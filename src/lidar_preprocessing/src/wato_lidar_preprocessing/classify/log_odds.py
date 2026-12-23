"""Log-odds ray-casting classifier (Amanatides-Woo).

All increments, thresholds, range weighting and the carve margin come from the
datasheet SensorModel (sensor_model.py). Two rules keep static structure out
of the dynamic set (measurements: docs/lidar_preprocessing_measurements.md):

- A frame's non-ground hits, from every scanner in it, shield their one-voxel
  neighbourhood from that frame's carving. Foliage, pole and edge voxels are
  partly free, so rays that clear the free part would otherwise carve them.
- Log-odds accumulate unclamped, so the verdict is the chunk's total evidence.
  A clamped walk lets the last few dozen observations decide: a wall passed
  through by the rays of a car driving away ends dynamic.
"""

from __future__ import annotations

import logging
import os

import numpy as np
from tqdm import tqdm

from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.ray_traversal import (
    ShardedLogOdds,
    accumulate_cov,
    compute_normal_table,
    make_cov_dicts,
)
from wato_lidar_preprocessing.sensor_model import SensorModel
from wato_lidar_preprocessing.voxel import voxel_indices

from .global_map_prior import GlobalMapPrior
from .io_helpers import load_world_full, sigmoid

log = logging.getLogger(__name__)


# Classification codes written to voxel_diag.npz.
# viz.py's _CLASS_COLORS keys must stay aligned with these values.
CLASS_STATIC = 0
CLASS_AMBIGUOUS = 1  # evidenced + has_hits + p_dynamic ≤ p_occ < p_static
CLASS_UNDER_EVIDENCED = 2  # has_hits but n_obs < min_observations
CLASS_FREE_ONLY = 3  # traversed but never hit (n_hits == 0)
CLASS_DYNAMIC = 4  # evidenced + has_hits + p_occ < p_dynamic_threshold

# Ray-traversal threads per process (ShardedLogOdds); None = every CPU.
_threads: int | None = None


def set_threads(n: int | None) -> None:
    """Threads the log-odds pass uses in this process: the pipeline gives each
    of its worker processes a share of the CPUs."""
    global _threads
    _threads = None if n is None else max(1, int(n))


def frame_groups(meta_rows: list[dict], canonical_lidar: str | None) -> list[list[int]]:
    """Indices of valid rows grouped into frames, in time order.

    With the canonical lidar in the chunk, deskew gave every sweep within the
    frame-sync tolerance of a canonical tick that tick's frame_id, so sweeps
    sharing a frame_id were recorded together. Otherwise frame_ids are
    per-lidar ordinals that collide across lidars, so each sweep is its own
    frame.
    """
    valid = [i for i, r in enumerate(meta_rows) if r.get("valid") is not False]
    shared = canonical_lidar is not None and any(
        meta_rows[i]["lidar_id"] == canonical_lidar for i in valid
    )
    groups: dict[tuple[str, int], list[int]] = {}
    for i in valid:
        fid = meta_rows[i].get("frame_id")
        key = ("frame", int(fid)) if shared and fid is not None else ("sweep", i)
        groups.setdefault(key, []).append(i)
    return sorted(
        groups.values(),
        key=lambda g: min(int(meta_rows[i]["reference_timestamp_ns"]) for i in g),
    )


def build_log_odds_grid(
    meta_rows: list[dict],
    cfg: ComponentConfig,
    origin: np.ndarray,
    chunk_id: str,
    *,
    cache_xyz: bool,
    cache_intensity: bool = True,
    pose_sigma_m: float,
    sensor_model: SensorModel,
    global_map_prior: GlobalMapPrior | None = None,
) -> tuple[
    list[np.ndarray | None],
    list[np.ndarray | None],
    list[np.ndarray | None],
    list[np.ndarray | None],
    list[np.ndarray],
    dict[int, list[np.ndarray]],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    """Pass 1: sub-pass 1a estimates per-voxel surface normals, sub-pass 1b
    ray-casts the log-odds grid frame by frame (frame_groups), with the
    incidence gate and the frame's hit shield. Caches xyz/intensity/
    ground/origin/keys per sweep for Pass 2.

    pose_sigma_m: per-bag SLAM pose noise (poses.parquet); sets the carve margin.
    global_map_prior: two-pass mode — map-matched endpoints get a one-time
        credibility-weighted prior shift; touches log_odds only.

    Returns (xyz_cache, intensity_cache, ground_mask_cache, origin_cache,
    sweep_keys, frame_keys, log_odds_arrays) where log_odds_arrays =
    (unique_keys, lo, n_obs, n_hits). origin_cache feeds Pass 2's near-range
    dynamic gate (cfg.dynamic_min_range_m).
    """
    cov_dicts = make_cov_dicts()

    voxel_size = cfg.voxel_size_m
    l_occ = sensor_model.l_occ
    l_free = sensor_model.l_free
    d_star = sensor_model.credibility_crossover_m(voxel_size)
    margin_m = sensor_model.carve_margin_m(pose_sigma_m)
    grazing_cos = sensor_model.grazing_cos_threshold(voxel_size)
    max_len = sensor_model.max_range_m
    log.info(
        "chunk %s log-odds model (%s): l_occ=%.3f l_free=%.3f "
        "d*=%.1fm carve_margin=%.3fm grazing_cos=%.2f (σ_range=%.3f "
        "σ_pose=%.3f) max_ray=%.1fm",
        chunk_id,
        sensor_model.name,
        l_occ,
        l_free,
        d_star,
        margin_m,
        grazing_cos,
        sensor_model.range_sigma_m,
        pose_sigma_m,
        max_len,
    )

    # Two-pass global prior: accumulate per-voxel max credibility across all
    # sweeps, applied ONCE after the carve pass (a prior shift, not gain).
    prior_keys_parts: list[np.ndarray] = []
    prior_cred_parts: list[np.ndarray] = []

    xyz_cache: list[np.ndarray | None] = []
    intensity_cache: list[np.ndarray | None] = []
    ground_mask_cache: list[np.ndarray | None] = []
    origin_cache: list[np.ndarray | None] = []
    sweep_keys: list[np.ndarray] = []
    frame_keys: dict[int, list[np.ndarray]] = {}

    # --- Sub-pass 1a: load sweeps, build caches/keys, accumulate per-voxel
    # point moments (non-ground returns) for surface-normal estimation. ------
    for row in tqdm(
        meta_rows,
        desc=f"classify chunk {chunk_id} pass 1a",
        unit="sweep",
    ):
        if row.get("valid") is False:
            xyz_cache.append(None)
            intensity_cache.append(None)
            ground_mask_cache.append(None)
            origin_cache.append(None)
            sweep_keys.append(np.empty(0, dtype=np.int64))
            continue

        xyz, intensity, sweep_origin, ground_mask = load_world_full(row["world_path"])

        if xyz.shape[0] == 0:
            xyz_cache.append(xyz if cache_xyz else None)
            intensity_cache.append(intensity if cache_xyz and cache_intensity else None)
            ground_mask_cache.append(ground_mask)
            origin_cache.append(sweep_origin)
            sweep_keys.append(np.empty(0, dtype=np.int64))
            continue

        # Fail fast before mutating any accumulators or caches for this sweep.
        if sweep_origin is None:
            raise ValueError(
                f"chunk {chunk_id} sweep {row.get('sweep_id')}: world NPZ "
                f"missing 'origin' field — re-run deskew to regenerate."
            )

        keys = voxel_indices(xyz, origin, voxel_size, chunk_id=chunk_id)
        sweep_keys.append(keys)
        xyz_cache.append(xyz if cache_xyz else None)
        intensity_cache.append(intensity if cache_xyz and cache_intensity else None)
        # ground_mask + origin always cached — cheap, and Pass 2 / sub-pass 1b
        # need them regardless of cache_xyz.
        ground_mask_cache.append(ground_mask)
        origin_cache.append(sweep_origin)

        fid = row.get("frame_id")
        if fid is not None:
            frame_keys.setdefault(int(fid), []).append(keys)

        # Normals from non-ground returns (kernel skips ground internally).
        accumulate_cov(xyz, ground_mask, origin, voxel_size, cov_dicts)

    # Estimate one surface normal per planar, sufficiently-observed voxel.
    normal_table = compute_normal_table(cov_dicts, min_pts=cfg.min_observations)
    del cov_dicts

    # --- Sub-pass 1b: ray traversal, one frame at a time, with the incidence
    # gate, the frame's hit shield, and the global prior. The grid is split
    # over threads by voxel key; each voxel's updates keep the sequential
    # order, so the result is the single-threaded kernel's, bit for bit. ------
    grid = ShardedLogOdds(_threads or os.cpu_count() or 1)
    groups = frame_groups(meta_rows, cfg.frame_sync.canonical_lidar)
    try:
        for group in tqdm(
            groups, desc=f"classify chunk {chunk_id} pass 1b", unit="frame"
        ):
            # Every scanner's non-ground returns in this frame shield their
            # voxel and its neighbours from the frame's own carving.
            hit_parts = [
                sweep_keys[i]
                if ground_mask_cache[i] is None
                else sweep_keys[i][~ground_mask_cache[i]]
                for i in group
            ]
            hit_keys = np.unique(np.concatenate(hit_parts))

            origins, endpoints, grounds = [], [], []
            for i in group:
                row = meta_rows[i]
                keys = sweep_keys[i]
                if keys.shape[0] == 0:
                    continue
                if xyz_cache[i] is not None:
                    xyz = xyz_cache[i]
                else:
                    xyz, _, _, _ = load_world_full(row["world_path"])
                origins.append(origin_cache[i])
                endpoints.append(xyz)
                grounds.append(ground_mask_cache[i])

            # Ground rays are traversed for their free-space evidence but add
            # no +l_occ at the endpoint: the road is not a mover, and
            # crediting it with occupancy makes every drive-over reinforce a
            # surface that Patchwork++ has already claimed. The kernel applies
            # this per point.
            grid.trace_frame(
                origins,
                endpoints,
                grounds,
                hit_keys,
                origin,
                voxel_size,
                margin_m,
                max_len,
                l_occ,
                l_free,
                d_star,
                normal_table,
                grazing_cos,
            )

            for i, xyz in zip([i for i in group if sweep_keys[i].shape[0]], endpoints):
                sweep_origin = origin_cache[i]
                ground_mask = ground_mask_cache[i]
                keys = sweep_keys[i]

                # Collect global-map matches for the one-time prior
                # (non-ground only).
                if global_map_prior is not None:
                    if ground_mask is not None:
                        boost_select = ~ground_mask
                        boost_xyz = xyz[boost_select]
                        boost_keys = keys[boost_select]
                    else:
                        boost_xyz = xyz
                        boost_keys = keys
                    if boost_xyz.shape[0] > 0:
                        map_hit, ranges = global_map_prior.query_sweep(
                            boost_xyz, sweep_origin
                        )
                        if map_hit.any():
                            cred = sensor_model.range_weight(
                                ranges[map_hit], voxel_size
                            )
                            prior_keys_parts.append(boost_keys[map_hit])
                            prior_cred_parts.append(cred.astype(np.float32))

        # One-time global-map prior shift over the chunk-wide matched voxels.
        if prior_keys_parts:
            grid.apply_global_map_boost(
                np.concatenate(prior_keys_parts),
                np.concatenate(prior_cred_parts),
                sensor_model.l_map_prior,
            )

        unique_keys, lo_vals, n_obs_vals, n_hits_vals = grid.arrays()
    finally:
        grid.close()
    return (
        xyz_cache,
        intensity_cache,
        ground_mask_cache,
        origin_cache,
        sweep_keys,
        frame_keys,
        (unique_keys, lo_vals, n_obs_vals, n_hits_vals),
    )


def classify_from_log_odds(
    unique_keys: np.ndarray,
    lo_vals: np.ndarray,
    n_obs_vals: np.ndarray,
    n_hits_vals: np.ndarray,
    cfg: ComponentConfig,
    sensor_model: SensorModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Return (static_arr, dynamic_arr, classification, diag).

    static if p_occ ≥ p_static (= p_hit), dynamic if p_occ < p_dynamic
    (= 1-p_hit) AND the voxel is evidenced with hits; the band between is
    AMBIGUOUS → not dynamic (conservative).

    A point is dynamic IFF its voxel is in dynamic_arr. Everything else —
    static, ambiguous, under-evidenced, free-only, and voxels never observed
    at all — is not dynamic: absence of evidence is not motion evidence.

    Both returned key arrays are sorted (unique_keys is sorted; boolean
    masking preserves order), so callers may use np.searchsorted directly.
    """
    if unique_keys.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return (
            empty,
            empty,
            np.empty(0, dtype=np.int8),
            {
                "n_evidenced": 0,
                "n_under_evidenced_with_hits": 0,
                "n_ambiguous": 0,
                "n_free_only": 0,
                "n_dynamic_voxels": 0,
            },
        )

    p_static_threshold = sensor_model.p_static_threshold
    p_dynamic_threshold = sensor_model.p_dynamic_threshold

    p_occ = sigmoid(lo_vals)
    evidenced = n_obs_vals >= cfg.min_observations
    # "Was anything ever measured here?" — a yes/no question, not a threshold.
    has_hits = n_hits_vals > 0

    static_mask = evidenced & has_hits & (p_occ >= p_static_threshold)
    static_arr = unique_keys[static_mask]

    free_only_mask = ~has_hits

    under_evidenced_with_hits_mask = (~evidenced) & has_hits

    ambiguous_mask = (
        evidenced
        & has_hits
        & (p_occ < p_static_threshold)
        & (p_occ >= p_dynamic_threshold)
    )

    dynamic_mask = evidenced & has_hits & (p_occ < p_dynamic_threshold)
    dynamic_arr = unique_keys[dynamic_mask]

    # CLASS_FREE_ONLY is the default; predicates below are mutually
    # exclusive partitions of (evidenced, has_hits, p_occ) space.
    classification = np.full(unique_keys.shape[0], CLASS_FREE_ONLY, dtype=np.int8)
    classification[under_evidenced_with_hits_mask] = CLASS_UNDER_EVIDENCED
    classification[dynamic_mask] = CLASS_DYNAMIC
    classification[ambiguous_mask] = CLASS_AMBIGUOUS
    classification[static_mask] = CLASS_STATIC

    diag = {
        "n_evidenced": int(evidenced.sum()),
        "n_under_evidenced_with_hits": int(under_evidenced_with_hits_mask.sum()),
        "n_ambiguous": int(ambiguous_mask.sum()),
        "n_free_only": int(free_only_mask.sum()),
        "n_dynamic_voxels": int(dynamic_mask.sum()),
    }
    return static_arr, dynamic_arr, classification, diag
