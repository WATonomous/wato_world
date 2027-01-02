"""Step A — Deskew and project LiDAR sweeps into world frame.

Reads raw per-sweep NPZ + poses.parquet + calibration.json from ingest.
For each sweep, applies per-point pose interpolation so every point is
expressed in the SLAM world frame at its own sensor timestamp. Writes one
float64 world-frame NPZ per sweep plus a lidar_proc_index.parquet summary.

Patchwork++ runs on the raw sensor-frame xyz BEFORE deskewing (mirrors the
wato_monorepo C++ node). The resulting boolean mask rides along in the
world NPZ as `ground_mask` so downstream stages don't re-run Patchwork++.

Before both, returns the driver recorded in another direction than they were
fired in are turned back (``_beam_directions``); the raw files stay as they are.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from tqdm import tqdm

from wato_common.artifact_store import (
    ensure_local_dir,
    lidar_proc_dir,
    lidar_proc_index_path,
    lidar_sweeps_path,
)
from wato_common.artifacts.lidar_sweeps import WorldSweep, read_raw, write_world
from wato_common.geometry import PoseSample, batch_interpolate_poses
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import PROCESSED_SWEEPS_SCHEMA, ProcessedSweepMeta
from wato_common.sweep_times import NoPointTimesError, SweepClock
from wato_lidar_preprocessing._inputs import load_ego_T_lidar_dict
from wato_lidar_preprocessing.deskew._beam_directions import (
    DirectionFaults,
    correct_directions,
)
from wato_lidar_preprocessing.config import (
    ComponentConfig,
    FrameSyncParams,
    PatchworkParams,
)

log = logging.getLogger(__name__)


@dataclass
class DeskewResult:
    sweep_id: int
    lidar_id: str
    n_points: int
    deskewed: bool
    world_path: str


def _make_patchwork(params: PatchworkParams, *, required: bool = True) -> Optional[Any]:
    """Lazy-import + construct one Patchwork++ instance.

    Raises ImportError when ``required=True`` and pypatchworkpp isn't
    installed. Without ground extraction, ground points pollute both
    static_map.npz and dynamic_map.npz.
    """
    try:
        import pypatchworkpp  # type: ignore[import]
    except ImportError as exc:
        if required:
            raise ImportError(
                "pypatchworkpp is required for per-sweep ground extraction. "
                "Without it, ground points pollute both static_map.npz and "
                "dynamic_map.npz. Install via "
                "'uv pip install pypatchworkpp==1.0.4'. If you really need "
                "to run without ground extraction, set 'require_patchwork: "
                "false' in lidar_preprocessing.yaml."
            ) from exc
        log.warning(
            "pypatchworkpp not installed and require_patchwork=False — "
            "per-sweep ground extraction skipped. Ground points WILL "
            "pollute static_map.npz and dynamic_map.npz."
        )
        return None
    p = pypatchworkpp.Parameters()
    for k, v in params.to_patchwork_dict().items():
        setattr(p, k, v)
    return pypatchworkpp.patchworkpp(p)


def _estimate_ground_mask(
    xyz_lidar: np.ndarray,
    pw: Optional[Any],
) -> Optional[np.ndarray]:
    """Run Patchwork++ on sensor-frame points and return per-point ground mask.

    Returns None if pw is None (Patchwork++ unavailable).  Otherwise returns
    a bool array of shape (N,) where True == ground.
    """
    if pw is None or xyz_lidar.shape[0] == 0:
        return None

    pw.estimateGround(xyz_lidar.astype(np.float32))
    n = xyz_lidar.shape[0]
    mask = np.zeros(n, dtype=bool)
    try:
        idx = np.asarray(pw.getGroundIndices(), dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < n)]
        mask[idx] = True
    except AttributeError:
        # Older bindings without getGroundIndices — fall back to point-set
        # match. O(N log N), slightly less precise due to fp comparison.
        ground_pts = np.asarray(pw.getGround(), dtype=np.float32)
        if ground_pts.size == 0:
            return mask
        view_in = xyz_lidar.astype(np.float32).view([("", np.float32)] * 3).reshape(-1)
        view_g = ground_pts[:, :3].view([("", np.float32)] * 3).reshape(-1)
        mask = np.isin(view_in, view_g)
    return mask


def _assign_frame_ids(
    meta_rows: list[dict],
    frame_sync: FrameSyncParams,
) -> None:
    """Populate the ``frame_id`` field on each meta row in place.

    Two modes:

    1. canonical_lidar is None / absent from the chunk → per-lidar sequential
       frame_ids (0, 1, 2, ...) ordered by timestamp. Correct for single-
       lidar bags and the only safe fallback when the configured canonical
       is missing.

    2. canonical_lidar present → canonical sweeps anchor frames (0..N-1 by
       sorted timestamp); non-canonical sweeps within ±tolerance_ns of a
       canonical sweep inherit its frame_id, otherwise frame_id=None.

    Rows with valid=False always get frame_id=None.
    """
    tol_ns = frame_sync.tolerance_ns()
    canonical = frame_sync.canonical_lidar

    valid_rows = [r for r in meta_rows if r.get("valid", True) is not False]
    canonical_rows = (
        [r for r in valid_rows if r["lidar_id"] == canonical] if canonical else []
    )

    if not canonical_rows:
        # Mode 1: per-lidar sequential.
        if canonical:
            log.warning(
                "frame_sync.canonical_lidar=%r not present in chunk; "
                "falling back to per-lidar sequential frame_id",
                canonical,
            )
        by_lidar: dict[str, list[dict]] = {}
        for r in valid_rows:
            by_lidar.setdefault(r["lidar_id"], []).append(r)
        for rows in by_lidar.values():
            rows.sort(key=lambda r: int(r["reference_timestamp_ns"]))
            for i, r in enumerate(rows):
                r["frame_id"] = i
        for r in meta_rows:
            if r.get("valid", True) is False:
                r["frame_id"] = None
            elif "frame_id" not in r:
                r["frame_id"] = None
        return

    # Mode 2: canonical lidar present.
    canonical_rows.sort(key=lambda r: int(r["reference_timestamp_ns"]))
    can_ts = np.array(
        [int(r["reference_timestamp_ns"]) for r in canonical_rows], dtype=np.int64
    )
    for i, r in enumerate(canonical_rows):
        r["frame_id"] = i

    can_id_by_ts_id = {id(r): i for i, r in enumerate(canonical_rows)}

    for r in meta_rows:
        if r.get("valid", True) is False:
            r["frame_id"] = None
            continue
        if r["lidar_id"] == canonical:
            # Already assigned above; guard against None-typed `valid` rows.
            if "frame_id" not in r:
                r["frame_id"] = can_id_by_ts_id.get(id(r))
            continue
        ts = int(r["reference_timestamp_ns"])
        i = int(np.searchsorted(can_ts, ts))
        best = -1
        best_delta = tol_ns + 1
        for j in (i - 1, i):
            if 0 <= j < can_ts.size:
                d = abs(int(can_ts[j]) - ts)
                if d <= tol_ns and d < best_delta:
                    best = j
                    best_delta = d
        r["frame_id"] = int(best) if best >= 0 else None


@dataclass(frozen=True)
class Returns:
    """A sweep's kept returns, where the scanner saw them."""

    xyz: np.ndarray  # (N, 3) float64, sensor frame, directions corrected
    offset_ns: np.ndarray  # (N,), when each was fired, less the sweep's stamp
    time_source: str  # "point_time", "azimuth" or "none"
    faults: DirectionFaults
    intensity: Optional[np.ndarray]
    ring: Optional[np.ndarray]


def read_returns(
    raw_path: str,
    has_point_time: bool,
    lidar_id: str,
    clock: SweepClock,
    allow_uncompensated_motion: bool = False,
) -> Returns:
    # First of all, as the returns' order and holes tell what to correct, and the
    # times synthesized from azimuth read the directions.
    raw, faults = correct_directions(read_raw(raw_path), clock.sensor(lidar_id))
    # One keep mask for every per-point array, before Patchwork++ and before
    # the returns' times (the azimuth's anchor is the first kept point), so the
    # world sweep and every per-sweep file downstream index the same points.
    keep = clock.kept(raw)
    if not keep.all():
        log.debug("dropped %d returns from %s", int((~keep).sum()), raw_path)
    x = raw.x[keep].astype(np.float64)
    y = raw.y[keep].astype(np.float64)
    z = raw.z[keep].astype(np.float64)
    intensity = raw.intensity[keep] if raw.intensity is not None else None
    ring = raw.ring[keep] if raw.ring is not None else None

    n = x.shape[0]
    xyz_lidar = np.stack([x, y, z], axis=1)  # (N, 3)

    try:
        offset_ns, time_source = clock.offsets_ns(raw, keep, lidar_id, has_point_time)
    except NoPointTimesError as exc:
        if n > 0 and not allow_uncompensated_motion:
            raise ValueError(
                f"deskew has no way to compensate intra-sweep ego motion: {exc}. "
                "Either (a) re-ingest with a bag that has per-point times, (b) set "
                "synthesize_per_point_times: true to synthesize from azimuth "
                "(recommended for rotating LiDARs), or (c) set "
                "allow_uncompensated_motion: true if you accept smeared statics "
                "potentially leaking into dynamic_map.npz."
            ) from exc
        offset_ns, time_source = np.zeros(n, dtype=np.float64), "none"
    return Returns(xyz_lidar, offset_ns, time_source, faults, intensity, ring)


def place(
    xyz_lidar: np.ndarray,
    t_ns: np.ndarray,
    pose_samples: list[PoseSample],
    ego_T_lidar: np.ndarray,
) -> np.ndarray:
    """(N, 3) in the world, each return by the car's pose at its own time."""
    unique_ts, inv = np.unique(t_ns.astype(np.int64), return_inverse=True)
    world_T_ego_u = batch_interpolate_poses(pose_samples, unique_ts)
    world_T_lidar_u = world_T_ego_u @ ego_T_lidar  # (U,4,4) @ (4,4)
    R = world_T_lidar_u[inv, :3, :3]
    t = world_T_lidar_u[inv, :3, 3]
    return np.einsum("nij,nj->ni", R, xyz_lidar) + t


def _deskew_sweep(
    *,
    raw_path: str,
    header_timestamp_ns: int,
    has_point_time: bool,
    lidar_id: str,
    clock: SweepClock,
    pose_samples: list[PoseSample],
    ego_T_lidar: np.ndarray,
    pw: Optional[Any],
    allow_uncompensated_motion: bool = False,
) -> tuple[dict[str, np.ndarray], str, DirectionFaults]:
    """Transform one sweep from sensor frame to world frame (float64 xyz).

    Returns (arrays, time_source, faults).  ``arrays`` holds WorldSweep's fields
    (x, y, z, origin, and intensity / ring / ground_mask when available —
    ground_mask needs Patchwork++).  ``time_source`` says where the per-point times
    came from: "point_time" (the sweep's own field), "azimuth" (synthesized)
    or "none" (every point at the header pose — not deskewed). ``faults``: what
    was wrong with the returns' recorded directions, corrected here.
    """
    returns = read_returns(
        raw_path, has_point_time, lidar_id, clock, allow_uncompensated_motion
    )
    xyz_lidar, offset_ns = returns.xyz, returns.offset_ns

    # Per-sweep ground extraction runs in SENSOR frame.
    ground_mask = _estimate_ground_mask(xyz_lidar, pw)
    t_ns = header_timestamp_ns + clock.placed_ns(offset_ns)
    xyz_world = place(xyz_lidar, t_ns, pose_samples, ego_T_lidar)

    # Sensor origin at the sweep midpoint timestamp — halves worst-case
    # positional error vs picking sweep-start or sweep-end. The rays started
    # where the sensor was when it fired, wherever their points are placed.
    fired = np.unique((header_timestamp_ns + offset_ns).astype(np.int64))
    mid = batch_interpolate_poses(pose_samples, fired[[len(fired) // 2]])
    sensor_origin = (mid @ ego_T_lidar)[0, :3, 3].copy()

    out: dict[str, np.ndarray] = {
        "x": xyz_world[:, 0],
        "y": xyz_world[:, 1],
        "z": xyz_world[:, 2],
        "origin": sensor_origin,
    }
    if returns.intensity is not None:
        out["intensity"] = returns.intensity.astype(np.float32)
    if returns.ring is not None:
        out["ring"] = returns.ring
    if ground_mask is not None:
        out["ground_mask"] = ground_mask
    return out, returns.time_source, returns.faults


def _log_directions(chunk_id: str, lidar_id: str, found: list[DirectionFaults]) -> None:
    """One line per LiDAR on what its clouds' directions needed."""
    unchecked = sum(not f.checked for f in found)
    if unchecked:
        log.warning(
            "chunk %s, %s: %d of %d clouds are not firings x rings in firing order; "
            "their returns' directions can't be checked and stay as recorded",
            chunk_id,
            lidar_id,
            unchecked,
            len(found),
        )
    if any(f.any for f in found):
        log.info(
            "chunk %s, %s: of %d clouds, %d had every third firing in the direction "
            "of the one before and %d a firing's rings all in its first direction; "
            "corrected",
            chunk_id,
            lidar_id,
            len(found),
            sum(f.late_firings > 0 for f in found),
            sum(bool(f.turn_missing) for f in found),
        )


def process_chunk(
    cfg: ComponentConfig,
    bag_id: str,
    chunk_id: str,
) -> list[DeskewResult]:
    """Deskew all valid sweeps in a chunk and write world-frame NPZ files."""
    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    index_uri = lidar_proc_index_path(bag_id, chunk_id)

    poses = PoseLookup.load(bag_id, chunk_id)
    pose_samples = poses.samples
    if not pose_samples:
        log.warning("chunk %s has no valid poses; skipping deskew", chunk_id)
        write_table([], PROCESSED_SWEEPS_SCHEMA, index_uri)
        return []

    clock = cfg.clock()

    sweep_rows = read_rows(lidar_sweeps_path(bag_id, chunk_id))

    lidar_ids = {r["lidar_id"] for r in sweep_rows if r.get("valid", True)}
    ego_T_lidar_by_id = load_ego_T_lidar_dict(bag_id, lidar_ids)

    pw = _make_patchwork(cfg.patchwork, required=cfg.require_patchwork)

    results: list[DeskewResult] = []
    meta_rows: list[dict] = []
    n_zero_time_field = 0
    faults_by_lidar: dict[str, list[DirectionFaults]] = {}

    for row in tqdm(
        sweep_rows,
        desc=f"deskew chunk {chunk_id}",
        unit="sweep",
    ):
        if not row.get("valid", True):
            continue
        lid = row["lidar_id"]
        if lid not in ego_T_lidar_by_id:
            continue

        sweep_id = int(row["sweep_id"])
        header_ts = int(row["header_timestamp_ns"])

        # Skip a sweep whose time has no trusted pose rather than let
        # batch_interpolate_poses clamp it to a stale one; the valid=False row
        # tells downstream it existed.
        sweep_pose = poses.at(header_ts)
        if not sweep_pose.valid:
            meta_rows.append(
                ProcessedSweepMeta(
                    bag_id=bag_id,
                    chunk_id=chunk_id,
                    sweep_id=sweep_id,
                    lidar_id=lid,
                    reference_timestamp_ns=header_ts,
                    n_points_total=0,
                    n_points_static=0,
                    n_points_dynamic=0,
                    n_points_ground=0,
                    world_path="",
                    dynamic_mask_path="",
                    has_intensity=False,
                    deskewed=False,
                    valid=False,
                    drop_reason=f"pose_invalid: {sweep_pose.drop_reason} at the "
                    "sweep's time",
                ).model_dump()
            )
            continue

        has_pt = bool(row.get("has_point_time", False))
        raw_path = row["lidar_path"]
        ego_T_lidar = ego_T_lidar_by_id[lid]

        try:
            arrays, time_source, faults = _deskew_sweep(
                raw_path=raw_path,
                header_timestamp_ns=header_ts,
                has_point_time=has_pt,
                lidar_id=lid,
                clock=clock,
                pose_samples=pose_samples,
                ego_T_lidar=ego_T_lidar,
                pw=pw,
                allow_uncompensated_motion=cfg.allow_uncompensated_motion,
            )
        except Exception as exc:  # noqa: BLE001 — record failure, keep going
            log.exception("sweep %d deskew failed", sweep_id)
            # Explicit valid=False row distinguishes "sweep failed" from
            # "sweep never existed" for downstream stages.
            meta_rows.append(
                ProcessedSweepMeta(
                    bag_id=bag_id,
                    chunk_id=chunk_id,
                    sweep_id=sweep_id,
                    lidar_id=lid,
                    reference_timestamp_ns=header_ts,
                    n_points_total=0,
                    n_points_static=0,
                    n_points_dynamic=0,
                    n_points_ground=0,
                    world_path="",
                    dynamic_mask_path="",
                    has_intensity=False,
                    deskewed=False,
                    valid=False,
                    drop_reason=f"deskew_failed: {type(exc).__name__}: {exc}",
                ).model_dump()
            )
            continue

        if has_pt and time_source != "point_time":
            n_zero_time_field += 1
        deskewed = time_source != "none"
        faults_by_lidar.setdefault(lid, []).append(faults)

        out_uri = write_world(bag_id, chunk_id, sweep_id, WorldSweep(**arrays))

        n = arrays["x"].shape[0]

        # Cache world bbox + ground count so classify/ground don't re-scan
        # every NPZ to plan their work.
        if n > 0:
            xmin, xmax = float(arrays["x"].min()), float(arrays["x"].max())
            ymin, ymax = float(arrays["y"].min()), float(arrays["y"].max())
            zmin, zmax = float(arrays["z"].min()), float(arrays["z"].max())
        else:
            xmin = xmax = ymin = ymax = zmin = zmax = None

        n_ground = int(arrays["ground_mask"].sum()) if "ground_mask" in arrays else 0

        result = DeskewResult(
            sweep_id=sweep_id,
            lidar_id=lid,
            n_points=n,
            deskewed=deskewed,
            world_path=out_uri,
        )
        results.append(result)

        meta = ProcessedSweepMeta(
            bag_id=bag_id,
            chunk_id=chunk_id,
            sweep_id=sweep_id,
            lidar_id=lid,
            reference_timestamp_ns=header_ts,
            n_points_total=n,
            n_points_static=0,
            n_points_dynamic=0,
            n_points_ground=n_ground,
            world_path=out_uri,
            dynamic_mask_path="",
            has_intensity="intensity" in arrays,
            deskewed=deskewed,
            world_xmin=xmin,
            world_xmax=xmax,
            world_ymin=ymin,
            world_ymax=ymax,
            world_zmin=zmin,
            world_zmax=zmax,
        )
        meta_rows.append(meta.model_dump())

    # Assign frame_id before persisting the parquet so the on-disk index
    # already carries it (classify reads the column back).
    _assign_frame_ids(meta_rows, cfg.frame_sync)

    if n_zero_time_field:
        log.info(
            "chunk %s: %d sweeps carry an all-zero per-point time field; "
            "treated as missing (times synthesized from azimuth where enabled)",
            chunk_id,
            n_zero_time_field,
        )

    for lid, found in sorted(faults_by_lidar.items()):
        _log_directions(chunk_id, lid, found)

    write_table(meta_rows, PROCESSED_SWEEPS_SCHEMA, index_uri)
    log.info("deskewed %d sweeps for chunk %s", len(results), chunk_id)
    return results
