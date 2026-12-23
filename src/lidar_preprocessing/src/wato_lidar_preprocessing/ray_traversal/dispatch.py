"""Public dispatch surface for ray traversal.

Imports numba and the JIT kernel lazily. When numba is unavailable, every
public function raises ImportError with a clear remediation message — no
silent slow fallback.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

log = logging.getLogger(__name__)

_NUMBA_IMPORT_ERROR: BaseException | None = None
try:
    import numba
    import numba.types as _nbtypes
    from ._numba_kernel import (
        _accumulate_cov_numba,
        _apply_global_map_boost_numba,
        _build_normal_dicts_numba,
        _build_shield_numba,
        _extract_arrays_numba,
        _extract_cov_numba,
        _update_sweep_numba,
    )
    from . import _sharded_kernel

    _NUMBA_AVAILABLE = True
except Exception as _e:  # noqa: BLE001 — half-installed numba can raise AttributeError
    _NUMBA_AVAILABLE = False
    _NUMBA_IMPORT_ERROR = _e
    log.warning(
        "numba unavailable (%s: %s); log-odds classification will hard-fail "
        "when invoked.",
        type(_e).__name__,
        _e,
    )


_MISSING_NUMBA_MSG = (
    "log-odds classification requires numba; install it " "(pip install 'numba>=0.59')"
)


def _require_numba() -> None:
    if not _NUMBA_AVAILABLE:
        if _NUMBA_IMPORT_ERROR is not None:
            raise ImportError(
                f"{_MISSING_NUMBA_MSG}\n"
                f"(original error: {type(_NUMBA_IMPORT_ERROR).__name__}: "
                f"{_NUMBA_IMPORT_ERROR})"
            )
        raise ImportError(_MISSING_NUMBA_MSG)


def make_log_odds_dicts() -> tuple:
    """Return (log_odds, n_obs, n_hits) as Numba typed dicts.

    Hard-fails with ImportError if numba is not installed, instead of
    returning plain dicts that would cause the pipeline to silently run
    ~10^4× slower on real data.
    """
    _require_numba()
    log_odds = numba.typed.Dict.empty(
        key_type=_nbtypes.int64,
        value_type=_nbtypes.float32,
    )
    n_obs = numba.typed.Dict.empty(
        key_type=_nbtypes.int64,
        value_type=_nbtypes.int32,
    )
    n_hits = numba.typed.Dict.empty(
        key_type=_nbtypes.int64,
        value_type=_nbtypes.int32,
    )
    return log_odds, n_obs, n_hits


def make_cov_dicts() -> tuple:
    """Return (cnt, sx, sy, sz, sxx, syy, szz, sxy, sxz, syz) typed dicts for
    per-voxel surface-normal estimation. cnt is int32; the rest are float64."""
    _require_numba()
    cnt = numba.typed.Dict.empty(key_type=_nbtypes.int64, value_type=_nbtypes.int32)
    floats = [
        numba.typed.Dict.empty(key_type=_nbtypes.int64, value_type=_nbtypes.float64)
        for _ in range(9)
    ]
    return (cnt, *floats)


def make_normal_dicts() -> tuple:
    """Return (nx, ny, nz) typed dicts (int64 -> float32) for the carve gate."""
    _require_numba()
    return tuple(
        numba.typed.Dict.empty(key_type=_nbtypes.int64, value_type=_nbtypes.float32)
        for _ in range(3)
    )


def accumulate_cov(
    endpoints: np.ndarray,
    is_ground: np.ndarray | None,
    chunk_origin: np.ndarray,
    voxel_size: float,
    cov_dicts: tuple,
) -> None:
    """Accumulate per-voxel point moments from one sweep's non-ground endpoints."""
    _require_numba()
    if endpoints.shape[0] == 0:
        return
    if is_ground is None:
        ig = np.zeros(len(endpoints), dtype=np.bool_)
    else:
        ig = np.asarray(is_ground, dtype=np.bool_)
    _accumulate_cov_numba(
        endpoints.astype(np.float64),
        ig,
        float(chunk_origin[0]),
        float(chunk_origin[1]),
        float(chunk_origin[2]),
        float(voxel_size),
        *cov_dicts,
    )


def _normal_arrays(cov_dicts: tuple, min_pts: int) -> tuple:
    """(keys, nx, ny, nz, valid): every voxel's smallest-eigenvector normal of
    its return covariance (float32), valid for planar voxels with >= min_pts
    returns."""
    cnt = cov_dicts[0]
    n = len(cnt)
    keys = np.empty(n, dtype=np.int64)
    cnt_a = np.empty(n, dtype=np.int64)
    moments = [np.empty(n, dtype=np.float64) for _ in range(9)]
    _extract_cov_numba(*cov_dicts, keys, cnt_a, *moments)
    sx, sy, sz, sxx, syy, szz, sxy, sxz, syz = moments

    inv = 1.0 / np.maximum(cnt_a, 1)
    mx, my, mz = sx * inv, sy * inv, sz * inv
    # Covariance components (population): E[xx] - E[x]E[x], ...
    cxx = sxx * inv - mx * mx
    cyy = syy * inv - my * my
    czz = szz * inv - mz * mz
    cxy = sxy * inv - mx * my
    cxz = sxz * inv - mx * mz
    cyz = syz * inv - my * mz

    cov = np.empty((n, 3, 3), dtype=np.float64)
    cov[:, 0, 0] = cxx
    cov[:, 1, 1] = cyy
    cov[:, 2, 2] = czz
    cov[:, 0, 1] = cov[:, 1, 0] = cxy
    cov[:, 0, 2] = cov[:, 2, 0] = cxz
    cov[:, 1, 2] = cov[:, 2, 1] = cyz

    # eigh returns ascending eigenvalues; smallest-eigenvector is the normal.
    evals, evecs = np.linalg.eigh(cov)
    normals = evecs[:, :, 0]  # (n, 3)
    # Planarity: smallest eigenvalue much smaller than largest → a real plane.
    planar = evals[:, 0] <= 0.1 * np.maximum(evals[:, 2], 1e-12)
    valid = (cnt_a >= min_pts) & planar
    return (
        keys,
        normals[:, 0].astype(np.float32),
        normals[:, 1].astype(np.float32),
        normals[:, 2].astype(np.float32),
        valid,
    )


def compute_normals(cov_dicts: tuple, min_pts: int = 3) -> tuple:
    """Per-voxel surface normal (smallest-eigenvector of the return covariance)
    as (nx, ny, nz) dicts. Only planar voxels with >= min_pts returns get a
    normal; the rest are omitted (the carve gate treats them as carvable).
    """
    _require_numba()
    nx, ny, nz = make_normal_dicts()
    if len(cov_dicts[0]) == 0:
        return nx, ny, nz
    keys, nxa, nya, nza, valid = _normal_arrays(cov_dicts, min_pts)
    _build_normal_dicts_numba(keys, nxa, nya, nza, valid, nx, ny, nz)
    return nx, ny, nz


def compute_normal_table(cov_dicts: tuple, min_pts: int = 3) -> tuple:
    """compute_normals' normals as ShardedLogOdds' shared table
    (keys, nx, ny, nz); an empty table disables the incidence gate."""
    _require_numba()
    if len(cov_dicts[0]) == 0:
        return _empty_normal_table()
    keys, nxa, nya, nza, valid = _normal_arrays(cov_dicts, min_pts)
    if not valid.any():
        return _empty_normal_table()
    return _sharded_kernel.build_normal_table(
        keys[valid], nxa[valid], nya[valid], nza[valid], _capacity(int(valid.sum()))
    )


def _empty_normal_table() -> tuple:
    return (
        np.empty(0, np.int64),
        np.empty(0, np.float32),
        np.empty(0, np.float32),
        np.empty(0, np.float32),
    )


def _capacity(n: int) -> int:
    """A power-of-two table size holding n keys under the kernel's load cap."""
    cap = 16
    while cap * _sharded_kernel._MAX_LOAD <= n:
        cap *= 2
    return cap


def update_sweep_log_odds(
    sweep_origin: np.ndarray,
    endpoints: np.ndarray,
    is_ground: np.ndarray | None,
    chunk_origin: np.ndarray,
    voxel_size: float,
    margin_m: float,
    max_length_m: float,
    log_odds,
    n_obs,
    n_hits,
    l_occ: float,
    l_free: float,
    d_star: float,
    normal_dicts: tuple | None = None,
    grazing_cos: float = 0.0,
    shield=None,
) -> None:
    """Plumb a single sweep through the Numba DDA kernel.

    margin_m: carve stop-distance [m]. d_star: range-credibility crossover [m].
    normal_dicts: (nx, ny, nz) from compute_normals — occupied voxels grazed by
    the ray (|ray·n| < grazing_cos) are not carved. None disables the gate.
    shield: from build_hit_shield — voxels this sweep's rays must not carve.
    None disables it. Log-odds accumulate unclamped (order-independent).
    """
    _require_numba()
    if is_ground is None:
        ig = np.zeros(len(endpoints), dtype=np.bool_)
    else:
        ig = np.asarray(is_ground, dtype=np.bool_)
    if normal_dicts is None:
        nx, ny, nz = make_normal_dicts()
    else:
        nx, ny, nz = normal_dicts
    if shield is None:
        shield = make_shield_dict()
    _update_sweep_numba(
        float(sweep_origin[0]),
        float(sweep_origin[1]),
        float(sweep_origin[2]),
        endpoints.astype(np.float64),
        ig,
        float(chunk_origin[0]),
        float(chunk_origin[1]),
        float(chunk_origin[2]),
        float(voxel_size),
        float(margin_m),
        float(max_length_m),
        log_odds,
        n_obs,
        n_hits,
        float(l_occ),
        float(l_free),
        float(d_star),
        nx,
        ny,
        nz,
        float(grazing_cos),
        shield,
    )


def make_shield_dict():
    """Empty shield (int64 voxel key -> uint8) for update_sweep_log_odds."""
    _require_numba()
    return numba.typed.Dict.empty(key_type=_nbtypes.int64, value_type=_nbtypes.uint8)


def build_hit_shield(hit_keys: np.ndarray):
    """Shield for one frame: every voxel within one voxel of a hit voxel.

    hit_keys: voxel keys of the frame's non-ground returns, from every
    scanner in the frame. A voxel holding part of a surface (foliage, a pole,
    an edge) is also partly free, so a ray clearing the free part would carve
    it; the one-voxel margin also absorbs sub-voxel registration error
    between the frame's scanners.
    """
    shield = make_shield_dict()
    if hit_keys.size:
        _build_shield_numba(np.ascontiguousarray(hit_keys, dtype=np.int64), shield)
    return shield


def apply_global_map_boost(
    hit_keys: np.ndarray,
    hit_r_star: np.ndarray,
    l_occ_boost: float,
    log_odds,
) -> None:
    """Global-map prior boost for endpoints matched in the global static map.

    For each unique voxel key the sweep hit, take the max r_star across the
    sweep's hits and add `l_occ_boost * max_r_star` to that voxel's
    log_odds.

    Only touches log_odds — n_hits stays backed by real sweep returns so
    the has_hits gate isn't bypassed by the prior.
    """
    _require_numba()
    if hit_keys.size == 0:
        return
    unique_keys, inv = np.unique(hit_keys, return_inverse=True)
    max_r_star = np.zeros(len(unique_keys), dtype=np.float32)
    np.maximum.at(max_r_star, inv, hit_r_star.astype(np.float32))
    _apply_global_map_boost_numba(
        unique_keys.astype(np.int64),
        max_r_star,
        float(l_occ_boost),
        log_odds,
    )


def extract_log_odds_arrays(
    log_odds,
    n_obs,
    n_hits,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert the three typed dicts to sorted numpy arrays.

    Returns (unique_keys, lo_vals, n_obs_vals, n_hits_vals) sorted by key.
    """
    _require_numba()
    n = len(log_odds)
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    keys_buf = np.empty(n, dtype=np.int64)
    lo_buf = np.empty(n, dtype=np.float32)
    n_obs_buf = np.empty(n, dtype=np.int32)
    n_hits_buf = np.empty(n, dtype=np.int32)
    _extract_arrays_numba(
        log_odds, n_obs, n_hits, keys_buf, lo_buf, n_obs_buf, n_hits_buf
    )
    order = np.argsort(keys_buf)
    return keys_buf[order], lo_buf[order], n_obs_buf[order], n_hits_buf[order]


class ShardedLogOdds:
    """The log-odds grid of update_sweep_log_odds, ray-traced on n_shards
    threads. Each shard owns the voxels whose key hashes to it and walks every
    ray, so each voxel sees its updates in the single-threaded order and the
    grid is bit-identical to the typed-dict path (_sharded_kernel)."""

    def __init__(self, n_shards: int):
        _require_numba()
        self.n_shards = max(1, int(n_shards))
        self._state = [
            (
                np.full(1 << 16, _sharded_kernel.EMPTY, np.int64),
                np.zeros(1 << 16, np.float32),
                np.zeros(1 << 16, np.int32),
                np.zeros(1 << 16, np.int32),
                0,
            )
            for _ in range(self.n_shards)
        ]
        self._pool = (
            ThreadPoolExecutor(max_workers=self.n_shards) if self.n_shards > 1 else None
        )

    def _each_shard(self, fn) -> None:
        if self._pool is None:
            fn(0)
        else:
            for _ in self._pool.map(fn, range(self.n_shards)):
                pass

    def trace_frame(
        self,
        sweep_origins: list[np.ndarray],
        sweep_endpoints: list[np.ndarray],
        sweep_is_ground: list[np.ndarray | None],
        hit_keys: np.ndarray,
        chunk_origin: np.ndarray,
        voxel_size: float,
        margin_m: float,
        max_length_m: float,
        l_occ: float,
        l_free: float,
        d_star: float,
        normal_table: tuple,
        grazing_cos: float,
    ) -> None:
        """One frame's sweeps, in order: update_sweep_log_odds on each, with
        the frame's hit shield (hit_keys: its unique non-ground voxel keys;
        empty = no shield) and the normals' incidence gate."""
        if not sweep_endpoints:
            return
        endpoints = np.ascontiguousarray(
            np.concatenate([np.asarray(e, np.float64) for e in sweep_endpoints])
        )
        is_ground = np.concatenate(
            [
                np.zeros(len(e), np.bool_) if g is None else np.asarray(g, np.bool_)
                for e, g in zip(sweep_endpoints, sweep_is_ground)
            ]
        )
        offsets = np.zeros(len(sweep_endpoints) + 1, np.int64)
        np.cumsum([len(e) for e in sweep_endpoints], out=offsets[1:])
        origins = np.ascontiguousarray(np.stack(sweep_origins).astype(np.float64))
        hit_keys = np.ascontiguousarray(hit_keys, dtype=np.int64)
        nkeys, nx, ny, nz = normal_table

        def run(shard: int) -> None:
            self._state[shard] = _sharded_kernel.trace_frame_shard(
                shard,
                self.n_shards,
                origins,
                offsets,
                endpoints,
                is_ground,
                float(chunk_origin[0]),
                float(chunk_origin[1]),
                float(chunk_origin[2]),
                float(voxel_size),
                float(margin_m),
                float(max_length_m),
                float(l_occ),
                float(l_free),
                float(d_star),
                nkeys,
                nx,
                ny,
                nz,
                float(grazing_cos),
                hit_keys,
                *self._state[shard],
            )

        self._each_shard(run)

    def apply_global_map_boost(
        self, hit_keys: np.ndarray, hit_r_star: np.ndarray, l_occ_boost: float
    ) -> None:
        """apply_global_map_boost on this grid: log-odds only."""
        if hit_keys.size == 0:
            return
        unique_keys, inv = np.unique(hit_keys, return_inverse=True)
        max_r_star = np.zeros(len(unique_keys), dtype=np.float32)
        np.maximum.at(max_r_star, inv, hit_r_star.astype(np.float32))
        unique_keys = unique_keys.astype(np.int64)

        def run(shard: int) -> None:
            self._state[shard] = _sharded_kernel.boost_shard(
                shard,
                self.n_shards,
                unique_keys,
                max_r_star,
                float(l_occ_boost),
                *self._state[shard],
            )

        self._each_shard(run)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(unique_keys, lo, n_obs, n_hits) sorted by key, as
        extract_log_odds_arrays."""
        parts = []
        for keys, lo, n_obs, n_hits, _ in self._state:
            used = keys != _sharded_kernel.EMPTY
            parts.append((keys[used], lo[used], n_obs[used], n_hits[used]))
        keys = np.concatenate([p[0] for p in parts])
        order = np.argsort(keys)
        return (
            keys[order],
            np.concatenate([p[1] for p in parts])[order],
            np.concatenate([p[2] for p in parts])[order],
            np.concatenate([p[3] for p in parts])[order],
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
