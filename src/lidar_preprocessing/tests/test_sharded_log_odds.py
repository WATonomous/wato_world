"""ShardedLogOdds against the readable Python kernel: bit-identical grids.

The sharded grid splits voxels over threads by key and keeps each voxel's
updates in the single-threaded order, and both do the same float64 arithmetic,
rounded to float32 at the same steps. So its log-odds, observation and hit
counts must equal _update_sweep_python's exactly, whatever the shard count, with every gate on: range weighting, the carve margin, over-length
rays, ground endpoints, the frame's hit shield, the incidence gate and the
two-pass global-map boost.
"""

from __future__ import annotations

import numpy as np
import pytest

from wato_lidar_preprocessing.ray_traversal import (
    _NUMBA_AVAILABLE,
    ShardedLogOdds,
    accumulate_cov,
    compute_normal_table,
    make_cov_dicts,
)
from wato_lidar_preprocessing.ray_traversal._keys import SHIFT_X, SHIFT_Y

from ._python_kernel import _update_sweep_python

requires_numba = pytest.mark.skipif(not _NUMBA_AVAILABLE, reason="numba unavailable")

_PACK = np.array([1 << SHIFT_X, 1 << SHIFT_Y, 1], dtype=np.int64)
_MODEL = dict(margin_m=0.12, max_length_m=9.0, l_occ=1.99, l_free=0.41, d_star=4.0)
# A sensor origin exactly on a voxel face sends a ray leaving it backwards into
# its first voxel at t = 0, where both kernels' range weight d_star / t divides
# by zero; real origins (floats against a bbox-derived chunk origin) never sit
# there, so the scenes keep theirs off the grid.
_OFF_GRID = np.array([0.013, 0.027, 0.041])


def _keys(xyz, chunk_origin, voxel_size):
    return np.floor((xyz - chunk_origin) / voxel_size).astype(np.int64) @ _PACK


def _scene(seed: int):
    """Frames of one or two sweeps: a wall, a pole, a moving box and noise,
    seen from a moving origin; some rays beyond max_length_m. Origins sit off
    the voxel grid (_OFF_GRID)."""
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(6):
        sweeps = []
        for s in range(1 + f % 2):
            origin = np.array([0.3 * f + 0.07 * s, 0.11, 1.6]) + _OFF_GRID
            wall = np.column_stack(
                [rng.uniform(-4, 6, 120), np.full(120, 5.0), rng.uniform(0, 3, 120)]
            )
            pole = np.column_stack(
                [np.full(30, 2.0), np.full(30, -3.0), rng.uniform(0, 4, 30)]
            ) + rng.normal(0, 0.02, (30, 3))
            mover = rng.uniform(-0.5, 0.5, (40, 3)) + [1.0 + 0.5 * f, 1.5, 0.8]
            ground = np.column_stack(
                [rng.uniform(-6, 6, 80), rng.uniform(-6, 6, 80), np.zeros(80)]
            )
            far = rng.uniform(-1, 1, (10, 3)) + [12.0, 0.0, 1.0]
            xyz = np.concatenate([wall, pole, mover, ground, far])
            is_ground = np.zeros(len(xyz), bool)
            is_ground[190:270] = True
            sweeps.append((origin, xyz, is_ground))
        frames.append(sweeps)
    return frames


def _normals(table) -> list[dict[int, float]]:
    """The normal table as the reference's (nx, ny, nz) lookups."""
    keys, *normals = table
    used = keys >= 0
    return [dict(zip(keys[used].tolist(), n[used].tolist())) for n in normals]


def _reference(frames, chunk_origin, voxel_size, table, boost):
    nx, ny, nz = _normals(table)
    lo, n_obs, n_hits = {}, {}, {}
    neighbours = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3) @ _PACK
    for sweeps in frames:
        hits = np.unique(
            np.concatenate(
                [_keys(x[~g], chunk_origin, voxel_size) for _, x, g in sweeps]
            )
        )
        shield = set((hits[:, None] + neighbours).ravel().tolist())
        for origin, xyz, g in sweeps:
            _update_sweep_python(
                origin,
                xyz,
                g,
                chunk_origin,
                voxel_size,
                log_odds=lo,
                n_obs=n_obs,
                n_hits=n_hits,
                nx=nx,
                ny=ny,
                nz=nz,
                grazing_cos=0.86,
                shield=shield,
                **_MODEL,
            )
    if boost is not None:
        best: dict[int, float] = {}
        for k, r_star in zip(*(b.tolist() for b in boost)):
            best[k] = max(best.get(k, 0.0), r_star)
        for k, r_star in best.items():
            lo[k] = np.float32(lo.get(k, 0.0)) + np.float32(1.5 * r_star)
    keys = sorted(lo)
    return (
        np.array(keys, np.int64),
        np.array([lo[k] for k in keys], np.float32),
        np.array([n_obs.get(k, 0) for k in keys], np.int32),
        np.array([n_hits.get(k, 0) for k in keys], np.int32),
    )


def _sharded(frames, chunk_origin, voxel_size, table, boost, n_shards):
    grid = ShardedLogOdds(n_shards)
    try:
        for sweeps in frames:
            hits = np.unique(
                np.concatenate(
                    [_keys(x[~g], chunk_origin, voxel_size) for _, x, g in sweeps]
                )
            )
            grid.trace_frame(
                [o for o, _, _ in sweeps],
                [x for _, x, _ in sweeps],
                [g for _, _, g in sweeps],
                hits,
                chunk_origin,
                voxel_size,
                _MODEL["margin_m"],
                _MODEL["max_length_m"],
                _MODEL["l_occ"],
                _MODEL["l_free"],
                _MODEL["d_star"],
                table,
                0.86,
            )
        if boost is not None:
            grid.apply_global_map_boost(*boost, 1.5)
        return grid.arrays()
    finally:
        grid.close()


@requires_numba
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("n_shards", [1, 3, 8])
def test_sharded_grid_is_bit_identical_to_the_python_kernel(seed, n_shards):
    voxel_size = 0.25
    chunk_origin = np.array([-8.0, -8.0, -2.0])
    frames = _scene(seed)

    cov = make_cov_dicts()
    for sweeps in frames:
        for _, xyz, g in sweeps:
            accumulate_cov(xyz, g, chunk_origin, voxel_size, cov)
    table = compute_normal_table(cov, min_pts=3)
    assert len(_normals(table)[0]) > 0  # the wall's voxels: the incidence gate is live

    rng = np.random.default_rng(100 + seed)
    some = np.concatenate([x for _, x, _ in frames[0]])[::7]
    boost = (
        _keys(some, chunk_origin, voxel_size),
        rng.uniform(0.1, 1.0, len(some)).astype(np.float32),
    )

    expected = _reference(frames, chunk_origin, voxel_size, table, boost)
    got = _sharded(frames, chunk_origin, voxel_size, table, boost, n_shards)
    for e, g in zip(expected, got):
        assert e.dtype == g.dtype
        np.testing.assert_array_equal(g, e)


@requires_numba
def test_sharded_grid_grows_past_its_initial_tables():
    """Far more voxels than a shard's first table holds (rays within
    max_length_m, so they carve): rehashing keeps every value."""
    rng = np.random.default_rng(5)
    voxel_size = 0.05
    chunk_origin = np.array([-20.0, -20.0, -5.0])
    frames = [
        [(_OFF_GRID, rng.uniform(-5, 5, (2000, 3)), np.zeros(2000, bool))]
        for _ in range(3)
    ]
    no_normals = compute_normal_table(make_cov_dicts())
    expected = _reference(frames, chunk_origin, voxel_size, no_normals, None)
    got = _sharded(
        frames,
        chunk_origin,
        voxel_size,
        no_normals,
        None,
        2,
    )
    assert len(expected[0]) > 2 * (1 << 16)
    for e, g in zip(expected, got):
        np.testing.assert_array_equal(g, e)
