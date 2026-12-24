"""Unit tests for the Amanatides-Woo DDA kernels.

The kernel takes the carve margin directly in metres (margin_m) and a
beam-footprint credibility crossover d_star (range weighting is always on,
scaling every update by min(1, d_star / d)). Passing a very large d_star
recovers unweighted behaviour for the geometry-only tests.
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

# Large enough that min(1, d_star/d) == 1 for every endpoint in these tests,
# i.e. range weighting is a no-op.
_NO_WEIGHT = 1e12


def _pack(vx: int, vy: int, vz: int) -> int:
    return (vx << SHIFT_X) | (vy << SHIFT_Y) | vz


_NO_HITS = np.empty(0, np.int64)  # no shield


def _trace(
    sweep_origin,
    endpoints,
    is_ground,
    chunk_origin,
    voxel_size,
    margin_m,
    max_length_m,
    l_occ,
    l_free,
    d_star,
    hit_keys=_NO_HITS,
    normal_table=None,
    grazing_cos=0.0,
    grid=None,
):
    """One sweep through ShardedLogOdds: (keys, log-odds, n_obs, n_hits)."""
    grid = grid or ShardedLogOdds(1)
    if normal_table is None:
        normal_table = compute_normal_table(make_cov_dicts())
    grid.trace_frame(
        [sweep_origin],
        [endpoints],
        [is_ground],
        hit_keys,
        chunk_origin,
        voxel_size,
        margin_m,
        max_length_m,
        l_occ,
        l_free,
        d_star,
        normal_table,
        grazing_cos,
    )
    return grid.arrays()


def _shield(hit_keys) -> set[int]:
    """Every voxel within one voxel of a hit."""
    return {
        _pack(x + dx, y + dy, z + dz)
        for x, y, z in (_unpack(int(k)) for k in hit_keys)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    }


def _assert_matches_the_python_reference(*sweep, hit_keys=_NO_HITS):
    """The same voxels, counts and float32 log-odds, bit for bit."""
    lo: dict[int, np.float32] = {}
    n_obs: dict[int, np.int32] = {}
    n_hits: dict[int, np.int32] = {}
    *geometry, l_occ, l_free, d_star = sweep
    _update_sweep_python(
        *geometry,
        lo,
        n_obs,
        n_hits,
        l_occ,
        l_free,
        d_star,
        shield=_shield(hit_keys),
    )
    p_keys = np.array(sorted(lo), dtype=np.int64)
    n_keys, n_lo, n_no, n_nh = _trace(*sweep, hit_keys=hit_keys)
    assert np.array_equal(n_keys, p_keys), "voxel-key sets differ between kernels"
    assert np.array_equal(n_no, [n_obs[k] for k in p_keys]), "n_obs differ"
    assert np.array_equal(n_nh, [n_hits.get(k, 0) for k in p_keys]), "n_hits differ"
    assert n_lo.dtype == np.float32
    assert np.array_equal(n_lo, np.array([lo[k] for k in p_keys], np.float32)), (
        "log-odds differ between the Numba and Python kernels — the DDA "
        "implementations have diverged (likely a t_max init bug)"
    )


@requires_numba
def test_same_voxel_ray():
    """Origin and endpoint inside the same voxel: one endpoint hit, no carving."""
    sweep_origin = np.array([0.05, 0.05, 0.05])
    endpoints = np.array([[0.10, 0.05, 0.05]])  # both inside voxel (0,0,0)
    chunk_origin = np.zeros(3)

    keys, lo_vals, n_obs_vals, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=0.15,
        margin_m=0.15,
        max_length_m=80.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=_NO_WEIGHT,
    )
    assert keys.size == 1, f"expected 1 voxel touched, got {keys.size}"
    expected_key = _pack(0, 0, 0)
    assert int(keys[0]) == expected_key
    assert int(n_hits_vals[0]) == 1
    assert int(n_obs_vals[0]) == 1
    np.testing.assert_array_equal(lo_vals, np.array([0.85], dtype=np.float32))


@requires_numba
def test_python_parity():
    """Numba kernel must produce bit-identical f32 to the Python reference.

    Random rays spanning all 8 octants so every sign combination of
    (dxn, dyn, dzn) is exercised.
    """
    rng = np.random.default_rng(seed=42)
    n_rays = 50
    endpoints = rng.uniform(-3.0, 3.0, size=(n_rays, 3))
    is_ground = rng.choice([True, False], size=n_rays)
    sweep_origin = np.array([0.001, -0.002, 0.003])  # not on a voxel boundary
    chunk_origin = np.array([-5.0, -5.0, -5.0])
    voxel_size = 0.15
    margin_m = 0.15
    max_length_m = 80.0
    l_occ, l_free = 0.85, 0.40
    d_star = _NO_WEIGHT

    _assert_matches_the_python_reference(
        sweep_origin,
        endpoints,
        is_ground,
        chunk_origin,
        voxel_size,
        margin_m,
        max_length_m,
        l_occ,
        l_free,
        d_star,
    )


@requires_numba
def test_range_weight_large_d_star_endpoint_unweighted():
    """With d_star >> length, a 500m endpoint gets +l_occ unchanged."""
    sweep_origin = np.array([0.001, 0.0, 0.0])
    endpoints = np.array([[500.001, 0.0, 0.0]])  # ~500m endpoint
    chunk_origin = np.array([0.0, 0.0, 0.0])

    keys, lo_vals, _, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=1.0,
        margin_m=1.0,
        max_length_m=1000.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=_NO_WEIGHT,
    )
    endpoint_key = _pack(500, 0, 0)
    idx = np.searchsorted(keys, endpoint_key)
    assert keys[idx] == endpoint_key
    assert int(n_hits_vals[idx]) == 1
    np.testing.assert_allclose(float(lo_vals[idx]), 0.85, atol=1e-6)


@requires_numba
def test_range_weight_endpoint_scaled_by_d_star_over_length():
    """Endpoint l_occ scales by min(1, d_star/length) for length > d_star."""
    sweep_origin = np.array([0.001, 0.0, 0.0])
    # 500m endpoint, d_star=200 → r* = 200/500 = 0.4
    endpoints = np.array([[500.001, 0.0, 0.0]])
    chunk_origin = np.array([0.0, 0.0, 0.0])

    keys, lo_vals, _, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=1.0,
        margin_m=1.0,
        max_length_m=1000.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=200.0,
    )
    endpoint_key = _pack(500, 0, 0)
    idx = np.searchsorted(keys, endpoint_key)
    assert keys[idx] == endpoint_key
    assert int(n_hits_vals[idx]) == 1
    length = 500.0  # endpoint - origin along x ≈ 500
    expected = 0.85 * min(1.0, 200.0 / length)
    np.testing.assert_allclose(float(lo_vals[idx]), expected, rtol=1e-5)


@requires_numba
def test_range_weight_endpoint_inside_d_star_is_unweighted():
    """Endpoints at d <= d_star get full l_occ (min(1, d_star/d) pins r* to 1.0)."""
    sweep_origin = np.array([0.001, 0.0, 0.0])
    # 50m endpoint, d_star=200 → r* = min(1, 200/50) = 1.0
    endpoints = np.array([[50.001, 0.0, 0.0]])
    chunk_origin = np.array([0.0, 0.0, 0.0])

    keys, lo_vals, _, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=1.0,
        margin_m=1.0,
        max_length_m=200.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=200.0,
    )
    endpoint_key = _pack(50, 0, 0)
    idx = np.searchsorted(keys, endpoint_key)
    assert keys[idx] == endpoint_key
    assert int(n_hits_vals[idx]) == 1
    np.testing.assert_allclose(float(lo_vals[idx]), 0.85, atol=1e-6)


@requires_numba
def test_range_weight_per_voxel_free_space_uses_t_entry():
    """Traversed voxels are weighted by their own near-edge distance, not the endpoint's.

    Long ray (20 voxels at voxel_size=1 → 20m endpoint), d_star=5. Near voxels
    (t_entry <= 5) keep full -l_free; far voxels (t_entry > 5) get
    -l_free * (5 / t_entry). A 20m ray's near-field carving at voxel x=1 stays
    at full weight even though the endpoint at x=20 is down-weighted to 0.25.
    """
    sweep_origin = np.array([0.001, 0.0, 0.0])
    endpoints = np.array([[20.001, 0.0, 0.0]])
    chunk_origin = np.array([0.0, 0.0, 0.0])

    keys, lo_vals, _, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=1.0,
        margin_m=1.0,
        max_length_m=50.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=5.0,
    )

    # Voxel at cx=1: entered at t_entry ≈ 0.999 → r*_t = min(1, 5/0.999) = 1.0
    idx_near = np.searchsorted(keys, _pack(1, 0, 0))
    assert keys[idx_near] == _pack(1, 0, 0)
    assert int(n_hits_vals[idx_near]) == 0, "free-space voxel must have n_hits=0"
    np.testing.assert_allclose(float(lo_vals[idx_near]), -0.40, atol=1e-5)

    # Voxel at cx=10: t_entry ≈ 9.999 → r*_t ≈ 5/9.999
    idx_mid = np.searchsorted(keys, _pack(10, 0, 0))
    assert keys[idx_mid] == _pack(10, 0, 0)
    assert int(n_hits_vals[idx_mid]) == 0
    expected_mid = -0.40 * (5.0 / 9.999)
    np.testing.assert_allclose(float(lo_vals[idx_mid]), expected_mid, rtol=1e-4)

    # Voxel at cx=15: t_entry ≈ 14.999 → r*_t ≈ 5/14.999
    idx_far = np.searchsorted(keys, _pack(15, 0, 0))
    assert keys[idx_far] == _pack(15, 0, 0)
    expected_far = -0.40 * (5.0 / 14.999)
    np.testing.assert_allclose(float(lo_vals[idx_far]), expected_far, rtol=1e-4)

    # Near voxel must be more strongly carved than far voxel.
    assert (
        float(lo_vals[idx_near])
        < float(lo_vals[idx_mid])
        < float(lo_vals[idx_far])
        < 0.0
    )


@requires_numba
def test_range_weight_python_parity():
    """Parity test with range weighting active (small d_star) on both kernels."""
    rng = np.random.default_rng(seed=43)
    n_rays = 50
    endpoints = rng.uniform(-150.0, 150.0, size=(n_rays, 3))
    is_ground = rng.choice([True, False], size=n_rays)
    sweep_origin = np.array([0.001, -0.002, 0.003])
    chunk_origin = np.array([-200.0, -200.0, -200.0])
    voxel_size = 0.5
    margin_m = 0.5
    max_length_m = 300.0
    l_occ, l_free = 1.20, 0.25
    d_star = 50.0  # small enough that many endpoints are down-weighted

    _assert_matches_the_python_reference(
        sweep_origin,
        endpoints,
        is_ground,
        chunk_origin,
        voxel_size,
        margin_m,
        max_length_m,
        l_occ,
        l_free,
        d_star,
    )


@requires_numba
def test_normal_table_recovers_plane_normal():
    """A voxel filled with points on a y-z plane yields a normal along ±x."""
    rng = np.random.default_rng(0)
    # Points spread in y,z within voxel (0,0,0), nearly constant x → normal ≈ x.
    n = 40
    pts = np.empty((n, 3))
    pts[:, 0] = 0.5 + rng.normal(0, 0.001, n)  # thin in x
    pts[:, 1] = rng.uniform(0.0, 1.0, n)
    pts[:, 2] = rng.uniform(0.0, 1.0, n)
    is_ground = np.zeros(n, dtype=bool)

    cov = make_cov_dicts()
    accumulate_cov(pts, is_ground, np.zeros(3), 1.0, cov)
    keys, nx, ny, nz = compute_normal_table(cov, min_pts=3)

    slot = np.flatnonzero(keys == _pack(0, 0, 0))
    assert slot.size == 1, "a planar, well-populated voxel must get a normal"
    normal = np.array([nx[slot[0]], ny[slot[0]], nz[slot[0]]])
    assert abs(abs(normal[0]) - 1.0) < 0.05, f"normal should align with x, got {normal}"


def test_incidence_gate_skips_grazing_carve_python_kernel():
    """A through-ray grazing an occupied voxel (|ray·n| < grazing_cos) must not
    carve it; a head-on ray through the same voxel must carve it.

    Voxel (5,0,0) holds a wall whose normal points +x. A ray travelling +y
    skims the wall (dot=0) → no carve. A ray travelling +x hits it head-on
    (dot=1) → carve.
    """
    wall = _pack(5, 0, 0)
    nx = {wall: 1.0}
    ny = {wall: 0.0}
    nz = {wall: 0.0}
    chunk_origin = np.zeros(3)

    # Grazing ray: travels +y through column x-voxel 5.
    lo_g: dict[int, np.float32] = {}
    no_g: dict[int, np.int32] = {}
    nh_g: dict[int, np.int32] = {}
    _update_sweep_python(
        np.array([5.5, -3.0, 0.5]),
        np.array([[5.5, 3.0, 0.5]]),
        None,
        chunk_origin,
        1.0,
        0.5,
        50.0,
        lo_g,
        no_g,
        nh_g,
        0.85,
        0.40,
        _NO_WEIGHT,
        nx,
        ny,
        nz,
        0.5,
    )
    assert wall not in lo_g, "grazing ray must not carve the occupied wall voxel"

    # Head-on ray: travels +x through the same voxel.
    lo_h: dict[int, np.float32] = {}
    no_h: dict[int, np.int32] = {}
    nh_h: dict[int, np.int32] = {}
    _update_sweep_python(
        np.array([0.5, 0.5, 0.5]),
        np.array([[9.5, 0.5, 0.5]]),
        None,
        chunk_origin,
        1.0,
        0.5,
        50.0,
        lo_h,
        no_h,
        nh_h,
        0.85,
        0.40,
        _NO_WEIGHT,
        nx,
        ny,
        nz,
        0.5,
    )
    assert float(lo_h.get(wall, 0.0)) < 0.0, "head-on ray must carve the wall voxel"


def test_missing_numba_hard_fail_dispatch(monkeypatch):
    """When _NUMBA_AVAILABLE is False, ShardedLogOdds must raise ImportError."""
    import wato_lidar_preprocessing.ray_traversal.dispatch as dispatch_mod

    monkeypatch.setattr(dispatch_mod, "_NUMBA_AVAILABLE", False)
    monkeypatch.setattr(dispatch_mod, "_NUMBA_IMPORT_ERROR", None)

    with pytest.raises(ImportError) as exc_info:
        dispatch_mod.ShardedLogOdds(1)
    msg = str(exc_info.value)
    assert "install" in msg.lower() and "numba" in msg.lower()


@requires_numba
def test_over_length_ray_registers_endpoint_hit_only():
    """A ray longer than max_length_m must skip the carve but STILL register
    its endpoint hit (range-weighted). Regression: over-length rays used to
    be skipped entirely, leaving far voxels unobserved."""
    sweep_origin = np.zeros(3)
    endpoints = np.array([[60.0, 0.0, 0.0]])  # length 60 > max 50
    chunk_origin = np.array([-1.0, -1.0, -1.0])
    voxel_size = 0.15
    d_star = 40.0

    keys, lo_vals, n_obs_vals, n_hits_vals = _trace(
        sweep_origin,
        endpoints,
        None,
        chunk_origin,
        voxel_size=voxel_size,
        margin_m=0.15,
        max_length_m=50.0,
        l_occ=0.85,
        l_free=0.40,
        d_star=d_star,
    )
    assert (
        keys.size == 1
    ), f"only the endpoint voxel may be touched (no carve); got {keys.size}"
    assert int(n_hits_vals[0]) == 1
    assert int(n_obs_vals[0]) == 1
    expected = np.float32(0.85 * (d_star / 60.0))
    np.testing.assert_array_equal(lo_vals, np.array([expected], dtype=np.float32))


@requires_numba
def test_over_length_ray_python_parity():
    """Numba and Python kernels agree on over-length ray handling."""
    rng = np.random.default_rng(seed=7)
    n_rays = 30
    # Mix of in-range and over-length rays in all octants.
    endpoints = np.concatenate(
        [
            rng.uniform(-3.0, 3.0, size=(n_rays, 3)),
            rng.uniform(-90.0, 90.0, size=(n_rays, 3)),
        ]
    )
    is_ground = rng.choice([True, False], size=2 * n_rays)
    sweep_origin = np.array([0.001, -0.002, 0.003])
    chunk_origin = np.array([-100.0, -100.0, -100.0])
    voxel_size = 0.15
    margin_m = 0.15
    max_length_m = 5.0  # forces many rays over-length
    l_occ, l_free = 0.85, 0.40
    d_star = 3.0

    _assert_matches_the_python_reference(
        sweep_origin,
        endpoints,
        is_ground,
        chunk_origin,
        voxel_size,
        margin_m,
        max_length_m,
        l_occ,
        l_free,
        d_star,
    )


# ---------------------------------------------------------------------------
# Frame hit shield and unclamped accumulation
# ---------------------------------------------------------------------------


def _unpack(key: int) -> tuple[int, int, int]:
    mask = (1 << SHIFT_Y) - 1
    return (key >> SHIFT_X) & mask, (key >> SHIFT_Y) & mask, key & mask


def _kernel_shield(*hits: int) -> list[int]:
    """Both of two shards' shield voxels for one frame's hits."""
    from wato_lidar_preprocessing.ray_traversal._sharded_kernel import (
        EMPTY,
        _shard_shield,
    )

    keys = np.array(hits, dtype=np.int64)
    tables = [_shard_shield(keys, shard, 2) for shard in range(2)]
    return [int(k) for table in tables for k in table[table != EMPTY]]


@requires_numba
def test_hit_shield_covers_one_voxel_neighbourhood():
    """A hit shields its own voxel and all 26 neighbours, nothing farther."""
    shield = _kernel_shield(_pack(5, 5, 5))
    expected = {
        _pack(5 + dx, 5 + dy, 5 + dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
    }
    assert sorted(shield) == sorted(expected)
    assert _pack(7, 5, 5) not in shield


@requires_numba
def test_hit_shield_stays_inside_the_grid():
    """A hit on the grid edge must not wrap a -1 index into another axis's bits
    (that would alias a real voxel far away)."""
    shield = _kernel_shield(_pack(0, 0, 0))
    assert len(shield) == 8
    assert all(max(_unpack(k)) <= 1 for k in shield)


@requires_numba
def test_shield_blocks_carving_but_not_hits():
    """A shielded voxel is neither carved nor counted as observed by a passing
    ray; voxels outside the shield on the same ray are carved; an endpoint
    inside the shield still registers its hit."""
    keys, lo, _, n_hits = _trace(
        np.array([0.5, 0.5, 0.5]),
        np.array([[9.5, 0.5, 0.5], [6.5, 0.5, 0.5]]),
        None,
        np.zeros(3),
        voxel_size=1.0,
        margin_m=0.5,
        max_length_m=50.0,
        l_occ=2.0,
        l_free=0.5,
        d_star=_NO_WEIGHT,
        hit_keys=np.array([_pack(5, 0, 0)], dtype=np.int64),
    )
    log_odds = dict(zip(keys.tolist(), lo.tolist()))
    hits = dict(zip(keys.tolist(), n_hits.tolist()))
    for x in (4, 5, 6):  # shielded: no carve, no observation from the rays
        assert (_pack(x, 0, 0) in log_odds) == (x == 6)
    assert log_odds[_pack(6, 0, 0)] == 2.0
    assert hits[_pack(6, 0, 0)] == 1
    for x in (1, 2, 3, 7, 8):  # outside the shield: carved by the long ray
        assert log_odds[_pack(x, 0, 0)] < 0.0
    assert hits[_pack(9, 0, 0)] == 1


@requires_numba
def test_shield_python_parity():
    """With a non-empty shield, both kernels stay bit-identical."""
    rng = np.random.default_rng(seed=11)
    endpoints = rng.uniform(-3.0, 3.0, size=(80, 3))
    is_ground = rng.choice([True, False], size=80)
    sweep_origin = np.array([0.001, -0.002, 0.003])
    chunk_origin = np.array([-5.0, -5.0, -5.0])
    voxel_size, margin_m, max_length_m = 0.15, 0.15, 80.0
    hit_keys = np.unique(
        np.floor((endpoints[::3] - chunk_origin) / voxel_size).astype(np.int64)
        @ np.array([1 << SHIFT_X, 1 << SHIFT_Y, 1], dtype=np.int64)
    )

    _assert_matches_the_python_reference(
        sweep_origin,
        endpoints,
        is_ground,
        chunk_origin,
        voxel_size,
        margin_m,
        max_length_m,
        0.85,
        0.40,
        _NO_WEIGHT,
        hit_keys=hit_keys,
    )


@requires_numba
def test_log_odds_are_unclamped_and_order_independent():
    """Evidence sums without saturation, so the order sweeps arrive in can't
    change a voxel's log-odds. (0.5 and 2.0 are exact in float32, so the two
    orders must agree bit for bit.)"""
    voxel = _pack(3, 0, 0)

    def run(order: list[str]) -> float:
        grid = ShardedLogOdds(1)
        for kind in order:
            end = [3.5, 0.5, 0.5] if kind == "hit" else [8.5, 0.5, 0.5]
            keys, lo, _, _ = _trace(
                np.array([0.5, 0.5, 0.5]),
                np.array([end]),
                None,
                np.zeros(3),
                voxel_size=1.0,
                margin_m=0.5,
                max_length_m=50.0,
                l_occ=2.0,
                l_free=0.5,
                d_star=_NO_WEIGHT,
                grid=grid,
            )
        return float(lo[np.searchsorted(keys, voxel)])

    hits_first = run(["hit"] * 10 + ["carve"] * 30)
    carves_first = run(["carve"] * 30 + ["hit"] * 10)
    assert hits_first == carves_first == 10 * 2.0 - 30 * 0.5
