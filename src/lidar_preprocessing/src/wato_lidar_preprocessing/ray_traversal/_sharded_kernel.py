"""Sharded, multi-threaded log-odds ray traversal (Numba, nogil).

An Amanatides-Woo traversal split over threads by voxel key: every shard walks
every ray, and updates (and gates) only the voxels whose key hashes to it. A
voxel's updates therefore happen in exactly the order one thread would apply
them (frames in order, sweeps, rays, steps), so its float32 log-odds and its
counts are bit-identical whatever the shard count. The tests hold it to a
readable Python reference of the same arithmetic (tests/_python_kernel.py).
Walking a ray is cheap next to the hash-table work, which is what the shards
divide.

Each shard keeps its voxels in an open-addressing table of NumPy arrays (key,
log-odds, observations, hits), which needs less memory than three Numba
typed dicts and grows by doubling. The surface-normal table is shared and
read-only; each shard builds its own part of a frame's hit shield.

Imported lazily by dispatch.py, only when numba is installed.
"""

from __future__ import annotations

import math

import numba
import numpy as np

from ._keys import AXIS_RANGE, SHIFT_X, SHIFT_Y

EMPTY = np.int64(-1)  # keys are >= 0 (non-negative packed indices)
_MAX_LOAD = 0.6


@numba.njit(inline="always")
def _mix(key: int) -> np.uint64:
    """splitmix64's finaliser: a well-mixed 64-bit hash of a voxel key."""
    z = np.uint64(key)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@numba.njit(inline="always")
def _shard_of(z: np.uint64, n_shards: int) -> int:
    # High bits pick the shard, low bits the table slot: independent.
    return np.int64((z >> np.uint64(32)) % np.uint64(n_shards))


@numba.njit(inline="always")
def _slot(keys: np.ndarray, key: int, z: np.uint64) -> int:
    """The slot holding key, or the empty slot where it would go."""
    mask = keys.shape[0] - 1
    i = np.int64(z & np.uint64(mask))
    while True:
        k = keys[i]
        if k == key or k == EMPTY:
            return i
        i = (i + 1) & mask


@numba.njit(cache=True, nogil=True)
def _grow(keys, lo, n_obs, n_hits):
    cap = keys.shape[0] * 2
    nk = np.full(cap, EMPTY, np.int64)
    nl = np.zeros(cap, np.float32)
    no = np.zeros(cap, np.int32)
    nh = np.zeros(cap, np.int32)
    for i in range(keys.shape[0]):
        k = keys[i]
        if k != EMPTY:
            j = _slot(nk, k, _mix(k))
            nk[j] = k
            nl[j] = lo[i]
            no[j] = n_obs[i]
            nh[j] = n_hits[i]
    return nk, nl, no, nh


@numba.njit(cache=True, nogil=True)
def build_normal_table(
    keys_in: np.ndarray,  # (M,) int64, unique
    nx: np.ndarray,  # (M,) float32
    ny: np.ndarray,
    nz: np.ndarray,
    capacity: int,  # a power of two above M / _MAX_LOAD
):
    """Shared read-only table of surface normals: (keys, nx, ny, nz), the
    normals aligned with their keys' slots (EMPTY = free)."""
    table = np.full(capacity, EMPTY, np.int64)
    tx = np.zeros(capacity, np.float32)
    ty = np.zeros(capacity, np.float32)
    tz = np.zeros(capacity, np.float32)
    for i in range(keys_in.shape[0]):
        k = keys_in[i]
        j = _slot(table, k, _mix(k))
        table[j] = k
        tx[j] = nx[i]
        ty[j] = ny[i]
        tz[j] = nz[i]
    return table, tx, ty, tz


@numba.njit(inline="always")
def _lookup(table: np.ndarray, key: int) -> int:
    """Slot of key in table, or -1."""
    j = _slot(table, key, _mix(key))
    return j if table[j] == key else -1


@numba.njit(cache=True, nogil=True)
def _shard_shield(hit_keys: np.ndarray, shard: int, n_shards: int) -> np.ndarray:
    """This shard's part of the frame's shield: every voxel within Chebyshev
    distance 1 of a hit voxel, owned by the shard.

    A voxel holding part of a surface (foliage, a pole, an edge) is also partly
    free, so a ray clearing the free part would carve it; the one-voxel margin
    also absorbs sub-voxel registration error between the frame's scanners.
    Neighbours are built from decoded indices and bounds-checked, so a hit on
    the grid edge never wraps into another axis's bits and aliases a voxel."""
    cap = 16
    while cap * _MAX_LOAD < 27.0 * hit_keys.shape[0] / n_shards + 16:
        cap *= 2
    table = np.full(cap, EMPTY, np.int64)
    count = 0
    axis_mask = AXIS_RANGE - 1
    for i in range(hit_keys.shape[0]):
        k = hit_keys[i]
        cx = (k >> SHIFT_X) & axis_mask
        cy = (k >> SHIFT_Y) & axis_mask
        cz = k & axis_mask
        for dx in range(-1, 2):
            x = cx + dx
            if x < 0 or x >= AXIS_RANGE:
                continue
            for dy in range(-1, 2):
                y = cy + dy
                if y < 0 or y >= AXIS_RANGE:
                    continue
                for dz in range(-1, 2):
                    z = cz + dz
                    if z < 0 or z >= AXIS_RANGE:
                        continue
                    key = (x << SHIFT_X) | (y << SHIFT_Y) | z
                    h = _mix(key)
                    if _shard_of(h, n_shards) != shard:
                        continue
                    j = _slot(table, key, h)
                    if table[j] == EMPTY:
                        table[j] = key
                        count += 1
                        if count > _MAX_LOAD * table.shape[0]:
                            bigger = np.full(table.shape[0] * 2, EMPTY, np.int64)
                            for t in range(table.shape[0]):
                                if table[t] != EMPTY:
                                    bigger[_slot(bigger, table[t], _mix(table[t]))] = (
                                        table[t]
                                    )
                            table = bigger
    return table


@numba.njit(cache=True, nogil=True)
def trace_frame_shard(
    shard: int,
    n_shards: int,
    origins: np.ndarray,  # (S, 3) float64, one per sweep of the frame
    offsets: np.ndarray,  # (S + 1,) int64 into endpoints
    endpoints: np.ndarray,  # (N, 3) float64, the frame's sweeps concatenated
    is_ground: np.ndarray,  # (N,) bool
    cox: float,
    coy: float,
    coz: float,
    voxel_size: float,
    margin_m: float,
    max_length_m: float,
    l_occ: float,
    l_free: float,
    d_star: float,
    normal_keys: np.ndarray,  # shared table from build_normal_table
    normal_x: np.ndarray,  # (cap,) float32, aligned with normal_keys
    normal_y: np.ndarray,
    normal_z: np.ndarray,
    grazing_cos: float,
    hit_keys: np.ndarray,  # the frame's unique non-ground hit keys; empty = no shield
    keys: np.ndarray,  # this shard's table
    lo: np.ndarray,
    n_obs: np.ndarray,
    n_hits: np.ndarray,
    count: int,
):
    """One frame's rays into one shard's table; returns the (possibly grown)
    table and its count.

    Range weighting scales each update by min(1, d_star/d) (endpoint d=length,
    carve d=t_entry). Carving stops margin_m short of the endpoint. Incidence
    gate: a voxel with a surface normal is not carved when grazed (|ray·n| <
    grazing_cos). Shield: a voxel within one voxel of a hit in the same frame is
    not carved. Log-odds accumulate unclamped, so the result does not depend on
    the order sweeps are applied in.

    Rays longer than max_length_m skip the carve (a pure compute guard) but
    STILL register their endpoint hit — otherwise far returns would leave their
    voxels unobserved, and unobserved voxels carry no occupancy evidence."""
    INF = 1e18
    has_shield = hit_keys.shape[0] > 0
    shield = _shard_shield(hit_keys, shard, n_shards)
    has_normals = normal_keys.shape[0] > 0
    for s in range(origins.shape[0]):
        ox = origins[s, 0]
        oy = origins[s, 1]
        oz = origins[s, 2]
        for i in range(offsets[s], offsets[s + 1]):
            ex = endpoints[i, 0]
            ey = endpoints[i, 1]
            ez = endpoints[i, 2]

            dx = ex - ox
            dy = ey - oy
            dz = ez - oz
            length = math.sqrt(dx * dx + dy * dy + dz * dz)

            if length < 1e-9:
                continue

            r_star_endpoint = d_star / length
            if r_star_endpoint > 1.0:
                r_star_endpoint = 1.0

            exi = int(math.floor((ex - cox) / voxel_size))
            eyi = int(math.floor((ey - coy) / voxel_size))
            ezi = int(math.floor((ez - coz) / voxel_size))

            if length <= max_length_m:
                inv_len = 1.0 / length
                dxn = dx * inv_len
                dyn = dy * inv_len
                dzn = dz * inv_len

                cx = int(math.floor((ox - cox) / voxel_size))
                cy = int(math.floor((oy - coy) / voxel_size))
                cz = int(math.floor((oz - coz) / voxel_size))

                # frac_*: origin's offset within its voxel, in [0, voxel_size).
                frac_x = (ox - cox) - cx * voxel_size
                frac_y = (oy - coy) - cy * voxel_size
                frac_z = (oz - coz) - cz * voxel_size

                if dxn > 1e-12:
                    sx = 1
                    t_delta_x = voxel_size / dxn
                    t_max_x = (voxel_size - frac_x) / dxn
                elif dxn < -1e-12:
                    sx = -1
                    t_delta_x = voxel_size / (-dxn)
                    t_max_x = frac_x / (-dxn)
                else:
                    sx = 0
                    t_delta_x = INF
                    t_max_x = INF

                if dyn > 1e-12:
                    sy = 1
                    t_delta_y = voxel_size / dyn
                    t_max_y = (voxel_size - frac_y) / dyn
                elif dyn < -1e-12:
                    sy = -1
                    t_delta_y = voxel_size / (-dyn)
                    t_max_y = frac_y / (-dyn)
                else:
                    sy = 0
                    t_delta_y = INF
                    t_max_y = INF

                if dzn > 1e-12:
                    sz = 1
                    t_delta_z = voxel_size / dzn
                    t_max_z = (voxel_size - frac_z) / dzn
                elif dzn < -1e-12:
                    sz = -1
                    t_delta_z = voxel_size / (-dzn)
                    t_max_z = frac_z / (-dzn)
                else:
                    sz = 0
                    t_delta_z = INF
                    t_max_z = INF

                # Stop carving margin_m metres before the endpoint so the
                # measured surface is never claimed as free space.
                stop_t = length - margin_m

                # t_entry must be captured BEFORE incrementing t_max_<axis> so
                # it's the parametric distance the ray enters the new voxel
                # (what r*_t needs). Sensor-origin voxel is never emitted.

                while True:
                    if t_max_x <= t_max_y and t_max_x <= t_max_z:
                        if t_max_x >= stop_t:
                            break
                        t_entry = t_max_x
                        cx += sx
                        t_max_x += t_delta_x
                    elif t_max_y <= t_max_z:
                        if t_max_y >= stop_t:
                            break
                        t_entry = t_max_y
                        cy += sy
                        t_max_y += t_delta_y
                    else:
                        if t_max_z >= stop_t:
                            break
                        t_entry = t_max_z
                        cz += sz
                        t_max_z += t_delta_z

                    if (
                        cx < 0
                        or cx >= AXIS_RANGE
                        or cy < 0
                        or cy >= AXIS_RANGE
                        or cz < 0
                        or cz >= AXIS_RANGE
                    ):
                        continue

                    key = (cx << SHIFT_X) | (cy << SHIFT_Y) | cz
                    h = _mix(key)
                    if _shard_of(h, n_shards) != shard:
                        continue

                    r_star_t = d_star / t_entry
                    if r_star_t > 1.0:
                        r_star_t = 1.0

                    # Incidence gate: a voxel with a normal is not carved when
                    # grazed.
                    if has_normals:
                        j = _lookup(normal_keys, key)
                        if j >= 0:
                            dot = (
                                dxn * normal_x[j]
                                + dyn * normal_y[j]
                                + dzn * normal_z[j]
                            )
                            if dot < 0.0:
                                dot = -dot
                            if dot < grazing_cos:
                                continue

                    if has_shield:
                        j = _slot(shield, key, h)
                        if shield[j] == key:
                            continue

                    j = _slot(keys, key, h)
                    if keys[j] == EMPTY:
                        keys[j] = key
                        count += 1
                    lo[j] = lo[j] - np.float32(l_free * r_star_t)
                    n_obs[j] = n_obs[j] + np.int32(1)
                    if count > _MAX_LOAD * keys.shape[0]:
                        keys, lo, n_obs, n_hits = _grow(keys, lo, n_obs, n_hits)

            # Endpoint voxel: occupied observation (skipped when is_ground).
            if not is_ground[i] and (
                exi >= 0
                and exi < AXIS_RANGE
                and eyi >= 0
                and eyi < AXIS_RANGE
                and ezi >= 0
                and ezi < AXIS_RANGE
            ):
                key = (exi << SHIFT_X) | (eyi << SHIFT_Y) | ezi
                h = _mix(key)
                if _shard_of(h, n_shards) == shard:
                    j = _slot(keys, key, h)
                    if keys[j] == EMPTY:
                        keys[j] = key
                        count += 1
                    lo[j] = lo[j] + np.float32(l_occ * r_star_endpoint)
                    n_obs[j] = n_obs[j] + np.int32(1)
                    n_hits[j] = n_hits[j] + np.int32(1)
                    if count > _MAX_LOAD * keys.shape[0]:
                        keys, lo, n_obs, n_hits = _grow(keys, lo, n_obs, n_hits)
    return keys, lo, n_obs, n_hits, count


@numba.njit(cache=True, nogil=True)
def boost_shard(
    shard: int,
    n_shards: int,
    unique_keys: np.ndarray,  # (M,) int64, deduplicated
    max_r_star: np.ndarray,  # (M,) float32
    l_occ_boost: float,
    keys: np.ndarray,
    lo: np.ndarray,
    n_obs: np.ndarray,
    n_hits: np.ndarray,
    count: int,
):
    """The two-pass global-map prior on this shard's voxels: log-odds only, a
    new voxel gets no observation or hit."""
    for i in range(unique_keys.shape[0]):
        k = unique_keys[i]
        h = _mix(k)
        if _shard_of(h, n_shards) != shard:
            continue
        j = _slot(keys, k, h)
        if keys[j] == EMPTY:
            keys[j] = k
            count += 1
        lo[j] = lo[j] + np.float32(l_occ_boost * max_r_star[i])
        if count > _MAX_LOAD * keys.shape[0]:
            keys, lo, n_obs, n_hits = _grow(keys, lo, n_obs, n_hits)
    return keys, lo, n_obs, n_hits, count
