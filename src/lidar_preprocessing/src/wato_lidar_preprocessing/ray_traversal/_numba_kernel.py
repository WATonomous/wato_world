"""Numba-jitted per-voxel return moments, for the surface normals.

Imported lazily by dispatch.py only when numba is installed.
"""

from __future__ import annotations

import math

import numpy as np
import numba

from ._keys import AXIS_RANGE, SHIFT_X, SHIFT_Y


@numba.njit(cache=True)
def _accumulate_cov_numba(
    endpoints: np.ndarray,  # (N, 3) float64
    is_ground: np.ndarray,  # (N,) bool
    cox: float,
    coy: float,
    coz: float,
    voxel_size: float,
    cnt: numba.typed.Dict,  # int64 -> int32
    sx: numba.typed.Dict,  # int64 -> float64 (Σx)
    sy: numba.typed.Dict,
    sz: numba.typed.Dict,
    sxx: numba.typed.Dict,  # int64 -> float64 (Σx²)
    syy: numba.typed.Dict,
    szz: numba.typed.Dict,
    sxy: numba.typed.Dict,  # int64 -> float64 (Σxy)
    sxz: numba.typed.Dict,
    syz: numba.typed.Dict,
) -> None:
    """Accumulate per-voxel count + 1st/2nd moments of non-ground returns, for
    per-voxel surface-normal (PCA) estimation ahead of the carving pass."""
    for i in range(endpoints.shape[0]):
        if is_ground[i]:
            continue
        ex = endpoints[i, 0]
        ey = endpoints[i, 1]
        ez = endpoints[i, 2]
        cx = int(math.floor((ex - cox) / voxel_size))
        cy = int(math.floor((ey - coy) / voxel_size))
        cz = int(math.floor((ez - coz) / voxel_size))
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
        cnt[key] = numba.int32(cnt.get(key, numba.int32(0)) + numba.int32(1))
        sx[key] = sx.get(key, 0.0) + ex
        sy[key] = sy.get(key, 0.0) + ey
        sz[key] = sz.get(key, 0.0) + ez
        sxx[key] = sxx.get(key, 0.0) + ex * ex
        syy[key] = syy.get(key, 0.0) + ey * ey
        szz[key] = szz.get(key, 0.0) + ez * ez
        sxy[key] = sxy.get(key, 0.0) + ex * ey
        sxz[key] = sxz.get(key, 0.0) + ex * ez
        syz[key] = syz.get(key, 0.0) + ey * ez


@numba.njit(cache=True)
def _extract_cov_numba(
    cnt: numba.typed.Dict,
    sx: numba.typed.Dict,
    sy: numba.typed.Dict,
    sz: numba.typed.Dict,
    sxx: numba.typed.Dict,
    syy: numba.typed.Dict,
    szz: numba.typed.Dict,
    sxy: numba.typed.Dict,
    sxz: numba.typed.Dict,
    syz: numba.typed.Dict,
    keys_out: np.ndarray,
    cnt_out: np.ndarray,
    sx_out: np.ndarray,
    sy_out: np.ndarray,
    sz_out: np.ndarray,
    sxx_out: np.ndarray,
    syy_out: np.ndarray,
    szz_out: np.ndarray,
    sxy_out: np.ndarray,
    sxz_out: np.ndarray,
    syz_out: np.ndarray,
) -> None:
    """Flatten the per-voxel moment dicts into parallel arrays (cnt is canonical)."""
    i = 0
    for k, v in cnt.items():
        keys_out[i] = k
        cnt_out[i] = v
        sx_out[i] = sx[k]
        sy_out[i] = sy[k]
        sz_out[i] = sz[k]
        sxx_out[i] = sxx[k]
        syy_out[i] = syy[k]
        szz_out[i] = szz[k]
        sxy_out[i] = sxy[k]
        sxz_out[i] = sxz[k]
        syz_out[i] = syz[k]
        i += 1
