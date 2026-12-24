"""Spherical range-image projection.

IWU (Step E) uses it to tell whether a map point was seen, seen through or
occluded. Callers supply the image geometry from the scanner's SensorModel.
"""

from __future__ import annotations

import numpy as np


def spherical_pixels(
    points_xyz: np.ndarray,
    h: int,
    w: int,
    fov_up_deg: float,
    fov_down_deg: float,
    min_range_m: float = 0.0,
    max_range_m: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-point spherical pixel coordinates.

    Args:
        points_xyz: (N, 3) coordinates relative to the projection centre
            (origin-centred, world-axis-aligned for IWU).
        h, w: image rows / azimuth columns.
        fov_up_deg, fov_down_deg: vertical field of view (fov_down negative).
        min_range_m, max_range_m: points outside this range are not in FoV.

    Returns:
        row, col: (N,) int32 pixel indices (clipped into the image; only
            meaningful where in_fov).
        r: (N,) float64 range.
        in_fov: (N,) bool — inside the range window and the vertical FoV.
    """
    x = points_xyz[:, 0].astype(np.float64)
    y = points_xyz[:, 1].astype(np.float64)
    z = points_xyz[:, 2].astype(np.float64)
    r = np.sqrt(x**2 + y**2 + z**2)

    valid = (r >= min_range_m) & (r <= max_range_m)
    r_safe = np.where(r > 1e-6, r, 1.0)

    yaw = -np.arctan2(y, x)
    pitch = np.arcsin(np.clip(z / r_safe, -1.0, 1.0))

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov = fov_up - fov_down

    proj_x = 0.5 * (yaw / np.pi + 1.0)  # [0, 1]
    proj_y = 1.0 - (pitch - fov_down) / fov  # [0, 1], top=0

    col = np.clip(np.floor(proj_x * w).astype(np.int32), 0, w - 1)
    row = np.clip(np.floor(proj_y * h).astype(np.int32), 0, h - 1)

    in_fov = valid & (proj_y >= 0.0) & (proj_y <= 1.0)
    return row, col, r, in_fov


def min_range_image(
    points_xyz: np.ndarray,
    h: int,
    w: int,
    fov_up_deg: float,
    fov_down_deg: float,
    max_range_m: float = float("inf"),
) -> np.ndarray:
    """(H, W) float64 image of the closest return per pixel; +inf where empty.

    The occlusion-test primitive: a scene point at range r behind pixel range
    R (r > R + tol) is occluded; in front of it (r < R - tol) it was seen
    through.
    """
    img = np.full((h, w), np.inf, dtype=np.float64)
    if points_xyz.shape[0] == 0:
        return img
    row, col, r, in_fov = spherical_pixels(
        points_xyz, h, w, fov_up_deg, fov_down_deg, 0.0, max_range_m
    )
    np.minimum.at(img, (row[in_fov], col[in_fov]), r[in_fov])
    return img
