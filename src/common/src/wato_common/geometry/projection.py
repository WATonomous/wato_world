"""LiDAR → image projection (perception_2d depth anchors, semantic_lifting)."""

from __future__ import annotations

import numpy as np

from wato_common.geometry.camera_model import CameraModel


def _camera(K: np.ndarray | CameraModel) -> CameraModel:
    return K if isinstance(K, CameraModel) else CameraModel(K)


def project_with_depth(
    points_world: np.ndarray,
    K: np.ndarray | CameraModel,
    cam_T_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unclipped pixels and optical z using full intrinsics and lens model.

    Pass CameraCalibration.model for calibrated images, or a bare K for an
    explicitly undistorted pinhole camera. Invalid points have NaN pixels.
    """
    uv, depth, _ = _camera(K).project(points_world, cam_T_world)
    return uv, depth


def project_points(
    points_world: np.ndarray,
    K: np.ndarray | CameraModel,
    cam_T_world: np.ndarray,
    image_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 world points into a camera.

    Returns (uv, mask) where uv is Nx2 pixel coords (NaN for points behind the
    camera) and mask is the boolean array of points that landed inside the
    image (or in front of the camera if image_size is None).
    """
    pix, _, valid = _camera(K).project(points_world, cam_T_world, image_size)
    return pix, valid


def project_lidar_to_image(
    points_lidar: np.ndarray,
    K: np.ndarray | CameraModel,
    cam_T_lidar: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project N LiDAR-frame points into a camera image.

    Args:
        points_lidar: (N, 3) float — points in the LiDAR sensor frame.
        K: calibrated CameraModel, or a bare undistorted (3, 3) matrix.
        cam_T_lidar: (4, 4) SE3 — transforms LiDAR frame → camera frame.
        image_size: (width, height).

    Returns:
        uv: (N, 2) float — pixel coordinates (NaN for invalid points).
        depth_cam: (N,) float — z-depth in camera frame (0 for invalid).
        valid: (N,) bool — True for points in front of camera and inside image.
    """
    return _camera(K).project(points_lidar, cam_T_lidar, image_size)
