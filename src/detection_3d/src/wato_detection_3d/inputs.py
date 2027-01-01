"""One frame's model inputs: points, six images and their calibration.

Everything is expressed in the model's input frame at the frame's reference
time (geometry.ego_T_model), and every pose is looked up at its datum's own
time: each sweep's points are already deskewed into the world by
lidar_preprocessing, and each image's camera-to-LiDAR matrix composes the ego
pose at the *image's* time with the one at the reference time, as nuScenes'
own info converter (obtain_sensor2top) does for BEVFusion's training data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.frame_index import CameraFrame
from wato_common.artifacts.lidar_sweeps import WorldSweep
from wato_common.geometry import close_to_sensor
from wato_detection_3d.config import ComponentConfig, ImageConfig, PointsConfig
from wato_detection_3d.geometry import transform_points

# The model's fixed input contract (the fork's libpybev load(), the car's
# retrain-dependent parameters): six 1600x900 RGB images, resized by 0.48 and
# cropped from the bottom-centre to 704x256; points voxelized within this box.
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900
RESIZE = 0.48
NET_WIDTH = 704
NET_HEIGHT = 256
POINT_RANGE_MIN = np.array([-54.0, -54.0, -5.0])
POINT_RANGE_MAX = np.array([54.0, 54.0, 3.0])
MAX_POINTS = 300_000


@dataclass(frozen=True)
class SweepPoints:
    """One sweep's world points, as an earlier or current input sweep."""

    lidar_id: str
    sweep_id: int
    timestamp_ns: int
    sweep: WorldSweep
    # The sensor's frame at the sweep's time, from the world; None for the
    # current sweeps, whose close points are kept (LoadPointsFromMultiSweeps
    # drops them from earlier sweeps only) — as far as the world sweep still
    # has them: lidar_preprocessing's remove_close_m drops them upstream.
    sensor_T_world: Optional[np.ndarray]
    # How many of its LiDAR's sweeps before the frame's own: 0 is that one.
    back: int = 0


def kept_rings(s: SweepPoints, cfg: PointsConfig) -> Optional[np.ndarray]:
    """(N,) bool, the points on the rings cfg feeds of this sweep: every n-th,
    starting one ring higher for each sweep further back. None: all of them.

    The start depends on the place behind the frame's sweep, not on the sweep,
    so the frame's own sweep shows the same rings in every frame."""
    n = cfg.every_nth_ring
    if s.back > 0 and cfg.past_every_nth_ring is not None:
        n = cfg.past_every_nth_ring
    if n == 1:
        return None
    if s.sweep.ring is None:
        raise ValueError(
            f"sweep {s.sweep_id} has no ring numbers; feeding every {n}th ring needs them"
        )
    return np.asarray(s.sweep.ring).astype(np.int64) % n == s.back % n


def assemble_points(
    sweeps: Sequence[SweepPoints],
    model_T_world: np.ndarray,
    reference_timestamp_ns: int,
    cfg: PointsConfig,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """(N, 5) float32 x, y, z, intensity on the training scanner's scale, age
    in seconds, in the model frame, and the sweeps that contributed points.

    Points outside the model's voxel range are dropped first (it ignores them
    anyway); if more than MAX_POINTS remain, the oldest go first.
    """
    parts = []
    used = []
    for s in sweeps:
        if s.sweep.intensity is None:
            raise ValueError(f"sweep {s.sweep_id} has no intensity; the model needs it")
        if s.sweep.origin is None:
            raise ValueError(
                f"sweep {s.sweep_id} has no sensor origin; brightness depends on range"
            )
        scanner = cfg.sensor_model.build(s.lidar_id)
        xyz = s.sweep.xyz
        keep = np.ones(xyz.shape[0], dtype=bool)
        rings = kept_rings(s, cfg)
        if rings is not None:
            keep &= rings
        if s.sensor_T_world is not None and cfg.remove_close_m > 0:
            local = transform_points(s.sensor_T_world, xyz)
            keep &= ~close_to_sensor(local, cfg.remove_close_m)
        pts = transform_points(model_T_world, xyz[keep])
        inside = np.all((pts >= POINT_RANGE_MIN) & (pts <= POINT_RANGE_MAX), axis=1)
        pts = pts[inside]
        if pts.shape[0] == 0:
            continue
        age = max(0.0, (reference_timestamp_ns - s.timestamp_ns) * 1e-9)
        part = np.empty((pts.shape[0], 5), dtype=np.float32)
        part[:, :3] = pts
        part[:, 3] = scanner.intensity_as_trained(
            np.asarray(s.sweep.intensity)[keep][inside],
            np.linalg.norm(xyz[keep][inside] - s.sweep.origin, axis=1),
        )
        part[:, 4] = age
        parts.append(part)
        used.append(s.sweep_id)
    if not parts:
        return np.zeros((0, 5), dtype=np.float32), ()
    points = np.concatenate(parts)
    if points.shape[0] > MAX_POINTS:
        order = np.argsort(points[:, 4], kind="stable")
        points = points[np.sort(order[:MAX_POINTS])]
    return points, tuple(sorted(used))


def pick_sweeps(
    reference_timestamp_ns: int,
    current: dict[str, tuple[int, int]],
    history: dict[str, list[tuple[int, int]]],
    cfg: PointsConfig,
) -> list[tuple[str, int, int, bool]]:
    """(lidar_id, sweep_id, timestamp_ns, is_current) of the sweeps to feed:
    each LiDAR's sweep in the frame, then up to cfg.past_sweeps of its
    earlier sweeps, newest first, no older than cfg.max_time_lag_s.

    current: lidar_id -> (sweep_id, timestamp_ns) for the frame's sweeps.
    history: lidar_id -> every (timestamp_ns, sweep_id) of that LiDAR, sorted.
    """
    max_age_ns = int(round(cfg.max_time_lag_s * 1e9))
    out = []
    for lidar_id, (sweep_id, t) in current.items():
        out.append((lidar_id, sweep_id, t, True))
        earlier = [
            (ts, sid)
            for ts, sid in history.get(lidar_id, [])
            if ts < t and reference_timestamp_ns - ts <= max_age_ns
        ]
        for ts, sid in sorted(earlier, reverse=True)[: cfg.past_sweeps]:
            out.append((lidar_id, sid, ts, False))
    return out


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #


def img_aug_matrix() -> np.ndarray:
    """(4, 4) the vendor's resize + bottom-centre crop of a 1600x900 image
    (camera-normalization.cu; BEVFusion's test-time ImageAug3D)."""
    resized_w = int(IMAGE_WIDTH * RESIZE)
    resized_h = int(IMAGE_HEIGHT * RESIZE)
    m = np.eye(4)
    m[0, 0] = m[1, 1] = RESIZE
    m[0, 3] = -float((resized_w - NET_WIDTH) // 2)
    m[1, 3] = -float(resized_h - NET_HEIGHT)
    return m


@dataclass(frozen=True)
class Band:
    """Where a camera's image is cut and scaled to the model's 1600x900."""

    scale: float
    top: float  # first source row (fractional), after which band_h rows
    band_h: float


def band_for(width: int, height: int, cy: float, cfg: ImageConfig) -> Band:
    """Scale to 1600 wide; cut a 900-high band whose principal point lands on
    cfg.principal_row_px (as near as the image allows). A 1600x900 image is
    passed through unchanged."""
    scale = IMAGE_WIDTH / width
    band_h = IMAGE_HEIGHT / scale
    if band_h > height + 1e-6:
        raise ValueError(
            f"a {width}x{height} image is wider than 16:9; padding it to the "
            "model's 1600x900 is not supported"
        )
    # Pixel centres: row v maps to (v - top + 0.5) * scale - 0.5.
    top = cy + 0.5 - (cfg.principal_row_px + 0.5) / scale
    top = min(max(top, 0.0), height - band_h)
    return Band(scale=scale, top=top, band_h=band_h)


def apply_band(
    image: Image.Image, K: np.ndarray, band: Band
) -> tuple[np.ndarray, np.ndarray]:
    """The (900, 1600, 3) uint8 RGB model image and its 3x3 intrinsics."""
    width = image.width
    out = image.convert("RGB").resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        resample=Image.BILINEAR,
        box=(0.0, band.top, float(width), band.top + band.band_h),
    )
    s = band.scale
    K2 = np.asarray(K, dtype=np.float64).copy()
    K2[0, 0] *= s
    K2[0, 1] *= s
    K2[1, 1] *= s
    K2[0, 2] = (K[0, 2] + 0.5) * s - 0.5
    K2[1, 2] = (K[1, 2] - band.top + 0.5) * s - 0.5
    return np.ascontiguousarray(np.asarray(out, dtype=np.uint8)), K2


@dataclass(frozen=True)
class CameraInputs:
    images: np.ndarray  # (N cameras, 900, 1600, 3) uint8 RGB
    camera2lidar: np.ndarray  # (N, 4, 4) model_T_cam
    intrinsics: np.ndarray  # (N, 4, 4) K padded
    lidar2image: np.ndarray  # (N, 4, 4) K @ cam_T_model
    img_aug: np.ndarray  # (N, 4, 4)
    timestamps_ns: tuple[int, ...]


def load_band_image(
    frame: CameraFrame, calib: Calibration, cfg: ComponentConfig
) -> tuple[np.ndarray, np.ndarray]:
    """A frame's image as the model takes it: the (900, 1600, 3) uint8 RGB
    band and its 3x3 intrinsics (band_for / apply_band). Depends only on the
    image and its camera's calibration, so a frame's images can be loaded
    concurrently and an image paired with several frames loaded once."""
    cam = calib.camera(frame.cam_id)
    if cam.distortion and any(abs(d) > 0.0 for d in cam.distortion):
        raise ValueError(
            f"camera {frame.cam_id}: the model takes pinhole images; this one "
            f"declares {cam.distortion_model} distortion"
        )
    with Image.open(frame.image_path) as im:
        im.load()
        cam.model_for_image((im.width, im.height))
        band = band_for(im.width, im.height, float(cam.K[1, 2]), cfg.image)
        return apply_band(im, cam.K, band)


def camera_inputs(
    frames: Sequence[CameraFrame],
    calib: Calibration,
    model_T_world: np.ndarray,
    cfg: ComponentConfig,
    banded: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
) -> CameraInputs:
    """All configured cameras' images and matrices, in cfg.cameras order. Every
    frame must carry its pose at the image's time (world_T_ego). banded:
    load_band_image of each frame, when the caller loaded them already."""
    images, c2l, intr, l2i = [], [], [], []
    aug = img_aug_matrix()
    for k, f in enumerate(frames):
        cam = calib.camera(f.cam_id)
        if cam.ego_T_cam is None:
            raise ValueError(f"camera {f.cam_id}: no ego_T_cam")
        if f.world_T_ego is None:
            raise ValueError(f"camera {f.cam_id} frame {f.camera_seq}: no pose")
        rgb, K = banded[k] if banded is not None else load_band_image(f, calib, cfg)
        model_T_cam = model_T_world @ f.world_T_ego @ cam.ego_T_cam
        K4 = np.eye(4)
        K4[:3, :3] = K
        images.append(rgb)
        c2l.append(model_T_cam)
        intr.append(K4)
        l2i.append(K4 @ np.linalg.inv(model_T_cam))
    stack = lambda ms: np.ascontiguousarray(np.stack(ms).astype(np.float32))  # noqa: E731
    return CameraInputs(
        images=np.ascontiguousarray(np.stack(images)),
        camera2lidar=stack(c2l),
        intrinsics=stack(intr),
        lidar2image=stack(l2i),
        img_aug=stack([aug] * len(frames)),
        timestamps_ns=tuple(f.timestamp_ns for f in frames),
    )
