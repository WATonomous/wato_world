"""What "moved" means for a track of boxes, for every stage that judges it:
lidar_preprocessing's Step F scores its motion clusters with it, tracking
decides each track's motion state with it.

Chen et al., "Automatic Labeling to Generate Training Data for Online
LiDAR-based Moving Object Segmentation" (RA-L 2022, §III-D): "we label an
instance as moving if its accumulated trajectory is larger than its maximum
side length of the associated bounding box". Their boxes, like every box
here, are fit to each frame's visible points, so a static object's box centre
moves as its visible faces change, but it stays on the object: only a
displacement larger than the object is motion. A fixed distance (3D Auto
Labeling's and MS3D's 1 m) is a test for a detector's amodal boxes, whose
centre doesn't move with visibility.

The trajectory is the net displacement of the Kalman-filtered centre, the
median of the first and of the last few frames (net, not path length, so
jitter doesn't accumulate; the paper doesn't say which); the size is the
largest side (l, w or h) of any of the track's boxes.
"""

from __future__ import annotations

import numpy as np

# Chen §III-D: moving if the trajectory exceeds the largest box side.
MOVING_SCORE = 1.0
# Frames medianed at each end of the track for its net displacement.
ENDPOINT_FRAMES = 3


def track_motion(
    filtered_xy: np.ndarray, max_side_m: float, endpoint_frames: int = ENDPOINT_FRAMES
) -> tuple[float, float]:
    """(net displacement [m], motion_score) of one track: the BEV distance
    between the median of its first and of its last endpoint_frames centres,
    and that distance over max_side_m.

    filtered_xy: (T, 2) Kalman-filtered BEV centres in time order.
    """
    t = filtered_xy.shape[0]
    if t < 2:
        return 0.0, 0.0
    k = min(endpoint_frames, max(1, t // 2))
    a = np.median(filtered_xy[:k], axis=0)
    b = np.median(filtered_xy[-k:], axis=0)
    net = float(np.linalg.norm(b - a))
    return net, net / max(max_side_m, 1e-6)


def is_moving(motion_score: float) -> bool:
    """Chen's criterion on track_motion's score."""
    return motion_score > MOVING_SCORE
