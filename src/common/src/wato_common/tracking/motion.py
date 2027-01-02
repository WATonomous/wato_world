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

`whole_box_travel` is that other test, for boxes that are the whole object
whatever is visible of it.
"""

from __future__ import annotations

import numpy as np

# Chen §III-D: moving if the trajectory exceeds the largest box side.
MOVING_SCORE = 1.0
# 3D Auto Labeling's and MS3D's: a whole-object box that travelled this far moved.
WHOLE_BOX_MOVED_M = 1.0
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


def whole_box_travel(
    xy: np.ndarray,
    heading: np.ndarray,
    length: np.ndarray,
    endpoint_frames: int = ENDPOINT_FRAMES,
) -> float:
    """Metres a track of whole-object boxes (a detector's) travelled first ->
    last, for WHOLE_BOX_MOVED_M. It is the least of three, along the way the
    centre went, since each alone also reads standing vehicles as moving:

    - its front and its rear: a detector that changes its guess of the length
      moves the centre and one end, a vehicle takes both along;
    - its centre without its largest single step: a track that jumps to the
      next parked car covers the distance in one step.

    xy: (T, 2) BEV centres in time order; heading: (T,), a half turn between
    two boxes doesn't matter; length: (T,). 0 under three boxes.
    """
    n = xy.shape[0]
    if n < 3:
        return 0.0
    k = min(endpoint_frames, max(1, n // 2))

    def net(p: np.ndarray) -> np.ndarray:
        return np.median(p[-k:], axis=0) - np.median(p[:k], axis=0)

    way = net(xy)
    far = float(np.linalg.norm(way))
    if far == 0.0:
        return 0.0
    way = way / far
    ahead = np.stack([np.cos(heading), np.sin(heading)], axis=1)
    same = np.where((ahead[1:] * ahead[:-1]).sum(axis=1) < 0, -1.0, 1.0)
    ahead = ahead * np.concatenate([[1.0], np.cumprod(same)])[:, None]
    half = ahead * length[:, None] / 2
    steps = np.diff(xy, axis=0)
    j = int(np.linalg.norm(steps, axis=1).argmax())
    without = xy.copy()
    without[j + 1 :] -= steps[j]
    return float(min(net(p) @ way for p in (xy + half, xy - half, without)))
