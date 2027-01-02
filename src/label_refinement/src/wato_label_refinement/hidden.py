"""Which end of a vehicle something nearer hides from the scanner.

The returns' outermost point is where a vehicle ends only if the laser could
reach that end. A parked car behind another shows its far half: its returns
stop a metre or two inside it, and look like the near end of a shorter car. The
sweep itself says so: the beams on their way to that end stop before it.

Asked of the frame's observed box, whose end may be a little off: a beam counts
as stopped only when it is nearer than every return of the vehicle. Only the
lower half of the end is asked, where its bumper sticks out furthest and no
bonnet lets a beam past.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from wato_common.schemas import Box3D
from wato_common.sensor_model import SensorModel

# Beams that cross the end lower than this over its bottom (m) may have stopped
# at a kerb.
_KERB_M = 0.15


def beams_to_end(
    xyz: np.ndarray,
    origin: np.ndarray,
    on: np.ndarray,
    box: Box3D,
    scanner: SensorModel,
) -> tuple[float, int, int]:
    """(which way along the box's heading its end nearer the scanner is, 0 from
    beside it; how many of a sweep's non-ground returns xyz (N, 3) stopped on
    their way to that end; how many went there). on: (N,) the vehicle's own."""
    c, s = np.cos(box.heading), np.sin(box.heading)
    to = origin[:2] - [box.cx, box.cy]
    along, across = to @ [c, s], to @ [-s, c]
    end = float(np.sign(along))
    if abs(along) <= box.l / 2 or not on.any():
        return 0.0, 0, 0
    ray = xyz - origin
    range_m = np.maximum(np.hypot(ray[:, 0], ray[:, 1]), 1e-6)
    closing = -end * (ray[:, :2] @ [c, s]) / range_m
    toward = closing > 1e-6
    # Where each beam meets the plane of the end.
    at = np.where(toward, (abs(along) - box.l / 2) / np.where(toward, closing, 1), 0)
    aside = np.abs(across + at * (ray[:, :2] @ [-s, c]) / range_m)
    over = origin[2] + ray[:, 2] / range_m * at - (box.cz - box.h / 2)
    m = toward & (aside <= box.w / 2 + at * np.radians(scanner.azimuth_res_deg) / 2)
    m &= (over > _KERB_M) & (over < box.h / 2)
    nearer = ~on & (range_m < range_m[on].min() - scanner.range_sigma_m)
    return end, int((m & nearer).sum()), int(m.sum())


def hidden_end(
    box: Box3D, seen: Iterable[tuple[float, int, int]]
) -> Optional[np.ndarray]:
    """(2,) the way out of the box's hidden end, from beams_to_end of each of
    the frame's sweeps, or None: hidden where at least half of the beams that
    went to an end stopped before it."""
    seen = list(seen)
    for end in (1.0, -1.0):
        stopped = sum(n for e, n, _ in seen if e == end)
        every = sum(n for e, _, n in seen if e == end)
        if stopped and 2 * stopped >= every:
            return end * np.array([np.cos(box.heading), np.sin(box.heading)])
    return None
