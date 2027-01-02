"""Which ends of a vehicle something nearer hides from the scanner.

The returns' outermost point is where a vehicle ends only if the laser could
reach that end. A parked car behind another shows its far half: its returns
stop a metre or two inside it, and look like the near end of a shorter car. The
sweep itself says so: the beams on their way to that end stop before it.

Asked of the frame's observed box, whose end may be a little off: a beam counts
as stopped only when it is nearer than every return of the vehicle. Only the
lower half of the end is asked, where its bumper sticks out furthest and no
bonnet lets a beam past.

The end away from the scanner shows as the last return along the side it is
beside. What hides it starts there: the beams next to that return stop nearer.
"""

from __future__ import annotations

from typing import Iterable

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


def beams_past_side(
    xyz: np.ndarray,
    origin: np.ndarray,
    on: np.ndarray,
    box: Box3D,
    scanner: SensorModel,
) -> list[tuple[float, int, int]]:
    """beams_to_end's answer for each end the scanner isn't in front of, along
    the side it is in front of: of a sweep's returns xyz (N, 3), ground and all,
    those next to the vehicle's last one that way, at its heights. Empty where
    it is in front of no side."""
    c, s = np.cos(box.heading), np.sin(box.heading)
    to = origin[:2] - [box.cx, box.cy]
    along, across = to @ [c, s], to @ [-s, c]
    if abs(across) <= box.w / 2 or not on.any():
        return []
    ray = xyz - origin
    range_m = np.maximum(np.hypot(ray[:, 0], ray[:, 1]), 1e-6)
    # From the box's middle, growing towards the end its heading points to.
    turn = np.arctan2(ray[:, :2] @ [to[1], -to[0]], -(ray[:, :2] @ to))
    turn *= np.sign(across)
    step = np.radians(scanner.azimuth_res_deg)
    out = []
    for end in (1.0, -1.0):
        if end * along > box.l / 2:
            continue
        last = (end * turn[on]).max()
        r = range_m[on & (end * turn >= last - step)].min()
        over = origin[2] + ray[:, 2] / range_m * r - (box.cz - box.h / 2)
        # A spin is never quite even: the next beam is about one step on.
        m = ~on & (end * turn > last) & (end * turn <= last + 1.5 * step)
        m &= (over > _KERB_M) & (over < box.h)
        nearer = range_m < r - scanner.range_sigma_m
        out.append((end, int((m & nearer).sum()), int(m.sum())))
    return out


def hidden_ends(box: Box3D, seen: Iterable[tuple[float, int, int]]) -> np.ndarray:
    """(2, 2) the ways out of the box's front and rear, each zero unless hidden,
    from beams_to_end and beams_past_side of the frame's sweeps: hidden where at
    least half of the beams that went to an end stopped before it."""
    seen = list(seen)
    out = np.zeros((2, 2))
    for row, end in enumerate((1.0, -1.0)):
        stopped = sum(n for e, n, _ in seen if e == end)
        every = sum(n for e, _, n in seen if e == end)
        if stopped and 2 * stopped >= every:
            out[row] = end * np.cos(box.heading), end * np.sin(box.heading)
    return out
