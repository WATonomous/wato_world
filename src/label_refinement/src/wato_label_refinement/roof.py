"""How high a vehicle is, from the laser beams that pass just over it.

A return says the vehicle is at least that high. A beam that came back from
behind it says the vehicle ends below: together they bracket the roof, whatever
the detector's box says and however few returns the roof gives.

Each beam that crosses the middle of the box is

- a hit, when its return is on the frame's observed box and on no other
  object's mask;
- a pass, when it came back from beyond the box's far side (the ground behind
  it counts);
- nothing otherwise. One stopped before the box never reached it, one that
  didn't come back may have met dark paint or the sky, and a return at the box
  but not on the observed one is a branch over it or a wall close behind.

Its height is the top of the beam's light at the range of the box's middle, with
the box moved to the time the beam was fired. estimate.py asks its top, bottom plus
height, to explain them (`Roof`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wato_common.geometry.objects import CLASS_MEAN_SIZE_M
from wato_common.schemas import Box3D
from wato_common.sensor_model import SensorModel

# Beams this close to the box's middle, across the view (m), cross its roof and
# not the corners a roof slopes down to.
_MIDDLE_M = 0.4
# A return this far beyond the box's far side (m) is not on the vehicle, though
# the box is a little off or short.
_BEHIND_M = 0.5
# How far the refined box's middle may be from the observed one's, beyond what
# the observed one lacks of the vehicle (m). A beam further off isn't kept.
_SLACK_M = 1.0
# Nor is one that passes higher over the observed bottom than this many times
# the class's mean height: OpenBox's too-large gate, no vehicle reaches it.
_TALLEST = 1.5


@dataclass(frozen=True)
class Beams:
    """One sweep's beams that reached a box or went past it, as they were
    fired. Single precision: a recording has tens of millions of them."""

    origin: np.ndarray  # (3,) the scanner, world
    way: np.ndarray  # (M, 2) unit, horizontal
    slope: np.ndarray  # (M,) rise per metre of it
    range_m: np.ndarray  # (M,) horizontal, to the return
    t: np.ndarray  # (M,) s, when fired, less the frame's stamp
    on: np.ndarray  # (M,) bool, the return is the vehicle's own
    scanner: SensorModel


def near(
    xyz: np.ndarray,
    origin: np.ndarray,
    t: np.ndarray,
    on: np.ndarray,
    box: Box3D,
    cls: str,
    scanner: SensorModel,
) -> Beams:
    """The beams of a sweep's returns xyz (N, 3) that could cross the vehicle
    whose observed box this is. The observed box may be only the end that was
    seen: the vehicle's middle is off its by up to half of what it lacks."""
    ray = xyz - origin
    at = np.array([box.cx, box.cy]) - origin[:2]
    length, width, height = CLASS_MEAN_SIZE_M[cls]
    lacks = max(np.hypot(length, width) - np.hypot(box.l, box.w), 0.0)
    reach = _MIDDLE_M + lacks / 2 + _SLACK_M
    range_m = np.hypot(ray[:, 0], ray[:, 1])
    ceiling = box.cz - box.h / 2 + _TALLEST * height - origin[2]
    aside = np.abs(ray[:, 0] * at[1] - ray[:, 1] * at[0])
    m = (
        (aside <= reach * range_m)
        & (ray[:, :2] @ at > 0)
        & (on | (range_m > np.hypot(*at)))
        & (ray[:, 2] * np.hypot(*at) <= ceiling * range_m)
    )
    r = range_m[m]
    return Beams(
        origin,
        (ray[m, :2] / r[:, None]).astype(np.float32),
        (ray[m, 2] / r).astype(np.float32),
        r.astype(np.float32),
        t[m].astype(np.float32),
        on[m],
        scanner,
    )


def crossing(
    b: Beams, box: Box3D, t: float, velocity: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(heights, hit or pass, how blurred each height is, estimate.Roof.blur) of
    the beams that say something about the roof of a vehicle that is in this box
    at t (s, less the frame's stamp)."""
    at = np.array([box.cx, box.cy]) + (b.t - t)[:, None] * velocity - b.origin[:2]
    along = (at * b.way).sum(1)
    aside = np.abs(at[:, 0] * b.way[:, 1] - at[:, 1] * b.way[:, 0])
    # From the middle to where the beam leaves the box.
    c, s = np.cos(box.heading), np.sin(box.heading)
    ahead = np.abs(b.way @ [c, s])
    across = np.abs(b.way @ [-s, c])
    half = np.minimum(
        box.l / 2 / np.maximum(ahead, 1e-9), box.w / 2 / np.maximum(across, 1e-9)
    )
    behind = b.range_m > along + half + _BEHIND_M
    m = (aside <= _MIDDLE_M) & (along > 0) & (b.on | behind)
    # A round spot's light spreads over a quarter of its width.
    spot = b.scanner.beam_divergence_rad * along[m] / 4
    blur = np.hypot(spot, b.scanner.range_sigma_m)
    # A roof is grazed and sends back little: as soon as part of the light gets
    # past it, the return comes from behind. The beam counts by its light's top.
    return b.origin[2] + b.slope[m] * along[m] + spot, ~behind[m], blur
