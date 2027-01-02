"""What a track and a box are compared by: half a thing.

Two things can't stand within half a thing of each other: half a car's length
along and half its width across, half a person, half a bicycle. So two boxes
less than that apart are one thing (`pair_cost` over time, `same_thing` within
a frame), and two further apart are not.

A row with a detector box is that box, the whole thing. So is a person's or a
bicycle's without one: proposal_generation makes those at least their class's
mean. Any other row is a piece of the thing (a strip: the fused box is fit to
the returns that fell on it). It is not completed: what counts is the shift
that brings it inside the thing's box. Two strips are compared by their centres
and their class's mean size.

Kinds (wato_common.geometry.objects.CLASS_GROUP) never mix. A row without a
class (Step F's alone) can be any kind's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from wato_common.geometry.objects import CLASS_MEAN_SIZE_M, same_kind
from wato_common.schemas import Box3D
from wato_common.tracking import giou_3d
from wato_tracking.detections import Detection

Size = tuple[float, float]  # length, width

# Faster than this a strip track's velocity gives the car's direction.
HAS_DIRECTION_MPS = 2.0
# Classes whose lifted box proposal_generation extends to at least the class's
# mean (lifted.deformable): the whole thing, not a piece of it.
_EXTENDED = ("pedestrian", "bicycle")


def may_be_one(a: Optional[str], b: Optional[str]) -> bool:
    """Whether two classes can be one thing's; no class can be anything's."""
    return a is None or b is None or same_kind(a, b)


def mean_size(cls: Optional[str]) -> Size:
    """The class's mean; a car's for a row without a class."""
    return CLASS_MEAN_SIZE_M.get(cls or "car", CLASS_MEAN_SIZE_M["car"])[:2]


def detector_box(d: Detection) -> Optional[Box3D]:
    b = d.proposal.detector
    if b is None:
        return None
    return Box3D(cx=b.cx, cy=b.cy, cz=b.cz, w=b.w, l=b.l, h=b.h, heading=b.heading)


def whole_box(d: Detection) -> Optional[Box3D]:
    """The row's box of the whole thing, or None for a strip."""
    b = detector_box(d)
    return d.box if b is None and d.proposal.cls in _EXTENDED else b


def half_sides(b: Box3D, heading: float) -> tuple[float, float]:
    """Half the box's extent along and across a heading."""
    c, s = abs(math.cos(b.heading - heading)), abs(math.sin(b.heading - heading))
    return (b.l * c + b.w * s) / 2, (b.l * s + b.w * c) / 2


def offset(car: Box3D, b: Box3D) -> tuple[float, float]:
    """b's centre from the car's, along and across the car."""
    c, s = math.cos(car.heading), math.sin(car.heading)
    dx, dy = b.cx - car.cx, b.cy - car.cy
    return dx * c + dy * s, -dx * s + dy * c


def shift(car: Box3D, size: Size, strip: Box3D) -> tuple[float, float]:
    """How far the car must move, along and across itself, to hold the strip;
    zero on an axis where it does."""
    out = []
    for at, half, full in zip(offset(car, strip), half_sides(strip, car.heading), size):
        out.append(math.copysign(max(0.0, abs(at) + half - full / 2), at))
    return out[0], out[1]


def moved(car: Box3D, by: tuple[float, float]) -> Box3D:
    c, s = math.cos(car.heading), math.sin(car.heading)
    return replace_box(
        car, cx=car.cx + by[0] * c - by[1] * s, cy=car.cy + by[0] * s + by[1] * c
    )


def replace_box(b: Box3D, **kw: float) -> Box3D:
    v = dict(cx=b.cx, cy=b.cy, cz=b.cz, w=b.w, l=b.l, h=b.h, heading=b.heading)
    return Box3D(**{**v, **kw})


def strip_follows(a: "Place", b: "Place") -> bool:
    """Whether two strips' centres lie within half their class's mean
    size: along and across the direction the track drives in, or within half
    the length in any direction where none drives. On one car a strip moves
    further than that in one step in 400 (the recordings' rows between
    detector boxes)."""
    return _strips_within(a, b, _larger(a, b)[0])


def _larger(a: "Place", b: "Place") -> Size:
    """Two strips' size: of the one with a class where the other has none."""
    if (a.cls is None) != (b.cls is None):
        return b.size if a.cls is None else a.size
    return max(a.size[0], b.size[0]), max(a.size[1], b.size[1])


def _strips_within(a: "Place", b: "Place", standing: float) -> bool:
    """Whether two strips' centres lie within half their size along and across
    the direction of the faster one, or, where neither has one, within half of
    `standing` in any direction."""
    length, width = _larger(a, b)
    dx, dy = b.box.cx - a.box.cx, b.box.cy - a.box.cy
    vx, vy = max(a.velocity, b.velocity, key=lambda v: math.hypot(*v))
    speed = math.hypot(vx, vy)
    if speed <= HAS_DIRECTION_MPS:
        return math.hypot(dx, dy) < standing / 2
    along = abs(dx * vx + dy * vy) / speed
    across = abs(dx * vy - dy * vx) / speed
    return along < length / 2 and across < width / 2


def same_thing(a: "Place", b: "Place") -> bool:
    """Whether two boxes of one frame are one thing seen twice: their centres
    lie within half of it. Two strips whose direction nobody knows: within half
    its width, since two cars side by side stand closer than half a length."""
    if not may_be_one(a.cls, b.cls):
        return False
    if not a.whole and not b.whole:
        return _strips_within(a, b, _larger(a, b)[1])
    for thing, other in ((a, b), (b, a)):
        if thing.whole:
            along, across = offset(thing.box, other.box)
            if abs(along) < thing.size[0] / 2 and abs(across) < thing.size[1] / 2:
                return True
    return False


@dataclass(frozen=True)
class Place:
    """Where a track is or a row lies: a whole thing's box with its size, or a
    strip (`whole` False), whose size is its class's mean."""

    box: Box3D
    size: Size
    whole: bool
    velocity: tuple[float, float] = (0.0, 0.0)  # a strip track's, m/s
    cls: Optional[str] = None


def place(d: Detection) -> Place:
    cls = d.proposal.cls
    b = detector_box(d)
    if b is not None:
        return Place(b, (b.l, b.w), True, cls=cls)
    b = whole_box(d)
    return Place(b or d.box, mean_size(cls), b is not None, cls=cls)


def pair_cost(a: Place, b: Place) -> Optional[float]:
    """The rule, for a track's place and a row's, or two tracks': None where
    they can't be one thing, else 1 − GIoU to rank the pair by, a strip standing
    for the car moved by the shift that holds it."""
    if not may_be_one(a.cls, b.cls):
        return None
    if not a.whole and not b.whole:
        return 1.0 - giou_3d(a.box, b.box) if strip_follows(a, b) else None
    car, other = (a, b) if a.whole else (b, a)
    by = (
        offset(car.box, other.box)
        if other.whole
        else shift(car.box, car.size, other.box)
    )
    if abs(by[0]) >= car.size[0] / 2 or abs(by[1]) >= car.size[1] / 2:
        return None
    return 1.0 - giou_3d(other.box if other.whole else moved(car.box, by), car.box)
