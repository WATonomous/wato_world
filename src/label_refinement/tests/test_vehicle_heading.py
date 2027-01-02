"""A moving vehicle's heading is its detector boxes', its front the end it covers
more way towards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_label_refinement import refine
from wato_label_refinement.config import MovingConfig


def _off_deg(boxes, heading) -> np.ndarray:
    d = np.array([b.heading for b in boxes]) - heading
    return np.degrees(np.abs((d + np.pi) % (2 * np.pi) - np.pi))


def _refine(t, xy, detected=None, cls="car", trusted=None):
    n = len(t)
    boxes = [
        Box3D(cx=x, cy=y, cz=0.75, w=1.8, l=4.5, h=1.5, heading=0.0) for x, y in xy
    ]
    return refine.refine_moving(
        (t * 1e9).astype(np.int64),
        boxes,
        np.full(n, 50),
        np.tile([0.0, -20.0], (n, 1)),
        [None] * n,
        MovingConfig(),
        cls=cls,
        trusted=trusted,
        detected=detected,
    )


def _seen(heading, n, flipped=()) -> np.ndarray:
    """Detector boxes at heading, those in `flipped` with their ends mixed up."""
    out = np.column_stack([np.broadcast_to(heading, n), np.full(n, 0.8)]).astype(float)
    out[list(flipped), 0] += math.pi
    return out


def _stops(back: bool = False):
    """14 m along +x in 3 s, then 28 s of standing while the visible centre
    circles slowly by half a metre: most frames "move", in every direction. With
    `back` the circle drifts backwards more often than forwards."""
    t = np.arange(0, 31, 0.1)
    x = np.minimum(t, 3) * 14 / 3
    turn = np.maximum(t - 3, 0) * 1.5
    y = 0.5 * np.sin(turn)
    x = x + 0.5 * (np.cos(turn) - 1)
    if back:
        x -= 0.6 * np.maximum(t - 3, 0) % 3
    return t, np.column_stack([x, y])


@pytest.mark.parametrize("back", [False, True])
def test_a_car_that_stops_keeps_its_heading_and_its_front(back):
    t, xy = _stops(back)
    n = len(t)
    r = _refine(t, xy, _seen(0.0, n, range(0, n, 3)))
    assert all(r.heading_directed)
    assert _off_deg(r.boxes, 0.0).max() < 1


def test_a_car_that_turns_while_it_drives_keeps_up_with_the_turn():
    t = np.arange(0, 8, 0.1)
    heading = np.interp(t, [2, 6], [2.5, 2.5 + 2 * math.pi / 3])  # across +-pi
    xy = np.cumsum(0.5 * np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)
    seen = _seen(heading, len(t), (5, 30, 31, 60))
    seen[35:45] = np.nan  # no box in the middle of the turn
    r = _refine(t, xy, seen)
    assert _off_deg(r.boxes, heading).max() < 8  # a one-sided mean's lag


def test_a_car_that_backs_out_and_drives_off_faces_the_way_it_covers_more_of():
    t = np.arange(0, 10, 0.1)
    x = np.where(t < 7, -0.7 * t, -4.9 + 5 * (t - 7))  # 4.9 m back, 15 m forwards
    r = _refine(t, np.column_stack([x, 0 * x]), _seen(math.pi, len(t)))
    assert _off_deg(r.boxes, 0.0).max() < 1


def test_an_untrusted_frames_detector_box_gives_no_heading():
    t = np.arange(0, 4, 0.1)
    seen = _seen(0.0, len(t))
    seen[10:20, 0] = 1.2
    trusted = np.ones(len(t), bool)
    trusted[10:20] = False
    r = _refine(t, np.column_stack([5 * t, 0 * t]), seen, trusted=trusted)
    assert _off_deg(r.boxes, 0.0).max() < 1


def test_a_vehicle_that_never_moves_has_one_heading_and_no_front_from_motion():
    t = np.arange(0, 4, 0.1)
    seen = _seen(1.55, len(t))
    seen[::2, 0] = 1.6  # either side of a right angle, where modulo pi wraps
    r = _refine(t, np.zeros((len(t), 2)), seen)
    assert not any(r.heading_directed)
    assert np.ptp([b.heading for b in r.boxes]) == 0
    assert abs(math.sin(r.boxes[0].heading)) > 0.999


def test_without_detector_boxes_a_car_keeps_its_velocitys_heading():
    t = np.arange(0, 6, 0.1)
    heading = np.interp(t, [2, 4], [0.0, 1.0])
    xy = np.cumsum(0.5 * np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)
    none = np.full((len(t), 2), np.nan)
    with_none, without = _refine(t, xy, none), _refine(t, xy)
    assert with_none.boxes == without.boxes
    assert _off_deg(without.boxes, heading).max() < 10


def test_without_detector_boxes_a_cars_front_is_the_way_it_covers_more_of():
    """3 s at 5 m/s one way, 5 s at 1 m/s the other: more frames travel back."""
    t = np.arange(0, 8, 0.1)
    x = np.where(t < 3, 5 * t, 15 - (t - 3))
    xy = np.column_stack([x, 0 * x])
    assert _off_deg(_refine(t, xy).boxes, 0.0).max() < 1
    # A cyclist keeps the frames' majority.
    assert _off_deg(_refine(t, xy, cls="bicycle").boxes, math.pi).max() < 1


def test_people_and_two_wheelers_take_no_heading_from_the_detector_while_moving():
    t = np.arange(0, 4, 0.1)
    xy = np.column_stack([3 * t, 0 * t])
    for cls in ("pedestrian", "bicycle"):
        a = _refine(t, xy, _seen(1.0, len(t)), cls=cls)
        assert _off_deg(a.boxes, 0.0).max() < 1
