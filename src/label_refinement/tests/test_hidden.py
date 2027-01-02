"""hidden.py: whether the end of a vehicle nearer the scanner can be seen."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_common.sensor_model import get_sensor_model
from wato_label_refinement.hidden import beams_to_end, hidden_end

VLP32C = get_sensor_model("vlp32c")
SCANNER = np.array([0.0, 0.0, 2.0])
CAR = Box3D(cx=20.0, cy=0.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)


def _sweep(car, *others):
    """(returns, which are the car's) of a scanner's beams on boxes with the
    axes of the world: ground returns aren't among them."""
    azimuth = np.radians(np.arange(-20, 20, 0.4))
    slope = np.tan(np.radians(np.arange(-15, 3, 0.33)))
    a, s = (x.ravel() for x in np.meshgrid(azimuth, slope))
    way = np.column_stack([np.cos(a), np.sin(a), s])
    nearest, on = np.full(len(a), np.inf), np.zeros(len(a), bool)
    for k, b in enumerate((car, *others)):
        half = np.array([b.l, b.w, b.h]) / 2
        at = np.array([b.cx, b.cy, b.cz]) - SCANNER
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.stack([(at - half) / way, (at + half) / way])
        enter, leave = t.min(0).max(1), t.max(0).min(1)
        hit = (enter < leave) & (enter > 0) & (enter < nearest)
        nearest[hit], on[hit] = enter[hit], k == 0
    met = np.isfinite(nearest)
    return SCANNER + nearest[met, None] * way[met], on[met]


def _hidden(car, *others, turned=0.0):
    xyz, on = _sweep(car, *others)
    box = Box3D(car.cx, car.cy, car.cz, car.w, car.l, car.h, car.heading + turned)
    return hidden_end(box, [beams_to_end(xyz, SCANNER, on, box, VLP32C)])


def test_a_car_in_front_hides_the_near_end():
    parked = Box3D(cx=14.0, cy=0.0, cz=0.7, w=1.9, l=4.5, h=1.4, heading=0.0)
    np.testing.assert_allclose(_hidden(CAR, parked), [-1, 0], atol=1e-9)
    # The same end, whichever way round the box's heading is.
    np.testing.assert_allclose(_hidden(CAR, parked, turned=np.pi), [-1, 0], atol=1e-9)


@pytest.mark.parametrize(
    "other",
    [
        None,
        Box3D(cx=14.0, cy=4.0, cz=0.7, w=1.9, l=4.5, h=1.4, heading=0.0),  # beside
        Box3D(cx=26.0, cy=0.0, cz=1.5, w=2.5, l=4.5, h=3.0, heading=0.0),  # behind
        Box3D(cx=10.0, cy=0.6, cz=1.0, w=0.2, l=0.2, h=2.0, heading=0.0),  # a post
        Box3D(cx=17.0, cy=0.0, cz=0.06, w=4.0, l=0.3, h=0.12, heading=0.0),  # a kerb
    ],
)
def test_an_end_most_beams_reach_is_in_sight(other):
    assert _hidden(CAR, *([other] if other else [])) is None


def test_beside_a_car_neither_end_faces_the_scanner():
    beside = Box3D(cx=0.5, cy=6.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)
    assert beams_to_end(
        np.array([[0.5, 5.05, 1.0]]), SCANNER, np.array([True]), beside, VLP32C
    ) == (0.0, 0, 0)


def test_a_frames_sweeps_count_together():
    assert hidden_end(CAR, [(-1.0, 6, 6), (-1.0, 0, 20)]) is None
    assert hidden_end(CAR, [(-1.0, 6, 6), (-1.0, 0, 5)]) is not None
    assert hidden_end(CAR, [(0.0, 0, 0)]) is None
