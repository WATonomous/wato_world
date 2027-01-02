"""hidden.py: whether the end of a vehicle nearer the scanner can be seen."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_common.sensor_model import get_sensor_model
from wato_label_refinement.hidden import beams_past_side, beams_to_end, hidden_ends

VLP32C = get_sensor_model("vlp32c")
SCANNER = np.array([0.0, 0.0, 2.0])
CAR = Box3D(cx=20.0, cy=0.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)


def _sweep(car, *others):
    """(returns, which are the car's) of a scanner's beams on boxes with the
    axes of the world: ground returns aren't among them."""
    azimuth = np.radians(np.arange(-180, 180, VLP32C.azimuth_res_deg))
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
    return hidden_ends(
        box,
        [
            beams_to_end(xyz, SCANNER, on, box, VLP32C),
            *beams_past_side(xyz, SCANNER, on, box, VLP32C),
        ],
    )


def test_a_car_in_front_hides_the_near_end():
    parked = Box3D(cx=14.0, cy=0.0, cz=0.7, w=1.9, l=4.5, h=1.4, heading=0.0)
    front, rear = _hidden(CAR, parked)
    np.testing.assert_allclose([*front, *rear], [0, 0, -1, 0], atol=1e-9)
    # The same end, whichever way round the box's heading is.
    front, rear = _hidden(CAR, parked, turned=np.pi)
    np.testing.assert_allclose([*front, *rear], [-1, 0, 0, 0], atol=1e-9)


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
    assert not _hidden(CAR, *([other] if other else [])).any()


# The scanner sees its side, all along.
ASIDE = Box3D(cx=12.0, cy=6.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)
BESIDE = Box3D(cx=0.0, cy=6.0, cz=0.8, w=1.9, l=4.5, h=1.6, heading=0.0)


def _post(x, y, w=0.6, h=2.0):
    return Box3D(cx=x, cy=y, cz=h / 2, w=w, l=w, h=h, heading=0.0)


@pytest.mark.parametrize("turned", [0.0, np.pi])
@pytest.mark.parametrize("mirrored", [1, -1])
def test_what_stands_before_the_far_end_hides_it(mirrored, turned):
    def at(b, y):
        return Box3D(b.cx, y * mirrored, b.cz, b.w, b.l, b.h, b.heading)

    car = at(ASIDE, 6.0)
    way = np.cos(turned)
    hides = _post(11.0, 3.95, w=1.1)
    found = _hidden(car, at(hides, hides.cy), turned=turned)
    np.testing.assert_allclose(found.sum(0), [1, 0], atol=1e-9)
    assert (found[0 if way > 0 else 1] != 0).any()
    # A bollard below the bonnet, or a post whose far side shows more of it.
    assert not _hidden(car, at(_post(11.0, 3.95, w=1.1, h=0.4), 3.95)).any()
    assert not _hidden(car, at(_post(8.0, 3.6, w=0.3), 3.6)).any()


def test_beside_a_car_either_end_can_be_hidden():
    assert not _hidden(BESIDE).any()
    found = _hidden(BESIDE, _post(1.2, 3.0))
    np.testing.assert_allclose(found, [[1, 0], [0, 0]], atol=1e-9)
    found = _hidden(BESIDE, _post(1.2, 3.0), _post(-1.2, 3.0))
    np.testing.assert_allclose(found, [[1, 0], [-1, 0]], atol=1e-9)


def test_a_frames_sweeps_count_together():
    assert not hidden_ends(CAR, [(-1.0, 6, 6), (-1.0, 0, 20)]).any()
    assert hidden_ends(CAR, [(-1.0, 6, 6), (-1.0, 0, 5)]).any()
    assert not hidden_ends(CAR, [(0.0, 0, 0)]).any()
