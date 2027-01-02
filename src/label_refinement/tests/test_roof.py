"""roof.py: which of the laser's beams say how high a vehicle is."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_common.sensor_model import get_sensor_model
from wato_label_refinement import estimate, roof

SCANNER = get_sensor_model("vlp32c")
ORIGIN = np.array([0.0, 0.0, 2.0])
# 20 m ahead, side on: its faces at 19 and 21 m.
BOX = Box3D(cx=20.0, cy=0.0, cz=0.8, w=2.0, l=4.5, h=1.6, heading=np.pi / 2)


def _at(range_m, z_at_20, aside=0.0):
    """The return at range_m of a beam that is at z_at_20 where the box's middle
    is, `aside` m from it."""
    return [
        range_m,
        aside * range_m / 20,
        ORIGIN[2] + (z_at_20 - ORIGIN[2]) * range_m / 20,
    ]


def _crossing(points, on, t=0.0, velocity=(0.0, 0.0), box=BOX, seen=BOX):
    points = np.array(points, float)
    fired = np.broadcast_to(np.asarray(t, float), (len(points),))
    b = roof.near(points, ORIGIN, fired, np.array(on), seen, "car", SCANNER)
    return roof.crossing(b, box, 0.0, np.array(velocity))


def test_a_return_on_the_car_is_a_hit_and_one_behind_it_a_pass():
    z, hit, blur = _crossing([_at(19.0, 1.4), _at(35.0, 1.7)], [True, False])
    assert hit.tolist() == [True, False]
    # The laser's spot at 20 m is 6 cm wide.
    np.testing.assert_allclose(z, np.add([1.4, 1.7], 0.06 / 4), atol=1e-5)
    np.testing.assert_allclose(blur, np.hypot(0.06 / 4, 0.03), rtol=1e-3)


def test_a_far_roof_hit_only_by_whole_beams_is_not_too_low():
    # At 50 m a beam that is partly over the roof comes back from behind.
    far = replace(BOX, cx=50.0)
    light = SCANNER.beam_divergence_rad * 50 / 4
    heights = np.arange(1.3, 1.9, 0.01)
    on = heights + light <= 1.6
    ends = np.where(on, 49.0, 60.0)
    rise = (heights - ORIGIN[2]) / 50
    points = np.column_stack([ends, 0 * ends, ORIGIN[2] + rise * ends])
    z, hit, blur = _crossing(points, on, box=far, seen=far)
    assert hit.sum() == on.sum() and len(z) == len(heights)
    beams = estimate.Roof(np.zeros(len(z), int), z, hit, blur)
    roofs = np.arange(1.4, 1.8, 0.001)
    best = roofs[np.argmin([beams.surprise(r).sum() for r in roofs])]
    assert best == pytest.approx(1.6, abs=0.015)


@pytest.mark.parametrize(
    "point",
    [
        _at(10.0, 1.2),  # stopped before the car
        _at(20.0, 2.4),  # a branch over it
        _at(21.3, 1.8),  # a wall close behind
        _at(35.0, 1.7, aside=1.0),  # over the bonnet
        _at(35.0, 4.0),  # higher than any car
        [-19.0, 0.0, 1.0],  # the other way
    ],
)
def test_other_returns_say_nothing(point):
    z, _, _ = _crossing([point], [False])
    assert len(z) == 0


def test_the_box_is_where_the_car_was_when_the_beam_was_fired():
    # At 12 m/s across the view, fired 0.1 s after the box's time.
    point = _at(35.0, 1.7, aside=1.2)
    assert len(_crossing([point], [False], t=0.1)[0]) == 0
    assert len(_crossing([point], [False], t=0.1, velocity=(0.0, 12.0))[0]) == 1


def test_the_observed_box_may_be_one_end_of_the_car():
    end = replace(BOX, cy=-2.0, l=0.5)
    assert len(_crossing([_at(35.0, 1.7)], [False], seen=end)[0]) == 1
