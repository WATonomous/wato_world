"""Whether a track is an object, on all of its evidence (existence.py)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_tracking.existence import Instant, beams, judge

CAR = Box3D(cx=10.0, cy=0.0, cz=0.0, w=2.0, l=4.0, h=2.0, heading=0.0)
ORIGIN = np.zeros(3)


def _at(*points):
    return np.array(points, float)


def test_beams_end_in_the_box_or_pass_through_it():
    xyz = _at(
        [8.0, 0.0, 0.0],  # on its near face
        [10.0, 0.5, 0.0],  # inside
        [30.0, 0.0, 0.0],  # through it
        [5.0, 0.0, 0.0],  # stopped before it
        [30.0, 9.0, 0.0],  # beside it
        [-10.0, 0.0, 0.0],  # the other way
    )
    assert beams(xyz, ORIGIN, CAR) == (2, 1)


def test_a_return_on_a_face_within_range_noise_ends_in_the_box():
    assert beams(_at([7.9, 0.0, 0.0], [12.1, 0.0, 0.0]), ORIGIN, CAR) == (2, 0)
    assert beams(_at([7.5, 0.0, 0.0], [12.5, 0.0, 0.0]), ORIGIN, CAR) == (0, 1)


def test_beams_follow_the_boxs_heading():
    # Turned a quarter, the box spans x 9-11 and y -2-2.
    turned = replace(CAR, heading=math.pi / 2)
    xyz = _at([10.0, 1.8, 0.0], [8.0, 0.0, 0.0])
    assert beams(xyz, ORIGIN, turned) == (1, 0)
    assert beams(xyz, ORIGIN, CAR) == (1, 0)
    assert beams(_at([8.2, 0.0, 0.0]), ORIGIN, turned) == (0, 0)


def _tracks(rng, n, detector, verified, inside, frames=40, reach=50):
    """n tracks: the detector has a box in this share of frames, the lift is
    verified in that share, and this share of the beams end in the box."""
    out = []
    for _ in range(n):
        ended = rng.binomial(reach, inside, frames)
        out.append(
            [
                Instant(
                    0.55 if rng.random() < detector else None,
                    bool(rng.random() < verified),
                    False,
                    int(e),
                    int(reach - e),
                )
                for e in ended
            ]
        )
    return out


@pytest.fixture(scope="module")
def recording():
    """200 cars and 200 hedges, on which every witness errs sometimes."""
    rng = np.random.default_rng(0)
    cars = _tracks(rng, 200, detector=0.7, verified=0.6, inside=0.85)
    hedges = _tracks(rng, 200, detector=0.05, verified=0.3, inside=0.45)
    return cars, hedges, rng


def test_the_rates_are_found_from_a_poor_start(recording):
    cars, hedges, rng = recording
    truth = np.r_[np.ones(200, bool), np.zeros(200, bool)]
    start = np.where(rng.random(400) < 0.3, ~truth, truth)
    found = judge(cars + hedges, start)
    assert ((found.log_odds > 0) == truth).mean() > 0.99
    detector = found.worth[0][2]  # 30-100 beams reached every box
    assert detector[0] < 0 < detector[3]  # its silence counts against


def test_a_few_good_frames_do_not_outweigh_a_life_against(recording):
    # Three verified instants pass confirmation's count for a parked car.
    cars, hedges, rng = recording
    passing = _tracks(rng, 1, detector=0.0, verified=0.0, inside=0.45)[0]
    passing[:3] = [Instant(None, True, False, 30, 20)] * 3
    start = [True] * 200 + [False] * 200 + [True]
    assert judge(cars + hedges + [passing], start).log_odds[-1] < 0


def test_repeated_looks_count_as_few():
    rng = np.random.default_rng(1)
    apart = _tracks(rng, 60, 0.7, 0.6, 0.85) + _tracks(rng, 60, 0.05, 0.3, 0.45)
    again = [[i for i in t[:8] for _ in range(5)] for t in apart]
    start = [True] * 60 + [False] * 60
    a, b = judge(apart, start), judge(again, start)
    assert b.correlation > 0.6 > a.correlation
    assert np.abs(b.log_odds).mean() < np.abs(a.log_odds).mean() / 2
