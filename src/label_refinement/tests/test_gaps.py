"""gaps.py: which of the boxes in a track's missed frames are written."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.artifacts.refined_labels import RefinedBox
from wato_common.schemas import Box3D
from wato_label_refinement import gaps

CAR = Box3D(cx=5.0, cy=0.0, cz=0.8, w=2.0, l=4.5, h=1.6, heading=3.0)


def _row(tid="a", stamp=0, box=CAR, **other) -> RefinedBox:
    row = dict(
        track_id=tid, chunk_id="0000", sweep_id=stamp, reference_timestamp_ns=stamp,
        cx=box.cx, cy=box.cy, cz=box.cz, w=box.w, l=box.l, h=box.h, heading=box.heading,
        heading_directed=True, cls="car", motion_state="moving",
        size_source="estimate", confidence=0.7, owned=True,
    )  # fmt: skip
    return RefinedBox(**{**row, **other})


FILLED = gaps.Filled("a", "0001", 7, 50, CAR, 0)


@pytest.mark.parametrize("sd, ok", [(0.49, True), (0.51, False)])
def test_a_place_is_known_to_half_the_width(sd, ok):
    cov = np.zeros((1, 3, 3))
    cov[0, [0, 1], [0, 1]] = sd**2 / 2
    assert gaps.known(cov, CAR.w).tolist() == [ok]


def test_a_hidden_vehicles_box_says_no_return_is_in_it():
    (b,) = gaps.boxes([FILLED], {"a": [_row()]}, [_row()])
    assert (b.chunk_id, b.sweep_id, b.reference_timestamp_ns) == ("0001", 7, 50)
    assert b.filled_points == 0 and b.owned and b.heading == 3.0
    assert (b.cls, b.size_source, b.confidence) == ("car", "estimate", 0.7)


@pytest.mark.parametrize("front", [0.0, np.pi])
def test_a_filled_box_faces_the_way_its_nearest_row_does(front):
    """The finished rows may have been turned after the estimate placed the box."""
    near = _row(stamp=40, heading=3.0 - front)
    far = _row(stamp=90, heading=3.0 + np.pi - front)
    (b,) = gaps.boxes([FILLED], {"a": [near, far]}, [])
    assert b.heading_directed and b.heading == pytest.approx(3.0 - front)


def test_a_heading_without_a_front_stays_without_one():
    (b,) = gaps.boxes([FILLED], {"a": [_row(heading_directed=False)]}, [])
    assert b.heading == pytest.approx(3.0 - np.pi)


@pytest.mark.parametrize(
    "other, written",
    [
        (_row("b", 50), False),
        (_row("b", 50, Box3D(5.0, 1.1, 0.8, 2.0, 4.5, 1.6, 3.0)), True),
        (_row("b", 50, Box3D(5.0, 0.0, 1.5, 3.0, 12.0, 3.0, 3.0)), False),  # in a bus
        (_row("b", 50, cls="pedestrian"), True),
        (_row("b", 40), True),  # another instant
        (_row("b", 50, owned=False), True),  # another chunk's second row
    ],
)
def test_no_box_goes_onto_another_vehicle(other, written):
    assert bool(gaps.boxes([FILLED], {"a": [_row()]}, [_row(), other])) == written


def test_a_track_slf_gave_its_size_gets_none():
    assert gaps.boxes([FILLED], {}, []) == []
