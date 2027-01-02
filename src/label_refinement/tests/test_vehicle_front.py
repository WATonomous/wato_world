"""Which end of a vehicle or two-wheeler that never moved is its front: the detector's vote."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_label_refinement.pipeline import Phase3, with_front

AXIS = 0.4


def _finished(
    n: int, directed: bool = False, heading: float = AXIS, way_m: float = 0.0
) -> Phase3:
    """n boxes that cover way_m along their heading."""
    boxes = [
        Box3D(
            cx=3.0 + s * math.cos(heading),
            cy=4.0 + s * math.sin(heading),
            cz=0.8 + 0.01 * k,
            w=1.8,
            l=4.5,
            h=1.6,
            heading=heading,
        )
        for k, s in enumerate(np.linspace(0, way_m, n))
    ]
    return Phase3(
        boxes, [directed] * n, None, "estimate", np.zeros((n, 2)), np.zeros((n, 2))
    )


def _frames(*seen):
    """One frame per (heading, score), None without a detector box."""
    return [
        SimpleNamespace(
            detector=None if s is None else SimpleNamespace(heading=s[0], score=s[1])
        )
        for s in seen
    ]


@pytest.mark.parametrize("heading", [AXIS, -AXIS, 0.0, math.pi / 2])
def test_a_clear_vote_turns_the_boxes_by_pi_and_nothing_else(heading) -> None:
    before = _finished(4, heading=heading)
    back = heading + math.pi
    after = with_front(
        _frames((back + 0.1, 0.8), None, (back - 0.1, 0.3), (heading, 0.1)),
        "car",
        before,
    )
    assert after.directed == [True] * 4
    for a, b in zip(after.boxes, before.boxes):
        assert abs(a.heading - b.heading) == pytest.approx(math.pi, abs=1e-12)
        assert -math.pi <= a.heading <= math.pi
        assert replace(a, heading=b.heading) == b
    assert replace(after, boxes=before.boxes, directed=before.directed) == before


def test_a_clear_vote_for_the_written_end_only_sets_the_flag() -> None:
    before = _finished(3)
    after = with_front(_frames(*[(AXIS + 0.2, 0.7)] * 3), "truck", before)
    assert after.boxes == before.boxes and after.directed == [True] * 3


def test_an_undecided_vote_leaves_the_track_without_a_front() -> None:
    before = _finished(4)
    split = [(AXIS, 0.6), (AXIS + math.pi, 0.6)] * 2
    assert with_front(_frames(*split), "car", before) is before
    across = [(AXIS + math.pi / 2, 0.9)] * 4
    assert with_front(_frames(*across), "car", before) is before


def test_one_sure_box_outweighs_several_unsure_ones() -> None:
    seen = [(AXIS + math.pi, 0.9), (AXIS, 0.05), (AXIS, 0.05), (AXIS, 0.05)]
    assert with_front(_frames(*seen), "bus", _finished(4)).directed == [True] * 4


def test_a_track_without_a_detector_box_stays_as_it_is() -> None:
    before = _finished(3)
    assert with_front(_frames(None, None, None), "car", before) is before


def test_a_driving_vehicle_keeps_the_front_it_drives_with() -> None:
    """Two detector boxes, both wrong, against 20 m of driving."""
    before = _finished(40, directed=True, way_m=20.0)
    seen = [(AXIS + math.pi, 0.9)] * 2 + [None] * 38
    assert with_front(_frames(*seen), "car", before) is before


def test_a_vehicle_that_drifts_less_than_its_length_faces_as_the_detector_says() -> (
    None
):
    before = _finished(40, directed=True, way_m=0.8)
    after = with_front(_frames(*[(AXIS + math.pi, 0.7)] * 40), "car", before)
    assert after.directed == [True] * 40
    assert after.boxes[0].heading == pytest.approx(AXIS - math.pi)
    # Without a clear vote the way it drifted is all there is.
    split = [(AXIS, 0.6), (AXIS + math.pi, 0.6)] * 20
    assert with_front(_frames(*split), "car", before) is before
    assert with_front(_frames(*[None] * 40), "car", before) is before


def test_a_two_wheeler_that_moved_keeps_its_front_however_short_its_way() -> None:
    before = _finished(3, directed=True, way_m=0.8)
    seen = [(AXIS + math.pi, 0.9)] * 3
    assert with_front(_frames(*seen), "bicycle", before) is before


@pytest.mark.parametrize("cls", ["bicycle", "motorcycle"])
def test_two_wheelers_take_it_too(cls) -> None:
    after = with_front(_frames(*[(AXIS + math.pi, 0.9)] * 3), cls, _finished(3))
    assert after.directed == [True] * 3
    assert after.boxes[0].heading == pytest.approx(AXIS - math.pi)


@pytest.mark.parametrize("cls", ["pedestrian", None])
def test_a_person_or_an_unknown_thing_does_not(cls) -> None:
    before = _finished(3)
    assert with_front(_frames(*[(AXIS + math.pi, 0.9)] * 3), cls, before) is before
