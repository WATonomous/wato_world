"""Tracks by half a thing (places.py, tracker.py)."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from wato_common.schemas import Box3D
from wato_tracking import gaps, places, relink, tracker
from wato_tracking.config import AssociationConfig, NoiseConfig, RelinkConfig
from wato_tracking.detections import DetFrame, Detection
from wato_tracking.places import Place, pair_cost, same_thing

NOISE = NoiseConfig()
STEP = 50_000_000
SIZE = (4.6, 2.0)


def box(cx, cy=0.0, l=4.6, w=2.0, h=1.7, heading=0.0):  # noqa: E741
    return Box3D(cx=cx, cy=cy, cz=0.85, w=w, l=l, h=h, heading=heading)


def row(visible, whole=None, v=(0.0, 0.0), key=None, cls="car", name="p"):
    det = whole and SimpleNamespace(
        cx=whole.cx, cy=whole.cy, cz=whole.cz, w=whole.w, l=whole.l, h=whole.h,
        heading=whole.heading, vx=v[0], vy=v[1], score=0.6,
    )  # fmt: skip
    b = visible
    p = SimpleNamespace(
        cx=b.cx, cy=b.cy, cz=b.cz, w=b.w, l=b.l, h=b.h, heading=b.heading,
        cls=cls, score=1.0, detector=det, proposal_id=name, lidar_point_count=10,
    )  # fmt: skip
    return Detection(p, True, key, False, False)


def frames(rows):
    """{frame number: rows} at 20 Hz."""
    return [DetFrame(k, k * STEP, tuple(r)) for k, r in sorted(rows.items())]


def run(rows):
    return tracker.run(frames(rows), AssociationConfig(), NOISE)


def car(x, y=0.0, **kw):
    return row(box(x, y, 1.0, 1.0), box(x, y), **kw)


def test_half_a_car_along_and_across():
    at = Place(box(0), SIZE, True)
    for x, y, one in [(2.2, 0, 1), (2.4, 0, 0), (0, 0.9, 1), (0, 1.1, 0)]:
        assert (pair_cost(at, Place(box(x, y), SIZE, True)) is not None) == bool(one)


def test_a_strip_counts_by_the_shift_that_brings_it_inside():
    strip = box(2.0, 0.0, 0.4, 1.8)
    assert places.shift(box(0), SIZE, strip) == (0.0, 0.0)
    assert places.shift(box(0), SIZE, box(3.1, 0, 0.4, 1.8))[0] == pytest.approx(1.0)
    turned = box(0, 3.1, 0.4, 1.8, heading=math.pi / 2)
    at = box(0, 0, heading=math.pi / 2)
    assert places.shift(at, SIZE, turned)[0] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "v, x, y, one",
    [
        ((0, 0), 1.6, 1.6, True),  # standing: half the length, any direction
        ((0, 0), 1.7, 1.7, False),
        ((1.9, 0), 0.0, 2.2, True),
        ((10, 0), 2.2, 0.9, True),  # driving: along and across
        ((10, 0), 2.4, 0.0, False),
        ((10, 0), 0.0, 1.1, False),
        ((0, 10), 0.9, 2.2, True),
    ],
)
def test_a_strip_follows_a_strip_within_half_a_car(v, x, y, one):
    at = Place(box(0, 0, 0.3, 1.8), places.mean_size("car"), False, v)
    new = Place(box(x, y, 0.3, 1.8), places.mean_size("car"), False)
    assert (pair_cost(at, new) is not None) is one
    assert (pair_cost(new, at) is not None) is one


def test_a_track_of_strips_leaves_the_next_car_ahead_alone():
    def strips(x):
        return [row(box(x, 0.0, 0.3, 1.8))]

    rows = {k: strips(0.0) for k in range(10)} | {10: strips(4.6)}
    assert [len(t) for t in run(rows)] == [10, 1]


def test_a_strip_inside_the_box_moves_nothing_and_keeps_the_car_known():
    strips = {k: [row(box(2.0, 0.1, 0.4, 1.8))] for k in range(10, 210)}
    (track,) = run({**{k: [car(0.0)] for k in range(10)}, **strips})
    assert len(track) == 210
    assert track[-1].filtered.cx == pytest.approx(0.0, abs=0.02)
    assert track[-1].filtered.l == 4.6


def test_the_next_car_over_is_another_car_even_with_a_shared_instance():
    rows = {k: [car(0.0, key="m")] for k in range(10)}
    rows |= {k: [car(0.0, 2.6, key="m")] for k in range(10, 20)}
    assert [len(t) for t in run(rows)] == [10, 10]


def test_a_car_out_of_sight_is_taken_up_again_only_while_its_place_is_known():
    def seen(gap, v):
        ks = (*range(20), *range(20 + gap, 30 + gap))
        return len(run({k: [car(v * k / 20, v=(v, 0.0))] for k in ks}))

    assert [seen(g, 10.0) for g in (15, 40)] == [1, 2]  # 0.75 s, 2 s
    assert [seen(g, 0.0) for g in (40, 80)] == [1, 2]  # 2 s, 4 s


def test_the_relink_holds_to_the_same_rule():
    def halves(y):
        a = run({k: [car(0.5 * k, v=(10.0, 0.0))] for k in range(20)})
        b = run({k: [car(0.5 * k, y, v=(10.0, 0.0), key="m")] for k in range(25, 45)})
        fs = frames({k: [car(0)] for k in range(45)})
        return relink.relink(a + b, fs, RelinkConfig(), NOISE)

    assert len(halves(0.3)) == 1
    assert len(halves(1.5)) == 2


def test_a_gap_takes_no_box_half_a_car_off():
    (track,) = run({k: [car(0.0)] for k in range(20) if k != 10})
    for y, off in ((0.5, False), (1.5, True)):
        assert math.isinf(gaps._cost(track, 10 * STEP, car(0.0, y))) is off


def person(x, y=0.0, **kw):
    b = box(x, y, 0.73, 0.67)
    return row(b, b, cls="pedestrian", **kw)


def sure(d, score=0.3):
    """The row as a detector's box no fused row holds."""
    d.proposal.score = score
    return replace(d, left_over=True, detector_score=score)


def test_a_person_and_a_neighbour_half_a_person_off_are_two():
    rows = {k: [person(0.0)] for k in range(20)}
    near = rows | {k: [person(0.3)] for k in range(20, 30)}
    far = rows | {k: [person(0.9)] for k in range(20, 30)}
    assert [len(t) for t in run(near)] == [30]
    assert [len(t) for t in run(far)] == [20, 10]


def test_a_persons_own_box_is_the_whole_person_and_a_motorcycles_is_not():
    b = box(0, 0, 0.73, 0.67)
    assert places.place(row(b, cls="pedestrian")).whole
    assert places.place(row(b, cls="bicycle")).whole
    assert not places.place(row(b, cls="motorcycle")).whole
    (track,) = run({k: [row(b, cls="pedestrian")] for k in range(20)})
    assert len(track) == 20


def test_kinds_never_mix_and_a_row_without_a_class_may_be_either():
    rows = {k: [person(0.0)] for k in range(10)} | {10: [car(0.0)]}
    assert [len(t) for t in run(rows)] == [10, 1]
    strip = row(box(0, 0, 0.5, 0.5), cls=None)
    for one in (person, car):
        (track,) = run({k: [one(0.0)] for k in range(10)} | {10: [strip]})
        assert len(track) == 11
        # A track that starts without a class takes the kind of the first that has one.
        (track,) = run({0: [strip], 1: [one(0.0)], 2: [one(0.0)]})
        assert len(track) == 3


def test_a_second_box_within_half_a_thing_starts_no_track_and_changes_none():
    twice = {k: [person(0.0, name="a"), sure(person(0.3, name="b"))] for k in range(20)}
    (track,) = run(twice)
    assert {o.det.proposal.proposal_id for o in track} == {"a"}
    beside = {k: [person(0.0), sure(person(0.5))] for k in range(20)}
    assert [len(t) for t in run(beside)] == [20, 20]
    # Of two left-over boxes the surer one starts the track.
    (track,) = run({0: [sure(person(0.0), 0.3), sure(person(0.3, name="b"), 0.5)]})
    assert track[0].det.proposal.proposal_id == "b"


def test_strips_of_two_cars_side_by_side_are_not_one():
    def strip(x, y, v=(0.0, 0.0)):
        return Place(box(x, y, 0.3, 1.8), places.mean_size("car"), False, v, "car")

    assert same_thing(strip(0, 0), strip(0, 0.9))
    assert not same_thing(strip(0, 0), strip(0, 2.0))
    assert not same_thing(strip(0, 0), strip(2.0, 0))  # nobody knows its direction
    assert same_thing(strip(0, 0, (10.0, 0.0)), strip(2.0, 0))


def test_left_over_boxes_join_their_frame_from_the_score_up():
    rows = [
        SimpleNamespace(sweep_id=k, reference_timestamp_ns=k * STEP) for k in range(2)
    ]
    left = {
        1: [
            replace(car(0.0, name=n), detector_score=score, can_birth=False)
            for n, score in (("low", 0.29), ("sure", 0.3))
        ]
    }
    first = DetFrame(0, 0, (car(9.0),))
    a, b = tracker.with_left_over([first], rows, left, 0.3, 0.5)
    assert a == first
    (d,) = b.dets
    assert (d.proposal.proposal_id, d.left_over, d.can_birth) == ("sure", True, True)
