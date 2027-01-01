"""Low-scored detector boxes in the frames a track missed (gaps.py).

One car drives +x at 10 m/s, a fused box every 50 ms; the frames in `missing`
have no fused box, and the detector's boxes no fused row holds are the test's.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from wato_common.artifacts.detector_box import DetectorBox
from wato_common.artifacts.proposals import Proposal
from wato_tracking import detections, gaps
from wato_tracking.config import ComponentConfig
from wato_tracking.tracker import run, with_left_over

MS = 1_000_000
N = 12


def _p(pid, k, cx, cy=0.0, provenance="fused", members=(), score=0.9, points=40):
    return Proposal(
        proposal_id=pid,
        sweep_id=k,
        frame_id=k,
        sweep_ids=(k,),
        reference_timestamp_ns=k * 50 * MS,
        cx=cx,
        cy=cy,
        cz=0.8,
        w=1.8,
        l=4.4,
        h=1.6,
        heading=0.0,
        cls="car",
        score=score,
        provenance=provenance,
        lidar_point_count=points,
        member_proposal_ids=tuple(members),
    )


def _x(k):
    return 0.5 * k


def _car(missing=(), y=0.0, name="a"):
    rows = []
    for k in set(range(N)) - set(missing):
        m = f"mos-{name}-{k}"
        rows += [
            _p(m, k, _x(k), y, "lidar_mos"),
            _p(f"fused-{name}-{k}", k, _x(k), y, members=[m]),
        ]
    return rows


def _left_over(k, cx, cy=0.0, score=0.1, points=40, name="d"):
    p = _p(f"{name}-{k}", k, cx, cy, "fusion_detector", (), score, points)
    box = {f: getattr(p, f) for f in ("cx", "cy", "cz", "w", "l", "h", "heading")}
    det = DetectorBox(
        source="fusion_detector", id=p.proposal_id, vx=10.0, vy=0.0, cls="car",
        score=score, **box,
    )  # fmt: skip
    return replace(p, detector=det)


def _run(rows):
    cfg = ComponentConfig()
    least = cfg.association.min_left_over_score
    frames = with_left_over(
        detections.frames(rows, cfg.strong, cfg.duplicates),
        rows,
        gaps.unused(rows),
        least,
        cfg.strong.min_detector_score,
    )
    before = run(frames, cfg.association, cfg.noise)
    return before, gaps.fill(before, rows, cfg.gaps, cfg.duplicates, least)


def _ids(obs):
    return [o.det.proposal.proposal_id for o in obs]


def test_a_missed_frame_takes_the_detectors_box_whatever_it_scored():
    before, after = _run(_car({5}) + [_left_over(5, _x(5) + 0.3)])
    assert len(before) == len(after) == 1
    assert len(before[0]) == N - 1
    assert [o.frame.sweep_id for o in after[0]] == list(range(N))
    o = after[0][5]
    assert (_ids(after[0])[5], o.det.box.cx) == ("d-5", pytest.approx(_x(5) + 0.3))
    assert not o.det.strong and not o.det.confident


def test_a_frame_the_track_has_keeps_its_box():
    before, after = _run(_car() + [_left_over(5, _x(5))])
    assert _ids(after[0]) == _ids(before[0])


def test_it_starts_no_track_and_lengthens_none():
    late = [_left_over(k, _x(k)) for k in (9, 10, 11)]
    alone = [_left_over(k, 40.0, 40.0, score=0.29, name="e") for k in range(N)]
    before, after = _run(_car({9, 10, 11}) + late + alone)
    assert [_ids(t) for t in after] == [_ids(t) for t in before]


def test_a_box_beside_another_labelled_car_is_that_car():
    # 0.5 m from the neighbour's box, 0.7 m from the track that missed frame 5.
    rows = _car({5}) + _car(y=1.2, name="b") + [_left_over(5, _x(5), 0.7)]
    before, after = _run(rows)
    assert sorted(map(len, after)) == sorted(map(len, before)) == [N - 1, N]


def test_a_hidden_car_does_not_take_its_neighbours_box():
    # Both cars missed frame 5. The one box there is on the neighbour, 2.6 m
    # beside the first car's place.
    first, neighbour = _car({5}), _car({5}, y=2.6, name="b")
    beside, on_it = _left_over(5, _x(5), 2.6), _left_over(5, _x(5) + 0.3, 0.5)
    _, after = _run(first + [beside])
    assert [_ids(t) for t in after] == [_ids(t) for t in _run(first)[0]]
    _, after = _run(first + neighbour + [beside])
    assert ["d-5" in _ids(t) for t in after if "fused-a-4" in _ids(t)] == [False]
    assert ["d-5" in _ids(t) for t in after if "fused-b-4" in _ids(t)] == [True]
    # A box on the first car's own place is its.
    _, after = _run(first + [on_it])
    assert _ids(after[0])[5] == "d-5"


def test_two_tracks_never_take_one_box():
    rows = _car({5}) + _car({5}, y=3.0, name="b") + [_left_over(5, _x(5), 0.2)]
    _, after = _run(rows)
    assert sorted(map(len, after)) == [N - 1, N]
    assert "d-5" in _ids(max(after, key=len))


def test_boxes_a_fused_row_holds_or_almost_without_returns_are_left_alone():
    # The held one belongs to a box elsewhere; the other has 4 returns.
    held = _left_over(5, _x(5), name="h")
    far = _p("fused-far-5", 5, 60.0, 60.0, members=["h-5"])
    _, after = _run(_car({5}) + [held, far, _left_over(5, _x(5), points=4)])
    assert max(map(len, after)) == N - 1
    assert not {"h-5", "d-5"} & {i for t in after for i in _ids(t)}
