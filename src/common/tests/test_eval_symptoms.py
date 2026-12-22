import math

import pytest

from wato_common.eval.boxes import Scored
from wato_common.eval.symptoms import Frame, Pred, Truth, profile
from wato_common.schemas import Box3D


def car(x=0.0, y=0.0, heading=0.0, l=4.5, w=1.8):  # noqa: E741
    return Box3D(cx=x, cy=y, cz=0.8, w=w, l=l, h=1.6, heading=heading)


def truth(*boxes, ids=None, groups=None, cls="car"):
    n = len(boxes)
    return Truth(
        tuple(Scored(b, cls=cls) for b in boxes),
        tuple(ids or range(n)),
        tuple(groups or [f"{cls}:parked"] * n),
    )


def at(t_s, *preds, gt=None):
    return Frame(int(t_s * 1e9), tuple(preds), gt)


def test_a_backwards_parked_car_is_a_flip_the_half_turn_error_hides():
    p = profile(
        [at(0, Pred(car(heading=math.pi), cls="car", directed=False), gt=truth(car()))]
    )
    h = p["gt"]["heading"]["car:parked"]
    assert h["median_deg_mod_pi"] == pytest.approx(0.0, abs=1e-9)
    assert h["median_deg"] == pytest.approx(180.0)
    assert h["flip_rate"] == 1.0
    assert p["gt"]["heading_by_front"]["no_front"]["flip_rate"] == 1.0


def test_false_positives_split_as_tide_reads_them_by_centre_distance():
    preds = [
        Pred(car(0.2), score=0.9),  # the match
        Pred(car(0.5), score=0.5),  # its ground truth taken: Dupe
        Pred(car(3.0, 3.0), score=0.4),  # 4.2 m from it: past Loc's 4 m, Bkg
        Pred(car(0.0, 3.0), score=0.3),  # 3 m: Loc
        Pred(car(30.0), score=0.2),  # nothing near: Bkg
    ]
    fp = profile([at(0, *preds, gt=truth(car()))])["gt"]["false_positives"]
    assert (fp["n"], fp["dupe"], fp["loc"], fp["bkg"]) == (4, 1, 1, 2)


def test_jitter_is_the_change_of_error_not_the_error():
    gts = [truth(car(x=float(k)), groups=["car:moving"]) for k in range(4)]
    steady = [at(k, Pred(car(x=k + 0.3), track_id="a"), gt=gts[k]) for k in range(4)]
    wobbly = [
        at(k, Pred(car(x=k + (0.3 if k % 2 else -0.3)), track_id="a"), gt=gts[k])
        for k in range(4)
    ]
    j0 = profile(steady)["gt"]["jitter"]["car:moving"]
    j1 = profile(wobbly)["gt"]["jitter"]["car:moving"]
    assert j0["centre_m"]["median"] == pytest.approx(0.0, abs=1e-9)
    assert j1["centre_m"]["median"] == pytest.approx(0.6)
    assert j0["median_gap_s"] == pytest.approx(1.0)


def test_jitter_skips_an_unmatched_instant():
    gts = [truth(car(x=float(k))) for k in range(3)]
    frames = [
        at(0, Pred(car(0.0), track_id="a"), gt=gts[0]),
        at(1, gt=gts[1]),
        at(2, Pred(car(2.0), track_id="a"), gt=gts[2]),
    ]
    assert "all" not in profile(frames)["gt"]["jitter"]


def test_overlaps_count_pairs_of_different_tracks_and_the_ground_truth_floor():
    frame = at(
        0,
        Pred(car(0.0), cls="car", track_id="a"),
        Pred(car(0.5), cls="car", track_id="b"),  # 89% of a: a duplicate
        Pred(car(10.0), cls="car", track_id="c"),
        Pred(car(14.6), cls="car", track_id="d"),  # 0.1 m clear of c
        gt=truth(car(0.0), car(10.0), car(14.6), car(30.0), car(30.4)),
    )
    o = profile([frame])["gt"]["overlaps"]
    assert o["pred"]["pairs"] == 1
    assert o["pred"]["by_class_pair"] == {"car/car": 1}
    assert o["gt"]["pairs"] == 1


def test_overlap_uses_the_smaller_box_and_its_group():
    rider = Box3D(cx=0.0, cy=0.0, cz=1.0, w=0.6, l=0.6, h=1.7, heading=0.0)
    bike = Box3D(cx=0.1, cy=0.0, cz=0.6, w=0.6, l=1.8, h=1.2, heading=0.0)
    frame = at(
        0,
        Pred(rider, cls="pedestrian", track_id="p"),
        Pred(bike, cls="bicycle", track_id="b"),
    )
    assert profile([frame])["gt_free"]["overlaps"]["by_class_pair"] == {
        "bicycle/pedestrian": 1
    }
    same = at(
        0, Pred(car(), cls="car", track_id="a"), Pred(car(0.2), cls="car", track_id="a")
    )
    assert profile([same])["gt_free"]["overlaps"]["pairs"] == 0
    unclassed = at(0, Pred(car()), Pred(car(0.2)))
    assert profile([unclassed])["gt_free"]["overlaps"]["pairs"] == 0


def test_id_switches_split_as_simpletrack_does():
    gt = lambda: truth(car(0.0), car(20.0), ids=["x", "y"])  # noqa: E731
    frames = [
        at(0, Pred(car(0.0), track_id="a"), Pred(car(20.0), track_id="c"), gt=gt()),
        # x moves to track b while a has a box elsewhere: wrong association;
        # y moves to track d and c has no box: early termination.
        at(
            1,
            Pred(car(0.0), track_id="b"),
            Pred(car(10.0), track_id="a"),
            Pred(car(20.0), track_id="d"),
            gt=gt(),
        ),
    ]
    idn = profile(frames)["gt"]["identity"]
    assert idn["IDSW"] == 2
    assert (idn["wrong_association"], idn["early_termination"]) == (1, 1)
    causes = {e["gt"]: e["cause"] for e in idn["events"]}
    assert causes == {"x": "wrong_association", "y": "early_termination"}


def test_no_identity_section_without_track_ids():
    p = profile([at(0, Pred(car()), gt=truth(car()))])
    assert p["gt"]["identity"] is None


def test_without_truth_front_flips_and_the_undirected_wrap():
    turning = [
        at(
            k,
            Pred(
                car(x=k, heading=math.pi * (k % 2)),
                cls="car",
                track_id="a",
                directed=True,
            ),
        )
        for k in range(3)
    ]
    j = profile(turning)["gt_free"]["jitter"]["car"]
    assert j["front_flips"] == 2
    # Undirected 89° then −89°: the same axis 2° apart, not a half turn.
    wrap = [
        at(
            0,
            Pred(
                car(heading=math.radians(89)), cls="car", track_id="a", directed=False
            ),
        ),
        at(
            1,
            Pred(
                car(heading=math.radians(-89)), cls="car", track_id="a", directed=False
            ),
        ),
    ]
    h = profile(wrap)["gt_free"]["jitter"]["car"]["heading_change_deg"]
    assert h["median"] == pytest.approx(2.0)


def test_without_truth_second_difference_and_reference_agreement():
    frames = [
        at(
            0.1 * k,
            Pred(
                car(x=1.5 * k),
                cls="car",
                track_id="a",
                directed=True,
                reference_heading=0.0 if k < 3 else math.pi,
            ),
        )
        for k in range(4)
    ]
    w = profile(frames)["gt_free"]
    assert w["jitter"]["all"]["centre_second_difference_m"]["median"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert w["front"]["reference_agreement"]["all"] == dict(n=4, agree=0.75)
    assert w["front"]["shares"]["front"] == 1.0
    assert w["frame_period_s"] == pytest.approx(0.1)
    assert profile(frames)["gt"] is None


def test_a_gap_in_a_track_is_no_step():
    frames = [
        at(0, Pred(car(0.0), track_id="a")),
        at(1),
        at(2, Pred(car(5.0), track_id="a")),
    ]
    assert profile(frames)["gt_free"]["jitter"] == {}


def test_frames_must_be_in_time_order():
    with pytest.raises(ValueError):
        profile([at(1), at(0)])


def test_truth_lengths_must_agree():
    with pytest.raises(ValueError):
        Truth((Scored(car(), cls="car"),), ("x", "y"), ("car:parked",))
