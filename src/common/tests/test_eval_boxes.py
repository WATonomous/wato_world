"""wato_common.eval.boxes: matching predictions to ground truth at one instant."""

from __future__ import annotations

import pytest

from wato_common.eval.boxes import Scored, Tally, band_of, match_frame, tally_frame
from wato_common.schemas import Box3D


def _box(cx, cy, l=4.0, w=1.8, h=1.5) -> Box3D:  # noqa: E741 — box length
    return Box3D(cx=cx, cy=cy, cz=0.75, w=w, l=l, h=h, heading=0.0)


def test_higher_score_claims_the_ground_truth_first():
    gts = [Scored(_box(0, 0), cls="car")]
    preds = [Scored(_box(0.3, 0), score=0.2), Scored(_box(0.9, 0), score=0.9)]
    m = match_frame(preds, gts, max_dist_m=1.0)
    assert m.pairs == ((1, 0),)
    assert m.false_positives == (0,)
    assert m.misses == ()


def test_out_of_taxonomy_ground_truth_is_ignored_not_scored():
    gts = [Scored(_box(0, 0), cls=None), Scored(_box(10, 0), cls="car")]
    preds = [Scored(_box(0.2, 0))]
    m = match_frame(preds, gts, max_dist_m=1.0)
    assert m.pairs == ()
    assert m.ignored_preds == (0,)
    assert m.false_positives == ()
    assert m.misses == (1,)


def test_tally_counts_bands_and_errors():
    tallies: dict[str, Tally] = {}
    gts = [
        Scored(_box(0, 0), cls="car", range_m=10.0),
        Scored(_box(40, 0), cls="pedestrian", range_m=40.0),
    ]
    preds = [
        Scored(_box(0.5, 0, l=2.0), cls="car", range_m=10.0),
        Scored(_box(80, 0), range_m=80.0),
    ]
    tally_frame(tallies, preds, gts, max_dist_m=1.0)
    s = tallies["all"].summary()
    assert (s["n_gt"], s["n_pred"], s["hits"], s["false_positives"]) == (2, 2, 1, 1)
    assert s["recall"] == 0.5 and s["precision"] == 0.5
    assert s["median_dl_m"] == -2.0 and s["class_accuracy"] == 1.0
    assert tallies["0-15"].summary()["recall"] == 1.0
    assert tallies["30-50"].summary()["recall"] == 0.0
    assert tallies["50+"].summary()["false_positives"] == 1


def test_band_names():
    assert band_of(0.0) == "0-15" and band_of(29.9) == "15-30" and band_of(99) == "50+"


def test_heading_error_is_axial_and_in_degrees():
    import math

    from wato_common.eval.boxes import heading_error_deg

    assert heading_error_deg(0.0, math.pi) == 0.0  # front/back isn't scored
    assert heading_error_deg(0.1, -0.1) == pytest.approx(math.degrees(0.2))
    assert heading_error_deg(math.pi / 2 + 0.05, 0.0) == pytest.approx(
        90 - math.degrees(0.05)
    )
    assert heading_error_deg(3.1, -3.1) == pytest.approx(
        math.degrees(2 * math.pi - 6.2)
    )


def test_tally_reports_yaw_error_and_gt_groups():
    tallies: dict[str, Tally] = {}
    groups: dict[str, Tally] = {}
    gts = [Scored(_box(0, 0), cls="car"), Scored(_box(10, 0), cls="car")]
    turned = Box3D(cx=10.1, cy=0, cz=0.75, w=1.8, l=4.0, h=1.5, heading=0.2)
    preds = [Scored(_box(0.1, 0)), Scored(turned)]
    tally_frame(
        tallies,
        preds,
        gts,
        max_dist_m=1.0,
        gt_groups=["car:parked", "car:moving"],
        by_group=groups,
    )
    import math

    assert tallies["all"].yaw_err_deg == pytest.approx([0.0, math.degrees(0.2)])
    assert groups["car:moving"].summary()["median_yaw_err_deg"] == pytest.approx(
        math.degrees(0.2)
    )
    assert groups["car:parked"].summary()["hits"] == 1
    with pytest.raises(ValueError, match="go together"):
        tally_frame({}, preds, gts, 1.0, gt_groups=["a", "b"])


def test_a_false_positive_counts_in_its_own_group_a_hit_in_the_ground_truths():
    groups: dict[str, Tally] = {}
    gts = [Scored(_box(53, 0), cls="car"), Scored(_box(80, 0), cls="car")]
    preds = [Scored(_box(54.5, 0)), Scored(_box(0, 0)), Scored(_box(60, 9))]
    tally_frame(
        {},
        preds,
        gts,
        max_dist_m=2.0,
        gt_groups=["within", "beyond"],
        by_group=groups,
        pred_groups=["beyond", "within", "beyond"],
    )
    within, beyond = groups["within"], groups["beyond"]
    assert (within.n_gt, within.hits, within.false_positives) == (1, 1, 1)
    assert (beyond.n_gt, beyond.hits, beyond.false_positives) == (1, 0, 1)
    assert (within.n_pred, beyond.n_pred) == (1, 2)
    with pytest.raises(ValueError, match="pred_groups"):
        tally_frame({}, preds, gts, 2.0, pred_groups=["within"] * 3)


def test_prediction_inside_an_ignore_region_is_ignored_not_scored():
    region = Box3D(cx=20, cy=0, cz=1, w=10, l=10, h=3, heading=0.5)
    gts = [Scored(region, region=True), Scored(_box(0, 0), cls="car")]
    preds = [Scored(_box(23, 2), score=0.9), Scored(_box(0.2, 0), score=0.5)]
    m = match_frame(preds, gts, max_dist_m=1.0)
    assert m.ignored_preds == (0,)
    assert m.pairs == ((1, 1),)
    assert m.false_positives == ()
    assert m.misses == ()


def test_a_region_is_never_matched_by_distance():
    region = Box3D(cx=0, cy=0, cz=1, w=1, l=1, h=3, heading=0.0)
    m = match_frame([Scored(_box(0.9, 0))], [Scored(region, region=True)], 1.0)
    assert m.false_positives == (0,) and m.ignored_preds == ()


def test_a_region_has_no_class():
    with pytest.raises(ValueError, match="no class"):
        Scored(_box(0, 0), cls="car", region=True)
