"""Tests for wato_common.tracking (box fit, IoU, Kalman, association)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wato_common.schemas import Box3D
from wato_common.tracking import (
    AssociationGates,
    BoxKalmanFilter,
    MultiObjectTracker,
    associate,
    bev_inside_fraction,
    box_corners_3d,
    cost_terms,
    fit_bev_box,
    giou_3d,
    iou_3d,
    is_moving,
    points_in_box,
    track_motion,
    whole_box_travel,
    wrap_heading_half_pi,
)


def _box(cx=0.0, cy=0.0, cz=0.0, l=4.0, w=2.0, h=1.5, heading=0.0) -> Box3D:  # noqa: E741
    return Box3D(cx=cx, cy=cy, cz=cz, w=w, l=l, h=h, heading=heading)


def _cuboid_points(box: Box3D, n: int = 400, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    local = rng.uniform(-0.5, 0.5, size=(n, 3)) * np.array([box.l, box.w, box.h])
    c, s = math.cos(box.heading), math.sin(box.heading)
    xy = local[:, :2] @ np.array([[c, s], [-s, c]])
    return np.column_stack([xy + [box.cx, box.cy], local[:, 2] + box.cz])


# --------------------------------------------------------------------------- #
# Boxes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("heading", [0.0, 0.3, -1.2, math.pi / 2])
def test_fit_bev_box_recovers_oriented_cuboid(heading):
    truth = _box(cx=10.0, cy=-3.0, cz=1.0, heading=wrap_heading_half_pi(heading))
    fit = fit_bev_box(_cuboid_points(truth, n=2000))
    assert fit.l >= fit.w
    assert fit.l == pytest.approx(truth.l, abs=0.1)
    assert fit.w == pytest.approx(truth.w, abs=0.1)
    assert fit.cx == pytest.approx(truth.cx, abs=0.1)
    assert fit.cy == pytest.approx(truth.cy, abs=0.1)
    dh = wrap_heading_half_pi(fit.heading - truth.heading)
    assert abs(dh) < 0.05


def test_fit_bev_box_degenerate_inputs_have_floored_extents():
    one = fit_bev_box(np.array([[1.0, 2.0, 3.0]]))
    assert one.l > 0 and one.w > 0 and one.h > 0
    line = fit_bev_box(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 2.0, 0.0]]))
    assert line.l == pytest.approx(math.sqrt(8), abs=1e-6)
    assert abs(wrap_heading_half_pi(line.heading - math.pi / 4)) < 1e-6


def _l_view(heading, stray=(), seed=0, n=300):
    """Two faces of a 4.5 x 1.8 m car seen from its (-x, -y) corner: its
    right side and its rear, 2 cm range noise, turned to `heading` about the
    origin; `stray` returns (car frame) off the faces, a mirror or a pole."""
    rng = np.random.default_rng(seed)
    side = np.column_stack([rng.uniform(-2.25, 2.25, n), np.full(n, -0.9)])
    rear = np.column_stack([np.full(n // 2, -2.25), rng.uniform(-0.9, 0.9, n // 2)])
    xy = np.vstack([side, rear]) + rng.normal(0, 0.02, (n + n // 2, 2))
    xy = np.vstack([xy, np.reshape(stray, (-1, 2))])
    c, s = math.cos(heading), math.sin(heading)
    xy = xy @ np.array([[c, s], [-s, c]])
    return np.column_stack([xy, np.full(len(xy), 0.8)])


@pytest.mark.parametrize("heading", [0.0, 0.3, -1.2, math.pi / 2])
def test_closeness_fit_recovers_oriented_cuboid(heading):
    truth = _box(cx=10.0, cy=-3.0, cz=1.0, heading=wrap_heading_half_pi(heading))
    fit = fit_bev_box(_cuboid_points(truth, n=2000), "closeness")
    assert fit.l == pytest.approx(truth.l, abs=0.1)
    assert fit.w == pytest.approx(truth.w, abs=0.1)
    assert abs(wrap_heading_half_pi(fit.heading - truth.heading)) < math.radians(1)


def test_closeness_fit_holds_an_l_view_a_stray_return_turns_minimum_area():
    # One return 0.45 m off the far end turns the minimum-area rectangle onto
    # the L's diagonal; the L-shape fit keeps the faces.
    pts = _l_view(0.0, stray=[(2.45, -0.5)])
    assert abs(math.degrees(fit_bev_box(pts).heading)) > 10
    assert abs(math.degrees(fit_bev_box(pts, "closeness").heading)) < 1


@pytest.mark.parametrize("heading", [0.2, 1.0, -0.7])
def test_closeness_fit_takes_the_faces_not_the_diagonal(heading):
    # A clean L: the minimum-area rectangle on the diagonal ties the one on
    # the faces, so noise picks the heading; closeness has no such tie.
    for seed in range(5):
        fit = fit_bev_box(_l_view(heading, seed=seed), "closeness")
        assert abs(wrap_heading_half_pi(fit.heading - heading)) < math.radians(1.5)
        assert fit.l == pytest.approx(4.5, abs=0.1)


def test_closeness_fit_encloses_its_points_and_rejects_unknown_criteria():
    pts = _l_view(0.4, stray=[(1.0, 0.5)])
    fit = fit_bev_box(pts, "closeness")
    assert points_in_box(pts, fit, 1e-9).all()
    assert fit_bev_box(np.array([[1.0, 2.0, 3.0]]), "closeness").l > 0
    with pytest.raises(ValueError):
        fit_bev_box(pts, "variance")


def test_box_corners_3d_span_the_box():
    box = _box(cx=10.0, cy=-3.0, cz=1.0, heading=0.4)
    corners = box_corners_3d(box)
    assert corners.shape == (8, 3)
    np.testing.assert_allclose(corners[:4, 2], 0.25)
    np.testing.assert_allclose(corners[4:, 2], 1.75)
    np.testing.assert_allclose(corners[:4, :2], corners[4:, :2])
    np.testing.assert_allclose(corners.mean(axis=0), [10.0, -3.0, 1.0])
    assert points_in_box(corners, box, margin_m=1e-9).all()


def test_iou_identical_disjoint_and_half_overlap():
    a = _box()
    assert iou_3d(a, a) == pytest.approx(1.0)
    assert iou_3d(a, _box(cx=100.0)) == 0.0
    # Shift by half the length along heading → intersection = half volume.
    half = iou_3d(a, _box(cx=2.0))
    assert half == pytest.approx(0.5 / 1.5, rel=1e-6)


def test_iou_rotated_boxes_symmetric():
    a = _box(heading=0.2)
    b = _box(cx=0.5, cy=0.3, heading=-0.4)
    assert iou_3d(a, b) == pytest.approx(iou_3d(b, a), rel=1e-9)
    assert 0.0 < iou_3d(a, b) < 1.0


def test_bev_inside_fraction_is_the_share_of_the_first_box():
    big = _box()  # 4 x 2
    small = _box(cx=2.0, l=2.0, w=1.0)  # 2 x 1, half of it past big's end
    assert bev_inside_fraction(small, big) == pytest.approx(0.5)
    assert bev_inside_fraction(big, small) == pytest.approx(1.0 / 8.0)
    assert bev_inside_fraction(small, _box(cx=50.0)) == 0.0
    assert bev_inside_fraction(big, big) == pytest.approx(1.0)


def test_points_in_box_respects_heading():
    b = _box(heading=math.pi / 2)  # long axis along y
    pts = np.array([[0.0, 1.9, 0.0], [1.9, 0.0, 0.0]])
    assert points_in_box(pts, b).tolist() == [True, False]


# --------------------------------------------------------------------------- #
# Kalman
# --------------------------------------------------------------------------- #


def test_kalman_learns_constant_velocity():
    kf = BoxKalmanFilter(_box())
    for k in range(1, 20):
        kf.predict(0.1)
        kf.update(_box(cx=1.0 * k))  # 10 m/s along x
    assert kf.velocity[0] == pytest.approx(10.0, abs=0.5)
    pred = kf.predict(0.1)
    assert pred.cx == pytest.approx(20.0, abs=0.3)


def test_kalman_heading_update_wraps_undirected():
    kf = BoxKalmanFilter(_box(heading=math.pi / 2 - 0.01))
    kf.predict(0.1)
    # Same physical orientation measured on the other side of the wrap.
    out = kf.update(_box(heading=-math.pi / 2 + 0.01))
    assert abs(wrap_heading_half_pi(out.heading - math.pi / 2)) < 0.05


# --------------------------------------------------------------------------- #
# Association
# --------------------------------------------------------------------------- #


def test_cost_terms_match_chen_definitions():
    a = _box()
    b = _box(cx=2.0, l=4.0, w=2.0, h=0.75)
    c_d, c_o, c_v = cost_terms(a, b)
    assert c_d == pytest.approx(math.hypot(2.0, 0.0))
    assert c_v == pytest.approx(0.5)
    assert 0.0 < c_o < 1.0


def test_associate_gates_reject_distant_pair():
    dets = [_box(cx=0.0), _box(cx=50.0)]
    preds = [_box(cx=0.3)]
    matches, ud, up = associate(dets, preds)
    assert matches == [(0, 0)]
    assert ud == [1] and up == []


def test_associate_infeasible_pair_never_displaces_feasible():
    # det0: c_d = 2.1 m > T_d (infeasible) but lowest raw cost (~2.79).
    # det1: every term inside its gate, raw cost ~3.42. Solving on raw cost
    # and gating afterwards would pick det0, reject it, and match nothing.
    preds = [_box()]
    dets = [_box(cx=2.1), _box(cx=1.9, h=0.5)]
    c0 = sum(cost_terms(dets[0], preds[0]))
    c1 = sum(cost_terms(dets[1], preds[0]))
    assert c0 < c1
    matches, ud, _ = associate(dets, preds, AssociationGates())
    assert matches == [(1, 0)]
    assert ud == [0]


def test_tracker_follows_mover_and_reidentifies_after_gap():
    trk = MultiObjectTracker(n_old=3)
    ids = []
    for k in range(12):
        if k in (5, 6):  # two missed frames
            trk.step(0.1 * k, [])
            continue
        ids.append(trk.step(0.1 * k, [_box(cx=0.8 * k)])[0])
    assert len(set(ids)) == 1
    (track,) = trk.all_tracks()
    assert len(track.history) == 10


def test_tracker_retires_after_n_old_and_births_new_id():
    trk = MultiObjectTracker(n_old=1)
    first = trk.step(0.0, [_box()])[0]
    trk.step(0.1, [])
    trk.step(0.2, [])  # misses=2 > n_old → retired
    second = trk.step(0.3, [_box()])[0]
    assert first != second
    assert len(trk.all_tracks()) == 2


# --------------------------------------------------------------------------- #
# GIoU
# --------------------------------------------------------------------------- #


def test_giou_equals_iou_for_a_box_inside_another_and_falls_with_distance():
    car = _box(l=4.5, w=1.8)
    sliver = _box(cx=1.0, l=1.0, w=0.2)
    assert giou_3d(car, car) == pytest.approx(1.0)
    # The hull is the car's box, so GIoU = IoU = 0.2 / 8.1.
    assert giou_3d(car, sliver) == pytest.approx(iou_3d(car, sliver))
    assert giou_3d(car, sliver) == pytest.approx(0.2 / 8.1, abs=1e-6)
    far = [giou_3d(car, _box(cx=x)) for x in (5.0, 8.0, 20.0)]
    assert far[0] < 0 and far[0] > far[1] > far[2] > -1.0


def test_a_box_drifting_within_its_object_is_not_motion():
    """Chen's test: a parked 4.5 m car seen rear-first, then side-on, has its
    fitted box's centre slide 2 m along it; it moved only if further than
    its own size."""
    slide = np.column_stack([np.linspace(0.0, 2.0, 50), np.zeros(50)])
    net, score = track_motion(slide, max_side_m=4.5)
    assert net == pytest.approx(2.0, abs=0.1) and not is_moving(score)
    drive = np.column_stack([np.linspace(0.0, 6.0, 50), np.zeros(50)])
    assert is_moving(track_motion(drive, max_side_m=4.5)[1])
    assert track_motion(slide[:1], 4.5) == (0.0, 0.0)


def _boxes(front, rear):
    """Boxes along x from their two ends."""
    front, rear = np.asarray(front, float), np.asarray(rear, float)
    xy = np.stack([(front + rear) / 2, np.zeros(len(front))], axis=1)
    return xy, np.zeros(len(front)), front - rear


def test_whole_boxes_travel_when_both_ends_go_and_keep_going():
    n = 14
    s = np.linspace(0, 3, n)
    xy, yaw, length = _boxes(s + 4.8, s)
    assert whole_box_travel(xy, yaw, length) == pytest.approx(3.0, abs=0.7)
    # Backwards, and with the detector's direction flipped in some frames.
    assert whole_box_travel(xy[::-1], yaw, length) > 2
    assert whole_box_travel(xy, yaw + np.pi * (np.arange(n) % 3 == 0), length) > 2


def test_a_box_that_grows_at_one_end_or_jumps_did_not_travel():
    n = 14
    late = np.arange(n) >= n // 2
    # The rear comes into view: the centre moves 1.5 m, the front none.
    assert whole_box_travel(*_boxes(np.full(n, 4.8), -3.0 * late)) < 0.1
    # The next parked car's box, 5 m on, from one frame to the next.
    assert whole_box_travel(*_boxes(4.8 + 5 * late, 5.0 * late)) < 0.1
    assert whole_box_travel(*_boxes([4.8, 9.8], [0, 5])) == 0.0
