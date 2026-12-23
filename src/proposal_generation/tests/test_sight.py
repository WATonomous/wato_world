"""Where the mask shows the object, against where its returns are (sight.py).

A camera at the origin, 1.8 m up, looks along +x at a parked car 20 m away
behind a hedge 12 m away: the hedge hides the car up to its windows, and every
return on the mask's rays is the hedge's.
"""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.artifacts.proposals import Proposal
from wato_common.geometry import CameraModel
from wato_common.schemas import Box3D
from wato_proposal_generation.boxes import SourceBox, box_of
from wato_proposal_generation.config import FusionConfig
from wato_proposal_generation.fusion import _alone
from wato_proposal_generation.sight import (
    ELSEWHERE,
    HERE,
    Sight,
    apply,
    judge,
    rectangle,
)

SIZE = (640, 480)
CAMERA = CameraModel(np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]))
CAM_T_WORLD = np.array(
    [[0, -1, 0, 0], [0, 0, -1, 1.8], [1, 0, 0, 0], [0, 0, 0, 1]], float
)
CAR = Box3D(cx=20.0, cy=0.0, cz=0.8, w=1.9, l=4.6, h=1.6, heading=np.pi / 2)
HEDGE = Box3D(cx=12.0, cy=0.0, cz=0.35, w=0.5, l=2.6, h=0.7, heading=np.pi / 2)
ON_HEDGE = np.arange(30) < 20  # which of the frame's returns
ON_CAR = ~ON_HEDGE


def _row(box, members, provenance="lifted", score=0.9, name="lifted-a-000000"):
    return SourceBox(
        Proposal(
            proposal_id=name,
            sweep_id=0,
            frame_id=0,
            sweep_ids=(0,),
            reference_timestamp_ns=0,
            cx=box.cx,
            cy=box.cy,
            cz=box.cz,
            w=box.w,
            l=box.l,
            h=box.h,
            heading=box.heading,
            cls="car",
            score=score,
            provenance=provenance,
            lidar_point_count=int(members.sum()),
            lidar_verified=True if provenance == "lifted" else None,
        ),
        members,
    )


def _mask(box, above=None):
    """The pixels of a box, without the rows ``above`` hides from below."""
    m = np.zeros(SIZE[::-1], bool)
    u0, v0, u1, v1 = rectangle(box, CAMERA, CAM_T_WORLD, SIZE).round().astype(int)
    m[v0:v1, u0:u1] = True
    if above is not None:
        m[int(rectangle(above, CAMERA, CAM_T_WORLD, SIZE)[1]) :] = False
    return m


def _judge(mask, lifted, *detected):
    return judge(mask, lifted, detected, CAMERA, CAM_T_WORLD, FusionConfig(), 0.5)


def _detector(box, members, score=0.1):
    return _row(box, members, "fusion_detector", score, "det-0")


def test_a_box_on_the_car_is_the_masks():
    s = _judge(_mask(CAR), _row(CAR, ON_CAR))
    assert s.iou == pytest.approx(1.0, abs=0.05) and s.detector is None
    assert s.on_object(0.5)


def test_a_box_on_the_hedge_leaves_the_car_out():
    s = _judge(_mask(CAR, above=HEDGE), _row(HEDGE, ON_HEDGE))
    assert s.iou < 0.1
    assert not s.on_object(0.5)


def test_a_box_much_bigger_than_the_mask_is_not_the_masks():
    # A sign mistaken for a car: the car-sized box on it covers the mask.
    sign = Box3D(cx=20.0, cy=0.0, cz=1.0, w=0.1, l=1.2, h=0.8, heading=np.pi / 2)
    s = _judge(_mask(sign), _row(CAR, ON_CAR))
    assert s.iou < 0.5 and not s.on_object(0.5)


def test_the_detectors_box_decides_whatever_it_scored():
    mask = _mask(CAR)
    sliver = Box3D(cx=18.0, cy=1.0, cz=0.4, w=0.4, l=1.0, h=0.8, heading=0.0)
    here = _judge(mask, _row(sliver, ON_CAR), _detector(CAR, ON_CAR))
    assert here.iou < 0.5 and here.detector == HERE and here.on_object(0.5)

    # A hedge that fills the mask, but the detector's car is behind it.
    tall = Box3D(cx=12.0, cy=0.0, cz=1.2, w=0.5, l=2.8, h=0.9, heading=np.pi / 2)
    there = _judge(mask, _row(tall, ON_HEDGE), _detector(CAR, ON_CAR))
    assert there.iou > 0.5 and there.detector == ELSEWHERE
    assert not there.on_object(0.5)


def test_a_detector_box_on_another_mask_says_nothing():
    beside = Box3D(cx=20.0, cy=6.0, cz=0.8, w=1.9, l=4.6, h=1.6, heading=np.pi / 2)
    assert _judge(_mask(CAR), _row(CAR, ON_CAR), _detector(beside, ON_HEDGE)) == (
        _judge(_mask(CAR), _row(CAR, ON_CAR))
    )


def test_a_box_behind_the_camera_has_no_rectangle():
    behind = Box3D(cx=-5.0, cy=0.0, cz=0.8, w=1.9, l=4.6, h=1.6, heading=0.0)
    assert rectangle(behind, CAMERA, CAM_T_WORLD, SIZE) is None
    assert _judge(_mask(CAR), _row(behind, ON_CAR)).iou == 0.0


def test_only_the_verdict_changes():
    rows = [_row(CAR, ON_CAR, name=n) for n in ("a", "b", "c")]
    out = apply(rows, {"a": Sight(0.9, None), "b": Sight(0.2, None)}, 0.5)
    assert [r.proposal.mask_agrees for r in out] == [True, False, None]
    assert all(r.proposal.lidar_verified for r in out)
    assert [box_of(r.proposal) for r in out] == [CAR] * 3
    # Evidence stays on the source row.
    assert _alone(out[0].proposal, "fused-0").mask_agrees is None
