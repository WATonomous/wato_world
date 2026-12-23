"""fusion_detector rows (detector.py) and how fusion takes them in."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from wato_common.artifacts.detections_3d import Detection3D
from wato_common.artifacts.lidar_sweeps import Frame
from wato_common.schemas import Box3D
from wato_proposal_generation import detector, fusion
from wato_proposal_generation.boxes import SourceBox, proposal
from wato_proposal_generation.config import FusionConfig, FusionDetectorConfig
from wato_proposal_generation.frame_points import FramePoints

FRAME = Frame(
    frame_id=2, reference_sweep_id=4, sweep_ids=(4,), reference_timestamp_ns=40
)


def _points(xyz) -> FramePoints:
    n = len(xyz)
    return FramePoints(
        sweep_id=np.full(n, 4, np.int64),
        point_index=np.arange(n, dtype=np.int64),
        xyz=np.asarray(xyz, float),
        instance_id=np.array([""] * n),
        cls=np.array([""] * n),
        confidence=np.zeros(n, np.float32),
        cluster_id=np.full(n, -1, np.int64),
    )


def _det(k=0, **overrides) -> Detection3D:
    fields = dict(
        detection_id=f"det-000004-{k}",
        sweep_id=4,
        frame_id=2,
        reference_timestamp_ns=40,
        cx=10.0,
        cy=0.0,
        cz=1.0,
        w=2.0,
        l=4.0,
        h=1.6,
        heading=math.pi,
        vx=0.0,
        vy=0.0,
        class_id=0,
        cls="car",
        score=0.6,
        model_x=0.0,
        model_y=10.0,
        model_z=-0.8,
        model_w=2.0,
        model_l=4.0,
        model_h=1.6,
        model_rot=0.0,
        model_vx=0.0,
        model_vy=0.0,
    )
    fields.update(overrides)
    return Detection3D(**fields)


def test_kept_applies_score_class_and_the_cars_ego_zone():
    cfg = FusionDetectorConfig(enabled=True)
    assert detector.kept(_det(), cfg)
    assert not detector.kept(_det(score=0.05), cfg)
    assert not detector.kept(_det(class_id=4, cls="trailer"), cfg)
    assert not detector.kept(_det(model_x=1.0, model_y=1.0), cfg)


def test_rows_keep_the_models_box_in_the_proposal_convention():
    fp = _points([[10.0, 0.5, 1.0], [11.5, -0.5, 0.5], [20.0, 0.0, 1.0]])
    (box,) = detector.proposals(
        FRAME,
        [_det(w=4.0, l=2.0, heading=math.pi / 2), _det(1, score=0.01)],
        fp,
        FusionDetectorConfig(enabled=True),
    )
    p = box.proposal
    assert p.provenance == "fusion_detector" and p.proposal_id == "det-000004-0"
    assert (p.cx, p.cy, p.cz, p.h) == (10.0, 0.0, 1.0, 1.6)
    # l the longer side; heading undirected, along it: wider than long -> turned.
    assert (p.l, p.w) == (4.0, 2.0)
    assert p.heading == pytest.approx(0.0, abs=1e-12)
    assert box.members.tolist() == [True, True, False]
    assert p.lidar_point_count == 2 and p.cls == "car" and p.score == 0.6


def test_a_detections_direction_and_velocity_stay_with_it_through_fusion():
    fp = _points([[10.0, 0.5, 1.0], [11.5, -0.5, 0.5], [9.0, 0.0, 1.0]])
    d = _det(heading=3.0, vx=-6.0, vy=0.5)
    (box,) = detector.proposals(FRAME, [d], fp, FusionDetectorConfig(enabled=True))
    carried = box.proposal.detector
    assert (carried.source, carried.id) == ("fusion_detector", d.detection_id)
    for k in ("cx", "cy", "cz", "w", "l", "h", "heading", "vx", "vy", "cls", "score"):
        assert getattr(carried, k) == getattr(d, k)

    lift = _box("f0", [1, 1, 1], "lifted", "car")
    cfg = FusionConfig(min_shared_points=2)
    (without,) = fusion.fuse(FRAME, [], [lift], fp, None, cfg)
    (joined,) = fusion.fuse(FRAME, [], [lift], fp, None, cfg, detector=[box])
    # Beside the object's own box, which it doesn't move.
    assert joined == replace(
        without, member_proposal_ids=("f0", d.detection_id), detector=carried
    )
    # And on an object only the detector saw.
    alone = fusion.fuse(
        FRAME, [], [], fp, None, cfg, detector=[box], unmatched_detector_min_points=1
    )
    assert [p.detector for p in alone] == [carried]


def test_class_map_renames_and_restricts():
    cfg = FusionDetectorConfig(
        enabled=True, class_map={"truck": "truck", "bus": "truck"}
    )
    fp = _points([[10.0, 0.0, 1.0]])
    rows = detector.proposals(FRAME, [_det(class_id=3, cls="bus"), _det(1)], fp, cfg)
    assert [r.proposal.cls for r in rows] == ["truck"]


def _box(pid, members, provenance, cls=None, box=None, score=0.5):
    p = proposal(
        pid,
        FRAME,
        box or Box3D(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0),
        cls=cls,
        score=score,
        provenance=provenance,
        lidar_point_count=int(np.sum(members)),
    )
    return SourceBox(p, np.asarray(members, bool))


XYZ = np.column_stack([np.arange(10.0), np.zeros(10), np.ones(10)])


def test_without_detector_boxes_fusion_is_unchanged():
    fp = _points(XYZ)
    m0 = _box("m0", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0], "lidar_mos")
    f0 = _box("f0", [0, 1, 1, 1, 1, 0, 0, 0, 0, 0], "lifted", "car")
    cfg = FusionConfig(min_shared_points=2)
    assert fusion.fuse(FRAME, [m0], [f0], fp, None, cfg) == fusion.fuse(
        FRAME, [m0], [f0], fp, None, cfg, detector=[]
    )


def test_a_detector_box_joins_as_provenance_and_adds_only_new_objects():
    fp = _points(XYZ)
    m0 = _box("m0", [1, 1, 1, 1, 0, 0, 0, 0, 0, 0], "lidar_mos")
    f0 = _box("f0", [0, 1, 1, 1, 1, 0, 0, 0, 0, 0], "lifted", "car", score=0.9)
    model_box = Box3D(2.5, 0.0, 0.9, 1.9, 4.6, 1.7, 0.1)
    d0 = _box(
        "det-000004-0",
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        "fusion_detector",
        "truck",
        model_box,
        score=0.6,
    )
    d1 = _box(
        "det-000004-1", [0] * 5 + [1] * 5, "fusion_detector", "pedestrian", score=0.6
    )
    rows = fusion.fuse(
        FRAME,
        [m0],
        [f0],
        fp,
        None,
        FusionConfig(min_shared_points=2),
        detector=[d0, d1],
    )
    assert [p.member_proposal_ids for p in rows] == [
        ("m0", "f0", "det-000004-0"),
        ("det-000004-1",),
    ]
    obj = rows[0]
    (baseline,) = fusion.fuse(
        FRAME, [m0], [f0], fp, None, FusionConfig(min_shared_points=2)
    )
    assert obj == replace(baseline, member_proposal_ids=("m0", "f0", "det-000004-0"))
    assert obj.cls == "car" and obj.score == pytest.approx((0.5 + 0.9) / 2)
    assert obj.lidar_point_count == 5
    assert rows[1].cls == "pedestrian" and rows[1].provenance == "fused"


def test_unmatched_detector_boxes_can_be_left_out():
    fp = _points(XYZ)
    f0 = _box("f0", [0, 1, 1, 1, 1, 0, 0, 0, 0, 0], "lifted", None)
    d0 = _box("det-000004-0", [0, 1, 1, 1, 0, 0, 0, 0, 0, 0], "fusion_detector", "car")
    d1 = _box("det-000004-1", [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], "fusion_detector", "car")
    rows = fusion.fuse(
        FRAME,
        [],
        [f0],
        fp,
        None,
        FusionConfig(min_shared_points=2),
        detector=[d0, d1],
        add_unmatched_detector=False,
    )
    assert [p.member_proposal_ids for p in rows] == [("f0", "det-000004-0")]
    # A detector cannot supply a class the independent source did not support.
    assert rows[0].cls is None


@pytest.mark.parametrize("sources", ["mos", "lifted", "both"])
def test_detector_cannot_override_an_existing_objects_evidence(sources):
    fp = _points(XYZ)
    m = _box("m", [1] * 6 + [0] * 4, "lidar_mos", score=0.3)
    f = _box("f", [1] * 5 + [0] * 5, "lifted", "car", score=0.2)
    d = _box(
        "det",
        [1] * 8 + [0] * 2,
        "fusion_detector",
        "truck",
        Box3D(20.0, 2.0, 3.0, 4.0, 8.0, 5.0, 0.8),
        score=0.99,
    )
    mos = [m] if sources in ("mos", "both") else []
    lifted = [f] if sources in ("lifted", "both") else []
    cfg = FusionConfig(min_shared_points=2)
    (baseline,) = fusion.fuse(FRAME, mos, lifted, fp, None, cfg)
    (actual,) = fusion.fuse(FRAME, mos, lifted, fp, None, cfg, detector=[d])
    assert actual == replace(
        baseline, member_proposal_ids=baseline.member_proposal_ids + ("det",)
    )


@pytest.mark.parametrize(
    "score,n_points,kept", [(0.59, 5, False), (0.6, 4, False), (0.6, 5, True)]
)
def test_only_confident_point_supported_unmatched_detections_add_objects(
    score, n_points, kept
):
    d = _box(
        "det",
        [1] * n_points + [0] * (10 - n_points),
        "fusion_detector",
        "car",
        score=score,
    )
    rows = fusion.fuse(FRAME, [], [], _points(XYZ), None, FusionConfig(), detector=[d])
    assert bool(rows) is kept
