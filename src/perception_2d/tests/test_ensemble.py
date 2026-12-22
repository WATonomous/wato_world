"""Tests for the ensemble detector backend — WBF grouping and fusion, the
affirmative / consensus / unanimous vote, and backend selection — with fake
member detectors (no weights)."""

from __future__ import annotations

import numpy as np
import pytest

from wato_perception_2d.models.detector import Detection
from wato_perception_2d.models.ensemble import EnsembleDetector, fuse_detections


def _d(box, cls="car", score=0.5, phrase=""):
    return Detection(
        box_xyxy=tuple(float(v) for v in box), cls=cls, score=score, phrase=phrase
    )


CAR_A = _d((0, 0, 100, 100), score=0.8, phrase="car")
CAR_B = _d((10, 0, 110, 100), score=0.4, phrase="car")  # IoU with A 0.82
BIN = _d((300, 300, 340, 360), score=0.3, phrase="car")  # only one member


def test_unanimous_keeps_only_boxes_every_member_found():
    out = fuse_detections([[CAR_A, BIN], [CAR_B]], vote="unanimous")
    assert len(out) == 1
    # WBF: score-weighted mean corners, mean score (2 of 2 models).
    np.testing.assert_allclose(
        out[0].box_xyxy,
        ((0 * 0.8 + 10 * 0.4) / 1.2, 0, (100 * 0.8 + 110 * 0.4) / 1.2, 100),
    )
    assert out[0].score == pytest.approx(0.6)
    assert out[0].cls == "car" and out[0].phrase == "car"


def test_affirmative_keeps_single_member_boxes_at_wbf_scaled_score():
    out = fuse_detections([[CAR_A, BIN], [CAR_B]], vote="affirmative")
    assert [d.score for d in out] == pytest.approx([0.6, 0.15])  # BIN: 0.3 x 1/2


def test_consensus_of_two_is_any_one_and_of_three_is_two():
    assert len(fuse_detections([[CAR_A, BIN], [CAR_B]], vote="consensus")) == 2
    three = fuse_detections([[CAR_A, BIN], [CAR_B], []], vote="consensus")
    assert len(three) == 1 and three[0].score == pytest.approx(0.6 * 2 / 3)


def test_classes_never_match_each_other():
    truck = _d(CAR_B.box_xyxy, cls="truck", score=0.4)
    assert fuse_detections([[CAR_A], [truck]], vote="unanimous") == []


def test_iou_must_exceed_the_threshold():
    far = _d((50, 0, 150, 100), score=0.4)  # IoU with A = 1/3
    assert fuse_detections([[CAR_A], [far]], iou_threshold=0.5) == []
    assert len(fuse_detections([[CAR_A], [far]], iou_threshold=0.3)) == 1


def test_two_boxes_from_one_member_are_not_agreement():
    twin = _d((5, 0, 105, 100), score=0.7)
    assert fuse_detections([[CAR_A, twin], []], vote="unanimous") == []


def test_box_joins_the_best_overlapping_cluster():
    left = _d((0, 0, 100, 100), score=0.9)
    right = _d((60, 0, 160, 100), score=0.85)  # IoU with left 0.25: its own cluster
    between = _d((40, 0, 140, 100), score=0.5)  # IoU 0.43 left, 0.67 right
    out = fuse_detections([[left, right], [between]], iou_threshold=0.3)
    assert len(out) == 1 and out[0].box_xyxy[0] == pytest.approx(
        (60 * 0.85 + 40 * 0.5) / 1.35
    )


def test_no_members_no_boxes():
    assert fuse_detections([[], []]) == []


class _Fake:
    def __init__(self, dets):
        self.dets, self.loaded, self.calls = dets, False, 0

    def load(self):
        self.loaded = True

    def detect(self, image_rgb, concepts):
        self.calls += 1
        return list(self.dets)


def test_detector_runs_every_member_and_loads_them():
    a, b = _Fake([CAR_A, BIN]), _Fake([CAR_B])
    det = EnsembleDetector({"yolo": a, "sam3": b})
    det.load()
    out = det.detect(np.zeros((4, 4, 3), np.uint8), [("car", "car")])
    assert a.loaded and b.loaded and a.calls == b.calls == 1
    assert len(out) == 1


def test_one_member_is_not_an_ensemble():
    with pytest.raises(ValueError, match="two"):
        EnsembleDetector({"yolo": _Fake([])})


def test_build_detector_makes_the_configured_members():
    from wato_perception_2d.config import ComponentConfig
    from wato_perception_2d.models.sam3_detector import Sam3Detector
    from wato_perception_2d.models.yolo_detector import YoloDetector
    from wato_perception_2d.pipeline import build_detector

    cfg = ComponentConfig.model_validate({"detection": {"backend": "ensemble"}})
    det = build_detector(cfg, [("car", "car"), ("pedestrian", "pedestrian")])
    assert isinstance(det, EnsembleDetector)
    assert list(det.members) == ["yolo", "sam3"]
    assert isinstance(det.members["yolo"], YoloDetector)
    assert isinstance(det.members["sam3"], Sam3Detector)


def test_config_rejects_one_member_and_a_repeated_member():
    from pydantic import ValidationError

    from wato_perception_2d.config import ComponentConfig
    from wato_perception_2d.pipeline import build_detector

    with pytest.raises(ValidationError):
        ComponentConfig.model_validate(
            {"detection": {"backend": "ensemble", "ensemble": {"members": ["yolo"]}}}
        )
    cfg = ComponentConfig.model_validate(
        {
            "detection": {
                "backend": "ensemble",
                "ensemble": {"members": ["yolo", "yolo"]},
            }
        }
    )
    with pytest.raises(ValueError, match="twice"):
        build_detector(cfg, [("car", "car")])
