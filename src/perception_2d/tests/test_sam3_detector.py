"""Tests for the SAM 3 detector backend — one noun-phrase prompt per taxonomy
class on one image encoding, class mapping, the score threshold and
fail-loud loading — exercised with a fake SAM 3 processor (no weights, no
sam3 install needed).
"""

from __future__ import annotations

import numpy as np
import pytest

from wato_perception_2d.models import sam3_detector
from wato_perception_2d.models.sam3_detector import Sam3Detector, check_prompts

PROMPTS = {"car": "car", "truck": "truck", "pedestrian": "person"}
CONCEPTS = [("car", "car"), ("pedestrian", "pedestrian"), ("bus", "bus")]

torch = pytest.importorskip("torch")


class _FakeProcessor:
    """Stands in for sam3's Sam3Processor: one set_image, then prompts."""

    def __init__(self, boxes_by_prompt):
        self._boxes = boxes_by_prompt
        self.images: list = []
        self.prompts: list[str] = []

    def set_image(self, image):
        self.images.append(image)
        return {"backbone_out": object()}

    def set_text_prompt(self, prompt, state):
        assert "backbone_out" in state
        self.prompts.append(prompt)
        rows = self._boxes.get(prompt, [])
        return {
            "boxes": torch.tensor([r[0] for r in rows], dtype=torch.float32).reshape(
                -1, 4
            ),
            "scores": torch.tensor([r[1] for r in rows], dtype=torch.float32),
        }


def _detector(proc) -> Sam3Detector:
    det = Sam3Detector("unused.pt", prompts=PROMPTS, device="cpu")
    det._processor = proc
    return det


def test_each_taxonomy_class_is_one_prompt_on_one_image_encoding():
    proc = _FakeProcessor(
        {
            "car": [([10, 20, 110, 80], 0.9), ([200, 20, 260, 60], 0.6)],
            "person": [([300, 10, 320, 90], 0.7)],
            "truck": [([0, 0, 5, 5], 0.95)],
        }
    )
    image = np.zeros((120, 400, 3), np.uint8)
    dets = _detector(proc).detect(image, CONCEPTS)
    # One encoding; prompts only for taxonomy classes the concepts ask for and
    # the config names ("truck" isn't asked for, "bus" has no prompt).
    assert len(proc.images) == 1
    assert sorted(proc.prompts) == ["car", "person"]
    got = sorted((d.cls, d.phrase, d.box_xyxy, round(d.score, 2)) for d in dets)
    assert got == [
        ("car", "car", (10.0, 20.0, 110.0, 80.0), 0.9),
        ("car", "car", (200.0, 20.0, 260.0, 60.0), 0.6),
        ("pedestrian", "person", (300.0, 10.0, 320.0, 90.0), 0.7),
    ]


def test_the_image_is_passed_as_rgb():
    proc = _FakeProcessor({})
    image = np.zeros((4, 4, 3), np.uint8)
    image[..., 0] = 200  # red channel
    _detector(proc).detect(image, CONCEPTS)
    assert proc.images[0].mode == "RGB"
    assert np.asarray(proc.images[0])[0, 0].tolist() == [200, 0, 0]


def test_check_prompts_names_the_classes_never_detected():
    assert check_prompts(PROMPTS, CONCEPTS) == {"bus"}
    assert check_prompts({**PROMPTS, "bus": "bus"}, CONCEPTS) == set()


def test_missing_checkpoint_fails_loud(tmp_path):
    det = Sam3Detector(str(tmp_path / "sam3.pt"), prompts=PROMPTS, device="cpu")
    with pytest.raises(RuntimeError, match="gated"):
        det.load()


def test_missing_package_fails_loud(tmp_path, monkeypatch):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"")
    monkeypatch.setattr(sam3_detector, "sam3_importable", lambda: False)
    with pytest.raises(RuntimeError, match="SAM3_COMMIT"):
        Sam3Detector(str(ckpt), prompts=PROMPTS, device="cpu").load()


# ---------------------------------------------------------------------------
# Backend selection (pipeline.build_detector)
# ---------------------------------------------------------------------------


def test_build_detector_makes_the_sam3_backend_with_its_config():
    from wato_perception_2d.config import ComponentConfig
    from wato_perception_2d.pipeline import build_detector

    cfg = ComponentConfig.model_validate(
        {"detection": {"backend": "sam3", "sam3": {"score_threshold": 0.4}}}
    )
    det = build_detector(cfg, CONCEPTS)
    assert isinstance(det, Sam3Detector)
    assert det._threshold == 0.4
    assert det._prompts["pedestrian"] == "person"


def test_sam3_cannot_be_prompted_by_open_vocabulary_discovery():
    from wato_perception_2d.config import ComponentConfig
    from wato_perception_2d.pipeline import build_detector

    cfg = ComponentConfig.model_validate(
        {"detection": {"backend": "sam3"}, "discovery": {"backend": "florence2"}}
    )
    with pytest.raises(ValueError, match="fixed"):
        build_detector(cfg, [])
