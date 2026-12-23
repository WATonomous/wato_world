"""SAM 3 image mode as the per-keyframe box source (``detection.backend: sam3``).

Same contract as ``YoloDetector.detect``: class-labeled boxes for one frame,
which prompt SAM2 (sam2_tracker.py). SAM 3 (Meta, 2025) detects every
instance of a noun phrase, scoring each box as its query score times a
presence score that the phrase appears in the image at all. Each taxonomy
class is one prompt (``detection.sam3.prompts``: class → noun phrase); the
image is encoded once per keyframe and the prompts share it.

Why it is a backend: on the Nov 24 WATO drive it boxes the real vehicles
COCO YOLO boxes (hard 0.79 vs 0.80, clear 0.91 vs 0.91 of keyframes) and
almost none of the junk YOLO started tracks on — bins, a tire, sign bases, a
storefront as `bus` (docs/perception_2d_measurements.md, "Detector").

Inference as Meta's example runs it, since the measurements did: bfloat16
autocast with TF32 matmuls, the processor's own 1008 px square resize, and a
box kept at score ≥ ``score_threshold`` (the processor's default 0.5).

Weights by path, never downloaded at runtime: ``facebook/sam3`` is gated on
HuggingFace; scripts/fetch_models.py fetches the pinned file
(model_registry.RAW_CHECKPOINTS["sam3"]) with an HF token.

Lazy-imports ``sam3``; detect() without it raises.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

from wato_perception_2d.models.detector import Concept, Detection

log = logging.getLogger(__name__)


def check_prompts(prompts: dict[str, str], concepts: list[Concept]) -> set[str]:
    """Taxonomy classes with no prompt: never detected by this backend. Pure."""
    return {c for _, c in concepts} - set(prompts)


class Sam3Detector:
    """SAM 3 image detector, one noun phrase per taxonomy class.

    ``load()`` only checks the package and the checkpoint (cheap, before the
    depth pass); the weights go to the GPU on the first ``detect()``, in the
    tracking pass, so they never share VRAM with depth.
    """

    def __init__(
        self,
        checkpoint: str,
        prompts: dict[str, str],
        score_threshold: float = 0.5,
        device: Optional[str] = None,
    ) -> None:
        self._checkpoint = checkpoint
        self._prompts = dict(prompts)
        self._threshold = score_threshold
        self._device = device or self._default_device()
        self._processor = None
        self._checked = False

    @staticmethod
    def _default_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def load(self) -> None:
        """Fail fast on a missing checkpoint or package; idempotent, no VRAM."""
        if self._checked:
            return
        if not os.path.isfile(self._checkpoint):
            raise RuntimeError(
                f"SAM 3 checkpoint {self._checkpoint!r} not found. Fetch the pinned "
                "weights with scripts/fetch_models.py (model_registry: sam3; "
                "facebook/sam3 is gated: request access, then pass --hf-token). "
                "perception_2d does not download weights at runtime."
            )
        if not sam3_importable():
            raise RuntimeError(
                "detection.backend sam3: the `sam3` package is not importable "
                "(docker/perception_2d.Dockerfile installs it at SAM3_COMMIT)."
            )
        self._checked = True

    def _build(self) -> None:
        self.load()
        import torch
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if self._device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        model = build_sam3_image_model(
            checkpoint_path=self._checkpoint, load_from_HF=False, device=self._device
        )
        self._processor = Sam3Processor(
            model, device=self._device, confidence_threshold=self._threshold
        )
        log.info("SAM 3 loaded (%s) on %s", self._checkpoint, self._device)

    def detect(self, image_rgb: np.ndarray, concepts: list[Concept]) -> list[Detection]:
        """Detect taxonomy objects in one RGB image.

        Args:
            image_rgb: (H, W, 3) uint8 RGB image.
            concepts: (prompt_text, canonical_class) per taxonomy class; only
                the canonical classes are used, each prompted by its noun
                phrase in ``detection.sam3.prompts``.

        Returns:
            One Detection per box at score ≥ ``score_threshold``, in pixels of
            the input image, ``phrase`` holding the noun phrase.
        """
        if self._processor is None:
            self._build()
        import torch
        from PIL import Image

        wanted = sorted({cls for _, cls in concepts if cls in self._prompts})
        dets: list[Detection] = []
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self._device.startswith("cuda")
        ):
            state = self._processor.set_image(
                Image.fromarray(np.ascontiguousarray(image_rgb))
            )
            for cls in wanted:
                phrase = self._prompts[cls]
                out = self._processor.set_text_prompt(prompt=phrase, state=state)
                boxes = out["boxes"].float().cpu().numpy()
                scores = out["scores"].float().cpu().numpy()
                for (x1, y1, x2, y2), score in zip(boxes, scores):
                    dets.append(
                        Detection(
                            box_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                            cls=cls,
                            score=float(score),
                            phrase=phrase,
                        )
                    )
        return dets


def sam3_importable() -> bool:
    """Cheap check that the ``sam3`` package imports (mirrors yolo_importable)."""
    import importlib.util

    return importlib.util.find_spec("sam3") is not None


def installed_sam3_commit() -> Optional[str]:
    """The git commit the ``sam3`` package was installed from (pip's
    direct_url.json; docker/perception_2d.Dockerfile's SAM3_COMMIT), None
    when it wasn't installed from git, isn't installed or can't be read."""
    import importlib.metadata
    import json

    try:
        text = importlib.metadata.distribution("sam3").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    try:
        return json.loads(text).get("vcs_info", {}).get("commit_id")
    except ValueError:
        return None
