"""Several detectors voting on each keyframe (``detection.backend: ensemble``).

Same contract as ``YoloDetector.detect``: class-labeled boxes for one frame,
which prompt SAM2. Every member detector boxes the image; their boxes are
grouped and a group is kept by a vote over the members that boxed it.

Why: on the Nov 24 WATO drive COCO YOLO and SAM 3 make disjoint junk (YOLO:
bins, signs, a storefront as `bus`; SAM 3: storage containers, a dumpster,
garage openings), and every real vehicle but one was tracked by both runs
(docs/perception_2d_measurements.md, "`detection.backend: sam3` end to end").

Two published methods, combined:

- Grouping and fusion are Weighted Boxes Fusion's (Solovyev et al., "Weighted
  boxes fusion: Ensembling boxes from different object detection models",
  2021; ZFTurbo/Weighted-Boxes-Fusion, ``ensemble_boxes_wbf.py``): boxes are
  taken highest score first, each joins the same-class cluster whose fused box
  it overlaps best at IoU > ``iou_threshold``, else starts a cluster; a
  cluster's box is the score-weighted mean of its members' corners and its
  score their mean, scaled by min(models, boxes) / models (WBF's
  ``conf_type="avg"`` without overflow).
- The vote is Casado-García & Heras's ("Ensemble methods for object
  detection", ECAI 2020; ancasag/ensembleObjectDetection, ``Ensemble/main.py``):
  ``affirmative`` keeps every group, ``consensus`` one boxed by at least
  ceil(m / 2) of the m detectors, ``unanimous`` one boxed by all. With two
  detectors consensus keeps a box either finds, so agreement is unanimous.
  Their code counts a group's boxes; this counts its distinct detectors, so
  two boxes from one detector never pass as agreement.

Matching is within a class in both references, so a pickup one detector calls
``truck`` and the other ``car`` does not agree. Each member keeps its own
score threshold; scores of different detectors are averaged as they come
(WBF's equal weights), so the fused score is on neither detector's scale.
"""

from __future__ import annotations

import math
from typing import Protocol, Sequence

import numpy as np

from wato_perception_2d.models.detector import Concept, Detection, _box_iou

VOTES = ("affirmative", "consensus", "unanimous")


class _Member(Protocol):
    def detect(self, image_rgb: np.ndarray, concepts: list[Concept]) -> list[Detection]: ...


def _fused(cluster: list[tuple[int, Detection]], n_models: int) -> Detection:
    """WBF's box for one cluster: score-weighted mean corners, mean score
    scaled by min(models, boxes) / models."""
    scores = np.array([d.score for _, d in cluster], dtype=np.float64)
    boxes = np.array([d.box_xyxy for _, d in cluster], dtype=np.float64)
    conf = float(scores.sum())
    if conf > 0.0:
        corners = (boxes * scores[:, None]).sum(axis=0) / conf
    else:
        corners = boxes.mean(axis=0)
    score = conf / len(cluster) * min(n_models, len(cluster)) / n_models
    phrases = []
    for _, d in cluster:
        if d.phrase and d.phrase not in phrases:
            phrases.append(d.phrase)
    return Detection(
        box_xyxy=tuple(float(v) for v in corners),
        cls=cluster[0][1].cls,
        score=score,
        phrase="+".join(phrases),
    )


def _required_votes(vote: str, n_models: int) -> int:
    if vote == "affirmative":
        return 1
    if vote == "consensus":
        return math.ceil(n_models / 2)
    if vote == "unanimous":
        return n_models
    raise ValueError(f"ensemble vote {vote!r} is not one of {VOTES}")


def fuse_detections(
    per_model: Sequence[list[Detection]],
    *,
    iou_threshold: float = 0.5,
    vote: str = "unanimous",
) -> list[Detection]:
    """Group the members' boxes for one image (WBF) and keep the groups the
    vote passes. Pure.

    Args:
        per_model: each member detector's boxes for the image, one list per
            member (an empty list is a member that boxed nothing).
        iou_threshold: a box joins a same-class cluster whose fused box it
            overlaps at IoU strictly above this.
        vote: ``affirmative`` / ``consensus`` / ``unanimous``.

    Returns:
        One fused Detection per passing cluster, highest score first.
    """
    n_models = len(per_model)
    need = _required_votes(vote, n_models)
    if n_models == 0:
        return []
    pooled = [(m, d) for m, dets in enumerate(per_model) for d in dets]
    # Stable sort: ties keep member order, so the result doesn't depend on
    # Python's sort beyond the scores.
    pooled.sort(key=lambda md: md[1].score, reverse=True)
    clusters: list[list[tuple[int, Detection]]] = []
    fused: list[Detection] = []
    for m, det in pooled:
        best, best_iou = -1, iou_threshold
        for i, f in enumerate(fused):
            if f.cls != det.cls:
                continue
            iou = _box_iou(f.box_xyxy, det.box_xyxy)
            if iou > best_iou:
                best, best_iou = i, iou
        if best < 0:
            clusters.append([(m, det)])
            fused.append(_fused(clusters[-1], n_models))
        else:
            clusters[best].append((m, det))
            fused[best] = _fused(clusters[best], n_models)
    kept = [
        f for c, f in zip(clusters, fused) if len({m for m, _ in c}) >= need
    ]
    kept.sort(key=lambda d: d.score, reverse=True)
    return kept


class EnsembleDetector:
    """Runs each member on the image and returns ``fuse_detections``.

    ``load()`` forwards to members that have one (YOLO, SAM 3: package and
    checkpoint checks before the depth pass).
    """

    def __init__(
        self,
        members: dict[str, _Member],
        *,
        iou_threshold: float = 0.5,
        vote: str = "unanimous",
    ) -> None:
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two member detectors")
        _required_votes(vote, len(members))
        self.members = dict(members)
        self._iou = iou_threshold
        self._vote = vote

    def load(self) -> None:
        for det in self.members.values():
            load = getattr(det, "load", None)
            if load is not None:
                load()

    def detect(self, image_rgb: np.ndarray, concepts: list[Concept]) -> list[Detection]:
        per_model = [det.detect(image_rgb, concepts) for det in self.members.values()]
        return fuse_detections(per_model, iou_threshold=self._iou, vote=self._vote)
