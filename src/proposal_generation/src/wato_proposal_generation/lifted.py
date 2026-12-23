"""Source "lifted": a box around each semantic_lifting instance's points.

The opt-in scan_clusters method uses SAL-style matching to replace support with
its best-IoU full-scan DBSCAN cluster when IoU > the threshold, retaining the
original support otherwise. A class height cap then filters box support, and
a pedestrian's or bicycle's support is cut to OpenBox's largest HDBSCAN
cluster and its statistical inliers (deformable.py); the box is fit to it and
lowered to ground (a pedestrian's or bicycle's, after the size gate, extended
to its class mean on the ground: deformable.class_box). The default largest_group method keeps
radius-connected support per independent hypothesis. Larger hypotheses are
considered first; two filters compare their final support only to already
accepted survivors and reject another object's:
- a fragment: nearly all its points lie against a much bigger instance's
  points. A small mask beside a big one (a far car past a near car's edge, a
  low-score duplicate) claims a few of the big object's edge points, which
  box as a thin column beside it.
- a nested box: one mostly inside a same-class box with more points, a hidden
  object boxed on its occluder.

Coverage suppression, exclusive support, and the geometry filters share one
acceptance pass. Each box is fit to its proposed final support before its
geometry checks. Rejected hypotheses never take points away from another
object or suppress later candidates. The provisional exclusive semantic
labels are not used as seeds when retained claims are present.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from scipy.spatial import cKDTree

from wato_common.artifacts.ground import GroundGrid
from wato_common.artifacts.lidar_sweeps import Frame
from wato_common.artifacts.lifted_labels import LiftedInstance
from wato_common.geometry.objects import ClassSizeGate, largest_group
from wato_common.tracking import bev_inside_fraction, fit_bev_box
from wato_proposal_generation.boxes import SourceBox, box_of, proposal
from wato_proposal_generation.config import BoxFitConfig, LiftedConfig
from wato_proposal_generation.deformable import class_box, class_means, cleanup
from wato_proposal_generation.frame_points import FramePoints
from wato_proposal_generation.overlap import resolve_support
from wato_proposal_generation.scan_refinement import Bank, RefinedMask, refine
from wato_proposal_generation.verification import Verdict

PROVENANCE = "lifted"


def instance(instances: dict[str, LiftedInstance], iid: str) -> LiftedInstance:
    try:
        return instances[iid]
    except KeyError:
        raise KeyError(
            f"lifted instance {iid!r} labels points but is missing from "
            "lifted_instances.parquet; re-run semantic_lifting"
        ) from None


VERIFIED_CLUSTER = "verified_cluster"


def refine_support(
    fp: FramePoints,
    instances: dict[str, LiftedInstance],
    cfg: LiftedConfig,
    bank: Optional[Bank] = None,
    verdicts: Optional[dict[str, Verdict]] = None,
) -> dict[str, RefinedMask]:
    """Select the published matcher or legacy cleanup for an explicit ablation.

    The legacy method remains separate; it is never a fallback for failed SAL
    matches. Its audit IoU is the retained component's overlap with its seed.
    ``bank`` is the frame's scan_refinement.build_bank, when already built.
    verified_clusters replaces a verified instance's support with the cluster
    its verdict names (its best-IoU passing scale, on ``bank``) and leaves
    every other instance to largest_group.
    """
    seeds = fp.seeds()
    if cfg.support_method == "scan_clusters":
        return refine(
            fp.xyz,
            {iid: s.point_indices for iid, s in seeds.items()},
            cfg.refinement,
            bank=bank,
        )
    scales = {scale.radius_m: scale for scale in (bank or [])}
    out = {}
    for iid, claims in sorted(seeds.items()):
        seed = claims.point_indices
        v = verdicts.get(iid) if verdicts is not None else None
        if cfg.support_method == "verified_clusters" and v is not None and v.verified:
            members = np.flatnonzero(scales[v.radius_m].labels == v.cluster_id)
            out[iid] = RefinedMask(
                seed, members, v.radius_m, v.cluster_id, v.iou, VERIFIED_CLUSTER
            )
            continue
        cls = instance(instances, iid).cls
        radius = cfg.cluster_radius_by_class_m.get(cls, cfg.cluster_radius_m)
        keep = seed[largest_group(fp.xyz[seed], radius)]
        out[iid] = RefinedMask(
            seed, keep, radius, None, len(keep) / len(seed), "largest_group"
        )
    return out


def below_height(
    keep: np.ndarray, xyz: np.ndarray, ground: Optional[GroundGrid], cap_m: float
) -> np.ndarray:
    """The indices in keep at most cap_m above the ground (above the lowest
    of them without a grid)."""
    p = xyz[keep]
    above = ground.height_above(p) if ground is not None else p[:, 2] - p[:, 2].min()
    return keep[above <= cap_m]


def proposals(
    frame: Frame,
    fp: FramePoints,
    ground: Optional[GroundGrid],
    instances: dict[str, LiftedInstance],
    cfg: LiftedConfig,
    refinements: Optional[dict[str, RefinedMask]] = None,
    verdicts: Optional[dict[str, Verdict]] = None,
    size_gate: Optional[ClassSizeGate] = None,
    box_fit: Optional[BoxFitConfig] = None,
) -> list[SourceBox]:
    """Accepted lifted boxes; each carries its instance's LiDAR verification
    verdict (lidar_verified) when ``verdicts`` is given, else None. A support
    whose fit ``size_gate`` finds too big for its class is rejected first,
    so it owns no points and suppresses no other hypothesis. ``box_fit``
    picks each class's fit (the minimum-area rectangle without it)."""
    if refinements is None:
        refinements = refine_support(fp, instances, cfg)
    seeds = fp.seeds()
    means = class_means(size_gate)

    def fit(keep: np.ndarray, cls: Optional[str]):
        return fit_bev_box(
            fp.xyz[keep], box_fit.criterion(cls) if box_fit is not None else "area"
        )

    def make_box(iid: str, keep: np.ndarray) -> SourceBox:
        inst = instance(instances, iid)
        refined = refinements[iid]
        idx = refined.seed_indices
        members = np.zeros(fp.n, bool)
        members[keep] = True
        # Cluster-acquired points have no new camera evidence. Preserve the
        # original seed's confidence; only retained seed returns count toward
        # tracking's strong-lift gate.
        evidence = seeds[iid]
        confidence = float(
            evidence.confidences.mean()
            if cfg.support_method == "scan_clusters"
            or refined.status == VERIFIED_CLUSTER
            else evidence.confidences[np.isin(evidence.point_indices, keep)].mean()
        )
        p = proposal(
            f"lifted-{iid}-{frame.reference_sweep_id:06d}",
            frame,
            class_box(fit(keep, inst.cls), inst.cls, ground, cfg.deformable, means),
            cls=inst.cls,
            # Placeholder until per-source reliability is measured.
            score=confidence,
            provenance=PROVENANCE,
            lidar_point_count=int(keep.size),
            supporting_cam_ids=inst.cam_ids,
            supporting_masklet_ids=inst.masklet_ids,
            lift_confidence=confidence,
            lift_seed_point_count=int(np.intersect1d(idx, keep).size),
            lidar_verified=(verdicts[iid].verified if verdicts is not None else None),
        )
        return SourceBox(p, members)

    supports = {}
    for iid, refined in sorted(refinements.items()):
        inst = instance(instances, iid)
        keep = refined.point_indices
        cap = cfg.max_height_m.get(inst.cls)
        if cap is not None and keep.size:
            keep = below_height(keep, fp.xyz, ground, cap)
        if inst.cls in cfg.deformable.classes and keep.size:
            keep = keep[cleanup(fp.xyz[keep], cfg.deformable)]
        supports[iid] = keep

    boxes: dict[str, SourceBox] = {}

    def accept(iid: str, keep: np.ndarray, accepted: dict[str, np.ndarray]) -> bool:
        # No candidate may suppress another and then disappear at a later
        # geometry gate. Check the proposed final box against survivors only;
        # after acceptance this box and its ownership are permanent.
        cls = instance(instances, iid).cls
        if size_gate is not None and size_gate.too_big(fit(keep, cls), cls):
            return False
        box = make_box(iid, keep)
        previous = [boxes[other] for other in accepted]
        p = box.proposal
        n = p.lidar_point_count
        if any(
            other.proposal.cls == p.cls
            and other.proposal.lidar_point_count > n
            and bev_inside_fraction(box_of(p), box_of(other.proposal))
            >= cfg.max_nested_fraction
            for other in previous
        ):
            return False
        bigger = [
            other
            for other in previous
            if other.proposal.lidar_point_count >= cfg.fragment_min_ratio * n
        ]
        if bigger:
            near = cKDTree(
                fp.xyz[np.logical_or.reduce([other.members for other in bigger])]
            )
            d, _ = near.query(fp.xyz[keep], distance_upper_bound=cfg.fragment_radius_m)
            if np.mean(np.isfinite(d)) >= cfg.fragment_min_fraction:
                return False
        boxes[iid] = box
        return True

    owned = resolve_support(
        supports,
        min_points=cfg.min_points,
        max_iom=cfg.max_support_iom,
        accept=accept,
    )
    return [boxes[iid] for iid in sorted(owned)]


def semantic_view(fp: FramePoints, boxes: list[SourceBox]) -> FramePoints:
    """Camera evidence retained by the final 3D owners, for motion class votes.

    A rejected candidate must not class an unmatched motion proposal through
    the provisional label raster. Geometric additions have no camera evidence
    and remain unlabeled in this view. Source artifacts stay unchanged.
    """
    seeds = fp.seeds()
    ids = np.full(fp.n, "", dtype=f"U{max(map(len, seeds), default=1)}")
    classes = np.full(
        fp.n, "", dtype=f"U{max((len(b.proposal.cls) for b in boxes), default=1)}"
    )
    confidence = np.zeros(fp.n, np.float32)
    for box in boxes:
        iid = min(box.proposal.supporting_masklet_ids)
        seed = seeds[iid]
        retained = box.members[seed.point_indices]
        idx = seed.point_indices[retained]
        ids[idx] = iid
        classes[idx] = box.proposal.cls
        confidence[idx] = seed.confidences[retained]
    return replace(fp, instance_id=ids, cls=classes, confidence=confidence)
