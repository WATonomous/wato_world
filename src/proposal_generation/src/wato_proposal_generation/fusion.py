"""Fusion: one fused proposal per object in a frame.

A lidar_mos box and a lifted box are the same object when they share enough of
the frame's LiDAR points (config `fusion`); pairs are taken greedily, most
shared points first, each box in at most one pair. A pair becomes one box fit
to both boxes' points (config box_fit's fit for its class), with the lifted
box's class; with a size gate, a pair
whose union is too big for that class is no pair (ClassSizeGate: no one
object of the class holds both). Of the boxes left over, a class-less
lidar_mos box and a lifted box are a pair too when one detector box holds more
than half of each one's points: LiDAR can see a car's side move while the mask
covers its bonnet, and the two share nothing but the car. More than half can
lie in only one of several boxes that don't overlap, and a person beside the
car keeps their own box though the detector's reaches a few of their points.
A pair under a deformable class is then
extended to its class mean (deformable.class_box), as its lifted box was. A box no other source
matched is fused on its own, class-less if it has no class, so every object
either source found has a fused row.

A fusion_detector box (detector.py) then joins the object it shares the most
points with, by the same rule, one to one. The object's geometry, class, score
and point count remain those of the motion/lifted sources; the model's own box,
score and velocity are carried beside them (Proposal.detector), as evidence
nothing in fusion or tracking weighs. An unmatched detector box can supply a new
object when fusion_detector.add_unmatched is set.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from wato_common.artifacts.ground import GroundGrid
from wato_common.artifacts.lidar_sweeps import Frame
from wato_common.artifacts.proposals import FUSED, Proposal
from wato_common.tracking import fit_bev_box
from wato_common.geometry.objects import ClassSizeGate, same_kind
from wato_proposal_generation.boxes import SourceBox, proposal
from wato_proposal_generation.config import (
    BoxFitConfig,
    DeformableConfig,
    FusionConfig,
)
from wato_proposal_generation.deformable import class_box, class_means
from wato_proposal_generation.frame_points import FramePoints


def shares_points(a: np.ndarray, b: np.ndarray, cfg: FusionConfig) -> bool:
    """Whether two member masks hold enough of the same points to be one
    object's."""
    smaller = min(int(a.sum()), int(b.sum()))
    shared = int((a & b).sum())
    return (
        smaller > 0
        and shared >= cfg.min_shared_points
        and shared / smaller >= cfg.min_shared_fraction
    )


def _pairs(
    a: list[np.ndarray],
    b: list[np.ndarray],
    cfg: FusionConfig,
    admissible: Optional[Callable[[int, int], bool]] = None,
) -> list[tuple[int, int]]:
    """(a index, b index) pairs of member masks sharing enough points, one to
    one, most shared points first, among the pairs ``admissible`` allows."""
    candidates = []
    for i, ma in enumerate(a):
        for j, mb in enumerate(b):
            if shares_points(ma, mb, cfg) and (admissible is None or admissible(i, j)):
                shared = int((ma & mb).sum())
                fraction = shared / min(int(ma.sum()), int(mb.sum()))
                candidates.append((shared, fraction, i, j))
    pairs = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for _, _, i, j in sorted(candidates, key=lambda c: (-c[0], -c[1], c[2], c[3])):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    return pairs


def match(
    mos: list[SourceBox],
    lifted: list[SourceBox],
    cfg: FusionConfig,
    fp: Optional[FramePoints] = None,
    size_gate: Optional[ClassSizeGate] = None,
    box_fit: Optional[BoxFitConfig] = None,
    detector: Optional[list[SourceBox]] = None,
) -> list[tuple[int, int]]:
    """(mos index, lifted index) pairs, one to one: those that share enough
    points, then those one of the ``detector``'s boxes joins. With ``size_gate`` (and
    the frame's points ``fp``), a pair whose union fit (``box_fit``'s for the
    lifted box's class) is too big for that class is no pair: no one object
    of that class holds both boxes' points."""
    admissible = None
    if size_gate is not None:
        if fp is None:
            raise ValueError("match needs the frame's points to gate pair unions")
        admissible = _union_fits(mos, lifted, fp, size_gate, box_fit)
    pairs = _pairs(
        [m.members for m in mos], [f.members for f in lifted], cfg, admissible
    )
    return pairs + _joined_by_detector(mos, lifted, detector or [], pairs, admissible)


def _mostly_in(box: SourceBox, other: SourceBox) -> bool:
    """Whether more than half of the box's points are the other's too."""
    return 2 * int((box.members & other.members).sum()) > int(box.members.sum())


def _joined_by_detector(
    mos: list[SourceBox],
    lifted: list[SourceBox],
    detector: list[SourceBox],
    pairs: list[tuple[int, int]],
    admissible: Optional[Callable[[int, int], bool]],
) -> list[tuple[int, int]]:
    """Pairs among the boxes ``pairs`` leaves over: a class-less mos box and a
    lifted box that each have most of their points in one detector box of the
    lifted box's kind, most points in that box first. A mos box the camera
    classed is not one: its points say what it is."""
    left_m = [i for i, m in enumerate(mos) if m.proposal.cls is None]
    left_m = [i for i in left_m if i not in {p for p, _ in pairs}]
    left_f = [j for j in range(len(lifted)) if j not in {p for _, p in pairs}]
    held = []
    for d in detector:
        ms = [i for i in left_m if _mostly_in(mos[i], d)]
        fs = [
            j
            for j in left_f
            if same_kind(lifted[j].proposal.cls, d.proposal.cls)
            and _mostly_in(lifted[j], d)
        ]
        for i in ms:
            for j in fs:
                if admissible is None or admissible(i, j):
                    union = mos[i].members | lifted[j].members
                    held.append((-int((union & d.members).sum()), i, j))
    out: list[tuple[int, int]] = []
    for _, i, j in sorted(held):
        if all(i != a and j != b for a, b in out):
            out.append((i, j))
    return out


def _union_fits(
    mos: list[SourceBox],
    lifted: list[SourceBox],
    fp: FramePoints,
    size_gate: ClassSizeGate,
    box_fit: Optional[BoxFitConfig] = None,
) -> Callable[[int, int], bool]:
    def fits(i: int, j: int) -> bool:
        union = mos[i].members | lifted[j].members
        cls = lifted[j].proposal.cls
        return not size_gate.too_big(_fit(fp.xyz[union], cls, box_fit), cls)

    return fits


def _fit(xyz: np.ndarray, cls: Optional[str], box_fit: Optional[BoxFitConfig]):
    """The class's fit (box_fit), the minimum-area rectangle without one."""
    return fit_bev_box(xyz, box_fit.criterion(cls) if box_fit is not None else "area")


def _alone(p: Proposal, fused_id: str) -> Proposal:
    """A fused row standing for a single source row."""
    return replace(
        p,
        proposal_id=fused_id,
        provenance=FUSED,
        member_proposal_ids=(p.proposal_id,),
        motion_score=None,
        n_sources=None,
        frac_persistent=None,
        track_life=None,
        lift_confidence=None,
        lift_seed_point_count=None,
        lidar_verified=None,
        mask_agrees=None,
    )


@dataclass(frozen=True)
class _Object:
    """What the lidar_mos / lifted matching found, before the detector joins."""

    mos: Optional[SourceBox]
    lifted: Optional[SourceBox]

    @property
    def members(self) -> np.ndarray:
        if self.mos is not None and self.lifted is not None:
            return self.mos.members | self.lifted.members
        return (self.mos or self.lifted).members


def fuse(
    frame: Frame,
    mos: list[SourceBox],
    lifted: list[SourceBox],
    fp: FramePoints,
    ground: Optional[GroundGrid],
    cfg: FusionConfig,
    detector: Optional[list[SourceBox]] = None,
    add_unmatched_detector: bool = True,
    unmatched_detector_min_score: float = 0.6,
    unmatched_detector_min_points: int = 5,
    size_gate: Optional[ClassSizeGate] = None,
    deformable: Optional[DeformableConfig] = None,
    box_fit: Optional[BoxFitConfig] = None,
) -> list[Proposal]:
    pairs = match(mos, lifted, cfg, fp, size_gate, box_fit, detector)
    means = class_means(size_gate)
    matched_m = {i for i, _ in pairs}
    matched_f = {j for _, j in pairs}
    # In emission order: pairs, then lone lidar_mos, then lone lifted boxes.
    objects = [_Object(mos[i], lifted[j]) for i, j in pairs]
    objects += [_Object(m, None) for i, m in enumerate(mos) if i not in matched_m]
    objects += [_Object(None, f) for j, f in enumerate(lifted) if j not in matched_f]

    detector = detector or []
    joined = dict(
        _pairs([o.members for o in objects], [d.members for d in detector], cfg)
    )

    out: list[Proposal] = []

    def next_id() -> str:
        return f"fused-{frame.reference_sweep_id:06d}-{len(out)}"

    for k, o in enumerate(objects):
        if o.mos is not None and o.lifted is not None:
            m, f = o.mos.proposal, o.lifted.proposal
            union = o.members
            out.append(
                replace(
                    proposal(
                        next_id(),
                        frame,
                        class_box(
                            _fit(fp.xyz[union], f.cls, box_fit),
                            f.cls,
                            ground,
                            deformable,
                            means,
                        ),
                        cls=f.cls,
                        score=(m.score + f.score) / 2.0,
                        provenance=FUSED,
                        lidar_point_count=int(union.sum()),
                        supporting_cam_ids=f.supporting_cam_ids,
                        supporting_masklet_ids=f.supporting_masklet_ids,
                    ),
                    member_proposal_ids=(m.proposal_id, f.proposal_id),
                )
            )
        else:
            out.append(_alone((o.mos or o.lifted).proposal, next_id()))
        if k in joined:
            p = out[-1]
            out[-1] = replace(
                p,
                member_proposal_ids=p.member_proposal_ids
                + (detector[joined[k]].proposal.proposal_id,),
                detector=detector[joined[k]].proposal.detector,
            )
    if add_unmatched_detector:
        taken = set(joined.values())
        for j, d in enumerate(detector):
            if (
                j not in taken
                and d.proposal.score >= unmatched_detector_min_score
                and int(d.members.sum()) >= unmatched_detector_min_points
            ):
                out.append(_alone(d.proposal, next_id()))
    return out


def counts(proposals: list[Proposal]) -> dict[str, int]:
    """Rows per provenance, and fused rows by how many sources they merge."""
    out: dict[str, int] = {}
    for p in proposals:
        out[p.provenance] = out.get(p.provenance, 0) + 1
        if p.provenance == FUSED and len(p.member_proposal_ids) > 1:
            out["fused_matched"] = out.get("fused_matched", 0) + 1
    return out
