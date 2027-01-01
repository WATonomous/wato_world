"""A chunk's fused proposals as per-frame detections for the tracker.

Each fused row is one detection. Its member rows say what backs it: a lidar_mos
member is Step F motion evidence, a lifted member carries SAM2's instance id
(the matching key), its masklets and its confidence, a fusion_detector member
carries BEVFusion's score. A detection is strong when lidar_mos and lifted agree
on it, its lift is confident, or it is detector-only with a high score (config
`strong`). Matched detector scores never promote independent evidence.
A detection is *confident* (its box is geometry a label can rest on) when LiDAR
evidence backs it: a lidar_mos member, a lifted member proposal_generation
verified against a distinct LiDAR segment, or a detector-only box scored to
start a track. It is *confirming* (tracking's confirmation counts these) when,
in addition, the lifted member's mask shows the thing its box is on.
The detector and lifting share cameras, so their agreement alone
doesn't count as two sources. A box backed only by the detector starts a
track only when scored high enough (ByteTrack's birth rule); otherwise it can
only extend one.

`frames` lists the frames with a fused row; tracker.with_left_over adds the
others with any row, and the tracker steps them all.

With `duplicates` on, of two boxes on one vehicle in a frame only one is kept
(CenterPoint's circle NMS, by the boxes themselves).
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from wato_common.artifacts import proposals
from wato_common.artifacts.proposals import Proposal
from wato_common.schemas import Box3D
from wato_tracking.config import DuplicatesConfig, StrongConfig

log = logging.getLogger(__name__)

LIFTED = "lifted"
LIDAR_MOS = "lidar_mos"
FUSION_DETECTOR = "fusion_detector"


@dataclass(frozen=True)
class Detection:
    proposal: Proposal  # the fused row
    strong: bool
    key: Optional[str]  # the lifted member's instance id
    two_source: bool
    has_lidar_mos: bool
    detector_score: Optional[float] = None  # its fusion_detector member's
    can_birth: bool = True  # may start a track when no track takes it
    # Its lifted member's LiDAR verification verdict (proposal_generation's
    # lidar_verified); None without a lifted member or without verification.
    lift_verified: Optional[bool] = None
    # Whether its lifted member's mask shows the thing the box is on
    # (mask_agrees); None when proposal_generation could not tell.
    mask_agrees: Optional[bool] = None
    # A detector box no fused row holds (tracker.with_left_over).
    left_over: bool = False

    @property
    def detector_only(self) -> bool:
        return (
            self.detector_score is not None
            and self.key is None
            and not self.has_lidar_mos
        )

    @property
    def sure_alone(self) -> bool:
        """A detector-only box scored to start a track by itself."""
        return self.detector_only and self.can_birth and not self.left_over

    @property
    def confident(self) -> bool:
        """LiDAR evidence backs this frame's box: Step F motion, a lift a distinct LiDAR
        segment backs, a detector-only box scored to start a track, or one no
        fused row holds (tracker.with_left_over). A matched detector never adds
        to a lift's evidence."""
        return (
            self.has_lidar_mos
            or self.lift_verified is True
            or self.sure_alone
            or self.left_over
        )

    @property
    def confirming(self) -> bool:
        """A confident frame that is evidence that the object exists,
        what MS3D++'s retroactive labelling counts: not a lift boxed on a distinct thing its
        mask doesn't show (the hedge in front of a car). The geometry of a
        track so confirmed still comes from every confident frame. Boxes no
        fused row holds count by their number alone (confirmation.min_detector_frames)."""
        return (
            self.has_lidar_mos
            or (self.lift_verified is True and self.mask_agrees is not False)
            or self.sure_alone
        )

    @property
    def box(self) -> Box3D:
        p = self.proposal
        return Box3D(cx=p.cx, cy=p.cy, cz=p.cz, w=p.w, l=p.l, h=p.h, heading=p.heading)


@dataclass(frozen=True)
class DetFrame:
    sweep_id: int  # the frame's reference sweep
    t_ns: int
    dets: tuple[Detection, ...]


def instance_of(lifted_proposal_id: str) -> str:
    """The instance id inside a lifted row's id, "lifted-<instance>-<sweep:06d>"."""
    return lifted_proposal_id[len(LIFTED) + 1 :].rsplit("-", 1)[0]


def detection(
    fused: Proposal, by_id: dict[str, Proposal], cfg: StrongConfig
) -> Detection:
    members = [by_id[m] for m in fused.member_proposal_ids]
    lift = next((m for m in members if m.provenance == LIFTED), None)
    has_mos = any(m.provenance == LIDAR_MOS for m in members)
    det = next((m for m in members if m.provenance == FUSION_DETECTOR), None)
    two_source = lift is not None and has_mos
    # Recovered scan geometry must not manufacture strong camera evidence.
    # Before scan refinement the total count was labeled support, so retain
    # that interpretation for legacy artifacts with no separate seed count.
    lift_points = 0
    if lift is not None:
        lift_points = lift.lift_seed_point_count
        if lift_points is None:
            lift_points = lift.lidar_point_count
    confident_lift = (
        lift is not None
        and (lift.lift_confidence or 0.0) >= cfg.min_lift_confidence
        and (lift_points or 0) >= cfg.min_lift_points
    )
    detector_only = det is not None and lift is None and not has_mos
    detected = detector_only and det.score >= cfg.min_detector_score
    return Detection(
        proposal=fused,
        strong=two_source or confident_lift or detected,
        key=instance_of(lift.proposal_id) if lift is not None else None,
        two_source=two_source,
        has_lidar_mos=has_mos,
        detector_score=det.score if det is not None else None,
        can_birth=not detector_only or det.score >= cfg.min_detector_birth_score,
        lift_verified=lift.lidar_verified if lift is not None else None,
        mask_agrees=lift.mask_agrees if lift is not None else None,
    )


def _centre_inside(a: Box3D, b: Box3D) -> bool:
    dx, dy = a.cx - b.cx, a.cy - b.cy
    c, s = math.cos(b.heading), math.sin(b.heading)
    return abs(c * dx + s * dy) <= b.l / 2 and abs(c * dy - s * dx) <= b.w / 2


def same_place(a: Box3D, b: Box3D) -> bool:
    """Whether the BEV centre of one box lies inside the other."""
    return _centre_inside(a, b) or _centre_inside(b, a)


def suppress_duplicates(
    dets: list[Detection], cfg: DuplicatesConfig
) -> list[Detection]:
    """CenterPoint's circle NMS by the boxes themselves, independent boxes
    before detector-only additions (config `duplicates`): each kept box drops
    the lower-ranked boxes of its class that are at the same_place. Boxes with
    no class, or a class not listed, are always kept."""
    order = sorted(
        range(len(dets)),
        key=lambda i: (
            dets[i].detector_only,
            not dets[i].strong,
            -(dets[i].proposal.lidar_point_count or 0),
            i,
        ),
    )
    dropped = [False] * len(dets)
    for a, i in enumerate(order):
        cls = dets[i].proposal.cls
        if dropped[i] or cls not in cfg.classes:
            continue
        for j in order[a + 1 :]:
            if dets[j].proposal.cls == cls and same_place(dets[i].box, dets[j].box):
                dropped[j] = True
    return [d for d, x in zip(dets, dropped) if not x]


def frames(
    rows: list[Proposal],
    cfg: StrongConfig,
    duplicates: Optional[DuplicatesConfig] = None,
) -> list[DetFrame]:
    """The chunk's frames with fused rows, in time order."""
    by_id = {p.proposal_id: p for p in rows}
    by_sweep: dict[int, list[Detection]] = defaultdict(list)
    for p in proposals.fused(rows):
        by_sweep[p.sweep_id].append(detection(p, by_id, cfg))
    if duplicates is not None and duplicates.enabled:
        n = sum(map(len, by_sweep.values()))
        by_sweep = {
            sid: suppress_duplicates(dets, duplicates) for sid, dets in by_sweep.items()
        }
        kept = sum(map(len, by_sweep.values()))
        log.info("duplicates: %d of %d fused boxes suppressed", n - kept, n)
    out = [
        DetFrame(sid, dets[0].proposal.reference_timestamp_ns, tuple(dets))
        for sid, dets in by_sweep.items()
    ]
    return sorted(out, key=lambda f: (f.t_ns, f.sweep_id))
