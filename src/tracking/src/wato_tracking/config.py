"""Pydantic config for tracking, sourced from tracking.yaml."""

from __future__ import annotations

from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from wato_common.tracking import ENDPOINT_FRAMES


class AssociationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # "chen": Chen et al.'s cost and gates (wato_common.tracking, Step F's):
    # centre distance, 1 − IoU, 1 − volume ratio; a pair over any of them
    # starts a new track. "giou_3d": SimpleTrack's 1 − GIoU (3D) with one gate,
    # max_one_minus_giou (GIoU > −0.5 for every class on nuScenes and WOD):
    # IoU is 0 for a one-sided sliver beside the track's whole box, GIoU still
    # ranks it by how far apart they are.
    cost: Literal["chen", "giou_3d"] = "giou_3d"
    max_centre_dist_m: float = 2.0
    max_one_minus_iou: float = 0.95
    max_one_minus_volume_ratio: float = 0.7
    max_one_minus_giou: float = 1.5
    # A track that misses frames keeps coasting on its prediction this long;
    # None: until the chunk ends (Immortal Tracker: ending tracks early causes
    # most ID switches). Only the frames it matched are output.
    max_coast_s: Optional[float] = None
    # Cost taken off a pair whose box comes from the same lifted instance as
    # the track's last box: SAM2 already followed that object across frames.
    instance_bonus: float = 1.0
    # Such a pair is held only to the distance gate (max_centre_dist_m): a
    # one-sided box's IoU and volume swing as its visible face changes, and
    # the shape gates (or the GIoU gate) exist to stop jumps to a neighbour,
    # which the shared identity already rules out.
    instance_opens_shape_gates: bool = True
    # Opt-in: a box is never matched to a track of another known class, whatever
    # its cost, instance or appearance: AB3DMOT and SimpleTrack track each class
    # on its own, and CenterPoint's tracker makes a pair of different classes
    # infeasible. A class-less box (lidar_mos only) may continue any track,
    # and a class-less track takes the first class it is given. Without it, a
    # pedestrian's track beside a parked truck took the truck's box for 61
    # frames on the VLS-128 drive (docs/tracking_measurements.md, "Class
    # gate"). Off because the class flickers per frame upstream: on the
    # labelled WATO chunk it broke tracks whose class alternates car / truck
    # (ID switches 23 -> 93). Turn it on once class is stable per track.
    class_consistent: bool = False


class DuplicateGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classes: list[str]
    min_radius: float  # squared BEV centre distance, m² (CenterPoint's unit)


class DuplicatesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # CenterPoint's circle NMS (det3d/core/utils/circle_nms_jit.py), before
    # association, per frame: within one group, a fused box whose BEV centre
    # lies within sqrt(min_radius) of a higher-ranked kept box is dropped. The
    # radii are CenterPoint's nuScenes task heads
    # (nusc_centerpoint_pp_02voxel_two_pfn_10sweep_circular_nms.py) for the
    # vehicle classes: [car] 4, [truck] 12, [bus] 10. Its [motorcycle,
    # bicycle] 0.85 and [pedestrian] 0.175 heads are left out: on scene-1100
    # the pedestrian one removed real neighbours (docs/tracking_measurements.md).
    # A box with no class (lidar_mos only) is in no group. Independent boxes
    # precede detector-only additions; within each tier rank strong first,
    # then by LiDAR points.
    enabled: bool = True
    groups: list[DuplicateGroup] = Field(
        default_factory=lambda: [
            DuplicateGroup(classes=["car"], min_radius=4.0),
            DuplicateGroup(classes=["truck"], min_radius=12.0),
            DuplicateGroup(classes=["bus"], min_radius=10.0),
        ]
    )

    @model_validator(mode="after")
    def _one_group_per_class(self) -> "DuplicatesConfig":
        seen: set[str] = set()
        for g in self.groups:
            twice = seen.intersection(g.classes)
            if twice:
                raise ValueError(f"classes {sorted(twice)} are in two groups")
            seen.update(g.classes)
        return self


class RelinkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Offline-Poly's STWO (arXiv 2602.13772 §IV-C) after the forward pass
    # (relink.py): two of a chunk's tracks that never exist at once are fused
    # when, at a frame, their observed or predicted boxes overlap, one to one
    # by the blossom algorithm.
    enabled: bool = True
    # "Predictions exceeding 1 second are discarded".
    horizon_s: float = 1.0
    # θ_blo: fuse at cost 1 − similarity below this; "optimal performance
    # occurs under a moderately relaxed threshold (around 0.9)" (§V-E).
    max_cost: float = 0.9
    # Eq. 3's IoU, in BEV or 3D; giou_3d is the alternative of Table VIII.
    metric: Literal["iou_bev", "iou_3d", "giou_3d"] = "iou_bev"
    # Never fuse two tracks whose classes are both known and differ.
    class_consistent: bool = True
    # Tracks sharing a lifted instance fuse whatever their IoU when their
    # states are within association.max_centre_dist_m.
    shared_instance: bool = True


class AppearanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Appearance ReID from perception_2d's masklet descriptors (appearance.py):
    # two boxes whose masklets look alike, within the association's distance
    # gate, may be one object whatever their overlap, at BoT-SORT's cost
    # min(geometric, d_cos / 2). Needs masklet_embeddings.npz on every chunk,
    # which perception_2d writes only with its embeddings.enabled or its
    # `embed` command; tracking raises before any chunk without it.
    # Off: on the nuScenes GT scenes it changes little, because most ID
    # switches there are between two tracks alive at once, which no ReID
    # joins (docs/tracking_measurements.md).
    enabled: bool = False
    # Where it counts. relink: two tracks that never exist at once and look
    # alike fuse when their states are within the distance gate.
    # association: a box may continue a track it looks like, per frame; off,
    # since it doubled the ID switches of the night scene, where the
    # descriptors separate objects poorly.
    relink: bool = True
    association: bool = False
    # Descriptors kept per masklet, evenly over its images: DeepSORT's gallery
    # budget (nn_budget = 100).
    budget: int = Field(default=100, ge=1)
    # θ_emb: two masklets look alike under this cosine distance. None:
    # calibrated on the bag's own masklet pairs (appearance.calibrate), since
    # no published value fits these descriptors.
    max_cosine_distance: Optional[float] = Field(default=None, gt=0.0, le=2.0)


class StrongConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A box is strong when two sources agree on it (a fused lidar_mos + lifted
    # pair), or when its lifted box has at least this confidence and this many
    # retained original seed points, excluding geometry acquired by scan
    # refinement. Legacy proposals use their total labeled count. Strong
    # boxes are matched to tracks first (SimpleTrack), so a weak
    # box can't take a track a strong one fits.
    min_lift_confidence: float = 0.5
    min_lift_points: int = 20
    # A detector-only box scored at least this is strong; a matched detector
    # never promotes its motion/lifted evidence:
    # ByteTrack's high-score split (track_thresh), the value the car's tracker
    # runs on BEVFusion (wato_monorepo tracking params.yaml). Lower-scored
    # detector boxes are matched only after the strong ones, as ByteTrack's
    # low-score boxes are.
    min_detector_score: float = 0.5
    # A box backed only by a fusion_detector row starts a track only when
    # scored at least this; below it, it can only extend one. ByteTrack's
    # new-track threshold (track_thresh + 0.1), the car's high_thresh.
    min_detector_birth_score: float = 0.6


class MotionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Fewer frames than this: motion state "unknown" (3DAL classifies tracks
    # of ≥ 7 boxes).
    min_frames: int = 7
    # Otherwise moving iff the Kalman-filtered centre moved first → last
    # further than the largest side of any of the track's boxes (Chen et al.;
    # wato_common.tracking.motion, Step F's test). The boxes are fit to the
    # visible points, so a parked car's centre drifts as its visible faces
    # change, but within the car: a fixed 1 m (3DAL's, MS3D's, for amodal
    # detector boxes) read parked cars and trucks as moving
    # (docs/tracking_measurements.md). Or, with min_frames detector boxes on
    # the track, iff those travelled over that 1 m (whole_box_travel).
    # Frames medianed at each end for the net displacement.
    endpoint_frames: int = ENDPOINT_FRAMES


class FilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A track is dropped only when it is both short and weak (Offline-Poly):
    # fewer frames than min_frames AND fewer strong frames than min_strong.
    min_frames: int = 5
    min_strong: int = 1


class ConfirmationConfig(BaseModel):
    """MS3D++'s retroactive object labelling (Tsai et al. 2023, code defaults
    in docs/MS3D_PARAMETERS.md, TRACK_FILTERING): a track becomes a label only
    with enough confirming instants (detections.Detection.confirming: LiDAR
    evidence the object exists), and then keeps its whole life. Counted over
    the linked track, one frame per instant. A vehicle track shorter than
    motion.min_frames is "unknown" and needs min_confident_vehicle, so with
    the shipped values every vehicle track under 7 instants is dropped (as
    MS3D++'s VEH_ALL count does). MS3D++'s USE_STATIC_PED_TRACKS: false is
    left out: on nuScenes it dropped 31 true standing-pedestrian tracks
    (docs/research/lidar_verified_lifting.md). Needs proposal_generation's
    lifted.verification.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_ALL.
    min_confident_vehicle: int = Field(default=7, ge=0)
    # MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_VEH_STATIC: a parked vehicle.
    min_confident_parked_vehicle: int = Field(default=3, ge=0)
    # MIN_DETS_ABOVE_POS_TH_FOR_TRACKS_PED, for every non-vehicle class.
    min_confident_other: int = Field(default=1, ge=0)
    vehicle_classes: tuple[str, ...] = ("car", "truck", "bus")


class GapsConfig(BaseModel):
    """Low-scored detector boxes fill the frames a track missed (gaps.py)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # Non-ground returns in the box: proposal_generation's
    # fusion_detector.unmatched_min_points, for the same reason.
    min_points: int = Field(default=5, ge=0)


class ExistenceConfig(BaseModel):
    """Vehicle tracks are judged on all of their evidence, for and against,
    in place of `confirmation`'s count (existence.py). The witnesses' rates
    are measured on the recording itself."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Fewer vehicle tracks than this (kept or not) can't tell the rates:
    # `confirmation` decides.
    min_tracks: int = Field(default=200, ge=2)
    # Processes reading sweeps; null: half the cores.
    workers: Optional[int] = Field(default=None, ge=1)


class StitchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A track of chunk k and one of chunk k+1 are one object when, at the
    # instants of their shared span both saw, their boxes' centres are within
    # max_centre_dist_m at no fewer than min_agreeing_frames instants, and at
    # no less than min_agreement of the instants the shorter of the two saw
    # there (SUSHI's shared-frame link); one to one, the pairs agreeing at the
    # most instants in total win. Both chunks decode the same sweeps there, so
    # the same object's box is usually identical in both
    # (docs/tracking_measurements.md).
    max_centre_dist_m: float = 1.0
    min_agreement: float = 0.5
    min_agreeing_frames: int = 3


class ComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    association: AssociationConfig = Field(default_factory=AssociationConfig)
    duplicates: DuplicatesConfig = Field(default_factory=DuplicatesConfig)
    relink: RelinkConfig = Field(default_factory=RelinkConfig)
    appearance: AppearanceConfig = Field(default_factory=AppearanceConfig)
    strong: StrongConfig = Field(default_factory=StrongConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    confirmation: ConfirmationConfig = Field(default_factory=ConfirmationConfig)
    gaps: GapsConfig = Field(default_factory=GapsConfig)
    existence: ExistenceConfig = Field(default_factory=ExistenceConfig)
    stitch: StitchConfig = Field(default_factory=StitchConfig)


def load_config(path: str) -> ComponentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    section = data.get("tracking", data)
    return ComponentConfig.model_validate(section)
