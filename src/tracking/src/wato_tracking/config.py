"""Pydantic config for tracking, sourced from tracking.yaml."""

from __future__ import annotations

from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from wato_common.tracking import ENDPOINT_FRAMES


class AssociationConfig(BaseModel):
    """What continues a track (tracker.py). Which box may is no setting: one
    within half a thing of the track's place (places.py)."""

    model_config = ConfigDict(extra="forbid")

    # Cost taken off a pair whose box comes from the same lifted instance as
    # the track's last box: SAM2 already followed that object across frames.
    instance_bonus: float = 1.0
    # The detector's boxes no fused row holds take part from this score up,
    # whatever their returns; `gaps` offers those below it.
    min_left_over_score: float = Field(default=0.3, ge=0.0, le=1.0)


class KindNoise(BaseModel):
    """What the forecast of one kind of thing is worth."""

    model_config = ConfigDict(extra="forbid")

    # Growth of the forecast's uncertainty, m/s^1.5 (its variance after T s is
    # this squared * T^3 / 3), up to 1 m/s and above.
    accel: float = Field(gt=0)
    accel_moving: float = Field(gt=0)
    # Noise of the detector's box centre from one frame to the next, and the
    # error of its velocity.
    box_sigma_m: float = Field(gt=0)
    box_velocity_sigma_mps: float = Field(gt=0)
    # A box of the whole thing that isn't the detector's: how far it lies from
    # the detector's in rows that have both.
    own_box_sigma_m: float = Field(default=0.3, gt=0)
    # Its speed before anything is known of it, per axis.
    start_speed_mps: float = Field(default=10.0, gt=0)


class NoiseConfig(BaseModel):
    """The tracker's noise per kind of thing. It decides how long a track is
    kept without a box: until its place is no longer known to half a thing."""

    model_config = ConfigDict(extra="forbid")

    # Vehicles. Standing: what label_refinement measured of the same recording's
    # standing cars. Driving: how far the detector's boxes lay from a straight
    # forecast 0.5 to 2 s ahead on the July 7 recording, 1.5 to 1.7 from 1 to 9
    # m/s and 1.2 above; 1.7 on November's at 2 s. Box: that recording's tracks
    # (0.047 m along, 0.024 m across; 1.25 and 0.48 m/s). People and two-wheelers,
    # measured the same way on that recording: people drift alike standing and
    # walking (0.3 to 0.4 at 0.5 s), and the moving two-wheeler's is the one
    # cyclist of nuScenes scene 1100 (0.7 to 0.9).
    vehicle: KindNoise = KindNoise(
        accel=0.43, accel_moving=1.6, box_sigma_m=0.05, box_velocity_sigma_mps=1.25
    )
    pedestrian: KindNoise = KindNoise(
        accel=0.4,
        accel_moving=0.4,
        box_sigma_m=0.03,
        box_velocity_sigma_mps=0.27,
        own_box_sigma_m=0.08,
        start_speed_mps=1.2,
    )
    two_wheeler: KindNoise = KindNoise(
        accel=0.4,
        accel_moving=0.8,
        box_sigma_m=0.045,
        box_velocity_sigma_mps=0.51,
        own_box_sigma_m=0.12,
        start_speed_mps=1.3,
    )

    def noise_of(self, kind: str) -> KindNoise:
        return getattr(self, kind)


class DuplicatesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # CenterPoint's circle NMS (det3d/core/utils/circle_nms_jit.py) with the
    # box itself in place of its radii, before association, per frame: of two
    # fused boxes of one of these classes where the BEV centre of one lies
    # inside the other, the lower-ranked is dropped. A truck's radius (3.46 m)
    # would reach the next lane and drop the car there; its own box doesn't.
    # Each class is compared with itself alone, as CenterPoint's heads are.
    # Independent boxes precede detector-only additions; within each tier rank
    # strong first, then by LiDAR points.
    enabled: bool = True
    classes: tuple[str, ...] = ("car", "truck", "bus")


class RelinkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Offline-Poly's STWO (arXiv 2602.13772 §IV-C) after the forward pass
    # (relink.py): two of a chunk's tracks that never exist at once are fused
    # when, at a frame, their observed or predicted boxes lie within half a
    # thing of each other, one to one by the blossom algorithm.
    enabled: bool = True
    # "Predictions exceeding 1 second are discarded".
    horizon_s: float = 1.0
    # Never fuse two tracks whose classes are both known and differ.
    class_consistent: bool = True
    # Of the pairs that may fuse, those sharing a lifted instance come first.
    shared_instance: bool = True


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
    # Also confirmed is a track, of any class, with min_detector_frames
    # instants whose row carries a detector box scored min_detector_score or
    # more, whatever lies beside it: what the detector sees where the track is
    # that often is there. A frame so counted is no more confident: its box may
    # still be an unverified lift's.
    min_detector_frames: int = Field(default=10, ge=1)
    min_detector_score: float = Field(default=0.3, ge=0.0, le=1.0)


class GapsConfig(BaseModel):
    """Low-scored detector boxes fill the frames a track missed (gaps.py)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # Non-ground returns in the box: proposal_generation's
    # fusion_detector.unmatched_min_points, for the same reason.
    min_points: int = Field(default=5, ge=0)


class FalseVehiclesConfig(BaseModel):
    """A vehicle track the 3D detector never saw, though it was within its
    range at confirmation.min_confident_vehicle instants or more, goes
    (false_vehicles.py)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # A track was seen too when a detector box of these classes holds the same
    # returns: trailers and construction vehicles join no track, as the
    # taxonomy has no such class. The rest is proposal_generation's:
    # fusion_detector.min_score and ego_suppression_radius_m,
    # fusion.min_shared_points and min_shared_fraction.
    detector_classes: list[str] = Field(
        default_factory=lambda: [
            "car",
            "truck",
            "bus",
            "trailer",
            "construction_vehicle",
        ]
    )
    min_score: float = Field(default=0.08, ge=0.0, le=1.0)
    ego_suppression_radius_m: float = Field(default=2.5, ge=0.0)
    min_shared_points: int = Field(default=5, ge=1)
    min_shared_fraction: float = Field(default=0.3, ge=0.0, le=1.0)


class RidersConfig(BaseModel):
    """A person and the two-wheeler they ride become one track (riders.py)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True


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
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    duplicates: DuplicatesConfig = Field(default_factory=DuplicatesConfig)
    relink: RelinkConfig = Field(default_factory=RelinkConfig)
    strong: StrongConfig = Field(default_factory=StrongConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    confirmation: ConfirmationConfig = Field(default_factory=ConfirmationConfig)
    gaps: GapsConfig = Field(default_factory=GapsConfig)
    false_vehicles: FalseVehiclesConfig = Field(default_factory=FalseVehiclesConfig)
    stitch: StitchConfig = Field(default_factory=StitchConfig)
    riders: RidersConfig = Field(default_factory=RidersConfig)


def load_config(path: str) -> ComponentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    section = data.get("tracking", data)
    return ComponentConfig.model_validate(section)
