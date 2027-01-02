"""Pydantic config for label_refinement, sourced from label_refinement.yaml."""

from __future__ import annotations

import os
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

from wato_common.geometry.objects import CLASS_MEAN_SIZE_M, ClassSizeGate


class FramesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The LiDAR lidar_preprocessing's frame_sync anchored frames on (as
    # proposal_generation's frames.canonical_lidar): a track frame's points are
    # every sweep of its frame.
    canonical_lidar: Optional[str] = None
    # A track's geometry comes only from its confident frames (tracking's
    # TrackRow.confident: Step F motion, a LiDAR-verified lift or a
    # detector box backs it): their points make a parked box, their boxes
    # the size and heading, their centres the path, and only they are SLF
    # views. Tracking's confirmation keeps a confirmed track's whole life
    # (MS3D++'s retroactive labelling), whose per-frame boxes come from LiDAR
    # detectors; a lift no LiDAR segment backs is boxed on whatever its
    # mask's frustum hit, the fence or glass in front of a car or the wall
    # behind a distant one. Its frames keep their rows: between confident
    # frames they take the track's path there, before its first and after
    # its last their own corner-anchored centre with the track's size and
    # heading (no motion model bounds an extrapolation). A track with no
    # confident frame (confirmation off) uses every frame.
    confident_only: bool = True


class ParkedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A parked track's points are each frame's points inside that frame's
    # own box grown by this much, merged in the world (3DAL's static path
    # crops each frame's object points by its box): each frame's box covers
    # the face visible then, and the car doesn't move. Its boxes' centres
    # drift up to the car's size as its visible faces change (tracking's
    # motion test allows that), so no one region fits every frame. A frame
    # whose box took a neighbour's points adds them only where they chain to
    # the car (cluster_radius_m).
    box_margin_m: float = 0.3
    # Which of those points: "lifted", only the returns the frame's lifted
    # instance (its row's masklets) claims (semantic_lifting's
    # lifted_candidates), the training-free stand-in for 3DAL's foreground
    # segmentation of the cropped points; "region", every non-ground return.
    # Over hundreds of frames the grown boxes of a car in a row of parked
    # cars take in its neighbours, which chain to it: the pool boxed two cars
    # as one square and turned it 90° (docs/label_refinement_measurements.md,
    # "Parked pool and L-shape fit"). With "lifted", a frame without a lifted
    # instance (a detector-only row) adds no points.
    points: Literal["lifted", "region"] = "lifted"
    # The pooled box's fit (wato_common.tracking.fit_bev_box): "closeness",
    # Zhang et al.'s L-shape criterion, or "area", the minimum-area rectangle,
    # which a few returns off the car's faces turn.
    fit: Literal["closeness", "area"] = "closeness"
    # Accumulated points are dense, so a short chain radius keeps the car and
    # leaves a neighbour parked a metre away.
    cluster_radius_m: float = 0.5
    # Deduplication grid for the accumulated points (runtime only).
    voxel_m: float = 0.05
    # Fewer accumulated points than this: refined like a moving track.
    min_points: int = 30
    # Only these classes are aggregated. A standing person still moves (3DAL
    # treats every pedestrian as moving), and a small object's region collects
    # its neighbours' points; class-less tracks have no shape to trust.
    aggregate_classes: list[str] = Field(
        default_factory=lambda: ["car", "truck", "bus"]
    )
    # Opt-in (max_ratio null: off). OpenBox's too-large gate
    # (wato_common.geometry.objects.ClassSizeGate) on the pooled box, before
    # it is lowered to the ground, against the track's class: a pool that
    # fails chained onto a neighbour or a wall, and the track is refined from
    # its boxes instead (as a moving track). OpenBox gates only its per-frame
    # fits; its aggregated static boxes are not gated
    # (docs/label_refinement_measurements.md, "Size gate").
    size_gate: ClassSizeGate = Field(
        default_factory=lambda: ClassSizeGate(max_ratio=None)
    )


class MovingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # One size per track: this percentile of l, w and h over its densest
    # frames (the share densest_fraction by point count). Far frames see one
    # face, so their boxes are small; the percentile takes the near ones
    # (LISO's 90th, OYSTER's 95-100th).
    size_percentile: float = 90.0
    densest_fraction: float = 0.5
    # Per-class override. A person's box isn't one face of a larger object,
    # and its high percentile is its frames with the most bleed.
    size_percentile_by_class: dict[str, float] = Field(
        default_factory=lambda: {
            "pedestrian": 50.0,
            "bicycle": 50.0,
            "motorcycle": 50.0,
        }
    )
    # Boxes of these classes keep their observed centre instead of their
    # corner nearest the ego: a person's returns surround their centre (the
    # observed box's centre is within 0.1 m of the ground truth's, radially,
    # on nuScenes), and growing the box away from the ego put it 0.2-0.3 m
    # behind them (docs/label_refinement_measurements.md).
    centred_classes: list[str] = Field(default_factory=lambda: ["pedestrian"])
    # A frame where the track moves at least this fast (VESPA's 0.5 m/s)
    # gives the track's heading from its smoothed velocity; the track's other
    # frames hold or interpolate it (refine.track_heading). A track with no
    # such frame takes its boxes' own heading.
    heading_min_speed_mps: float = 0.5
    # ...and at least heading_speed_z standard errors of that velocity (the
    # local linear fit's): a speed the centres' jitter explains is no heading.
    # 0 disables. Unlike a higher min speed, it adapts to each recording's
    # centre noise.
    heading_speed_z: float = Field(default=3.0, ge=0)
    # Centres are smoothed by a local linear fit over this window.
    smooth_window_s: float = 1.0


class EstimateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Replaces the steps of ParkedConfig and MovingConfig, for tracks of
    # `classes` that have a detector box, by one estimate per track
    # (estimate.py): the size and path, or a parked track's one pose, that best
    # explain the detector's boxes, the returns, the masks' outlines and the
    # ground together. Those steps still run: they box the tracks without a
    # detector box and give a mover its start and its front. There is no weight
    # to set: the noise is measured on the recording's own tracks (noise.py).
    # Needs a tracks.parquet that carries detector boxes. On in the WATO
    # profile; off here, since the nuScenes profile runs no detector to weigh
    # the returns against (docs/label_refinement_measurements.md,
    # "Whole-track estimate").
    enabled: bool = False
    # How far off each measurement is (noise.py): a file that
    # `./watod run label_refinement measure-noise` wrote, relative to this
    # config's directory. Without one the run stops.
    noise: Optional[str] = None
    classes: list[str] = Field(default_factory=lambda: ["car", "truck", "bus"])
    # Measure the outlines of the tracks' masks too (outlines.py). They say
    # whether the detector or the returns is wrong where the two disagree;
    # off, each is given half.
    outlines: bool = True
    # A box in the frames a track misses between its first and last (gaps.py),
    # where the estimate knows its centre to half the vehicle's width.
    fill_gaps: bool = True
    # Processes; null: half the cores. The result doesn't depend on it.
    workers: Optional[int] = Field(default=None, ge=1)


class SlfConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # SLF (slf.py): a box shape fit per track to its masks and LiDAR points,
    # replacing Phase 3's size where the fit passes the gates below. Off:
    # hand-labelled boxes explain the masks no better than Phase 3's do, so
    # min_silhouette_gain can't tell a good fit from a bad one
    # (docs/label_refinement_measurements.md, "SLF off by default").
    enabled: bool = False
    # Not pedestrian: proposal_generation's deformable boxes already extend
    # a person to the class mean, and SLF only shrank them, against the
    # ground truth (docs/label_refinement_measurements.md, "SLF without
    # pedestrians").
    classes: list[str] = Field(
        default_factory=lambda: [
            "car",
            "truck",
            "bus",
            "bicycle",
            "motorcycle",
        ]
    )
    # "auto" (CUDA if torch sees a GPU, else CPU), "cuda" or "cpu".
    device: str = "auto"

    # Views: images where one of the track's masklets has a mask, at most
    # max_views of them spread over the track's life (the largest projected
    # box in each stretch); a track with fewer than min_views is not fit.
    max_views: int = 16
    min_views: int = 3
    min_mask_px: int = 64
    # Each view is a crop_px x crop_px grid of rays over the box's and the
    # mask's bounding rectangle, grown by crop_margin of its size on each side.
    crop_px: int = Field(default=48, ge=2)
    crop_margin: float = 0.2
    # Samples along each ray, spanning the box's half diagonal + 0.5 m about
    # its centre.
    ray_samples: int = Field(default=32, ge=2)
    # The silhouette's soft edge, in crop pixels.
    edge_px: float = Field(default=1.0, gt=0)
    # Edges rounded by this share of the box's smallest half extent.
    corner_radius_frac: float = 0.2
    # Another object's mask hides the track where its box is this much nearer
    # the camera (SLF's occlusion map); those pixels are left out of the Dice.
    occluder_margin_m: float = 0.5
    # LiDAR returns inside each view frame's observed box grown by
    # point_margin_m, at most max_points of them.
    point_margin_m: float = 0.15
    max_points: int = 2048

    # Fit: Adam over log size and a shared offset (SLF's settings), this many
    # tracks per fit: each step's cost is in launching it, not its size, so a
    # batch takes about as long as one track (on the GPU).
    batch_tracks: int = 32
    iterations: int = 150
    lr: float = 0.1
    weight_mask: float = 1.0
    # |SDF| at the points, robust (Charbonnier) below lidar_robust_m. The
    # returns of enclosing_classes need only lie inside the box: a person's
    # box encloses arms and legs, and pulling its faces onto the front
    # surface's returns put it 0.2 m behind them (radially, on nuScenes).
    weight_lidar_per_m: float = 2.0
    lidar_robust_m: float = 0.05
    enclosing_classes: list[str] = Field(default_factory=lambda: ["pedestrian"])
    # A weak pull of log size to the class's mean size (l, w, h; the
    # nuScenes means CenterPoint's anchors use), sigma in log units.
    weight_size_prior: float = 0.01
    size_prior_sigma: float = 0.25
    size_prior_m: dict[str, list[float]] = Field(
        default_factory=lambda: {k: list(v) for k, v in CLASS_MEAN_SIZE_M.items()}
    )
    weight_offset: float = 0.01
    offset_sigma_m: float = 0.3
    min_size_m: float = 0.1
    max_size_m: float = 20.0

    # Heading (slf.py): Phase 3's plus a correction fit with the shape, for
    # tracks of fit_yaw_classes (an elongated footprint's silhouette says
    # which way it points; a pedestrian's doesn't). A parked vehicle's one
    # box gets one angle; any other track's correction is piecewise linear in
    # time between knots at most yaw_knot_spacing_s apart (null: one angle per
    # track). Adam steps it at yaw_lr (radians), it is clamped to
    # ±max_yaw_correction_deg, and weak priors pull each knot to zero
    # (yaw_prior_sigma_deg) and neighbouring knots together
    # (yaw_step_sigma_deg). Measurements: docs/label_refinement_measurements.md.
    fit_yaw_classes: list[str] = Field(
        default_factory=lambda: ["car", "truck", "bus", "bicycle", "motorcycle"]
    )
    yaw_knot_spacing_s: Optional[float] = Field(default=2.0, gt=0)
    yaw_lr: float = Field(default=0.02, gt=0)
    weight_yaw_prior: float = Field(default=0.01, ge=0)
    yaw_prior_sigma_deg: float = Field(default=10.0, gt=0)
    yaw_step_sigma_deg: float = Field(default=5.0, gt=0)
    max_yaw_correction_deg: float = Field(default=30.0, ge=0, le=90)

    # A fit replaces Phase 3's size only if it explains the masks better than
    # Phase 3's box by at least min_silhouette_gain (the drop in the mean
    # 1 − IoU over the views): where Phase 3's box already matches them, the
    # fit mostly shrinks a full-size box to masks drawn tight
    # (docs/label_refinement_measurements.md). A pedestrian's masks are a few
    # pixels wide and its LiDAR returns a sliver, so its fit is kept whatever
    # the gain: the prior gives the depth and width neither sees. Every fit
    # also needs the median |SDF| at its points and its silhouette residual
    # at most these, against masks of another object.
    min_silhouette_gain: float = 0.15
    min_silhouette_gain_by_class: dict[str, float] = Field(
        default_factory=lambda: {"pedestrian": -1.0}
    )
    max_residual_silhouette: float = 0.8
    max_residual_lidar_m: float = 0.3
    # OpenBox's too-large gate (wato_common.geometry.objects.ClassSizeGate)
    # on the fitted box, against the track's class: a fit with a side over
    # max_ratio x the class's mean keeps Phase 3's box. SLF bounds a shape by
    # its learned shape space, which isn't implemented here, so only
    # max_size_m bounds the fit, and a mask of something else stretches it
    # there: on the VLS-128 drive a storefront 95 m away that YOLO called a
    # bus became a 20 m box. null disables it. Measurements:
    # docs/label_refinement_measurements.md, "SLF size gate".
    size_gate: ClassSizeGate = Field(default_factory=ClassSizeGate)


class ComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: FramesConfig = Field(default_factory=FramesConfig)
    parked: ParkedConfig = Field(default_factory=ParkedConfig)
    moving: MovingConfig = Field(default_factory=MovingConfig)
    estimate: EstimateConfig = Field(default_factory=EstimateConfig)
    slf: SlfConfig = Field(default_factory=SlfConfig)
    # Opt-in (max_ratio null: off). OpenBox's too-large gate
    # (wato_common.geometry.objects.ClassSizeGate) on each frame's box,
    # against the track's class: a frame whose box fails gives no points to a
    # parked track's pool, no box to the size percentile and no SLF view; a
    # track with no frame passing keeps every frame. The pooled box has its
    # own gate (parked.size_gate). proposal_generation's gate already keeps
    # such boxes out of tracks. This one judges boxes already lowered to the
    # ground, and on nuScenes 0061 it, with the pool gate, only took real
    # trucks' tall frames: truck IoU 0.48 -> 0.20
    # (docs/label_refinement_measurements.md, "Size gate").
    size_gate: ClassSizeGate = Field(
        default_factory=lambda: ClassSizeGate(max_ratio=None)
    )


def load_config(path: str) -> ComponentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    section = data.get("label_refinement", data)
    cfg = ComponentConfig.model_validate(section)
    here = os.path.dirname(path)
    if cfg.estimate.noise:
        cfg.estimate.noise = os.path.join(here, cfg.estimate.noise)
    return cfg
