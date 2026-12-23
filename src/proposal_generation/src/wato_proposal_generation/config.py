"""Pydantic config for proposal_generation, sourced from proposal_generation.yaml."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from wato_common.geometry.objects import ClassSizeGate


class FramesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The LiDAR lidar_preprocessing's frame_sync anchored frames on. No
    # artifact records it, so it is restated here; a run fails when it doesn't
    # match how the chunk's frames were grouped.
    canonical_lidar: Optional[str] = None


class LidarMosConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Step F clusters become proposals only past these gates
    # (docs/lidar_preprocessing_measurements.md, "Step F against ground truth").
    min_motion_score: float = 1.0
    min_n_sources: int = 2
    max_frac_persistent: float = 0.5
    # A cluster takes a class only when this fraction of its points carry a
    # lifted label; below it cls is None.
    min_labeled_fraction: float = 0.3
    # Shape gates, on the median box of the cluster's Step F track
    # (track_hint_id). A track longer than this many widths is wall-shaped: a
    # strip of structure whose visible part slid as the ego passed (LISO's
    # length/width limit; ~20% of WATO's gated tracks,
    # docs/proposal_generation_measurements.md). Pedestrians and cyclists sit
    # well under it.
    max_aspect_ratio: float = 4.0
    # A row no lifted label classes is dropped when its track is smaller than
    # these (LISO's floors). A pedestrian is smaller, so a classed row keeps
    # its box; 0 disables.
    min_footprint_m2: float = 0.35
    min_volume_m3: float = 0.5


class ScanRefinementConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # SAL Appendix A.1/Table A.1's six density thresholds, in published order.
    # Interpreting them as Euclidean XYZ radii in metres is an implementation
    # choice: the paper does not name the metric, units, or DBSCAN backend.
    radii_m: tuple[float, ...] = (1.2488, 0.8136, 0.6952, 0.594, 0.4353, 0.3221)
    # SAL does not report this. Five is the standard sklearn DBSCAN default;
    # each point counts itself. It is configurable, not a claimed SAL value.
    min_samples: int = Field(default=5, ge=1)
    # Strictly greater, as in SAL. A failed match keeps the ORIGINAL seed.
    min_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    # Disable for an original-support ablation, without largest-group cleanup.
    enabled: bool = True

    @field_validator("radii_m")
    @classmethod
    def valid_radii(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("radii_m must contain finite, positive radii")
        return values


class VerificationConfig(BaseModel):
    """Does a distinct LiDAR segment back a lifted instance in this frame?

    The bank is the refinement section's (its radii and min_samples), built
    whatever support_method is. At each scale, the cluster with the best IoU
    against the instance's seed (its candidate claims) is tested; the instance
    is verified when some scale passes both tests. Recorded on the lifted
    rows (lidar_verified) and in proposal_refinement.parquet; geometry is
    unchanged. docs/research/lidar_verified_lifting.md.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # SAL Appendix A.1: a lifted mask matches a scan cluster at IoU strictly
    # above 0.5.
    min_iou: float = Field(default=0.5, ge=0.0, le=1.0)
    # FGR (ICRA 2021) Sec. 3.1 theta_seg: a component with less than this
    # share of its points inside the 2D box frustum belongs to another object
    # (a hedge strip, a wall, the tree line behind).
    min_containment: float = Field(default=0.8, ge=0.0, le=1.0)
    # The other half of containment (sight.py): the lifted box seen by the
    # camera must match its mask's rectangle at an IoU above this (Find n'
    # Propagate's score, PASCAL VOC's threshold), or the detector's box that
    # does must hold its returns. null: not asked, and no mask is read.
    min_mask_iou: Optional[float] = Field(default=0.5, ge=0.0, le=1.0)
    # Multi-frame clustering (CPD, CVPR 2024, Sec. 3.1; n = 5 there): the
    # bank clusters the frame's non-ground rows together with the static
    # (Step B ~dynamic_mask), non-ground returns of this many frames before
    # and after it, then judges every cluster on the frame's own rows
    # (scan_refinement.restrict). One scan gives a parked car 40 m away about
    # as few returns as a hedge piece, and a hedge DBSCAN splits into pieces
    # that each fit inside a car's frustum; pooled, the hedge is one segment
    # reaching past the frustum. 0: the frame alone (the default, and
    # nuScenes'); the WATO profile uses 5. Measured with 5: fewer false tracks
    # on nuScenes 0061 and in WATO's parking lots, at 2-10 s a WATO frame
    # (docs/research/lidar_verified_lifting.md, "Parking lots").
    aggregate_frames: int = Field(default=0, ge=0)
    # CPD's voxel sampling of the pooled frames before DBSCAN
    # (cpd/unsupervised_core/outline_utils.py voxel_sampling: 0.1 m, the last
    # point per voxel), applied to the neighbours' returns only: the frame's
    # rows are judged one by one. It keeps the pooled bank the same density
    # on a dense LiDAR as on a sparse one; 11 VLS-128 scans pooled whole need
    # a 19-32 GiB neighbour-pair list (docs/lidar_preprocessing_measurements.md,
    # "VLS-128"). 0: every return. Unused without aggregate_frames.
    aggregate_voxel_m: float = Field(default=0.1, ge=0.0, allow_inf_nan=False)


class DeformableHdbscan(BaseModel):
    """The hdbscan package's arguments; min_samples is that package's count
    (neighbours besides the point; scikit-learn's HDBSCAN counts the point)."""

    model_config = ConfigDict(extra="forbid")

    min_cluster_size: int = Field(default=3, ge=2)
    min_samples: int = Field(default=1, ge=1)
    cluster_selection_epsilon: float = Field(default=0.5, ge=0)


class DeformableConfig(BaseModel):
    """OpenBox's per-frame cleanup of a deformable class's support before
    its box is fit and gated (deformable.py). Defaults are OpenBox's release
    values (boxgen/configs/waymo.yaml, ``deformable``)."""

    model_config = ConfigDict(extra="forbid")

    # OpenBox's [person, bicycle] in this taxonomy; [] turns the cleanup off.
    classes: list[str] = Field(default_factory=lambda: ["pedestrian", "bicycle"])
    hdbscan: DeformableHdbscan = Field(default_factory=DeformableHdbscan)
    # Fewer points are not clustered, only outlier-filtered.
    min_points_for_clustering: int = Field(default=10, ge=1)
    # Outlier removal's neighbour count is the point count // this.
    outlier_neighbour_fraction: int = Field(default=2, ge=1)
    outlier_std_ratio: float = Field(default=2.0, gt=0)
    # A gated box is then at least the class's mean (size_gate.class_size_m)
    # and stands on the ground, as OpenBox's (gen_bbox, refine_z_deform): its
    # cleaned support is the visible part of a person. It keeps its own top
    # where that is over the mean height (OpenBox: the mean).
    # Applies to every box fit under these classes: lifted, a camera-classed
    # Step F box, a lidar_mos + lifted pair.
    extend_to_class_mean: bool = True


class LiftedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Keep the two algorithms selectable for frozen-input comparisons. This
    # chooses support before the same existing box postfilters are applied.
    # SAL remains opt-in: the frozen nuScenes comparison currently loses
    # proposal precision/recall (docs/research/sal_scan_cluster_refinement.md).
    # verified_clusters (opt-in, needs verification): a verified instance's
    # support is the scan cluster its verdict names (SAL replacement); any
    # other instance keeps largest_group, never the original seed.
    support_method: Literal["scan_clusters", "largest_group", "verified_clusters"] = (
        "largest_group"
    )
    refinement: ScanRefinementConfig = Field(default_factory=ScanRefinementConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    # Resolve ownership only after independent 3D refinement and box gates.
    # SAL-4D Appendix A.1.1 uses strict IoM > 0.5. Here support size ranks
    # hypotheses within one frame; temporal volume is not accumulated.
    max_support_iom: float = Field(default=0.5, ge=0.0, le=1.0)
    # Only the legacy largest_group method reads these fields.
    cluster_radius_m: float = Field(default=2.0, gt=0)
    cluster_radius_by_class_m: dict[str, float] = Field(default_factory=dict)
    # Points higher than this above the ground grid are left out of the box,
    # per class (CPD's vehicle window stops at 3 m): bleed onto a pole or wall
    # behind a car made car boxes 3.3 m tall at p90 on WATO. Without a ground
    # grid, height is over the refined support's lowest point. This is a box
    # postfilter, applied AFTER SAL matching; it never changes the seed IoU.
    max_height_m: dict[str, float] = Field(default_factory=dict)
    # A pedestrian's or bicycle's support is cut to OpenBox's largest HDBSCAN
    # cluster and then its statistical inliers, before ownership, the box fit
    # and the size gate: bleed past a narrow mask is a large share of it.
    deformable: DeformableConfig = Field(default_factory=DeformableConfig)
    # A box with at least this share of its BEV footprint inside a same-class
    # box with more points in the frame is dropped (DetZero's nested-box
    # filter): a car hidden behind another is boxed on its occluder's edge
    # returns, at the occluder's depth (docs/proposal_generation_measurements.md,
    # "Occlusion"), so point count, not depth, tells them apart. > 1 disables.
    max_nested_fraction: float = 0.3
    # A box with at least fragment_min_fraction of its points within
    # fragment_radius_m of the points of a box with at least
    # fragment_min_ratio times as many is dropped, whatever either's class: a
    # small mask beside a big one claims a few of the big object's edge
    # points (thin "car" columns beside a car, docs/tracking_measurements.md
    # "Duplicate tracks"). min_fraction > 1 disables.
    fragment_radius_m: float = 0.3
    fragment_min_fraction: float = 0.8
    fragment_min_ratio: float = 5.0
    # Fewer points than this in a frame: no box.
    min_points: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def verified_clusters_need_verification(self) -> "LiftedConfig":
        if self.support_method == "verified_clusters" and not self.verification.enabled:
            raise ValueError(
                "support_method verified_clusters needs verification.enabled"
            )
        return self


class BoxFitConfig(BaseModel):
    """How a box is fit to a camera-classed support (a lifted instance's, a
    lidar_mos + lifted pair's union): wato_common.tracking.fit_bev_box."""

    model_config = ConfigDict(extra="forbid")

    # Zhang et al.'s L-shape closeness criterion for these classes, as
    # Autoware's shape_estimation and the car's spatial_association fit
    # vehicles; the minimum-area rectangle for any other. On a car seen from
    # one corner the minimum-area rectangle ties its true heading with the
    # L's diagonal (docs/proposal_generation_measurements.md, "L-shape fit").
    # The size gate judges the box this fit emits.
    closeness_classes: list[str] = Field(
        default_factory=lambda: ["car", "truck", "bus"]
    )

    def criterion(self, cls: Optional[str]) -> str:
        return "closeness" if cls in self.closeness_classes else "area"


class FusionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A lidar_mos and a lifted box are one object when they share this many
    # LiDAR points in the frame, and this fraction of the smaller one's; a
    # fusion_detector box joins an object by the same rule.
    min_shared_points: int = 5
    min_shared_fraction: float = 0.3


class FusionDetectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Propose detection_3d's BEVFusion boxes (detector.py). Off: the stage
    # needs no detections_3d and its output is what it was without them.
    enabled: bool = False
    # Lower boxes are not proposed: the car's confidence_threshold (wato_monorepo
    # bevfusion params.yaml), a deployment choice, not a calibrated one.
    min_score: float = Field(default=0.08, ge=0.0, le=1.0)
    # A box centred this close (XY, the model's input frame) to its origin is
    # dropped: the car's ego_suppression_radius, against self-detections and
    # zero-position outputs.
    ego_suppression_radius_m: float = Field(default=2.5, ge=0.0)
    # The model's classes proposed, and their name in the pipeline's taxonomy.
    # Others (trailer, construction_vehicle, barrier, traffic_cone) stay in
    # detections_3d only, not relabelled.
    class_map: dict[str, str] = Field(
        default_factory=lambda: {
            c: c for c in ("car", "truck", "bus", "motorcycle", "bicycle", "pedestrian")
        }
    )
    # An unmatched detector can add recall. Matched detections supply
    # provenance only, preserving the other sources' box/class/score/support.
    add_unmatched: bool = True
    # New objects need the existing tracker's detector birth confidence and
    # actual non-ground returns. Low-score raw detections remain auditable.
    unmatched_min_score: float = Field(default=0.6, ge=0.0, le=1.0)
    unmatched_min_points: int = Field(default=5, ge=1)


class ComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames: FramesConfig = Field(default_factory=FramesConfig)
    lidar_mos: LidarMosConfig = Field(default_factory=LidarMosConfig)
    lifted: LiftedConfig = Field(default_factory=LiftedConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    fusion_detector: FusionDetectorConfig = Field(default_factory=FusionDetectorConfig)
    # OpenBox's too-large gate (wato_common.geometry.objects.ClassSizeGate) on
    # every box fit to points under a camera class: a lifted box (before it
    # owns points or suppresses another), a Step F box a camera vote classed,
    # and a lidar_mos + lifted pair's union (not paired when it fails). Not
    # on detector boxes, which are no point fits. A support bled onto the
    # wall or the car row behind made 10-40 m "car" and "truck" boxes on
    # WATO's VLS-128 (docs/proposal_generation_measurements.md, "Size gate").
    size_gate: ClassSizeGate = Field(default_factory=ClassSizeGate)
    box_fit: BoxFitConfig = Field(default_factory=BoxFitConfig)


def load_config(path: str) -> ComponentConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    section = data.get("proposal_generation", data)
    return ComponentConfig.model_validate(section)
