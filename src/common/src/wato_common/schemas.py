"""Pydantic + pyarrow schemas for the artifacts the pipeline produces.

Components serialize to Parquet using the field names defined here.  The artifact
tree is the source of truth for pipeline metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Ingest — bag / chunk / sensor tables.
# ---------------------------------------------------------------------------


class BagMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bag_id: str
    source_path: str
    duration_s: float
    storage_type: str = "sqlite3"  # rosbag2 storage backend (detected from the bag)
    topics: dict[str, int] = Field(description="topic_name -> message count")
    topic_types: dict[str, str] = Field(
        default_factory=dict, description="topic_name -> message type"
    )
    vehicle: Optional[str] = None
    calibration_version: Optional[str] = None
    recording_date: Optional[str] = None


class ChunkRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    t_start_ns: int
    t_end_ns: int
    t_overlap_start_ns: int
    t_overlap_end_ns: int


CHUNK_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("t_start_ns", pa.int64()),
        pa.field("t_end_ns", pa.int64()),
        pa.field("t_overlap_start_ns", pa.int64()),
        pa.field("t_overlap_end_ns", pa.int64()),
    ]
)


class CameraFrameRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    cam_id: str
    camera_seq: int
    image_path: str
    header_timestamp_ns: int
    record_timestamp_ns: int
    width: int
    height: int
    encoding: str
    is_compressed: bool
    valid: bool = True
    drop_reason: Optional[str] = None


CAMERA_FRAMES_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("cam_id", pa.string()),
        pa.field("camera_seq", pa.int64()),
        pa.field("image_path", pa.string()),
        pa.field("header_timestamp_ns", pa.int64()),
        pa.field("record_timestamp_ns", pa.int64()),
        pa.field("width", pa.int64()),
        pa.field("height", pa.int64()),
        pa.field("encoding", pa.string()),
        pa.field("is_compressed", pa.bool_()),
        pa.field("valid", pa.bool_()),
        pa.field("drop_reason", pa.string()),
    ]
)


class LidarSweepRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    lidar_id: str
    # Unique within the chunk across ALL LiDARs (numbered in record order), so
    # (bag_id, chunk_id, sweep_id) names one sweep on a multi-LiDAR rig too.
    sweep_id: int
    lidar_path: str
    header_timestamp_ns: int
    record_timestamp_ns: int
    num_points: int
    has_ring: bool
    has_intensity: bool
    has_point_time: bool
    min_range_m: float
    max_range_m: float
    valid: bool = True
    drop_reason: Optional[str] = None


LIDAR_SWEEPS_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("lidar_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("lidar_path", pa.string()),
        pa.field("header_timestamp_ns", pa.int64()),
        pa.field("record_timestamp_ns", pa.int64()),
        pa.field("num_points", pa.int64()),
        pa.field("has_ring", pa.bool_()),
        pa.field("has_intensity", pa.bool_()),
        pa.field("has_point_time", pa.bool_()),
        pa.field("min_range_m", pa.float64()),
        pa.field("max_range_m", pa.float64()),
        pa.field("valid", pa.bool_()),
        pa.field("drop_reason", pa.string()),
    ]
)


class PoseRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    timestamp_ns: int
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    world_T_ego_flat: list[float] = Field(description="row-major 4x4")
    source: str
    valid: bool = True
    # Why the stretch from this sample to the next can't be interpolated
    # across: pose_gap_<ms>ms | pose_jump_<mps>mps; None = trusted (and always
    # None on the last sample).  Set by ingest from pose_requirements; read by
    # wato_common.pose_lookup, which every component uses to look poses up.
    interval_drop_reason: Optional[str] = None


POSES_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("timestamp_ns", pa.int64()),
        pa.field("x", pa.float64()),
        pa.field("y", pa.float64()),
        pa.field("z", pa.float64()),
        pa.field("qx", pa.float64()),
        pa.field("qy", pa.float64()),
        pa.field("qz", pa.float64()),
        pa.field("qw", pa.float64()),
        pa.field("world_T_ego_flat", pa.list_(pa.float64(), 16)),
        pa.field("source", pa.string()),
        pa.field("valid", pa.bool_()),
        pa.field("interval_drop_reason", pa.string()),
    ]
)


class FrameIndexRow(BaseModel):
    """One row per (sweep_id, cam_id); format: wato_common.artifacts.frame_index."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str
    bag_id: str
    chunk_id: str
    sweep_id: int
    lidar_id: str
    lidar_path: str
    reference_timestamp_ns: int

    cam_id: str
    image_path: Optional[str] = None
    camera_seq: Optional[int] = None
    camera_timestamp_ns: Optional[int] = None
    camera_offset_ms: Optional[float] = None
    valid_camera: bool = False
    camera_drop_reason: Optional[str] = None

    # Whether the SWEEP's time (reference_timestamp_ns) has a trusted pose.
    # No pose is stored: consumers read camera frames, each posed at its own
    # time, through wato_common.artifacts.frame_index.
    valid_pose: bool = False
    # Why valid_pose is False: no_pose_samples | outside_pose_span |
    # pose_gap_<ms>ms | pose_jump_<mps>mps.  Null when valid_pose is True.
    pose_drop_reason: Optional[str] = None

    calibration_path: Optional[str] = None


FRAME_INDEX_SCHEMA = pa.schema(
    [
        pa.field("frame_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("lidar_id", pa.string()),
        pa.field("lidar_path", pa.string()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("cam_id", pa.string()),
        pa.field("image_path", pa.string()),
        pa.field("camera_seq", pa.int64()),
        pa.field("camera_timestamp_ns", pa.int64()),
        pa.field("camera_offset_ms", pa.float64()),
        pa.field("valid_camera", pa.bool_()),
        pa.field("camera_drop_reason", pa.string()),
        pa.field("valid_pose", pa.bool_()),
        pa.field("pose_drop_reason", pa.string()),
        pa.field("calibration_path", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# lidar_preprocessing artifacts.
# ---------------------------------------------------------------------------


class ProcessedSweepMeta(BaseModel):
    """One row per processed sweep written by lidar_preprocessing.

    `valid=False` rows record sweeps that ingest delivered but
    lidar_preprocessing failed to process — they let downstream stages
    distinguish "sweep dropped due to error" from "sweep never existed".

    `n_points_ground` and the `world_*` bbox columns are populated by Step A
    (deskew) so Steps B (classify) and C (ground) can plan their work
    without re-scanning every NPZ.  They're 0 / NaN for `valid=False` rows.
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    sweep_id: int
    lidar_id: str
    reference_timestamp_ns: int
    n_points_total: int
    n_points_static: int
    n_points_dynamic: int
    n_points_ground: int = 0
    world_path: str
    dynamic_mask_path: str
    has_intensity: bool
    # Per-point times were applied: the sweep's own time field, or times
    # synthesized from azimuth.  False = every point got the header pose.
    deskewed: bool
    valid: bool = True
    drop_reason: Optional[str] = None
    world_xmin: Optional[float] = None
    world_xmax: Optional[float] = None
    world_ymin: Optional[float] = None
    world_ymax: Optional[float] = None
    world_zmin: Optional[float] = None
    world_zmax: Optional[float] = None
    # SAM4D-style canonical-frame grouping: sweeps from different lidars whose
    # reference_timestamp_ns falls within the configured tolerance of a
    # canonical-lidar sweep share that sweep's frame_id.  Single-lidar bags
    # (canonical_lidar=None in config) just get frame_id = sweep ordinal.
    # Nullable: orphan sweeps outside any window are None.
    frame_id: Optional[int] = None


PROCESSED_SWEEPS_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("lidar_id", pa.string()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("n_points_total", pa.int64()),
        pa.field("n_points_static", pa.int64()),
        pa.field("n_points_dynamic", pa.int64()),
        pa.field("n_points_ground", pa.int64()),
        pa.field("world_path", pa.string()),
        pa.field("dynamic_mask_path", pa.string()),
        pa.field("has_intensity", pa.bool_()),
        pa.field("deskewed", pa.bool_()),
        pa.field("valid", pa.bool_()),
        pa.field("drop_reason", pa.string()),
        pa.field("world_xmin", pa.float64()),
        pa.field("world_xmax", pa.float64()),
        pa.field("world_ymin", pa.float64()),
        pa.field("world_ymax", pa.float64()),
        pa.field("world_zmin", pa.float64()),
        pa.field("world_zmax", pa.float64()),
        pa.field("frame_id", pa.int64()),
    ]
)


class ChunkSummaryRow(BaseModel):
    """One-row chunk-level rollup of lidar_proc_index plus runtime stats.

    Lets downstream stages spot pathological chunks (high invalid rate,
    cache auto-disabled, no ground returns) without iterating every sweep
    row in lidar_proc_index.parquet.
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    n_sweeps_total: int
    n_sweeps_valid: int
    n_sweeps_invalid: int
    n_points_total: int
    n_points_static: int
    n_points_dynamic: int
    n_points_ground: int
    n_dropped_dynamic_ground: int
    cache_auto_disabled: bool
    estimated_cache_bytes: int
    ground_status: str  # "ok" | "skipped_no_ground_mask" | "empty"
    # Dynamic candidates Step B's filter removed: too small a cluster in their
    # frame, then (of the rest) too persistent a voxel. None on chunks written
    # before the filter existed.
    n_filter_cluster_dropped: Optional[int] = None
    n_filter_persistence_dropped: Optional[int] = None
    # Step F motion-proposal stats — None until `proposals` has run on the
    # chunk (it rewrites this row in place after Step B/C wrote it).
    # n_points_proposal: points with any source bit set (the recall union).
    # n_clusters_moving: clusters with motion_score > 1 (Chen's criterion).
    n_points_proposal: Optional[int] = None
    n_clusters: Optional[int] = None
    n_clusters_moving: Optional[int] = None


CHUNK_SUMMARY_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("n_sweeps_total", pa.int64()),
        pa.field("n_sweeps_valid", pa.int64()),
        pa.field("n_sweeps_invalid", pa.int64()),
        pa.field("n_points_total", pa.int64()),
        pa.field("n_points_static", pa.int64()),
        pa.field("n_points_dynamic", pa.int64()),
        pa.field("n_points_ground", pa.int64()),
        pa.field("n_dropped_dynamic_ground", pa.int64()),
        pa.field("cache_auto_disabled", pa.bool_()),
        pa.field("estimated_cache_bytes", pa.int64()),
        pa.field("ground_status", pa.string()),
        pa.field("n_filter_cluster_dropped", pa.int64()),
        pa.field("n_filter_persistence_dropped", pa.int64()),
        pa.field("n_points_proposal", pa.int64()),
        pa.field("n_clusters", pa.int64()),
        pa.field("n_clusters_moving", pa.int64()),
    ]
)


# ---------------------------------------------------------------------------
# lidar_preprocessing Step F — motion proposals (per-frame clusters).
# ---------------------------------------------------------------------------


class MotionClusterRow(BaseModel):
    """One row per moving-object proposal cluster in motion_clusters.parquet.

    Recall-oriented and false-positive tolerant: nothing is dropped on motion
    evidence. Every row carries soft features (motion_score, track_life,
    n_sources, frac_seg_dynamic, frac_persistent) for downstream stages to
    threshold. Box columns follow ProposalRow's cx/cy/cz/w/l/h/heading so a
    cluster maps 1:1 onto a proposal (provenance "lidar_mos").

    track_hint_id is chunk-local and NOT an identity — it is the geometry-only
    track the motion score was computed on. The tracking component re-tracks
    proposals and must not reuse it.
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    frame_id: int
    reference_timestamp_ns: int
    sweep_ids: str  # JSON list[int] — the sweeps fused into this frame
    cluster_id: int  # unique within the chunk; matches motion_proposals.npz
    track_hint_id: int
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame, undirected (mod pi)
    n_points: int  # seed + attached points
    n_seed_points: int
    source_bits: int  # OR of member points' source bits
    n_sources: int  # popcount of source_bits, excluding BOX_FILL
    frac_seg_dynamic: float  # fraction of members the seg method called dynamic
    frac_persistent: float  # fraction of members in long-occupied voxels
    track_life: int  # frames in this cluster's track
    net_displacement_m: float  # BEV, smoothed first → last of the track
    motion_score: float  # net_displacement_m / max side (Chen: moving if > 1)
    box_filled: bool


MOTION_CLUSTER_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("frame_id", pa.int64()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("sweep_ids", pa.string()),
        pa.field("cluster_id", pa.int64()),
        pa.field("track_hint_id", pa.int64()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("n_points", pa.int64()),
        pa.field("n_seed_points", pa.int64()),
        pa.field("source_bits", pa.int64()),
        pa.field("n_sources", pa.int64()),
        pa.field("frac_seg_dynamic", pa.float64()),
        pa.field("frac_persistent", pa.float64()),
        pa.field("track_life", pa.int64()),
        pa.field("net_displacement_m", pa.float64()),
        pa.field("motion_score", pa.float64()),
        pa.field("box_filled", pa.bool_()),
    ]
)


# ---------------------------------------------------------------------------
# Downstream component artifacts.
# ---------------------------------------------------------------------------


@dataclass
class Box3D:
    """In-memory 3D box helper.  Not serialized to Parquet directly — downstream
    rows use flat cx/cy/cz/w/l/h/heading columns instead."""

    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame


# ---------------------------------------------------------------------------
# perception_2d — masklets (per-camera instance, temporally associated).
# ---------------------------------------------------------------------------


class MaskletRow(BaseModel):
    """One row per tracklet-camera instance produced by perception_2d.

    frames_present and supporting_masklet_ids are JSON-encoded lists so they
    round-trip cleanly through Parquet without native list-column handling.
    """

    model_config = ConfigDict(extra="forbid")

    masklet_id: str
    bag_id: str
    chunk_id: str
    cam_id: str  # camera name, e.g. "CAM_FRONT"
    cls: str  # canonical taxonomy class
    score: float
    frames_present: str  # JSON list[int] — camera_seq values where mask is present
    mask_path: str  # path to directory of per-frame mask PNG files
    # Unused: rows written before masklet_embeddings.npz name a per-masklet
    # mean embedding here; nothing reads it.
    dino_feature_path: Optional[str] = None
    # detector + SAM2 fields
    raw_phrase: str = ""  # raw detector label before canonicalisation
    det_score: float = 0.0  # detector (× SAM2 mask) confidence
    discovery_score: float = 0.0  # detector / Florence-2 confidence
    centroid_depth_m: float = 0.0  # not populated yet
    tracker_backend: str = "sam2"  # tracker that produced this masklet
    mask_semantics: str = "independent"  # overlapping per-object claims


MASKLET_SCHEMA = pa.schema(
    [
        pa.field("masklet_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("cam_id", pa.string()),
        pa.field("cls", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("frames_present", pa.string()),
        pa.field("mask_path", pa.string()),
        pa.field("dino_feature_path", pa.string()),
        pa.field("raw_phrase", pa.string()),
        pa.field("det_score", pa.float64()),
        pa.field("discovery_score", pa.float64()),
        pa.field("centroid_depth_m", pa.float64()),
        pa.field("tracker_backend", pa.string()),
        pa.field("mask_semantics", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# perception_2d — metric depth (Depth Anything V2 disparity fit to LiDAR).
# ---------------------------------------------------------------------------


class DepthFrameRow(BaseModel):
    """Per-frame metadata for the depth_2d artifact (the actual arrays live in npz).

    fit_status: 0=ok, 1=fell back to a prior frame's fit, 2=fit failed entirely.
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    cam_id: str
    frame_seq: int
    disp_scale: float  # 1 / d_lidar = disp_scale * disparity + disp_shift
    disp_shift: float
    n_anchors: int  # (d_lidar, disparity) pairs before RANSAC
    n_inliers: int  # RANSAC inliers
    rmse_inliers_m: float
    fit_status: int


DEPTH_FRAME_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("cam_id", pa.string()),
        pa.field("frame_seq", pa.int64()),
        pa.field("disp_scale", pa.float64()),
        pa.field("disp_shift", pa.float64()),
        pa.field("n_anchors", pa.int64()),
        pa.field("n_inliers", pa.int64()),
        pa.field("rmse_inliers_m", pa.float64()),
        pa.field("fit_status", pa.int32()),
    ]
)


# ---------------------------------------------------------------------------
# semantic_lifting — per-sweep diagnostics (actual labels in npz).
# ---------------------------------------------------------------------------


class LiftedStatsRow(BaseModel):
    """One row per sweep in lifted_stats.parquet."""

    model_config = ConfigDict(extra="forbid")

    sweep_id: int
    bag_id: str
    chunk_id: str
    n_points_total: int
    n_points_labeled: int
    # Non-ground points inside a mask in at least one camera, before the
    # visibility test (ground is never labeled).
    n_points_in_any_mask: int
    # Of those, points the visibility test rejected in every such camera
    # (= n_points_in_any_mask - n_points_labeled).
    n_points_failed_visibility: int
    # Labeled points with at least one camera voting another class.
    n_points_disagreement: int
    mean_confidence_labeled: float
    # Paired camera frames with masklets and a depth artifact.
    n_cameras_used: int


class LiftedInstanceRow(BaseModel):
    """One row per lifted instance (an object's masklets merged across
    cameras) in lifted_instances.parquet, for every instance with retained
    candidate support, including zero provisional ownership."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str  # the smallest masklet_id among its masklets
    bag_id: str
    chunk_id: str
    cls: str
    masklet_ids: str  # JSON list[str], sorted
    cam_ids: str  # JSON list[str], sorted, distinct
    n_points_labeled: int  # candidate support summed over the chunk's sweeps
    n_sweeps: int  # sweeps with at least one retained candidate point


LIFTED_INSTANCES_SCHEMA = pa.schema(
    [
        pa.field("instance_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("cls", pa.string()),
        pa.field("masklet_ids", pa.string()),
        pa.field("cam_ids", pa.string()),
        pa.field("n_points_labeled", pa.int64()),
        pa.field("n_sweeps", pa.int64()),
    ]
)


LIFTED_STATS_SCHEMA = pa.schema(
    [
        pa.field("sweep_id", pa.int64()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("n_points_total", pa.int64()),
        pa.field("n_points_labeled", pa.int64()),
        pa.field("n_points_in_any_mask", pa.int64()),
        pa.field("n_points_failed_visibility", pa.int64()),
        pa.field("n_points_disagreement", pa.int64()),
        pa.field("mean_confidence_labeled", pa.float64()),
        pa.field("n_cameras_used", pa.int64()),
    ]
)


# ---------------------------------------------------------------------------
# detection_3d — a learned 3D detector's boxes (one per frame × box).
# ---------------------------------------------------------------------------


class Detection3DRow(BaseModel):
    """One row per box a learned 3D detector returned for one frame.

    A frame is lidar_preprocessing's frame_sync group, keyed on its reference
    sweep as ProposalRow is. Every box the model returned is kept, whatever
    its score or class: thresholds belong to the consumer
    (proposal_generation), so they change without re-running the GPU stage.

    The box is stored twice: in the world frame in the pipeline's convention
    (centre; l along heading, which is directed: the model predicts a front),
    and exactly as the model returned it in its input frame (model_*), whose
    pose is the frame row's world_T_model.
    """

    model_config = ConfigDict(extra="forbid")

    detection_id: str  # unique within the chunk
    bag_id: str
    chunk_id: str
    sweep_id: int  # the frame's reference sweep
    frame_id: Optional[int]  # lidar_proc_index's; None for an unmatched sweep
    reference_timestamp_ns: int  # the reference sweep's
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame, directed
    vx: float  # m/s, world frame: the model's velocity head
    vy: float
    class_id: int  # the model's class index
    cls: str  # the model's own name for class_id (detections_3d.CLASSES)
    score: float
    # As returned, in the model's input frame: the vendor decoder's position,
    # size and rotation, converted by wato_detection_3d.geometry.
    model_x: float
    model_y: float
    model_z: float
    model_w: float
    model_l: float
    model_h: float
    model_rot: float
    model_vx: float
    model_vy: float


DETECTION_3D_SCHEMA = pa.schema(
    [
        pa.field("detection_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("frame_id", pa.int64()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("vx", pa.float64()),
        pa.field("vy", pa.float64()),
        pa.field("class_id", pa.int64()),
        pa.field("cls", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("model_x", pa.float64()),
        pa.field("model_y", pa.float64()),
        pa.field("model_z", pa.float64()),
        pa.field("model_w", pa.float64()),
        pa.field("model_l", pa.float64()),
        pa.field("model_h", pa.float64()),
        pa.field("model_rot", pa.float64()),
        pa.field("model_vx", pa.float64()),
        pa.field("model_vy", pa.float64()),
    ]
)


class Detection3DFrameRow(BaseModel):
    """One row per frame detection_3d considered: run, or skipped and why.

    status "ok": the model ran on input_sweep_ids' points and one image per
    camera (camera_timestamps_ns, in the config's camera order); its boxes
    are the Detection3DRows of this sweep_id, possibly none. Any other
    status names why the frame was skipped (detail says more).
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    chunk_id: str
    sweep_id: int
    frame_id: Optional[int]
    reference_timestamp_ns: int
    status: str  # "ok" | "no_pose" | "missing_camera" | "no_points"
    detail: Optional[str] = None
    input_sweep_ids: str = "[]"  # JSON list[int]
    n_points: int = 0
    camera_timestamps_ns: str = "[]"  # JSON list[int]
    # JSON list of 16 floats, row-major: the model's input frame at the
    # reference time, in the world; "[]" unless status is "ok".
    world_T_model: str = "[]"


DETECTION_3D_FRAME_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("frame_id", pa.int64()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("status", pa.string()),
        pa.field("detail", pa.string()),
        pa.field("input_sweep_ids", pa.string()),
        pa.field("n_points", pa.int64()),
        pa.field("camera_timestamps_ns", pa.string()),
        pa.field("world_T_model", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# proposal_generation — 3D box proposals (one per frame × object × source).
# ---------------------------------------------------------------------------


class DetectorColumns(BaseModel):
    """The learned detector's box behind a row, as the model gave it (world
    frame; read and written as wato_common.artifacts.detector_box.DetectorBox).
    All null on a row no detector box joined.

    It is evidence beside the row's own box, which fusion takes from the
    motion / lifted sources where they saw the object.
    """

    model_config = ConfigDict(extra="forbid")

    det_source: Optional[str] = None  # the provenance it proposes under
    det_id: Optional[str] = None  # its Detection3DRow.detection_id
    det_cx: Optional[float] = None
    det_cy: Optional[float] = None
    det_cz: Optional[float] = None
    det_w: Optional[float] = None
    det_l: Optional[float] = None  # along det_heading, not the longer side
    det_h: Optional[float] = None
    det_heading: Optional[float] = None  # radians, directed
    det_vx: Optional[float] = None  # m/s
    det_vy: Optional[float] = None
    det_cls: Optional[str] = None  # the model's own name (detections_3d.CLASSES)
    det_score: Optional[float] = None


_DETECTOR_FIELDS = [
    pa.field("det_source", pa.string()),
    pa.field("det_id", pa.string()),
    pa.field("det_cx", pa.float64()),
    pa.field("det_cy", pa.float64()),
    pa.field("det_cz", pa.float64()),
    pa.field("det_w", pa.float64()),
    pa.field("det_l", pa.float64()),
    pa.field("det_h", pa.float64()),
    pa.field("det_heading", pa.float64()),
    pa.field("det_vx", pa.float64()),
    pa.field("det_vy", pa.float64()),
    pa.field("det_cls", pa.string()),
    pa.field("det_score", pa.float64()),
]


class ProposalRow(DetectorColumns):
    """One row per 3D box proposal for one object in one frame.

    A frame is lidar_preprocessing's frame_sync group: a canonical-LiDAR sweep
    plus the other LiDARs' sweeps matched to it (each sweep its own frame on a
    bag without a canonical LiDAR). sweep_id is the frame's reference sweep —
    the canonical LiDAR's, or the lone sweep of one frame_sync matched to no
    canonical sweep — so per-sweep joins key on sweep_id alone.

    Every source's proposals are rows, and so are fusion's: provenance
    "lidar_mos" (lidar_preprocessing Step F motion clusters; MotionClusterRow
    shares the box columns), "lifted" (a box around one semantic_lifting
    instance's points), "fusion_detector" (a detection_3d BEVFusion box, its
    geometry the model's), "lidar_detector" or "fused". (SLF fits shapes per
    track in label_refinement, not per frame here.) A fused row lists
    the source rows it merges in member_proposal_ids; source rows stay so each
    source's reliability can be measured. tracking reads the fused rows. A
    fusion_detector row, and a fused row it joined, also carry the model's box
    unconverted (DetectorColumns). List
    columns are JSON-encoded. The evidence columns at the end are null except
    on rows of the source that measures them.
    """

    model_config = ConfigDict(extra="forbid")

    proposal_id: str  # unique within the chunk
    bag_id: str
    chunk_id: str
    sweep_id: int  # the frame's reference sweep
    # lidar_proc_index's frame_id; None for a sweep matched to no canonical
    # sweep (MotionClusterRow writes -1 for those).
    frame_id: Optional[int]
    sweep_ids: str  # JSON list[int]: the frame's sweeps, sweep_id among them
    reference_timestamp_ns: int  # the reference sweep's
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    # Radians, world frame. lidar_mos rows keep MotionClusterRow's undirected
    # (mod pi) heading.
    heading: float
    # The pipeline's taxonomy (e.g. "car", "truck", "pedestrian"):
    # perception_2d's class carried by semantic_lifting, else on a
    # fusion_detector row (and a fused row it alone classes) the detector's,
    # mapped by proposal_generation's fusion_detector.class_map; None when
    # neither supports the box.
    cls: Optional[str]
    score: float
    # "lidar_mos" | "lifted" | "fusion_detector" | "lidar_detector" | "fused"
    provenance: str
    lidar_point_count: Optional[int] = (
        None  # total geometric support, including recovery
    )
    supporting_cam_ids: str = "[]"  # JSON list[str] of cam_id
    supporting_masklet_ids: str = "[]"  # JSON list[str] of masklet_id
    member_proposal_ids: str = "[]"  # JSON list[str]; fused rows only
    # lidar_mos evidence: the Step F cluster's MotionClusterRow features.
    motion_score: Optional[float] = None
    n_sources: Optional[int] = None
    frac_persistent: Optional[float] = None
    track_life: Optional[int] = None
    # lifted evidence: mean original seed confidence for scan refinement;
    # legacy largest-group cleanup averages its final labeled support.
    lift_confidence: Optional[float] = None
    # Original labeled returns retained in the final box support. Cluster-only
    # additions contribute geometry, not camera evidence. Null on other sources
    # and legacy proposals that predate scan refinement.
    lift_seed_point_count: Optional[int] = None
    # Whether a distinct LiDAR segment backs the instance in this frame
    # (proposal_generation's verification: SAL's best-IoU scan cluster > 0.5,
    # lying >= 0.8 inside the masks' 2D box frustum, FGR). Lifted rows only;
    # null when verification is off and on legacy proposals.
    lidar_verified: Optional[bool] = None
    # Whether the mask shows the thing the box is on (proposal_generation's
    # sight.py). Lifted rows whose segment verified only; null when it was not
    # asked or no posed image shows the instance.
    mask_agrees: Optional[bool] = None


PROPOSAL_SCHEMA = pa.schema(
    [
        pa.field("proposal_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("frame_id", pa.int64()),
        pa.field("sweep_ids", pa.string()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("cls", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("provenance", pa.string()),
        pa.field("lidar_point_count", pa.int64()),
        pa.field("supporting_cam_ids", pa.string()),
        pa.field("supporting_masklet_ids", pa.string()),
        pa.field("member_proposal_ids", pa.string()),
        pa.field("motion_score", pa.float64()),
        pa.field("n_sources", pa.int64()),
        pa.field("frac_persistent", pa.float64()),
        pa.field("track_life", pa.int64()),
        pa.field("lift_confidence", pa.float64()),
        pa.field("lift_seed_point_count", pa.int64()),
        pa.field("lidar_verified", pa.bool_()),
        pa.field("mask_agrees", pa.bool_()),
        *_DETECTOR_FIELDS,
    ]
)


# Helpers for JSON-encoded list fields.
def encode_str_list(values: list[str]) -> str:
    return json.dumps(values)


def decode_str_list(s: str) -> list[str]:
    return json.loads(s) if s else []


def encode_int_list(values: list[int]) -> str:
    return json.dumps(values)


def decode_int_list(s: str) -> list[int]:
    return json.loads(s) if s else []


# tracking — tracks over each chunk's fused proposals (bag-level files).
# ---------------------------------------------------------------------------


class TrackRow(DetectorColumns):
    """One row per (track, chunk, frame) in tracks.parquet: the fused proposal
    the track took in that chunk's frame.

    track_id is unique in the bag: a track is one object over every chunk it
    was linked across ("<chunk_id>-<n>", named after its first chunk). sweep_id
    and proposal_id are chunk_id's (every id restarts per chunk). Neighbouring
    chunks share 6 s, so an instant there can have one row per chunk; owned
    marks the row of the chunk that labels it, the chunk on its side of the
    shared span's midpoint (wato_common.chunk_spans), so a track has at most
    one owned row per instant. The box is the proposal's, as measured;
    label_refinement refines it. cls is the track's class (TrackSummaryRow),
    on every row. confident: LiDAR evidence backs this frame's box (a lidar_mos member, a LiDAR-verified
    lifted member, or a detector-only box scored to start a track); a lift
    without it may be boxed on whatever its mask's frustum hit first, so
    label_refinement takes a track's geometry from its confident frames. The
    detector box that joined the proposal comes with it (DetectorColumns).
    List columns are JSON-encoded.
    """

    model_config = ConfigDict(extra="forbid")

    track_id: str
    bag_id: str
    chunk_id: str
    sweep_id: int  # the frame's reference sweep (ProposalRow.sweep_id)
    reference_timestamp_ns: int
    # The fused ProposalRow, or the fusion_detector one that filled a frame the
    # track missed.
    proposal_id: str
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame, undirected (mod pi) as proposed
    cls: Optional[str]  # as ProposalRow.cls: perception_2d's class, or None
    score: float
    owned: bool
    confident: bool
    supporting_cam_ids: str = "[]"  # JSON list[str]
    supporting_masklet_ids: str = "[]"  # JSON list[str]
    dino_feature_path: Optional[str] = None


TRACK_SCHEMA = pa.schema(
    [
        pa.field("track_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("proposal_id", pa.string()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("cls", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("owned", pa.bool_()),
        pa.field("confident", pa.bool_()),
        pa.field("supporting_cam_ids", pa.string()),
        pa.field("supporting_masklet_ids", pa.string()),
        pa.field("dino_feature_path", pa.string()),
        *_DETECTOR_FIELDS,
    ]
)


class TrackSummaryRow(BaseModel):
    """One row per track in track_summaries.parquet: what tracking concluded
    about the whole track, and the evidence it concluded it from.

    Judged over one frame per instant (the owned row where the track has one),
    so an instant both chunks saw counts once."""

    model_config = ConfigDict(extra="forbid")

    track_id: str
    bag_id: str
    n_frames: int  # distinct instants
    first_timestamp_ns: int
    last_timestamp_ns: int
    # "moving" | "parked" | "unknown" (too short to tell)
    motion_state: str
    cls: Optional[str]  # score-weighted vote over its frames' classes
    # Frames whose box was strong: two sources agreed, or a confident lift.
    n_strong: int
    # Frames with LiDAR evidence the object exists (tracking's confirmation):
    # a lidar_mos member, a LiDAR-verified lifted member, or a detector-only
    # box scored to start a track.
    n_confident: int
    frac_two_source: float  # frames whose fused box merged lidar_mos + lifted
    frac_lidar_mos: float  # frames with a gated Step F cluster (motion evidence)
    net_displacement_m: float  # BEV, Kalman-filtered, first → last few frames
    centre_var_m2: float  # mean of the x and y variances of its box centres
    median_points: float  # LiDAR points per frame


TRACK_SUMMARY_SCHEMA = pa.schema(
    [
        pa.field("track_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("n_frames", pa.int64()),
        pa.field("first_timestamp_ns", pa.int64()),
        pa.field("last_timestamp_ns", pa.int64()),
        pa.field("motion_state", pa.string()),
        pa.field("cls", pa.string()),
        pa.field("n_strong", pa.int64()),
        pa.field("n_confident", pa.int64()),
        pa.field("frac_two_source", pa.float64()),
        pa.field("frac_lidar_mos", pa.float64()),
        pa.field("net_displacement_m", pa.float64()),
        pa.field("centre_var_m2", pa.float64()),
        pa.field("median_points", pa.float64()),
    ]
)


# label_refinement — refined boxes per track and frame (bag-level).
# ---------------------------------------------------------------------------


class RefinedTrackRow(BaseModel):
    """One row per tracks.parquet row in refined_labels.parquet: the track's
    box in that chunk's frame after refinement.

    Every row of a track shares one size (w, l, h). A parked track has one box
    on every frame; a moving one a pose per instant (an instant's rows from
    both chunks of a shared span get the same box). heading_directed marks a
    heading taken from the track's motion (its front is known); otherwise
    heading is undirected (mod pi), as proposed. size_source says where the
    size came from: "aggregate" (fit to the parked track's points over every
    frame), "percentile" (a high percentile of its densest frames' boxes),
    "estimate" (one estimate with its path, from every measurement), "slf" (a box shape fit to the track's masks and points, which replaced
    either where it passed SLF's gates). confidence is an uncalibrated ranking
    until labels calibrate it. owned is tracks.parquet's. The residual
    columns are null unless the step that measures them ran.
    """

    model_config = ConfigDict(extra="forbid")

    track_id: str
    bag_id: str
    chunk_id: str
    sweep_id: int
    reference_timestamp_ns: int
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame
    heading_directed: bool
    cls: Optional[str]
    motion_state: str  # the track's (TrackSummaryRow.motion_state)
    size_source: str
    confidence: float
    owned: bool
    # Of the written box, on the views SLF fit (null where SLF didn't run):
    # mean 1 − IoU of its silhouette with the masks, and median |SDF| [m] at
    # its LiDAR returns (outside only, for a class whose box encloses them).
    residual_silhouette: Optional[float] = None
    residual_lidar_fit: Optional[float] = None
    # RMS distance [m] between the anchored and the smoothed centres
    # (size_source "percentile").
    residual_smoothness: Optional[float] = None


REFINED_TRACK_SCHEMA = pa.schema(
    [
        pa.field("track_id", pa.string()),
        pa.field("bag_id", pa.string()),
        pa.field("chunk_id", pa.string()),
        pa.field("sweep_id", pa.int64()),
        pa.field("reference_timestamp_ns", pa.int64()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("heading_directed", pa.bool_()),
        pa.field("cls", pa.string()),
        pa.field("motion_state", pa.string()),
        pa.field("size_source", pa.string()),
        pa.field("confidence", pa.float64()),
        pa.field("owned", pa.bool_()),
        pa.field("residual_silhouette", pa.float64()),
        pa.field("residual_lidar_fit", pa.float64()),
        pa.field("residual_smoothness", pa.float64()),
    ]
)


# ---------------------------------------------------------------------------
# evaluation — ground-truth boxes (bag-level), imported to score the pipeline.
# ---------------------------------------------------------------------------


class GtBoxRow(BaseModel):
    """One row per ground-truth box in gt_boxes.parquet.

    Imported from outside the pipeline (nuScenes keyframe annotations, hand
    labels) and read only by evaluation; no component consumes it.
    timestamp_ns is the instant the box describes, instance_id names one object
    across the bag, and heading is directed (a labelled box has a front, unlike
    the pipeline's undirected cluster boxes).
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    # who labelled it: "nuscenes_markers" | "sustechpoints" | "annotator"
    source: str
    timestamp_ns: int
    instance_id: str
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float  # radians, world frame, directed
    # The pipeline's class (ProposalRow.cls taxonomy); None for a category
    # outside it (cones, barriers, strollers, ...), kept so it can be ignored
    # rather than scored as a miss.
    cls: Optional[str]
    source_class: str  # the labeller's own category, e.g. "vehicle.car"
    # "moving" | "parked" over the object's whole life; None when unknown.
    motion_state: Optional[str]
    # nuScenes' visibility bin over all cameras: 1 (0-40 % of the object
    # visible), 2 (40-60), 3 (60-80), 4 (80-100); None when not labelled.
    visibility: Optional[int] = None
    # A region left out of scoring (KITTI's DontCare), not an object: a
    # prediction centred inside it is neither a hit nor a false positive, and
    # a ground-truth object centred inside it is never a miss. cls is None.
    # None when the source records no regions.
    ignore_region: Optional[bool] = None
    # The labeller doubted the box; evaluation ignores it like an
    # out-of-taxonomy object. None when the source doesn't record doubt.
    unsure: Optional[bool] = None


GT_BOX_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("timestamp_ns", pa.int64()),
        pa.field("instance_id", pa.string()),
        pa.field("cx", pa.float64()),
        pa.field("cy", pa.float64()),
        pa.field("cz", pa.float64()),
        pa.field("w", pa.float64()),
        pa.field("l", pa.float64()),
        pa.field("h", pa.float64()),
        pa.field("heading", pa.float64()),
        pa.field("cls", pa.string()),
        pa.field("source_class", pa.string()),
        pa.field("motion_state", pa.string()),
        pa.field("visibility", pa.int32()),
        pa.field("ignore_region", pa.bool_()),
        pa.field("unsure", pa.bool_()),
    ]
)


class GtInstantRow(BaseModel):
    """One row per instant a source labelled completely, in gt_instants.parquet.

    Every object there has a box, so an instant with no boxes is a labelled
    empty scene: a prediction at it is a false positive. gt_boxes.parquet
    alone can't say so (it has no row there).
    """

    model_config = ConfigDict(extra="forbid")

    bag_id: str
    source: str
    timestamp_ns: int


GT_INSTANT_SCHEMA = pa.schema(
    [
        pa.field("bag_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("timestamp_ns", pa.int64()),
    ]
)
