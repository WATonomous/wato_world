"""Pydantic schema for the ingest YAML config (values live in src/ingest/config/).

Ingest has no per-dataset code: a new recording needs only a new YAML.
"""

from __future__ import annotations

from typing import Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CameraTopics(BaseModel):
    """Per-camera topic pair: image stream + CameraInfo."""

    model_config = ConfigDict(extra="forbid")

    # sensor_msgs/CompressedImage (JPEG/PNG) or sensor_msgs/Image.
    image: str
    # sensor_msgs/CameraInfo.  Only needed when calibration comes from the bag;
    # omit it when the bag has none and pass --calibration instead.
    info: Optional[str] = None
    # The image topic is rectified (image_proc-style output). Its intrinsics
    # are then CameraInfo.P[:3, :3] with no distortion; CameraInfo.K and D
    # describe the raw sensor image, which ingest never sees. False: the image
    # is described by K and D.
    rectified: bool = False


class TopicMap(BaseModel):
    """Maps logical sensor names (used in artifact paths) to bag topic names."""

    model_config = ConfigDict(extra="forbid")

    cameras: dict[str, CameraTopics]
    # sensor_msgs/PointCloud2, one topic per physical LiDAR.
    lidars: dict[str, str]
    # Pose: one nav_msgs/Odometry, geometry_msgs/PoseStamped or
    # geometry_msgs/PoseWithCovarianceStamped topic giving the world pose of
    # `ego_frame` (an Odometry's child_frame_id must equal it). Must be dense
    # and smooth — see PoseRequirements. For a SLAM source, the stream its
    # back end's corrections don't move (REP 105's odom frame).
    pose: str
    # The same poses with the back end's corrections applied, where the source
    # publishes them too (same types as `pose`). Never used as a pose: ingest
    # compares the two and records each correction `pose` left out. Unset, or
    # missing from the bag, `pose` can't be checked for steps and ingest warns.
    pose_corrected: Optional[str] = None
    # tf2_msgs/TFMessage topic with full poses of `ego_frame`, in the frame
    # `pose` is in, for a `pose` stream recorded level (roll and pitch exactly
    # 0): each pose takes its lean from the full poses around it. Such a stream
    # without this topic is refused (pose_lean.py, README "Poses").
    pose_lean: Optional[str] = None
    # tf2_msgs/TFMessage topic carrying the rigid sensor extrinsics (usually
    # /tf_static); read once at bag scope.  Like `info`, only needed when
    # calibration comes from the bag.
    tf_static: Optional[str] = None

    @model_validator(mode="after")
    def _two_pose_streams(self) -> "TopicMap":
        if self.pose_corrected == self.pose:
            raise ValueError(
                f"topics.pose_corrected is topics.pose ({self.pose}): a stream "
                "always agrees with itself, so nothing would be checked"
            )
        return self


class PoseRequirements(BaseModel):
    """What ingest demands of the `topics.pose` stream.

    Every pose downstream is interpolated between the two samples around it,
    assuming constant velocity, so the samples must be close together. The two
    stretch-level rules are written into poses.parquet (`interval_drop_reason`)
    and applied by wato_common.pose_lookup. README: "Poses".
    """

    model_config = ConfigDict(extra="forbid")

    # Chunk level, hard failure: the fraction of the chunk's pose span that
    # lies between samples at most `max_bracket_ms` apart.  Below this, ingest
    # aborts the bag.  Coverage, not median spacing, so a bursty stream (many
    # samples at once, then seconds of nothing) can't pass on paper.
    min_dense_fraction: float = Field(gt=0, le=1)
    # Stretch level: two consecutive samples further apart than this can't be
    # interpolated between (interval_drop_reason pose_gap_*); a sweep or camera
    # frame inside that stretch gets no valid pose.
    max_bracket_ms: float = Field(gt=0)
    # Stretch level: an implied ego speed above this between two consecutive
    # samples is a pose jump (loop closure, INS reset), not motion
    # (interval_drop_reason pose_jump_*).
    max_speed_mps: float = Field(gt=0)
    # With `topics.pose_lean`: two full poses further apart than this don't
    # give the lean between them, and ingest aborts.
    max_lean_bracket_ms: Optional[float] = Field(default=None, gt=0)


class IngestConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_seconds: float
    chunk_overlap_seconds: float
    max_cam_offset_ms: float
    pose_requirements: PoseRequirements
    # rosbag2 storage plugin ("mcap", "sqlite3").  Empty = detect from the bag,
    # which is what every shipped profile does.
    storage_id: str = ""
    topics: TopicMap
    ego_frame: str
    quality_thresholds: dict[str, float]

    @model_validator(mode="after")
    def _lean_needs_its_bracket(self) -> "IngestConfig":
        if (self.topics.pose_lean is None) != (
            self.pose_requirements.max_lean_bracket_ms is None
        ):
            raise ValueError(
                "topics.pose_lean and pose_requirements.max_lean_bracket_ms go "
                "together: set both or neither"
            )
        return self


def load_config(path: str) -> IngestConfig:
    """Load and validate an ingest YAML config from `path`."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return IngestConfig.model_validate(data)
