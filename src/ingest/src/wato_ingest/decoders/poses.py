"""Extract ego pose over time from the configured pose topic.

`topics.pose` is a nav_msgs/Odometry, geometry_msgs/PoseStamped or
geometry_msgs/PoseWithCovarianceStamped topic giving the world pose of
`ego_frame`, and must be dense and smooth (README "Poses").
`extract` raises PoseRequirementError on a sparse stream and marks every
stretch between consecutive samples as trusted or not
(`interval_drop_reason`), which wato_common.pose_lookup applies everywhere a
pose is looked up.  Passing these checks is necessary, not sufficient: they
can't see a mis-stamped or attitude-biased stream.

A SLAM source's poses also step when its back end corrects the map, mostly by
less than any speed limit shows.  `topics.pose` is therefore the stream without
the corrections, and `topics.pose_corrected`, read beside it, shows where they
were (wato_ingest.pose_steps).

A stream whose roll and pitch are exactly 0 was flattened by whatever recorded
it. Its poses take their lean from the full ones on `topics.pose_lean`
(wato_ingest.pose_lean); without that topic it is refused.

Only an Odometry names the body frame it describes (child_frame_id), so only
an Odometry is checked against `ego_frame`; for the two Pose types the config
is taken on trust.

A pose that exists only on /tf is not read as `topics.pose`: TF relays commonly
re-stamp transforms with wall-clock time (eidos_transform does), which would
desync the pose from the sweeps it is interpolated for. `topics.pose_lean` may
name it, since every one of its poses is checked against `topics.pose` at its
stamp.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from wato_common.artifact_store import ensure_local_dir, local_path, poses_path
from wato_common.geometry import PoseSample, flatten_se3, make_se3
from wato_common.io.parquet_io import write_table
from wato_common.io.rosbag_reader import messages
from wato_common.pose_lookup import PoseLookup, interval_drop_reasons
from wato_common.schemas import POSES_SCHEMA, PoseRow
from wato_ingest.config import IngestConfig, PoseRequirements
from wato_ingest.pose_lean import (
    Agreement,
    LeanError,
    add_lean,
    check_agreement,
    is_level,
)
from wato_ingest.pose_steps import PoseStep, pose_steps, shared_timestamps

log = logging.getLogger(__name__)

# A sample whose position is bit-identical to the previous kept sample while
# its own twist says the ego is moving can't be a new measurement — it repeats
# an older fix under a newer stamp.  An INS publishing faster than its position
# updates does exactly this (/novatel/oem7/odom: 100 Hz messages, 50 Hz
# position), and interpolating through the repeat stalls the pose for one
# period then doubles its speed.  A stream with no twist (zero, or a Pose
# message) is never filtered.
_HELD_POSITION_MIN_SPEED_MPS = 0.5

# The bag is windowed by record time, but a pose describes an earlier moment:
# it's recorded after the scan or fix it came from is processed (a LiDAR SLAM
# front end measured 239-337 ms after its stamp).  Reading this much further on
# each side keeps the samples around every sweep and camera frame near the
# chunk edges.  Pose topics are small, so the extra read is cheap.
_PUBLISH_LATENCY_ALLOWANCE_NS = 1_000_000_000


class PoseRequirementError(RuntimeError):
    """The pose topic can't give trustworthy per-sweep / per-point poses."""


@dataclass
class PoseExtractionResult:
    rows_written: int
    output_uri: str
    n_held_dropped: int = 0
    dense_fraction: Optional[float] = None
    # The corrections topics.pose_corrected has and topics.pose doesn't; None
    # when the two couldn't be compared, so steps in topics.pose go unseen.
    corrections: Optional[list[PoseStep]] = None
    # How well topics.pose_lean agreed with topics.pose; None without it.
    lean: Optional[Agreement] = None


def _header_ts_ns(header) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def extract(
    bag_path: str,
    bag_id: str,
    chunk_id: str,
    *,
    t_start_ns: int,
    t_end_ns: int,
    cfg: IngestConfig,
) -> PoseExtractionResult:
    """Read every pose message on `cfg.topics.pose` around the chunk's
    window and write `poses.parquet`; compare it with
    `cfg.topics.pose_corrected` where that is configured and recorded.

    The window is padded on each side by `pose_requirements.max_bracket_ms`
    plus `_PUBLISH_LATENCY_ALLOWANCE_NS`, so a sweep or camera frame at the
    chunk edge still has a sample on both sides of it (poses are never
    extrapolated).  Raises PoseRequirementError — before writing anything — if
    the stream is sparse, its child frame isn't `ego_frame`, or it is level and
    `cfg.topics.pose_lean` doesn't give it its lean.
    """
    req = cfg.pose_requirements
    pose_topic = cfg.topics.pose
    corrected_topic = cfg.topics.pose_corrected
    pad_ns = int(req.max_bracket_ms * 1e6) + _PUBLISH_LATENCY_ALLOWANCE_NS

    samples: list[tuple[dict, float]] = []
    corrected: list[tuple[dict, float]] = []
    child_frames: set[str] = set()
    with messages(
        bag_path,
        storage_id=cfg.storage_id,
        topics=[pose_topic] + ([corrected_topic] if corrected_topic else []),
        t_start_ns=t_start_ns - pad_ns,
        t_end_ns=t_end_ns + pad_ns,
    ) as iterator:
        for topic, msg, _record_ts_ns in iterator:
            parsed = parse_pose_msg(msg)
            if parsed is None:
                continue
            pose, child, speed = parsed
            if topic == corrected_topic:
                corrected.append(
                    (_pose_row(bag_id, chunk_id, msg.header, pose, topic), speed)
                )
                continue
            if child is not None:
                child_frames.add(child)
            samples.append(
                (_pose_row(bag_id, chunk_id, msg.header, pose, pose_topic), speed)
            )

    if samples and not child_frames:
        log.info(
            "pose topic %s names no child frame (Pose message); taking it as the "
            "pose of ego_frame=%r",
            pose_topic,
            cfg.ego_frame,
        )
    check_child_frame(child_frames, cfg.ego_frame, pose_topic)
    samples = _dedupe_and_sort(samples)
    rows, n_held = _drop_held_positions(samples)
    dense = check_density(
        [r["timestamp_ns"] for r in rows], req, topic=pose_topic, chunk_id=chunk_id
    )
    if n_held:
        log.info(
            "poses %s: dropped %d held-position samples (repeated fix while moving)",
            chunk_id,
            n_held,
        )
    kept = [_sample(r) for r in rows]
    corrections = _corrections(
        kept,
        [_sample(r) for r, _ in _dedupe_and_sort(corrected)],
        topic=pose_topic,
        corrected_topic=corrected_topic,
        chunk_id=chunk_id,
    )
    reasons = interval_drop_reasons(
        kept,
        max_bracket_ns=int(req.max_bracket_ms * 1e6),
        max_speed_mps=req.max_speed_mps,
    )
    lean = _lean(bag_path, rows, PoseLookup(kept, reasons), cfg, chunk_id)
    for row, reason in zip(rows, reasons):
        row["interval_drop_reason"] = reason

    out_uri = poses_path(bag_id, chunk_id)
    ensure_local_dir(local_path(out_uri).rsplit("/", 1)[0])
    write_table(rows, POSES_SCHEMA, out_uri)
    return PoseExtractionResult(
        rows_written=len(rows),
        output_uri=out_uri,
        n_held_dropped=n_held,
        dense_fraction=dense,
        corrections=corrections,
        lean=lean,
    )


def _lean(
    bag_path: str, rows: list[dict], poses: PoseLookup, cfg: IngestConfig, chunk_id: str
) -> Optional[Agreement]:
    """Give the rows the lean `topics.pose_lean` has, in place; None when the
    topic isn't configured and the poses have their own."""
    topic, lean_topic = cfg.topics.pose, cfg.topics.pose_lean
    level = is_level(poses.samples)
    if lean_topic is None:
        if level:
            raise PoseRequirementError(
                f"chunk {chunk_id}: every pose on {topic} has roll and pitch of "
                "exactly 0, so it was flattened when it was recorded. A car leans, "
                "and without its lean everything away from it is at the wrong "
                "height. Name a tf2_msgs/TFMessage topic with the full poses of "
                f"{cfg.ego_frame!r} in topics.pose_lean (ingest README, 'Poses'), or "
                "a pose topic that has them."
            )
        return None
    if len(rows) < 2:
        return None  # as check_density: no stretch to pose anything in
    if not level:
        raise PoseRequirementError(
            f"chunk {chunk_id}: topics.pose_lean is {lean_topic}, but {topic} has "
            "roll and pitch of its own, which it would replace. Unset it."
        )
    full = _full_poses(bag_path, lean_topic, cfg)
    try:
        agreement = check_agreement(poses, full)
        leaning = add_lean(
            poses.samples,
            full,
            max_bracket_ns=int(cfg.pose_requirements.max_lean_bracket_ms * 1e6),
        )
    except LeanError as exc:
        raise PoseRequirementError(
            f"chunk {chunk_id}: {topic} can't take its lean from {lean_topic}: {exc}."
        ) from exc
    for row, s in zip(rows, leaning):
        row["qx"], row["qy"], row["qz"], row["qw"] = map(float, s.quat_xyzw)
        row["world_T_ego_flat"] = flatten_se3(make_se3(s.translation, s.quat_xyzw))
    log.info(
        "poses %s: lean from %s; at its %d poses in reach the two agree to "
        "%.3f m and %.2f deg",
        chunk_id,
        lean_topic,
        agreement.compared,
        agreement.max_place_m,
        agreement.max_yaw_deg,
    )
    return agreement


def _full_poses(bag_path: str, topic: str, cfg: IngestConfig) -> list[PoseSample]:
    """Every pose of ego_frame on a TF topic, over the whole bag: they are few,
    and a chunk's edge needs the one beyond it."""
    found: dict[int, PoseSample] = {}
    parents: set[str] = set()
    with messages(bag_path, storage_id=cfg.storage_id, topics=[topic]) as iterator:
        for _topic, msg, _record_ts_ns in iterator:
            for tf in msg.transforms:
                if tf.child_frame_id != cfg.ego_frame:
                    continue
                parents.add(tf.header.frame_id)
                t, q = tf.transform.translation, tf.transform.rotation
                ts = _header_ts_ns(tf.header)
                found.setdefault(
                    ts,
                    PoseSample(
                        timestamp_ns=ts,
                        translation=np.array([t.x, t.y, t.z], dtype=np.float64),
                        quat_xyzw=np.array([q.x, q.y, q.z, q.w], dtype=np.float64),
                    ),
                )
    if len(parents) > 1:
        raise PoseRequirementError(
            f"{topic} has {cfg.ego_frame!r} under several frames: {sorted(parents)}"
        )
    return [found[t] for t in sorted(found)]


def _corrections(
    samples: list[PoseSample],
    corrected: list[PoseSample],
    *,
    topic: str,
    corrected_topic: Optional[str],
    chunk_id: str,
) -> Optional[list[PoseStep]]:
    """The corrections `topic` leaves out; None, with a warning, when there is
    nothing to compare it with."""
    if len(samples) < 2:
        return None
    why = None
    if corrected_topic is None:
        why = "topics.pose_corrected is not configured"
    elif not corrected:
        why = f"{corrected_topic} has no messages here"
    elif len(shared_timestamps(samples, corrected)) < 2:
        why = f"{corrected_topic} shares no stamps with it"
    if why is not None:
        log.warning(
            "poses %s: %s was not checked for steps (%s); a correction smaller "
            "than max_speed_mps would go unseen",
            chunk_id,
            topic,
            why,
        )
        return None
    steps = pose_steps(samples, corrected)
    if steps:
        log.info(
            "poses %s: %s steps %d time(s) where %s doesn't, up to %.2f m / %.2f deg",
            chunk_id,
            corrected_topic,
            len(steps),
            topic,
            max(s.translation_m for s in steps),
            max(s.rotation_deg for s in steps),
        )
    return steps


def check_child_frame(child_frames: set[str], ego_frame: str, topic: str) -> None:
    """The pose describes its child frame; extrinsics are resolved relative to
    `ego_frame`.  If they differ, every point is shifted by the transform
    between them (e.g. base_footprint → base_link, 1.76 m on the WATO rig)."""
    named = {c for c in child_frames if c}
    if not named:
        if child_frames:
            log.warning(
                "pose topic %s has an empty child_frame_id; assuming ego_frame=%r",
                topic,
                ego_frame,
            )
        return
    if named != {ego_frame}:
        raise PoseRequirementError(
            f"pose topic {topic} has child_frame_id {sorted(named)} but ego_frame "
            f"is {ego_frame!r}. Extrinsics are resolved relative to ego_frame, so "
            "every point would be offset by the transform between the two frames. "
            "Set ego_frame to the pose's child frame."
        )


def dense_fraction(timestamps_ns: list[int], max_bracket_ms: float) -> float:
    """Fraction of [first, last] sample time lying between consecutive samples
    at most `max_bracket_ms` apart — i.e. the share of the span in which a
    sweep would get a trusted (pose_gap-free) pose."""
    dt = np.diff(np.sort(np.asarray(timestamps_ns, dtype=np.int64)))
    total = int(dt.sum())
    if total == 0:
        return 1.0
    return float(dt[dt <= max_bracket_ms * 1e6].sum() / total)


def check_density(
    timestamps_ns: list[int],
    req: PoseRequirements,
    *,
    topic: str,
    chunk_id: str,
) -> Optional[float]:
    """Dense fraction of the chunk's pose span; raises PoseRequirementError
    below `min_dense_fraction`.

    Fewer than two samples can't be judged — the chunk's sweeps simply get
    valid_pose=False (e.g. SLAM not yet initialised) and quality tags
    POSE_MISSING.  A short dropout inside a dense stream stays a per-sweep
    problem (pose_gap_*) as long as coverage stays above the threshold.
    """
    if len(timestamps_ns) < 2:
        return None
    frac = dense_fraction(timestamps_ns, req.max_bracket_ms)
    if frac < req.min_dense_fraction:
        ts = np.sort(np.asarray(timestamps_ns, dtype=np.int64))
        median_ms = float(np.median(np.diff(ts))) / 1e6
        raise PoseRequirementError(
            f"chunk {chunk_id}: pose topic {topic} is too sparse — only "
            f"{frac:.0%} of its {(ts[-1] - ts[0]) / 1e9:.1f} s span has pose "
            f"samples <= {req.max_bracket_ms:.0f} ms apart (required "
            f">= {req.min_dense_fraction:.0%}; {len(ts)} distinct poses, median "
            f"spacing {median_ms:.0f} ms). Sweep and per-point poses would be "
            "interpolated across the gaps assuming constant velocity. A "
            "keyframe-rate SLAM output or an unconverged INS looks like this. "
            "Use a dense pose source — see the ingest README, 'Pose "
            "requirements'."
        )
    return frac


def parse_pose_msg(msg) -> Optional[tuple[object, Optional[str], float]]:
    """(geometry_msgs/Pose, child frame or None, twist speed m/s) for a
    supported pose message; None for any other type."""
    mt = type(msg).__name__
    if mt == "Odometry":
        v = msg.twist.twist.linear
        speed = float(np.linalg.norm([v.x, v.y, v.z]))
        return msg.pose.pose, msg.child_frame_id, speed
    if mt == "PoseWithCovarianceStamped":
        return msg.pose.pose, None, 0.0
    if mt == "PoseStamped":
        return msg.pose, None, 0.0
    return None


def _pose_row(bag_id: str, chunk_id: str, header, pose, source_topic: str) -> dict:
    T = make_se3(
        np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64),
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ),
    )
    return PoseRow(
        bag_id=bag_id,
        chunk_id=chunk_id,
        timestamp_ns=_header_ts_ns(header),
        x=float(T[0, 3]),
        y=float(T[1, 3]),
        z=float(T[2, 3]),
        qx=float(pose.orientation.x),
        qy=float(pose.orientation.y),
        qz=float(pose.orientation.z),
        qw=float(pose.orientation.w),
        world_T_ego_flat=flatten_se3(T),
        source=source_topic,
        valid=True,
    ).model_dump()


def _sample(row: dict) -> PoseSample:
    return PoseSample(
        timestamp_ns=row["timestamp_ns"],
        translation=np.array([row["x"], row["y"], row["z"]], dtype=np.float64),
        quat_xyzw=np.array(
            [row["qx"], row["qy"], row["qz"], row["qw"]], dtype=np.float64
        ),
    )


def _dedupe_and_sort(
    samples: list[tuple[dict, float]],
) -> list[tuple[dict, float]]:
    """Drop duplicate timestamps (keeping the first) and sort ascending."""
    seen: set[int] = set()
    out: list[tuple[dict, float]] = []
    for s in sorted(samples, key=lambda s: s[0]["timestamp_ns"]):
        if s[0]["timestamp_ns"] in seen:
            continue
        seen.add(s[0]["timestamp_ns"])
        out.append(s)
    return out


def _drop_held_positions(
    samples: list[tuple[dict, float]],
) -> tuple[list[dict], int]:
    """Drop samples repeating the previous kept position while moving.

    Returns (kept rows, number dropped).  A stationary ego legitimately holds
    its position, so samples with twist speed <= _HELD_POSITION_MIN_SPEED_MPS
    are always kept.
    """
    kept: list[dict] = []
    dropped = 0
    for row, speed in samples:
        if (
            kept
            and speed > _HELD_POSITION_MIN_SPEED_MPS
            and (row["x"], row["y"], row["z"])
            == (kept[-1]["x"], kept[-1]["y"], kept[-1]["z"])
        ):
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped
