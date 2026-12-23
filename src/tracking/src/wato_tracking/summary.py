"""What one track is: its class, whether it is parked or moving, and whether
it is kept.

Motion is judged on the whole track (3D Auto Labeling, MS3D) by the test Step
F scores its clusters with (wato_common.tracking.motion, Chen et al.): moving
iff the Kalman-filtered centre moved first → last further than the largest
side of any of the track's boxes, which are fit to the visible points and so
drift as the visible faces change; "unknown" when the track is too short to
tell (3DAL judges tracks of at least 7 boxes). A track is dropped when it is both short and weak (Offline-Poly), and,
with confirmation on, when it has too few confirming instants (MS3D++'s
retroactive labelling, `confirmed`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

from wato_common.artifacts.tracks import MOVING, PARKED, UNKNOWN, TrackSummary
from wato_common.tracking import is_moving, track_motion
from wato_tracking.config import ConfirmationConfig, FilterConfig, MotionConfig
from wato_tracking.tracker import Observation


def track_class(obs: list[Observation]) -> Optional[str]:
    """Score-weighted vote over the frames' classes; None if none is classed."""
    votes: dict[str, float] = defaultdict(float)
    for o in obs:
        if o.det.proposal.cls is not None:
            votes[o.det.proposal.cls] += max(o.det.proposal.score, 1e-3)
    return max(sorted(votes), key=votes.__getitem__) if votes else None


def max_side(obs: list[Observation]) -> float:
    """The largest side (l, w or h) of any of the track's boxes: the object's
    size as the track saw it, which its visible-face drift stays within."""
    return max(max(o.det.proposal.l, o.det.proposal.w, o.det.proposal.h) for o in obs)


def motion_state(n_frames: int, motion_score: float, cfg: MotionConfig) -> str:
    """UNKNOWN under cfg.min_frames, else MOVING iff motion_score (track_motion's)
    passes Chen's test."""
    if n_frames < cfg.min_frames:
        return UNKNOWN
    return MOVING if is_moving(motion_score) else PARKED


def summarize(track_id: str, obs: list[Observation], cfg: MotionConfig) -> TrackSummary:
    """obs: one per instant, in time order (a track linked across chunks
    takes each chunk's Kalman-filtered centres in turn)."""
    filtered = np.array([[o.filtered.cx, o.filtered.cy] for o in obs])
    measured = np.array([[o.det.proposal.cx, o.det.proposal.cy] for o in obs])
    t = [o.frame.t_ns for o in obs]
    cls = track_class(obs)
    net, score = track_motion(filtered, max_side(obs), cfg.endpoint_frames)
    var = float(np.mean(np.var(measured, axis=0)))
    return TrackSummary(
        track_id=track_id,
        n_frames=len(obs),
        first_timestamp_ns=min(t),
        last_timestamp_ns=max(t),
        motion_state=motion_state(len(obs), score, cfg),
        cls=cls,
        n_strong=sum(o.det.strong for o in obs),
        n_confident=sum(o.det.confident for o in obs),
        frac_two_source=float(np.mean([o.det.two_source for o in obs])),
        frac_lidar_mos=float(np.mean([o.det.has_lidar_mos for o in obs])),
        net_displacement_m=net,
        centre_var_m2=var,
        median_points=float(
            np.median([o.det.proposal.lidar_point_count or 0 for o in obs])
        ),
    )


def keep(summary: TrackSummary, cfg: FilterConfig) -> bool:
    return summary.n_frames >= cfg.min_frames or summary.n_strong >= cfg.min_strong


def required_confident(summary: TrackSummary, cfg: ConfirmationConfig) -> int:
    """Confirming instants the track needs to be a label: a parked vehicle's
    count, any other vehicle's (moving or too short to tell), or the other
    classes' (a class-less track is not a vehicle)."""
    if summary.cls in cfg.vehicle_classes:
        if summary.motion_state == PARKED:
            return cfg.min_confident_parked_vehicle
        return cfg.min_confident_vehicle
    return cfg.min_confident_other


def confirmed(
    summary: TrackSummary, obs: Iterable[Observation], cfg: ConfirmationConfig
) -> bool:
    """obs: the summarized ones, one per instant."""
    return sum(o.det.confirming for o in obs) >= required_confident(summary, cfg)
