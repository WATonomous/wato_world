"""Vehicle tracks the 3D detector never saw though it could have.

A camera mask lands on a bus shelter, a hedge or a sign, a few LiDAR returns
back it, and tracking keeps a parked car that isn't there. The detector looks
at images and returns together: where such a track was within its range and it
had no box there at any instant, the track goes. One box is enough to stay, at
any score proposal_generation reads.

Where the detector couldn't look its silence says nothing, and a few instants
of it say little. Only instants within its range (detections_3d.RANGE_MIN /
RANGE_MAX) at which it ran count, and it takes as many of them to disbelieve a
vehicle as confirmation asks to believe in one that isn't known to be parked
(confirmation.min_confident_vehicle). A track with fewer isn't judged.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np

from wato_common.artifacts import detections_3d
from wato_common.artifacts.detections_3d import Detection3D
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps, read_world
from wato_common.schemas import Box3D
from wato_common.tracking import points_in_box
from wato_tracking.config import FalseVehiclesConfig
from wato_tracking.tracker import Observation


def unseen(
    cfg: FalseVehiclesConfig,
    bag_id: str,
    vehicles: dict[str, dict[str, list[Observation]]],
    min_instants: int,
) -> dict[str, int]:
    """The tracks the detector never saw though it could have at min_instants
    or more, each with how many those were. vehicles: each track's
    observations by chunk."""
    never = {
        tid: by_chunk
        for tid, by_chunk in vehicles.items()
        if all(o.det.detector_score is None for obs in by_chunk.values() for o in obs)
    }
    in_range: dict[str, set[int]] = defaultdict(set)
    seen: set[str] = set()
    for cid in sorted({c for by_chunk in never.values() for c in by_chunk}):
        if detections_3d.exists(bag_id, cid):
            here = {t: x[cid] for t, x in never.items() if cid in x and t not in seen}
            could, saw = _in_chunk(cfg, bag_id, cid, here)
            for tid, at in could.items():
                in_range[tid] |= at
            seen |= saw
    return {
        tid: len(at)
        for tid, at in in_range.items()
        if tid not in seen and len(at) >= min_instants
    }


def _in_chunk(
    cfg: FalseVehiclesConfig,
    bag_id: str,
    chunk_id: str,
    vehicles: dict[str, list[Observation]],
) -> tuple[dict[str, set[int]], set[str]]:
    """Of one chunk's tracks: the instants the detector could see each, and
    those it saw under a class or score that joins no track."""
    frames, boxes = detections_3d.read(bag_id, chunk_id)
    frame_at = {f.reference_timestamp_ns: f for f in frames}
    boxes_at: dict[int, list[Box3D]] = defaultdict(list)
    for d in boxes:
        if _counts(cfg, d):
            boxes_at[d.reference_timestamp_ns].append(_box(d))
    sweeps = None
    could: dict[str, set[int]] = defaultdict(set)
    seen: set[str] = set()
    for tid, obs in vehicles.items():
        for o in obs:
            t, box = o.frame.t_ns, o.det.box
            f = frame_at.get(t)
            if f is not None and f.within_range(box.cx, box.cy, box.cz):
                could[tid].add(t)
            near = [b for b in boxes_at.get(t, ()) if _may_touch(box, b)]
            if near and tid not in seen:
                sweeps = sweeps or ProcessedSweeps.load(bag_id, chunk_id)
                xyz = _returns(sweeps, o.det.proposal.sweep_ids)
                if any(_one_object(cfg, xyz, box, b) for b in near):
                    seen.add(tid)
    return could, seen


def _counts(cfg: FalseVehiclesConfig, d: Detection3D) -> bool:
    """Whether a detector box is one of a vehicle, outside the car's own."""
    return (
        d.cls in cfg.detector_classes
        and d.score >= cfg.min_score
        and math.hypot(d.model_x, d.model_y) >= cfg.ego_suppression_radius_m
    )


def _box(d: Detection3D) -> Box3D:
    return Box3D(cx=d.cx, cy=d.cy, cz=d.cz, w=d.w, l=d.l, h=d.h, heading=d.heading)


def _may_touch(a: Box3D, b: Box3D) -> bool:
    apart = math.hypot(a.cx - b.cx, a.cy - b.cy)
    return apart <= (math.hypot(a.l, a.w) + math.hypot(b.l, b.w)) / 2


def _returns(sweeps: ProcessedSweeps, sweep_ids: Sequence[int]) -> np.ndarray:
    """A frame's non-ground returns."""
    parts = [np.empty((0, 3))]
    for meta in map(sweeps.get, sweep_ids):
        if meta is not None:
            sweep = read_world(meta.world_path)
            keep = slice(None) if sweep.ground_mask is None else ~sweep.ground_mask
            parts.append(sweep.xyz[keep])
    return np.concatenate(parts)


def _one_object(cfg: FalseVehiclesConfig, xyz: np.ndarray, a: Box3D, b: Box3D) -> bool:
    """Whether two boxes hold enough of the same returns:
    proposal_generation's test for joining a detector box to an object."""
    in_a, in_b = points_in_box(xyz, a), points_in_box(xyz, b)
    shared, smaller = (in_a & in_b).sum(), min(in_a.sum(), in_b.sum())
    return bool(
        shared >= cfg.min_shared_points and shared >= cfg.min_shared_fraction * smaller
    )
