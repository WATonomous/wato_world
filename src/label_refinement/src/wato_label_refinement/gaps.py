"""The frames an estimated vehicle misses between its first and its last.

A car half hidden for a second, or one the masks and the detector both missed,
has no row in tracks.parquet there and would have no label. Its estimate
(estimate.py) already says where it was: its motion model carries the path
through (fill.py), and says how sure it is of it.

A box is kept only where that is sure enough: two standard deviations of its
centre within half the vehicle's width. Two vehicles can't stand within half a
width of each other, the border tracking goes by too. How long the gap is isn't
asked. Nor is a box written where at least half of it, or
of another vehicle's finished box, lies within the other: something else is there.

Each carries the number of returns in it. None is no reason to drop it: the
vehicle is hidden, and that is what the gap is.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from wato_common.artifact_store import chunks_index_path
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
from wato_common.artifacts.refined_labels import RefinedBox
from wato_common.artifacts.tracks import TrackFrame
from wato_common.chunk_spans import owned_windows
from wato_common.geometry.objects import CLASS_GROUP
from wato_common.io.parquet_io import read_rows
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import Box3D
from wato_common.sweep_times import SweepTimes
from wato_common.tracking import wrap_heading_half_pi
from wato_common.tracking.boxes import bev_inside_fraction, points_in_box
from wato_label_refinement import estimate
from wato_label_refinement import fill as between_frames

log = logging.getLogger(__name__)

_COUNT_MARGIN_M = 0.1


@dataclass(frozen=True)
class Filled:
    """A box in a frame its track missed."""

    track_id: str
    chunk_id: str  # the chunk that owns the instant
    sweep_id: int
    stamp_ns: int
    box: Box3D
    n_points: int  # non-ground returns in it


@dataclass
class _Missed:
    """The instants one track missed, in time order."""

    stamps: np.ndarray  # (K,) ns
    since_s: np.ndarray  # (K,) s, after the track's first stamp
    after: np.ndarray  # (K,) the track's own frame that follows
    share: np.ndarray  # (K,) how far from the frame before to that one, 0 to 1
    xy: np.ndarray  # (K, 2) world, on the line between the frames around it
    lag: np.ndarray  # (K,) s, when the laser passed there, less the stamp
    ego: np.ndarray  # (K, 2) world


Solved = tuple[np.ndarray, estimate.Track, estimate.Solution]  # with its origin


def fill(
    bag_id: str,
    canonical_lidar: Optional[str],
    lines: Mapping[str, Sequence[TrackFrame]],
    solved: Mapping[str, Solved],
    noise: estimate.Noise,
    map_: Callable,
) -> list[Filled]:
    """The boxes of the frames each solved track missed, where its place is
    known. lines: the tracks' own frames, one per instant."""
    chunk_ids = {f.chunk_id for fs in lines.values() for f in fs}
    windows = owned_windows(read_rows(chunks_index_path(bag_id)))
    sweeps = {c: ProcessedSweeps.load(bag_id, c) for c in sorted(chunk_ids)}
    # Every labelled instant of these chunks, by the chunk that owns it.
    frame_at = {
        f.reference_timestamp_ns: (c, f)
        for c, s in sweeps.items()
        for f in s.frames(canonical_lidar)
        if windows[c][0] <= f.reference_timestamp_ns < windows[c][1]
    }
    poses = {c: PoseLookup.load(bag_id, c) for c in sweeps}
    ego_at = {}
    for t, (c, _) in frame_at.items():
        pose = poses[c].at(t).world_T_ego
        if pose is not None:
            ego_at[t] = pose[:2, 3]
    instants = np.array(sorted(ego_at), np.int64)

    missed = {
        tid: m
        for tid, (origin, _, sol) in solved.items()
        if (m := _missed(lines[tid], sol.state[:, :2] + origin[:2], instants, ego_at))
    }
    _pass_times(bag_id, missed, frame_at, sweeps)

    todo = [(t, solved[t], m) for t, m in missed.items()]
    placed = map_(_place, [(*s, m, noise) for _, s, m in todo])
    at: dict[int, list[tuple[str, Box3D]]] = defaultdict(list)
    n_unsure = 0
    for (tid, _, m), (found, sure) in zip(todo, placed):
        n_unsure += int((~sure).sum())
        for t, box, ok in zip(m.stamps, found, sure):
            if ok:
                at[int(t)].append((tid, box))

    out = []
    for t, here in sorted(at.items()):
        chunk_id, frame = frame_at[t]
        xyz = []
        for s in frame.sweep_ids:
            w = sweeps[chunk_id].world(s)
            xyz.append(w.xyz if w.ground_mask is None else w.xyz[~w.ground_mask])
        points = np.concatenate(xyz)
        for tid, box in here:
            n = int(points_in_box(points, box, _COUNT_MARGIN_M).sum())
            out.append(Filled(tid, chunk_id, frame.reference_sweep_id, t, box, n))
    log.info(
        "missed frames: %d of %d tracks; %d boxes, %d left out, their place too "
        "uncertain",
        sum(len(m.stamps) for m in missed.values()),
        len(missed),
        len(out),
        n_unsure,
    )
    return out


def _missed(
    line: Sequence[TrackFrame],
    xy: np.ndarray,
    instants: np.ndarray,
    ego_at: Mapping[int, np.ndarray],
) -> Optional[_Missed]:
    """The instants between a track's first and last frame that it has none at."""
    own = np.array([f.reference_timestamp_ns for f in line], np.int64)
    m = instants[(instants > own[0]) & (instants < own[-1]) & ~np.isin(instants, own)]
    if not m.size:
        return None
    after = np.searchsorted(own, m)
    return _Missed(
        stamps=m,
        since_s=(m - own[0]) * 1e-9,
        after=after,
        share=(m - own[after - 1]) / (own[after] - own[after - 1]),
        xy=np.column_stack([np.interp(m, own, xy[:, k]) for k in (0, 1)]),
        lag=np.zeros(m.size),
        ego=np.array([ego_at[int(t)] for t in m]),
    )


def _pass_times(bag_id: str, missed: Mapping[str, _Missed], frame_at, sweeps) -> None:
    """Sets each _Missed.lag: a sweep takes a tenth of a second, in which a
    driving car is metres further on."""
    at: dict[int, list[tuple[_Missed, int]]] = defaultdict(list)
    for m in missed.values():
        for k, t in enumerate(m.stamps):
            at[int(t)].append((m, k))
    times: dict[str, SweepTimes] = {}
    for t, here in at.items():
        chunk_id, frame = frame_at[t]
        if chunk_id not in times:
            times[chunk_id] = SweepTimes.load(bag_id, chunk_id)
        sid = frame.reference_sweep_id
        w = sweeps[chunk_id].world(sid)
        if not w.n_points:
            continue
        fired = (times[chunk_id].fired_ns(sid, w.n_points) - t) * 1e-9
        rays = w.xyz[:, :2] - w.origin[:2]
        rays /= np.maximum(np.hypot(*rays.T), 1e-6)[:, None]
        for m, k in here:
            m.lag[k] = fired[np.argmax(rays @ (m.xy[k] - w.origin[:2]))]


def _place(args) -> tuple[list[Box3D], np.ndarray]:
    """(the missed frames' boxes where the laser passed them, (K,) whether each
    one's place is known)."""
    origin, trk, sol, m, noise = args
    before, after = m.after - 1, m.after
    t = trk.t[before] + m.share * (trk.t[after] - trk.t[before])
    dt = np.zeros(len(t)) if trk.still else m.since_s + m.lag - trk.first_dt - t
    full, own = between_frames.with_empty_frames(trk, t, dt, m.ego - origin[:2])
    state, cov = between_frames.between(full, own, sol, noise)
    length, width, height = (float(x) for x in sol.size)
    boxes = [
        Box3D(
            cx=float(y[0] + y[4] * d + origin[0]),
            cy=float(y[1] + y[5] * d + origin[1]),
            cz=float(y[3] + origin[2]) + height / 2,
            w=width,
            l=length,
            h=height,
            heading=math.atan2(math.sin(y[2]), math.cos(y[2])),
        )
        for y, d in zip(state, dt)
    ]
    return boxes, known(cov, width)


def known(cov: np.ndarray, width: float) -> np.ndarray:
    """(K,) whether two standard deviations of a centre are within half the
    vehicle's width. cov: (K, 3, 3) of x, y and heading."""
    return 2 * np.sqrt(cov[:, 0, 0] + cov[:, 1, 1]) <= width / 2


def boxes(
    filled: Sequence[Filled],
    rows_of: Mapping[str, Sequence[RefinedBox]],
    finished: Sequence[RefinedBox],
) -> list[RefinedBox]:
    """The filled boxes as rows, less those on another vehicle's finished box.
    rows_of: the finished rows, in time order, of each track whose size is still its
    estimate's. They are turned after the estimate where a track's front is found
    out otherwise, so a filled box takes the end its nearest row points to."""
    others = defaultdict(list)
    for r in finished:
        if r.owned and CLASS_GROUP.get(r.cls) == "vehicle":
            box = Box3D(r.cx, r.cy, r.cz, r.w, r.l, r.h, r.heading)
            others[r.reference_timestamp_ns].append((r.track_id, box))
    out = []
    for f in filled:
        if f.track_id not in rows_of or any(
            _same_place(f.box, box)
            for tid, box in others[f.stamp_ns]
            if tid != f.track_id
        ):
            continue
        b = f.box
        row = min(
            rows_of[f.track_id],
            key=lambda r: abs(r.reference_timestamp_ns - f.stamp_ns),
        )
        heading = b.heading
        if row.heading_directed and math.cos(heading - row.heading) < 0:
            heading += -math.pi if heading > 0 else math.pi
        out.append(
            replace(
                row,
                chunk_id=f.chunk_id,
                sweep_id=f.sweep_id,
                reference_timestamp_ns=f.stamp_ns,
                cx=b.cx,
                cy=b.cy,
                cz=b.cz,
                heading=(
                    heading if row.heading_directed else wrap_heading_half_pi(heading)
                ),
                owned=True,
                filled_points=f.n_points,
            )
        )
    return out


def _same_place(a: Box3D, b: Box3D) -> bool:
    """Whether half of the smaller footprint lies in the other."""
    if a.l * a.w > b.l * b.w:
        a, b = b, a
    return bev_inside_fraction(a, b) >= 0.5
