"""label_refinement pipeline orchestrator.

1. Each track's frames, one per instant (tracks.per_instant: the owned frame
   where two chunks saw it), are what is refined; a track linked across
   chunks is refined whole. A frame no LiDAR evidence backs
   (frames.confident_only: not TrackFrame.confident) and, with the opt-in
   size_gate, a frame whose box is too big for the track's class is
   untrusted: it gives the track no points, size, heading, path or SLF view
   (refine.py), unless no frame of the track is trusted.
2. SLF's views of each track of its classes (views.py): the images where its
   masklets have masks.
3. Per chunk, each such frame's non-ground world points, loaded once: every
   frame's box counts its points, a parked track gathers its lifted
   instance's returns inside each frame's own box (3DAL's static path;
   config parked.points), and a frame SLF views keeps the returns on its
   observed box.
4. Each track refined (refine.py): a parked vehicle from its gathered points
   (refined as a mover when there are too few), any other track from its
   boxes, each frame against its own chunk's ground grid and poses. With
   estimate.enabled, vehicle tracks without a parked box are then estimated
   whole from the detector's boxes, the returns, the laser beams that pass over
   it (roof.py), the outlines of its masks (outlines.py) and the ground
   (estimate.py), with the noise read from a file (noise.py). Then SLF
   (slf.py) fits the track's size to its views and points; where the fit
   passes its gates, the evaluated sizes and positions are written directly.
Then every tracks.parquet row gets its instant's refined box in
refined_labels.parquet (wato_common.artifacts.refined_labels), bag-level, with
owned carried from tracks.parquet.
"""

from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import Collection, Iterable, Mapping, Optional, Union

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    frame_index_path,
    poses_path,
    refined_labels_path,
    track_summaries_path,
    tracks_path,
)
from wato_common.artifacts import ground as ground_artifact
from wato_common.artifacts import (
    lifted_candidates,
    lifted_labels,
    refined_labels,
    tracks,
)
from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.detector_box import DetectorBox
from wato_common.artifacts.ground import GroundGrid
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
from wato_common.artifacts.refined_labels import (
    AGGREGATE,
    ESTIMATE,
    PERCENTILE,
    SLF,
    RefinedBox,
)
from wato_common.artifacts.tracks import PARKED, TrackFrame, TrackSummary
from wato_common.geometry.objects import CLASS_GROUP
from wato_common.io.parquet_io import read_rows
from wato_common.pose_lookup import PoseLookup
from wato_common.geometry.objects import CLASS_MEAN_SIZE_M
from wato_common.schemas import Box3D
from wato_common.sweep_times import SweepTimes
from wato_common.tracking import bev_corners, points_in_box, wrap_heading_half_pi
from wato_label_refinement import estimate, hidden, noise, outlines, refine, roof, views
from wato_label_refinement.config import ComponentConfig

log = logging.getLogger(__name__)

_COMPONENT = "label_refinement"

# Margin when counting a box's points: ~3σ of the scanners' range noise.
_COUNT_MARGIN_M = 0.1

# A detector's vote on a track's front counts from here (with_front): for
# boxes along its axis, three quarters of their weight for one end.
_CLEAR_FRONT = 0.5

# The detector's direction counts for people who stand (with_facing) where this
# share of walking people's boxes points the way they walk. A recording's share is
# under a half or nearly all, so the exact value decides nothing.
_KNOWS_PEOPLE = 0.8


@dataclass(frozen=True)
class Returns:
    """The returns on one frame's observed box."""

    # (M, 3) x, y and time (s, less the frame's stamp) of the hull of them (all
    # of them when few): whatever the box's velocity, the return furthest out
    # on a face of it at its own time is one of these.
    hull: np.ndarray
    n: int
    t: float  # their mean time, s less the frame's stamp
    hidden: Optional[np.ndarray] = None  # hidden.hidden_end()

    @classmethod
    def of(
        cls, xyz: np.ndarray, t: np.ndarray, hidden: Optional[np.ndarray] = None
    ) -> "Returns":
        xyt = np.column_stack([xyz[:, :2], t])
        mean = float(t.mean())
        if len(xyt) > 4:
            unit = xyt - xyt.mean(0)  # for Qhull's precision; no vertex changes
            unit /= np.maximum(np.abs(unit).max(0), 1e-9)
            try:
                xyt = xyt[ConvexHull(unit).vertices]
            except QhullError:  # in one plane
                pass
        return cls(xyt, len(xyz), mean, hidden)


def _box(f: Union[TrackFrame, DetectorBox]) -> Box3D:
    return Box3D(cx=f.cx, cy=f.cy, cz=f.cz, w=f.w, l=f.l, h=f.h, heading=f.heading)


Key = tuple[str, str, int]  # a track's frame: (track, chunk, sweep)


def _key(f: TrackFrame) -> Key:
    return f.track_id, f.chunk_id, f.sweep_id


@dataclass
class Gathered:
    """What the sweeps hold of the tracks' frames."""

    counts: dict[Key, int] = field(default_factory=dict)  # returns in its box
    # Each parked track's returns to fit its box to, chunk by chunk.
    pools: dict[str, list[np.ndarray]] = field(default_factory=dict)
    kept: dict[Key, np.ndarray] = field(default_factory=dict)  # for SLF's views
    returns: dict[Key, Returns] = field(default_factory=dict)  # where it has any
    # When the laser passed the box's middle, s less the frame's stamp.
    passed: dict[Key, float] = field(default_factory=dict)
    beams: dict[Key, list[roof.Beams]] = field(default_factory=dict)  # by sweep
    # Its masks' outlines, found before; gather() adds what is beside them.
    outlines: dict[Key, list[outlines.Outline]] = field(default_factory=dict)


def _ground(bag_id: str, chunk_id: str) -> Optional[GroundGrid]:
    try:
        return ground_artifact.read(bag_id, chunk_id, with_measured=True)
    except (FileNotFoundError, ground_artifact.GroundUnavailableError):
        log.warning("chunk %s: no ground grid — boxes keep their own bottoms", chunk_id)
        return None


def _instances(instance_of: dict[str, str], f: TrackFrame, chunk_id: str) -> set[str]:
    """The lifted instances (semantic_lifting's) of a track frame's masklets;
    empty for a row no lift supports."""
    try:
        return {instance_of[m] for m in f.supporting_masklet_ids}
    except KeyError as exc:
        raise KeyError(
            f"chunk {chunk_id}: track {f.track_id} names masklet {exc.args[0]!r}, "
            "which no lifted instance lists; re-run from proposal_generation"
        ) from None


def gather(
    bag_id: str,
    chunk_id: str,
    frames: list[TrackFrame],
    parked: set[str],
    box_margin_m: float,
    canonical_lidar: Optional[str],
    voxel_m: float,
    keep_points: Collection[Key] = (),
    point_margin_m: float = 0.0,
    untrusted: Collection[Key] = (),
    parked_points: str = "lifted",
    measured: Mapping[str, str] = MappingProxyType({}),
    into: Optional[Gathered] = None,
) -> Gathered:
    """into with the chunk's frames added. A `parked` track's pool holds the points
    inside each of its frames' boxes but the `untrusted` ones, grown by
    box_margin_m, one per voxel_m cell; the frames in keep_points keep the returns
    on their observed box grown by point_margin_m; returns, passed and beams are of
    the `measured` tracks (their class by id). parked_points (config
    parked.points) "lifted" pools only the returns the frame's lifted instance
    claims, "region" every non-ground return. A return another track's masks claim
    in the same frame is in no pool and no Returns, nor is one that moves (Step B's
    dynamic mask) in a parked track's: someone walking or riding past a parked car
    is inside its grown box, and one stray frame of them stretches it for good."""
    out = Gathered() if into is None else into
    sweeps = ProcessedSweeps.load(bag_id, chunk_id)
    frame_of = {f.reference_sweep_id: f for f in sweeps.frames(canonical_lidar)}
    at_sweep: dict[int, list[TrackFrame]] = defaultdict(list)
    for f in frames:
        at_sweep[f.sweep_id].append(f)
    lifted = parked_points == "lifted"
    instance_of = (
        {
            m: i.instance_id
            for i in lifted_labels.read_instances(bag_id, chunk_id)
            for m in i.masklet_ids
        }
        if any(f.track_id in parked or f.track_id in measured for f in frames)
        else {}
    )
    parts: dict[str, list[np.ndarray]] = defaultdict(list)
    times = SweepTimes.load(bag_id, chunk_id) if measured else None
    for sid, tfs in at_sweep.items():
        frame = frame_of.get(sid)
        if frame is None:
            raise KeyError(
                f"chunk {chunk_id}: track frame at sweep {sid} is no frame of "
                f"canonical LiDAR {canonical_lidar!r}; frames.canonical_lidar "
                "differs from the one the proposals were made with"
            )
        pooling = [f for f in tfs if f.track_id in parked and _key(f) not in untrusted]
        pts, moves, fired, whole = [], [], [], []
        timed = [f for f in tfs if f.track_id in measured]
        claims: dict[str, list[np.ndarray]] = defaultdict(list)
        n = 0
        any_parked = any(f.track_id in parked for f in tfs)
        for s in frame.sweep_ids:
            if any_parked:
                w, dynamic = sweeps.world_and_dynamic_mask(s)
            else:
                w = sweeps.world(s)
                dynamic = np.zeros(w.n_points, bool)
            up = (
                np.flatnonzero(~w.ground_mask)
                if w.ground_mask is not None
                else np.arange(w.n_points)
            )
            pts.append(w.xyz[up])
            moves.append(dynamic[up])
            if timed:
                t = times.fired_ns(s, w.n_points) - frame.reference_timestamp_ns
                fired.append(t[up] * 1e-9)
                whole.append((s, w, up, n, t * 1e-9))
                if s == sid and w.n_points:
                    at = np.array([[f.cx, f.cy] for f in timed]) - w.origin[:2]
                    rays = w.xyz[:, :2] - w.origin[:2]
                    for f, i in zip(timed, _same_way(rays, at)):
                        out.passed[_key(f)] = float(t[i] * 1e-9)
            if instance_of:
                at = np.full(w.n_points, -1)
                at[up] = n + np.arange(up.size)
                c = lifted_candidates.read_sweep(
                    bag_id, chunk_id, s, n_points=w.n_points
                )
                for iid in np.unique(c.instance_ids):
                    on = at[c.point_indices[c.instance_ids == iid]]
                    claims[str(iid)].append(on[on >= 0])
            n += up.size
        xyz, moving = np.concatenate(pts), np.concatenate(moves)
        # What each track's masks claim of the frame's returns, and how many
        # tracks claim each: a return only another track's masks are on is that
        # object's, whichever box it falls in.
        own: dict[str, np.ndarray] = {}
        for f in tfs:
            own[f.track_id] = mine = np.zeros(n, bool)
            for iid in _instances(instance_of, f, chunk_id) if instance_of else ():
                for on in claims.get(iid, ()):
                    mine[on] = True
        claimed = sum(own.values(), np.zeros(n, int))
        for f in tfs:
            on = points_in_box(xyz, _box(f), _COUNT_MARGIN_M)
            out.counts[_key(f)] = int(on.sum())
            if f.track_id in measured:
                if _key(f) in out.outlines:
                    off = [
                        (xyz[first : first + up.size][~on[first : first + up.size]], s)
                        for s, _, up, first, _ in whole
                    ]
                    out.outlines[_key(f)] = [
                        replace(
                            o,
                            beside=tuple(
                                outlines.beside(o, p, _box(f), times.sensor(s))
                                for p, s in off
                            ),
                        )
                        for o in out.outlines[_key(f)]
                    ]
                # The fused box may be fit to the returns, and end where they do.
                whose = _box(f.detector or f)
                its = points_in_box(xyz, whose, _COUNT_MARGIN_M)
                behind = hidden.hidden_end(
                    whose,
                    [
                        hidden.beams_to_end(
                            xyz[first : first + up.size],
                            w.origin,
                            its[first : first + up.size],
                            whose,
                            times.sensor(s),
                        )
                        for s, w, up, first, _ in whole
                    ],
                )
                on &= claimed <= own[f.track_id]
                if f.track_id in parked:
                    on &= ~moving
                if on.any():
                    out.returns[_key(f)] = Returns.of(
                        xyz[on], np.concatenate(fired)[on], behind
                    )
                out.beams[_key(f)] = []
                for s, w, up, first, t in whole:
                    hit = np.zeros(w.n_points, bool)
                    hit[up] = on[first : first + up.size]
                    out.beams[_key(f)].append(
                        roof.near(
                            w.xyz,
                            w.origin,
                            t,
                            hit,
                            _box(f),
                            measured[f.track_id],
                            times.sensor(s),
                        )
                    )
        for f in pooling:
            mine = own[f.track_id]
            cand = xyz[(mine if lifted else True) & (claimed <= mine) & ~moving]
            parts[f.track_id].append(cand[points_in_box(cand, _box(f), box_margin_m)])
        for f in tfs:
            if _key(f) in keep_points:
                out.kept[_key(f)] = views.object_points(xyz, _box(f), point_margin_m)
    for tid, p in parts.items():
        pool = refine.one_per_voxel(np.concatenate(p), voxel_m)
        out.pools.setdefault(tid, []).append(pool)
    return out


def _same_way(rays: np.ndarray, at: np.ndarray) -> list[int]:
    """For each (K, 2) direction, the (N, 2) ray that points most its way."""
    unit = rays / np.maximum(np.hypot(*rays.T), 1e-6)[:, None]
    return [int(np.argmax(unit @ a)) for a in at]


@dataclass(frozen=True)
class Phase3:
    """One track refined training-free, one box per frame (one per instant)."""

    boxes: list[Box3D]
    directed: list[bool]
    residual_smoothness: Optional[float]
    source: str  # AGGREGATE, PERCENTILE or ESTIMATE
    velocity: np.ndarray  # (N, 2) m/s, zero for a parked box
    ego_xy: np.ndarray  # (N, 2)
    still: bool = False  # one pose for every frame, but its bottom
    moves: Optional[np.ndarray] = None  # (N,) bool, the frames it moves at; None: still


def refine_track(
    cfg: ComponentConfig,
    frames: list[TrackFrame],
    summary: TrackSummary,
    counts: dict[Key, int],
    points: Optional[np.ndarray],
    grounds: dict[str, Optional[GroundGrid]],
    poses: dict[str, PoseLookup],
    trusted: Optional[np.ndarray] = None,
) -> Phase3:
    """frames one per instant; points is the parked region's gathered cloud
    (None for a track not aggregated); trusted (len(frames),) bool, the
    frames that may give the track its size (trusted_frames)."""
    ego = np.array(
        [
            poses[f.chunk_id].at(f.reference_timestamp_ns).world_T_ego[:2, 3]
            for f in frames
        ]
    )
    home = Counter(f.chunk_id for f in frames).most_common(1)[0][0]
    parked_box = (
        refine.refine_parked(points, grounds[home], cfg.parked, summary.cls)
        if points is not None
        else None
    )
    if parked_box is not None:
        n = len(frames)
        return Phase3(
            [parked_box] * n, [False] * n, None, AGGREGATE, np.zeros((n, 2)), ego, True
        )
    r = moving(cfg, frames, summary, counts, ego, grounds, trusted)
    return Phase3(
        r.boxes,
        r.heading_directed,
        r.residual_smoothness,
        PERCENTILE,
        r.velocity,
        ego,
        moves=r.moves,
    )


def moving(cfg, frames, summary, counts, ego, grounds, trusted=None):
    return refine.refine_moving(
        np.array([f.reference_timestamp_ns for f in frames], dtype=np.int64),
        [_box(f) for f in frames],
        np.array([counts[_key(f)] for f in frames]),
        ego,
        [grounds[f.chunk_id] for f in frames],
        cfg.moving,
        cls=summary.cls,
        trusted=trusted,
        detected=_detected(frames),
    )


def _detected(frames: list[TrackFrame]) -> np.ndarray:
    """(N, 2) heading and score of each frame's detector box, NaN without one."""
    return np.array(
        [
            (f.detector.heading, f.detector.score) if f.detector else (np.nan,) * 2
            for f in frames
        ]
    )


def with_facing(
    line: dict[str, list[TrackFrame]],
    summary_of: dict[str, TrackSummary],
    p3: dict[str, Phase3],
    window_s: float,
) -> dict[str, Phase3]:
    """p3 with the direction people face where they don't walk: the detector's
    (refine.facing_while_standing), where it is right about this recording's people
    who walk (refine.knows_people). Where it isn't, nobody who stands faces a known
    way: they keep their heading and aren't directed, but within window_s / 2 of a
    frame they walk at."""
    people = {
        t: _detected(line[t])
        for t, p in p3.items()
        if summary_of[t].cls == "pedestrian" and p.moves is not None
    }
    heading = {t: np.array([b.heading for b in p3[t].boxes]) for t in people}
    at = {t: p3[t].moves & np.isfinite(d[:, 0]) for t, d in people.items()}
    share, n = refine.knows_people(
        [(heading[t][at[t]], d[at[t], 0]) for t, d in people.items()]
    )
    good = share >= _KNOWS_PEOPLE
    if people:
        log.info(
            "the detector's direction is right on %.0f %% of %d boxes of people who "
            "walk: it %s those who stand",
            100 * share,
            n,
            "is taken for" if good else "says nothing about",
        )
    out = dict(p3)
    for t, d in people.items():
        p, moves = p3[t], p3[t].moves
        s = np.array([f.reference_timestamp_ns for f in line[t]], np.int64)
        s = (s - s[0]) * 1e-9
        if not good and moves.any():
            near = np.abs(s[:, None] - s[moves]).min(1) < window_s / 2
            out[t] = replace(p, directed=[bool(x) for x in near])
        elif good and np.isfinite(d).any():
            facing = refine.facing_while_standing(
                s, heading[t] if moves.any() else None, moves, d, window_s
            )
            out[t] = replace(
                p,
                boxes=[replace(b, heading=float(h)) for b, h in zip(p.boxes, facing)],
                directed=[True] * len(p.boxes),
            )
    return out


def with_front(frames: list[TrackFrame], cls: Optional[str], p3: Phase3) -> Phase3:
    """p3 with the front its detector boxes agree on, for a vehicle or
    two-wheeler whose motion gave none: the boxes turned by pi or left, and
    directed. Nothing else changes, and nothing at all where they don't agree.

    Nor does a vehicle's motion give one where it covers less way along its axis
    than its own length: its centres drift that far with the faces seen. Over a
    longer way motion stays first, as a few detector boxes can all be wrong."""
    kind = CLASS_GROUP.get(cls)
    if kind not in ("vehicle", "two_wheeler"):
        return p3
    if any(p3.directed):
        path = np.array([(b.cx, b.cy, b.heading) for b in p3.boxes])
        way = abs(refine.way_along(path[:, :2], path[:, 2]))
        if kind != "vehicle" or way >= p3.boxes[0].l:
            return p3
    vote = refine.front_vote(p3.boxes, _detected(frames))
    if abs(vote) < _CLEAR_FRONT:
        return p3
    boxes = p3.boxes
    if vote < 0:
        boxes = [
            replace(b, heading=b.heading + (-math.pi if b.heading > 0 else math.pi))
            for b in boxes
        ]
    return replace(p3, boxes=boxes, directed=[True] * len(boxes))


def measurements(b: "Bag", tid: str) -> tuple[estimate.Track, np.ndarray]:
    """(the track's measurements, the origin they are relative to). An untrusted
    frame's box and returns measure nothing: the path carries the box through it.
    Its outline does: a mask is the object's whatever the returns behind it hit."""
    frames, cls, trusted = b.line[tid], b.summary_of[tid].cls, b.trusted[tid]
    p3, still = b.boxes[tid], tid in b.parked
    seen = [
        (k, o) for k, f in enumerate(frames) for o in b.seen.outlines.get(_key(f), ())
    ]
    n = len(frames)
    stamps = np.array([f.reference_timestamp_ns for f in frames], np.int64)
    stamps = (stamps - stamps[0]) * 1e-9
    lag = np.zeros(n)  # when the laser passed it, less the stamp
    origin = np.array([p3.boxes[0].cx, p3.boxes[0].cy, p3.boxes[0].cz])
    det = np.full((n, 7), np.nan)
    ground_z = np.full(n, np.nan)
    over = []
    n_returns = np.zeros(n)
    hulls: list[Optional[np.ndarray]] = [None] * n
    behind = np.zeros((n, 2))
    for i, f in enumerate(frames):
        d = f.detector
        if trusted[i] and d is not None:
            det[i] = (
                *(np.array([d.cx, d.cy, d.cz - d.h / 2]) - origin),
                d.heading,
                d.l - estimate.DETECTOR_EXCESS_M[0],
                d.w - estimate.DETECTOR_EXCESS_M[1],
                d.h,
            )
        r = b.seen.returns.get(_key(f))
        lag[i] = b.seen.passed.get(_key(f), 0.0)  # an empty sweep passed nothing
        # Fewer than three returns span no footprint.
        if trusted[i] and r is not None and r.n >= 3:
            hulls[i] = r.hull - [*origin[:2], 0.0]
            n_returns[i], lag[i] = r.n, r.t
            if r.hidden is not None:
                behind[i] = r.hidden
        ground, box = b.grounds[f.chunk_id], p3.boxes[i]
        if trusted[i]:
            for part in b.seen.beams.get(_key(f), ()):
                z, hit, blur = roof.crossing(part, box, lag[i], p3.velocity[i])
                over.append((np.full(len(z), i), z - origin[2], hit, blur))
        if ground is not None and ground.measured_under(bev_corners(box)):
            ground_z[i] = ground.height_at(np.array([[box.cx, box.cy]]))[0] - origin[2]
    covered = np.zeros((len(seen), 2), bool)
    for j, (k, o) in enumerate(seen):
        r = b.seen.returns.get(_key(frames[k]))
        if r is not None:
            v = np.zeros(2) if still else p3.velocity[k]
            covered[j] = outlines.covered(o, r.hull, _box(frames[k]), v)
    if still:  # nothing moves it to another time
        lag[:] = 0
    t = estimate.frame_times(stamps + lag, stamps)
    for i, hull in enumerate(hulls):
        if hull is not None:
            hull[:, 2] = 0 if still else hull[:, 2] + stamps[i] - t[i]
    trk = estimate.Track(
        t=t - t[0],
        seen_dt=stamps + lag - t,
        ego=p3.ego_xy - origin[:2],
        det=det,
        hulls=hulls,
        n_returns=n_returns,
        ground_z=ground_z,
        size_mean=np.array(CLASS_MEAN_SIZE_M[cls]),
        slips=cls == "pedestrian",
        outlines=(
            estimate.Outlines(
                frame=np.array([k for k, _ in seen]),
                camera=np.unique([o.cam_id for _, o in seen], return_inverse=True)[1],
                dt=np.array(
                    [0.0 if still else o.dt + stamps[k] - t[k] for k, o in seen]
                ),
                origin=np.array([o.origin for _, o in seen]) - origin,
                normals=np.array([o.normals for _, o in seen]),
                covered=covered,
            )
            if seen
            else estimate.Outlines.none()
        ),
        roof=(
            estimate.Roof(*(np.concatenate(x) for x in zip(*over)))
            if over
            else estimate.Roof.none()
        ),
        still=still,
        hidden=behind,
    )
    return trk, origin


@contextlib.contextmanager
def _pool(workers: Optional[int]):
    """A map over processes. Each solves small systems: a BLAS thread per core
    in every one of them is ~60x slower than one, read when a process loads
    numpy."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(
        workers or max(1, (os.cpu_count() or 2) // 2),
        multiprocessing.get_context("spawn"),
    ) as pool:
        yield pool.map


def _estimable(
    line: dict[str, list[TrackFrame]], estimated: set[str], trusted: dict
) -> dict[str, list[TrackFrame]]:
    """The tracks estimate.py takes. A track without a detector box isn't one: the
    returns alone are what Phase 3 is made from, nothing says how far off they
    are, and estimating from them came out worse
    (docs/label_refinement_measurements.md, "Whole-track estimate")."""
    return {
        t: fs
        for t, fs in line.items()
        if t in estimated
        and any(ok and f.detector is not None for f, ok in zip(fs, trusted[t]))
    }


def _find_outlines(
    bag_id: str, lines: dict[str, list[TrackFrame]], chunks, calib, workers
) -> dict[Key, list[outlines.Outline]]:
    """The tracks' outlines."""
    t0 = time.monotonic()
    with _pool(workers) as map_:
        found = outlines.find(bag_id, lines, chunks, calib, partial(map_, chunksize=8))
    log.info(
        "%d outlines of %d tracks, %.0f s",
        sum(map(len, found.values())),
        len(found),
        time.monotonic() - t0,
    )
    out = defaultdict(list)
    for tid, seen in found.items():
        for k, o in seen:
            out[_key(lines[tid][k])].append(o)
    return dict(out)


def problems(b: "Bag") -> list[tuple]:
    """(track, the origin its positions are relative to, (its measurements,
    where its estimate starts, its size there)) of every track to estimate,
    starting from its Phase 3 boxes."""
    out = []
    for tid in _estimable(b.line, b.estimated, b.trusted):
        trk, origin = measurements(b, tid)
        bs = b.boxes[tid].boxes
        start = np.array([(x.cx, x.cy, x.heading, x.cz - x.h / 2) for x in bs])
        start[:, [0, 1, 3]] -= origin
        size = np.array([bs[0].l, bs[0].w, bs[0].h])
        if trk.still:
            # A pooled box can be a quarter turn off, which no gradient leaves.
            pose, size = estimate.detector_median(trk)
            start[:, :3] = pose[:3]
            has = np.isfinite(trk.det[:, 2])
            start[:, 3] = np.interp(trk.t, trk.t[has], trk.det[has, 2])
        out.append((tid, origin, (trk, start, size)))
    return out


def _settle(args) -> estimate.Solution:
    return estimate.settle(*args)


def estimate_tracks(b: "Bag", values: estimate.Noise) -> dict[str, Phase3]:
    """Each estimated track's boxes as estimate.py's one estimate from all of
    its measurements."""
    todo = problems(b)
    t0 = time.monotonic()
    with _pool(b.cfg.estimate.workers) as map_:
        sols = list(map_(_settle, [(*p, values) for _, _, p in todo]))
    log.info(
        "whole-track estimates: %d tracks, %d without convergence, %.0f s",
        len(sols),
        sum(not s.converged for s in sols),
        time.monotonic() - t0,
    )
    out = {}
    for (tid, origin, (trk, _, _)), sol in zip(todo, sols):
        length, width, height = (float(x) for x in sol.size)
        old, still = b.boxes[tid], tid in b.parked
        # Where the laser saw it: what the frame's returns and the labels show.
        at = sol.state[:, :2] + sol.state[:, 4:6] * trk.seen_dt[:, None]
        # A parked track's front is nobody's measurement here.
        directed = [False] * len(sol.state) if still else old.directed
        out[tid] = replace(
            old,
            boxes=[
                Box3D(
                    cx=float(xy[0] + origin[0]),
                    cy=float(xy[1] + origin[1]),
                    cz=float(y[3] + origin[2]) + height / 2,
                    w=width,
                    l=length,
                    h=height,
                    heading=(
                        math.atan2(math.sin(y[2]), math.cos(y[2]))
                        if front
                        else wrap_heading_half_pi(float(y[2]))
                    ),
                )
                for y, xy, front in zip(sol.state, at, directed)
            ],
            directed=directed,
            still=still,
            source=ESTIMATE,
            velocity=sol.state[:, 4:6].copy(),
            residual_smoothness=None,
        )
    return out


def trusted_frames(
    cfg: ComponentConfig, frames: list[TrackFrame], cls: Optional[str]
) -> np.ndarray:
    """(len(frames),) bool: the frames that may give the track its geometry:
    confident (TrackFrame.confident, with frames.confident_only) and with a
    box that passes cfg.size_gate for the track's class (all with the gate
    off). Every frame when none is: the track still needs a box, and its
    frames are all it has."""
    ok = np.array(
        [
            (f.confident or not cfg.frames.confident_only)
            and not cfg.size_gate.too_big(_box(f), cls)
            for f in frames
        ],
        bool,
    )
    return ok if ok.any() else np.ones(len(frames), bool)


@dataclass(frozen=True)
class SlfOutcome:
    accepted: bool
    residual_silhouette: Optional[float]
    residual_lidar_fit: Optional[float]


def _value(x: float) -> Optional[float]:
    return None if math.isnan(x) else float(x)


def slf_problem(
    cfg: ComponentConfig,
    frames: list[TrackFrame],
    summary: TrackSummary,
    p3: Phase3,
    selected: list[views.View],
    points: dict[int, np.ndarray],
    chunks: dict[str, views.Chunk],
    calib: Calibration,
):
    """The track's SLF fit (views.problem), or None when fewer than
    slf.min_views of its views could be built. Its heading is corrected
    (slf.Problem.yaw_mode) for classes in slf.fit_yaw_classes: one angle for a
    parked vehicle's one box, a correction over time for any other track."""
    if summary.cls not in cfg.slf.fit_yaw_classes:
        yaw_mode = "fixed"
    elif p3.still:
        yaw_mode = "shared"
    else:
        yaw_mode = "free"
    prob = views.problem(
        frames[0].track_id,
        summary.cls,
        frames,
        p3.boxes,
        p3.velocity,
        p3.ego_xy,
        not p3.still and summary.cls not in cfg.moving.centred_classes,
        selected,
        points,
        chunks,
        calib,
        cfg.slf,
        yaw_mode,
    )
    return prob if prob.origin.shape[0] >= cfg.slf.min_views else None


def apply_slf(
    cfg: ComponentConfig,
    frames: list[TrackFrame],
    summary: TrackSummary,
    p3: Phase3,
    fit,
) -> tuple[Phase3, SlfOutcome]:
    """Write SLF's evaluated geometry where it passes its gates (silhouette
    gain and residual, LiDAR residual, and slf.size_gate on the fitted size
    against the track's class); otherwise keep Phase 3 and its own residuals
    on the views."""
    gain = fit.start_residual_silhouette - fit.residual_silhouette
    need = cfg.slf.min_silhouette_gain_by_class.get(
        summary.cls, cfg.slf.min_silhouette_gain
    )
    lidar_ok = (
        math.isnan(fit.residual_lidar)
        or fit.residual_lidar <= cfg.slf.max_residual_lidar_m
    )
    length, width, height = (float(x) for x in fit.size)
    fitted = Box3D(cx=0.0, cy=0.0, cz=0.0, w=width, l=length, h=height, heading=0.0)
    if not (
        gain >= need
        and fit.residual_silhouette <= cfg.slf.max_residual_silhouette
        and lidar_ok
        and not cfg.slf.size_gate.too_big(fitted, summary.cls)
    ):
        return p3, SlfOutcome(
            False,
            _value(fit.start_residual_silhouette),
            _value(fit.start_residual_lidar),
        )
    centres = np.asarray(fit.centres)
    headings = np.asarray(fit.headings)
    if (
        centres.shape != (len(frames), 3)
        or headings.shape != (len(frames),)
        or not np.isfinite(centres).all()
        or not np.isfinite(headings).all()
    ):
        raise ValueError(
            "SLF must return a finite evaluated centre and heading for every "
            "track frame"
        )
    # Residuals describe these exact poses. Re-running moving() here would
    # smooth a different trajectory and re-sample ground the fitter held
    # fixed, invalidating both the optimization and its quality gates. The
    # correction is at most max_yaw_correction_deg, so a directed heading
    # keeps its front.
    boxes = [
        Box3D(
            cx=float(c[0]),
            cy=float(c[1]),
            cz=float(c[2]),
            w=width,
            l=length,
            h=height,
            heading=(
                math.atan2(math.sin(h), math.cos(h))
                if directed
                else wrap_heading_half_pi(float(h))
            ),
        )
        for c, h, directed in zip(centres, headings, p3.directed)
    ]
    new = replace(p3, boxes=boxes, source=SLF)
    return new, SlfOutcome(
        True, _value(fit.residual_silhouette), _value(fit.residual_lidar)
    )


def rows(
    frames: list[TrackFrame],
    summary: TrackSummary,
    p3: Phase3,
    outcome: Optional[SlfOutcome],
) -> list[RefinedBox]:
    confidence = float(np.median([f.score for f in frames]))
    return [
        RefinedBox(
            track_id=f.track_id,
            chunk_id=f.chunk_id,
            sweep_id=f.sweep_id,
            reference_timestamp_ns=f.reference_timestamp_ns,
            cx=b.cx,
            cy=b.cy,
            cz=b.cz,
            w=b.w,
            l=b.l,
            h=b.h,
            heading=b.heading,
            heading_directed=d,
            cls=summary.cls,
            motion_state=summary.motion_state,
            size_source=p3.source,
            confidence=confidence,
            owned=f.owned,
            residual_silhouette=outcome.residual_silhouette if outcome else None,
            residual_lidar_fit=outcome.residual_lidar_fit if outcome else None,
            residual_smoothness=p3.residual_smoothness,
        )
        for f, b, d in zip(frames, p3.boxes, p3.directed)
    ]


def _recipe(
    cfg: ComponentConfig, bag_id: str, chunk_id: str, noise_path: Optional[str]
) -> made_from.Recipe:
    """What one chunk brings to the bag's refined labels."""
    inputs = {
        "tracking": made_from.run_of("tracking", bag_id, chunk_id),
        "lidar_preprocessing": made_from.run_of(
            "lidar_preprocessing", bag_id, chunk_id
        ),
        "poses": made_from.file_id(poses_path(bag_id, chunk_id)),
    }
    if cfg.parked.aggregate_classes or cfg.estimate.enabled:
        inputs["semantic_lifting"] = made_from.run_of(
            "semantic_lifting", bag_id, chunk_id
        )
    if cfg.slf.enabled or (cfg.estimate.enabled and cfg.estimate.outlines):
        inputs["perception_2d masks"] = made_from.run_of(
            "perception_2d", bag_id, chunk_id, "masks"
        )
        inputs["calibration"] = made_from.calibration_id(bag_id, ["cameras"])
        inputs["frame_index"] = made_from.file_id(frame_index_path(bag_id, chunk_id))
    if noise_path is not None:
        # Its content; its name changes nothing.
        inputs["noise values"] = made_from.file_id(noise_path)
    return made_from.Recipe.of(
        cfg, inputs, ignore=("slf.device", "estimate.workers", "estimate.noise")
    )


def _write_chunk_manifest(
    bag_id: str,
    chunk_id: str,
    config_path: Optional[str],
    with_views: bool,
    made: made_from.Recipe,
    with_lifted: bool = False,
    noise_path: Optional[str] = None,
) -> None:
    """Record the config and inputs behind this chunk's labels. with_lifted:
    points of a parked or estimated track were read, less what other objects
    claim."""
    root = chunk_root(bag_id, chunk_id)
    lifted_inputs = (
        {
            "manifest_semantic_lifting": (
                f"{root}/{common_manifest.component_manifest_name('semantic_lifting')}"
            ),
        }
        if with_lifted
        else {}
    )
    view_inputs = (
        {
            "frame_index": frame_index_path(bag_id, chunk_id),
            "manifest_perception_2d": (
                f"{root}/{common_manifest.component_manifest_name('perception_2d')}"
            ),
        }
        if with_views
        else {}
    )
    common_manifest.write(
        component="label_refinement",
        bag_id=bag_id,
        chunk_id=chunk_id,
        inputs={
            "tracks": tracks_path(bag_id),
            "track_summaries": track_summaries_path(bag_id),
            "manifest_lidar_preprocessing": (
                f"{root}/{common_manifest.component_manifest_name('lidar_preprocessing')}"
            ),
            **view_inputs,
            **lifted_inputs,
            **({"noise_values": noise_path} if noise_path else {}),
        },
        outputs={"refined_labels": refined_labels_path(bag_id)},
        config_path=config_path,
        extra=made_from.record(_COMPONENT, bag_id, chunk_id, {made_from.OUTPUTS: made}),
        filename=common_manifest.component_manifest_name("label_refinement"),
    )


@dataclass(frozen=True)
class Bag:
    """A bag's tracks, what is measured of them, and their boxes so far."""

    cfg: ComponentConfig
    bag_id: str
    rows_of: dict[str, list[TrackFrame]]  # every tracks.parquet row
    line: dict[str, list[TrackFrame]]  # one frame per instant
    summary_of: dict[str, TrackSummary]
    parked: set[str]
    estimated: set[str]  # of the classes estimate.py takes
    trusted: dict[str, np.ndarray]  # trusted_frames() of each line
    outlined: bool  # whether their masks' outlines are measured
    chunks: dict[str, views.Chunk]  # empty where no mask is read
    calib: Optional[Calibration]
    selected: dict[str, list[views.View]]  # SLF's views
    seen: Gathered
    grounds: dict[str, Optional[GroundGrid]]
    boxes: dict[str, Phase3]


def load_bag(
    cfg: ComponentConfig,
    bag_id: str,
    frames: list[TrackFrame],
    summaries: list[TrackSummary],
) -> Bag:
    """Everything but the estimates and SLF."""
    rows_of: dict[str, list[TrackFrame]] = defaultdict(list)
    for f in frames:
        rows_of[f.track_id].append(f)
    line = {tid: tracks.per_instant(fs) for tid, fs in rows_of.items()}
    summary_of = {s.track_id: s for s in summaries}
    parked = {
        tid
        for tid in line
        if summary_of[tid].motion_state == PARKED
        and summary_of[tid].cls in cfg.parked.aggregate_classes
    }
    chunk_ids = sorted({f.chunk_id for fs in line.values() for f in fs})
    trusted = {
        tid: trusted_frames(cfg, fs, summary_of[tid].cls) for tid, fs in line.items()
    }
    untrusted = {
        _key(f) for tid, fs in line.items() for f, ok in zip(fs, trusted[tid]) if not ok
    }

    estimated: set[str] = set()
    if cfg.estimate.enabled:
        if not tracks.records_detector(bag_id):
            raise ValueError(
                f"bag {bag_id!r}: estimate.enabled needs the detector boxes "
                "tracks.parquet carries since they are kept through fusion; "
                "re-run tracking, or set estimate.enabled: false"
            )
        estimated = {t for t in line if summary_of[t].cls in cfg.estimate.classes}
    outlined = cfg.estimate.outlines and any(
        f.supporting_masklet_ids for t in estimated for f in line[t]
    )

    # SLF's views, chosen before the points are read: their frames keep theirs.
    slf_tracks = [
        tid
        for tid in line
        if cfg.slf.enabled and summary_of[tid].cls in cfg.slf.classes
    ]
    chunks: dict[str, views.Chunk] = {}
    calib = None
    selected: dict[str, list[views.View]] = {}
    if slf_tracks or outlined:
        calib = Calibration.load(bag_id)
        chunks = {cid: views.Chunk.load(bag_id, cid, frames) for cid in chunk_ids}
    if slf_tracks:
        for tid in slf_tracks:
            sel = views.select(
                [
                    v
                    for v in views.candidates(line[tid], chunks, calib, cfg.slf)
                    if trusted[tid][v.frame]
                ],
                cfg.slf.max_views,
            )
            if len(sel) >= cfg.slf.min_views:
                selected[tid] = sel
    keep = {_key(line[tid][v.frame]) for tid, sel in selected.items() for v in sel}

    seen = Gathered()
    if outlined:
        some = _estimable(line, estimated, trusted)
        seen.outlines = _find_outlines(
            bag_id, some, chunks, calib, cfg.estimate.workers
        )
    for cid in chunk_ids:
        gather(
            bag_id,
            cid,
            [f for fs in line.values() for f in fs if f.chunk_id == cid],
            parked,
            cfg.parked.box_margin_m,
            cfg.frames.canonical_lidar,
            cfg.parked.voxel_m,
            keep,
            cfg.slf.point_margin_m,
            untrusted,
            cfg.parked.points,
            {t: summary_of[t].cls for t in estimated},
            seen,
        )
    grounds = {cid: _ground(bag_id, cid) for cid in chunk_ids}
    poses = {cid: PoseLookup.load(bag_id, cid) for cid in chunk_ids}
    p3 = {
        tid: refine_track(
            cfg,
            fs,
            summary_of[tid],
            seen.counts,
            np.concatenate(seen.pools[tid]) if tid in seen.pools else None,
            grounds,
            poses,
            trusted[tid],
        )
        for tid, fs in line.items()
    }
    # Only which way people face: nothing before depends on it.
    p3 = with_facing(line, summary_of, p3, cfg.moving.smooth_window_s)

    return Bag(
        cfg,
        bag_id,
        rows_of,
        line,
        summary_of,
        parked,
        estimated,
        trusted,
        outlined,
        chunks,
        calib,
        selected,
        seen,
        grounds,
        p3,
    )


def run(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    force: bool = False,
    config_path: Optional[str] = None,
    accept_existing: bool = False,
) -> None:
    """Refine every track of the bag. Skips when refined labels exist unless
    force=True, and raises when they were made with other settings or inputs.
    accept_existing: refine nothing; record labels that predate the record of
    what made them as made with ``cfg``."""
    if not tracks.exists(bag_id):
        raise FileNotFoundError(f"bag {bag_id!r} has no tracks.parquet (run tracking)")
    frames, summaries = tracks.read(bag_id)
    chunk_ids = sorted({f.chunk_id for f in frames})
    noise_path = values = None
    if cfg.estimate.enabled and chunk_ids:
        noise_path = cfg.estimate.noise
        values = noise.load(noise_path)
    finished = refined_labels.exists(bag_id) and not force
    made_from.settle(
        _COMPONENT,
        bag_id,
        chunk_ids if finished else [],
        lambda cid: {made_from.OUTPUTS: _recipe(cfg, bag_id, cid, noise_path)},
        accept_existing=accept_existing,
        config_path=config_path,
    )
    if accept_existing:
        return
    if finished:
        log.info("bag %s already refined — skipping (use --force)", bag_id)
        return
    made = {cid: _recipe(cfg, bag_id, cid, noise_path) for cid in chunk_ids}
    b = load_bag(cfg, bag_id, frames, summaries)
    line, summary_of, p3 = b.line, b.summary_of, b.boxes
    dev = None
    if b.selected:
        from wato_label_refinement import slf

        dev = slf.device(cfg.slf.device)
        log.info("SLF on %d tracks, on %s", len(b.selected), dev)
    if values is not None:
        p3.update(estimate_tracks(b, values))

    # SLF, slf.batch_tracks tracks per fit.
    t0 = time.monotonic()
    fits: dict = {}
    batch: list = []

    def flush():
        from wato_label_refinement import slf

        for (tid, _), f in zip(
            batch, slf.fit_many([p for _, p in batch], cfg.slf, dev)
        ):
            fits[tid] = f
        batch.clear()

    for tid, sel in b.selected.items():
        fs = line[tid]
        kept = b.seen.kept
        on = {k: kept[_key(f)] for k, f in enumerate(fs) if _key(f) in kept}
        prob = slf_problem(
            cfg, fs, summary_of[tid], p3[tid], sel, on, b.chunks, b.calib
        )
        if prob is not None:
            batch.append((tid, prob))
        if len(batch) >= cfg.slf.batch_tracks:
            flush()
    if batch:
        flush()

    out: list[RefinedBox] = []
    n_aggregate = n_linked = n_slf = 0
    for tid, fs in line.items():
        p, outcome = p3[tid], None
        if tid in fits:
            p, outcome = apply_slf(cfg, fs, summary_of[tid], p, fits[tid])
            n_slf += outcome.accepted
        # Last: everything before takes a front from motion alone.
        p = with_front(fs, summary_of[tid].cls, p)
        n_aggregate += p.source == AGGREGATE
        n_linked += len({f.chunk_id for f in b.rows_of[tid]}) > 1
        refined = rows(fs, summary_of[tid], p, outcome)
        at = {x.reference_timestamp_ns: x for x in refined}
        # A shared instant's second row (the other chunk's) gets the same box.
        for f in b.rows_of[tid]:
            x = at[f.reference_timestamp_ns]
            out.append(
                x
                if (x.chunk_id, x.sweep_id) == (f.chunk_id, f.sweep_id)
                else replace(x, chunk_id=f.chunk_id, sweep_id=f.sweep_id, owned=f.owned)
            )
    for cid in made:
        made_from.begin(_COMPONENT, bag_id, cid)
    refined_labels.write(bag_id, out)
    for cid in made:
        _write_chunk_manifest(
            bag_id,
            cid,
            config_path,
            bool(b.selected) or b.outlined,
            made[cid],
            with_lifted=bool(b.parked or b.estimated),
            noise_path=noise_path,
        )
    log.info(
        "label_refinement complete for bag %s: %d tracks (%d across chunks, %d "
        "parked from their accumulated points, %d SLF fits of which %d kept, "
        "%.0f s), %d boxes; %d of %d track frames gave no geometry (not "
        "confident, or too big for their class)",
        bag_id,
        len(line),
        n_linked,
        n_aggregate,
        len(fits),
        n_slf,
        time.monotonic() - t0,
        len(out),
        sum(int((~ok).sum()) for ok in b.trusted.values()),
        sum(len(fs) for fs in line.values()),
    )


def measure_noise(
    cfg: ComponentConfig,
    bag_ids: Iterable[str],
    out_path: str,
    leave_out: Iterable[tuple[str, str]] = (),
) -> estimate.Noise:
    """Measure a scanner's noise (noise.py) from tracked bags recorded with it,
    and write it to out_path. leave_out: (bag, chunk) whose instants give
    nothing, so that they can judge the values."""
    leave_out, bag_ids = list(leave_out), list(dict.fromkeys(bag_ids))
    if other := {b for b, _ in leave_out} - set(bag_ids):
        raise ValueError(f"--leave-out names {sorted(other)}, which isn't measured")
    todo, bags, scanners = [], [], set()
    for bag_id in bag_ids:
        rows = {c["chunk_id"]: c for c in read_rows(chunks_index_path(bag_id))}
        out = sorted(c for x, c in leave_out if x == bag_id)
        if unknown := set(out) - rows.keys():
            raise ValueError(f"bag {bag_id!r} has no chunk {sorted(unknown)}")
        spans = [
            (rows[c]["t_overlap_start_ns"], rows[c]["t_overlap_end_ns"]) for c in out
        ]
        frames, summaries = tracks.read(bag_id)
        # Its neighbours decode part of a chunk's span too.
        frames = [
            f
            for f in frames
            if not any(a <= f.reference_timestamp_ns <= z for a, z in spans)
        ]
        chunk_ids = sorted({f.chunk_id for f in frames})
        scanners.add(noise.scanner_of(bag_id, chunk_ids))
        bags.append(dict(bag=bag_id, clips=chunk_ids, left_out=out))
        todo.append((bag_id, frames, summaries))
    if len(scanners) != 1:
        raise ValueError(f"one scanner at a time, not {sorted(scanners)}")
    with _pool(cfg.estimate.workers) as map_:
        found = [
            p
            for bag_id, frames, summaries in todo
            for _, _, p in problems(load_bag(cfg, bag_id, frames, summaries))
        ]
        try:
            values, _ = noise.measure(found, map_=map_)
        except noise.TooFewTracksError as exc:
            clips = "; ".join(f"{b['bag']} {', '.join(b['clips'])}" for b in bags)
            raise noise.TooFewTracksError(f"{clips}: {exc}. No file written") from exc
    measured = dict(tracks=len(found), recordings=bags)
    noise.write(out_path, values, scanners.pop(), measured)
    log.info("noise of %d tracks written to %s", len(found), out_path)
    return values
