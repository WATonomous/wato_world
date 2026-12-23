"""The symptom profile: what an output's boxes get wrong, in the terms a
person reviewing them uses — a box facing backwards, a box where nothing is,
two boxes on one object, a box that wobbles, an identity that changes.

Every stage's eval script reports it beside its own tables, for proposals
(each source), tracks and refined labels alike. profile() is the core and
takes frames in memory; build_frames() makes them from a bag's artifacts,
from the predictions refined_preds / track_preds / proposal_preds key by
(chunk_id, reference sweep_id). Two halves:

**Against ground truth** (frames with truth; matching as
wato_common.eval.boxes: nuScenes' greedy centre distance, class-agnostic,
with ignore-GT and ignore regions):

- heading: each match's heading error modulo 2π, as nuScenes' AOE scores
  orientation for every class but barriers, beside the modulo-π error the
  stages' own tables report. A flip is an error over FLIP_DEG: the box's
  front nearer the object's back. Split by ground-truth class × motion and by
  what the prediction declares about its front (Pred.directed).
- false positives in TIDE's categories (Bolya et al., ECCV 2020, §2.2), its
  IoU thresholds read as centre distances to the cared-for ground truth:
  Dupe, one within the match distance (a higher-scoring box took it, or the
  greedy match would have); Loc, the nearest within BACKGROUND_M, nuScenes'
  widest threshold; Bkg, none within it. Matching is class-agnostic, so
  TIDE's Cls and Both don't arise.
- jitter: for each ground-truth object, from one labelled instant to its
  next where it is matched both times, how much the prediction's error
  changes — centre (BEV), heading, length, width. A box off by a constant has
  none; one wobbling about the object has it. It follows the object, not the
  prediction's id, so sources without identity get it too.
- overlaps: pairs of predictions (not of one track) at one instant whose BEV
  overlap, as a share of the smaller box's own area, reaches DetZero's
  track-merge threshold for that box's class group (OVERLAP_THRESHOLD), and
  the same count on the ground truth there: real scenes have some (riders
  over their cycles, people at trucks), so the ground truth is the floor.
- identity (sources with track ids): CLEAR's IDSW and Frag
  (wato_common.eval.mot), and each IDSW as SimpleTrack splits them (Pang et
  al., arXiv 2111.09621, Fig. 6): early termination, the object's previous
  track had no box in that frame; wrong association, it had one.

**Without ground truth** (every frame, so WATO bags too):

- front: the share of boxes declaring a front and, where a box carries an
  independent directed heading (Pred.reference_heading: refined_preds
  attaches the best matching BEVFusion box), how often the two agree within
  FLIP_DEG.
- jitter: each track's frame-to-frame second difference of its centre
  (metres per frame step, three consecutive frames) and change of heading
  (two). It also holds real acceleration, a few centimetres a step for a car
  at 10–20 Hz. Front flips: steps over FLIP_DEG between two boxes that both
  declare a front.
- overlaps: as above, on every frame.

Headings of boxes that don't declare a front are compared modulo π
throughout, so a box crossing the ±90° wrap of the undirected convention
(wato_common.tracking.boxes) isn't counted as a half turn it never made.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Hashable, Mapping, Optional, Sequence

import numpy as np

from wato_common.artifact_store import chunks_index_path
from wato_common.artifacts import detections_3d, proposals, refined_labels, tracks
from wato_common.artifacts.gt_boxes import GtBox
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
from wato_common.chunk_spans import owned_windows
from wato_common.eval import mot
from wato_common.eval.boxes import (
    DISTANCE_THRESHOLDS_M,
    Scored,
    heading_error_deg,
    match_frame,
)
from wato_common.eval.instants import box_of, gt_by_time, labelled_instants
from wato_common.io.parquet_io import read_rows
from wato_common.schemas import Box3D
from wato_common.tracking.boxes import bev_inside_fraction

# TIDE's background threshold, read as nuScenes' widest centre distance (m).
BACKGROUND_M = DISTANCE_THRESHOLDS_M[-1]
# A heading this far from the truth points nearer the object's back than its
# front: the definition of a flip, not a tuned cut.
FLIP_DEG = 90.0
# DetZero's class groups (Waymo's Vehicle / Pedestrian / Cyclist) over this
# pipeline's taxonomy, and its track-merge thresholds: BEV overlap over the
# box's own area (PJLab-ADG/DetZero, tk_model_cfgs/waymo_detzero_track.yaml
# TRACK_MERGE.CLASS_THRESHOLD; track_manager.py overlap_track_merge).
CLASS_GROUP = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "pedestrian": "pedestrian",
    "bicycle": "cyclist",
    "motorcycle": "cyclist",
}
OVERLAP_THRESHOLD = {"vehicle": 0.5, "pedestrian": 0.4, "cyclist": 0.4}
# Detections weaker than the car's own confidence_threshold (proposal_generation's
# fusion_detector.min_score) are no reference for a box's front.
REFERENCE_MIN_SCORE = 0.08

FRONT = "front"  # Pred.directed True
NO_FRONT = "no_front"  # Pred.directed False
UNDECLARED = "undeclared"  # Pred.directed None


@dataclass(frozen=True)
class Pred:
    """One predicted box at a frame."""

    box: Box3D
    score: float = 1.0
    cls: Optional[str] = None
    # None: the source keeps no identity (proposals).
    track_id: Optional[Hashable] = None
    # True: the heading claims the front; False: it claims not to know it;
    # None: the source's convention says nothing either way.
    directed: Optional[bool] = None
    range_m: float = 0.0  # from the ego, for range bands (labelled frames)
    # An independent directed heading of the same object, e.g. a matched
    # detector box's, to check a declared front against without ground truth.
    reference_heading: Optional[float] = None
    # The source row, for callers' own source-specific numbers; never read here.
    row: Any = field(default=None, compare=False)

    def scored(self) -> Scored:
        return Scored(self.box, score=self.score, cls=self.cls, range_m=self.range_m)


@dataclass(frozen=True)
class Truth:
    """A labelled instant's ground truth, as wato_common.eval.instants makes
    it: cls None is ignore-GT, region an ignore region."""

    boxes: tuple[Scored, ...]
    ids: tuple[Hashable, ...]  # one per box: the object's identity across instants
    groups: tuple[Optional[str], ...]  # one per box, e.g. "car:parked"

    def __post_init__(self):
        if not len(self.boxes) == len(self.ids) == len(self.groups):
            raise ValueError("Truth boxes, ids and groups differ in length")


@dataclass(frozen=True)
class Frame:
    """One frame of an output: its boxes, and its ground truth when labelled."""

    t_ns: int
    preds: tuple[Pred, ...] = ()
    truth: Optional[Truth] = None
    # What build_frames made it from: (chunk_id, LabelledInstant or
    # lidar_sweeps.Frame); for callers, never read here.
    origin: Any = field(default=None, compare=False)


# --------------------------------------------------------------------------- #
# The core
# --------------------------------------------------------------------------- #


def profile(frames: Sequence[Frame], distance_m: float = 2.0) -> dict:
    """The symptom profile of one output's frames (in time order, each frame
    of the output once), matched within distance_m (module docstring)."""
    t = [f.t_ns for f in frames]
    if any(b < a for a, b in zip(t, t[1:])):
        raise ValueError("frames must be in time order")
    labelled = [k for k, f in enumerate(frames) if f.truth is not None]
    return dict(
        distance_m=distance_m,
        gt=_against_truth(frames, labelled, distance_m) if labelled else None,
        gt_free=_without_truth(frames),
    )


def mot_frames(frames: Sequence[Frame], distance_m: float) -> list[mot.MotFrame]:
    """The labelled frames for wato_common.eval.mot: cared-for ground truth,
    and the boxes not matched to ignore-GT, with their track ids."""
    out = []
    for f in frames:
        if f.truth is None:
            continue
        m = match_frame([p.scored() for p in f.preds], f.truth.boxes, distance_m)
        out.append(_mot_frame(f, m, distance_m))
    return out


def _mot_frame(f: Frame, m, distance_m: float) -> mot.MotFrame:
    tr = f.truth
    cared = [j for j, g in enumerate(tr.boxes) if g.cls is not None]
    ignored = set(m.ignored_preds)
    kept = [i for i in range(len(f.preds)) if i not in ignored]
    g_xy = np.array([[tr.boxes[j].box.cx, tr.boxes[j].box.cy] for j in cared])
    t_xy = np.array([[f.preds[i].box.cx, f.preds[i].box.cy] for i in kept])
    return mot.MotFrame(
        tuple(tr.ids[j] for j in cared),
        tuple(f.preds[i].track_id for i in kept),
        mot.distance_similarity(g_xy, t_xy, distance_m),
    )


def _front(p: Pred) -> str:
    return {True: FRONT, False: NO_FRONT, None: UNDECLARED}[p.directed]


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _error_2pi_deg(a: float, b: float) -> float:
    return abs(math.degrees(_wrap(a - b)))


def _change_deg(p0: Pred, p1: Pred, h0: float, h1: float) -> float:
    """|h1 − h0| in degrees: modulo 2π when both boxes declare a front,
    modulo π otherwise."""
    if p0.directed and p1.directed:
        return _error_2pi_deg(h1, h0)
    return heading_error_deg(h1, h0)


def _stats(v: Sequence[float]) -> dict:
    return dict(
        n=len(v),
        median=float(np.median(v)) if len(v) else None,
        p90=float(np.percentile(v, 90)) if len(v) else None,
    )


def _heading_summary(e: list[tuple[float, float]]) -> dict:
    a = np.array(e, float).reshape(-1, 2)
    return dict(
        n=len(e),
        median_deg=float(np.median(a[:, 1])) if e else None,
        p90_deg=float(np.percentile(a[:, 1], 90)) if e else None,
        flip_rate=float(np.mean(a[:, 1] > FLIP_DEG)) if e else None,
        median_deg_mod_pi=float(np.median(a[:, 0])) if e else None,
        p90_deg_mod_pi=float(np.percentile(a[:, 0], 90)) if e else None,
    )


def _tide(box: Box3D, cared: Sequence[Box3D], distance_m: float) -> str:
    d = min((math.hypot(box.cx - g.cx, box.cy - g.cy) for g in cared), default=math.inf)
    if d <= distance_m:
        return "dupe"
    if d <= BACKGROUND_M:
        return "loc"
    return "bkg"


class _Overlaps:
    """Frames with overlapping boxes (module docstring), and the class pairs."""

    def __init__(self):
        self.frames = 0
        self.frames_with = 0
        self.pairs: Counter = Counter()

    def add(self, items: Sequence[tuple[Box3D, Optional[str], Optional[Hashable]]]):
        """items: one frame's (box, class, identity) — boxes of one identity
        are never a pair."""
        self.frames += 1
        found = False
        n = len(items)
        if n > 1:
            xy = np.array([[b.cx, b.cy] for b, _, _ in items])
            r = np.array([0.5 * math.hypot(b.l, b.w) for b, _, _ in items])
            d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
            near = np.argwhere(np.triu(d <= r[:, None] + r[None, :], k=1))
            for i, j in near:
                (a, ca, ia), (b, cb, ib) = items[i], items[j]
                if ia is not None and ia == ib:
                    continue
                if _overlapping(a, ca, b, cb):
                    found = True
                    self.pairs["/".join(sorted((str(ca), str(cb))))] += 1
        self.frames_with += found

    def summary(self) -> dict:
        return dict(
            frames=self.frames,
            share_of_frames=self.frames_with / self.frames if self.frames else None,
            pairs=sum(self.pairs.values()),
            by_class_pair=dict(self.pairs.most_common()),
        )


def _overlapping(a: Box3D, ca: Optional[str], b: Box3D, cb: Optional[str]) -> bool:
    """Whether the smaller box's BEV overlap with the other, over its own
    area, reaches its class group's DetZero threshold (no group: never)."""
    if a.l * a.w > b.l * b.w:
        a, ca, b, cb = b, cb, a, ca
    group = CLASS_GROUP.get(ca)
    return group is not None and bev_inside_fraction(a, b) >= OVERLAP_THRESHOLD[group]


def _against_truth(
    frames: Sequence[Frame], labelled: list[int], distance_m: float
) -> dict:
    heading: dict[str, list[tuple[float, float]]] = defaultdict(list)
    by_front: dict[str, list[tuple[float, float]]] = defaultdict(list)
    fp: Counter = Counter()
    fp_cls: dict[str, Counter] = defaultdict(Counter)
    seq: dict[Hashable, list] = defaultdict(
        list
    )  # gt id -> (t, pred | None, gt box, group)
    pred_overlaps, gt_overlaps = _Overlaps(), _Overlaps()
    has_ids = any(p.track_id is not None for f in frames for p in f.preds)
    mots: list[mot.MotFrame] = []
    mot_k: list[int] = []
    n_gt = n_pred = hits = 0
    for k in labelled:
        f = frames[k]
        tr = f.truth
        m = match_frame([p.scored() for p in f.preds], tr.boxes, distance_m)
        cared = [j for j, g in enumerate(tr.boxes) if g.cls is not None]
        ignored = set(m.ignored_preds)
        n_gt += len(cared)
        n_pred += len(f.preds) - len(ignored)
        hits += len(m.pairs)
        matched = {j: i for i, j in m.pairs}
        for i, j in m.pairs:
            p, g = f.preds[i], tr.boxes[j]
            e = (
                heading_error_deg(p.box.heading, g.box.heading),
                _error_2pi_deg(p.box.heading, g.box.heading),
            )
            heading["all"].append(e)
            heading[tr.groups[j] or "other"].append(e)
            by_front[_front(p)].append(e)
        for j in cared:
            i = matched.get(j)
            seq[tr.ids[j]].append(
                (
                    f.t_ns,
                    f.preds[i] if i is not None else None,
                    tr.boxes[j].box,
                    tr.groups[j],
                )
            )
        cared_boxes = [tr.boxes[j].box for j in cared]
        for i in m.false_positives:
            cat = _tide(f.preds[i].box, cared_boxes, distance_m)
            fp[cat] += 1
            fp_cls[str(f.preds[i].cls)][cat] += 1
        pred_overlaps.add(
            [
                (p.box, p.cls, p.track_id)
                for i, p in enumerate(f.preds)
                if i not in ignored
            ]
        )
        gt_overlaps.add([(tr.boxes[j].box, tr.boxes[j].cls, None) for j in cared])
        if has_ids:
            mots.append(_mot_frame(f, m, distance_m))
            mot_k.append(k)

    jitter: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for s in seq.values():
        s.sort(key=lambda x: x[0])
        for (t0, p0, g0, _), (t1, p1, g1, group) in zip(s, s[1:]):
            if p0 is None or p1 is None:
                continue
            r0 = np.array([p0.box.cx - g0.cx, p0.box.cy - g0.cy])
            r1 = np.array([p1.box.cx - g1.cx, p1.box.cy - g1.cy])
            for key in ("all", group or "other"):
                j = jitter[key]
                j["gap_s"].append((t1 - t0) * 1e-9)
                j["centre_m"].append(float(np.linalg.norm(r1 - r0)))
                j["heading_deg"].append(
                    _change_deg(
                        p0,
                        p1,
                        _wrap(p0.box.heading - g0.heading),
                        _wrap(p1.box.heading - g1.heading),
                    )
                )
                j["length_m"].append(abs((p1.box.l - g1.l) - (p0.box.l - g0.l)))
                j["width_m"].append(abs((p1.box.w - g1.w) - (p0.box.w - g0.w)))

    identity = None
    if has_ids:
        clear = mot.clear(mots)
        events = []
        for e in mot.id_switches(mots):
            f = frames[mot_k[e.frame]]
            old_there = any(p.track_id == e.previous_tracker_id for p in f.preds)
            events.append(
                dict(
                    t_ns=f.t_ns,
                    gt=e.gt_id,
                    previous_track=e.previous_tracker_id,
                    track=e.tracker_id,
                    cause="wrong_association" if old_there else "early_termination",
                )
            )
        causes = Counter(e["cause"] for e in events)
        identity = dict(
            IDSW=clear["IDSW"],
            Frag=clear["Frag"],
            early_termination=causes["early_termination"],
            wrong_association=causes["wrong_association"],
            events=events,
        )

    n_fp = sum(fp.values())
    return dict(
        instants=len(labelled),
        n_gt=n_gt,
        n_pred=n_pred,
        hits=hits,
        recall=hits / n_gt if n_gt else None,
        precision=hits / (hits + n_fp) if hits + n_fp else None,
        heading={k: _heading_summary(v) for k, v in sorted(heading.items())},
        heading_by_front={k: _heading_summary(v) for k, v in sorted(by_front.items())},
        false_positives=dict(
            n=n_fp,
            dupe=fp["dupe"],
            loc=fp["loc"],
            bkg=fp["bkg"],
            by_class={c: dict(v) for c, v in sorted(fp_cls.items())},
        ),
        jitter={
            k: dict(
                median_gap_s=float(np.median(v["gap_s"])),
                **{
                    m: _stats(v[m])
                    for m in ("centre_m", "heading_deg", "length_m", "width_m")
                },
            )
            for k, v in sorted(jitter.items())
        },
        overlaps=dict(pred=pred_overlaps.summary(), gt=gt_overlaps.summary()),
        identity=identity,
    )


def _without_truth(frames: Sequence[Frame]) -> dict:
    t = np.array([f.t_ns for f in frames], dtype=np.int64)
    fronts: Counter = Counter()
    fronts_cls: dict[str, Counter] = defaultdict(Counter)
    agree: dict[str, list[bool]] = defaultdict(list)
    overlaps = _Overlaps()
    by_track: dict[Hashable, list[tuple[int, Pred]]] = defaultdict(list)
    n_preds = 0
    for k, f in enumerate(frames):
        n_preds += len(f.preds)
        for p in f.preds:
            fronts[_front(p)] += 1
            fronts_cls[str(p.cls)][_front(p)] += 1
            if p.directed and p.reference_heading is not None:
                ok = _error_2pi_deg(p.box.heading, p.reference_heading) < FLIP_DEG
                agree["all"].append(ok)
                agree[str(p.cls)].append(ok)
            if p.track_id is not None:
                by_track[p.track_id].append((k, p))
        overlaps.add([(p.box, p.cls, p.track_id) for p in f.preds])

    second: dict[str, list[float]] = defaultdict(list)
    turn: dict[str, list[float]] = defaultdict(list)
    flips: Counter = Counter()
    for seq in by_track.values():
        seq.sort(key=lambda x: x[0])
        for (k0, p0), (k1, p1) in zip(seq, seq[1:]):
            if k1 != k0 + 1:
                continue
            d = _change_deg(p0, p1, p0.box.heading, p1.box.heading)
            for key in ("all", str(p1.cls)):
                turn[key].append(d)
                if p0.directed and p1.directed and d > FLIP_DEG:
                    flips[key] += 1
        for (k0, p0), (k1, p1), (k2, p2) in zip(seq, seq[1:], seq[2:]):
            if not k0 + 2 == k1 + 1 == k2:
                continue
            dd = math.hypot(
                p2.box.cx - 2 * p1.box.cx + p0.box.cx,
                p2.box.cy - 2 * p1.box.cy + p0.box.cy,
            )
            for key in ("all", str(p1.cls)):
                second[key].append(dd)

    def shares(c: Counter) -> dict:
        n = sum(c.values())
        return {k: c[k] / n for k in (FRONT, NO_FRONT, UNDECLARED)} if n else {}

    return dict(
        frames=len(frames),
        preds=n_preds,
        frame_period_s=float(np.median(np.diff(t))) * 1e-9 if len(t) > 1 else None,
        front=dict(
            shares=shares(fronts),
            by_class={c: shares(v) for c, v in sorted(fronts_cls.items())},
            reference_agreement={
                k: dict(n=len(v), agree=float(np.mean(v)))
                for k, v in sorted(agree.items())
            },
        ),
        jitter={
            k: dict(
                centre_second_difference_m=_stats(second.get(k, [])),
                heading_change_deg=_stats(turn[k]),
                front_flips=flips[k],
            )
            for k in sorted(turn)
        },
        overlaps=overlaps.summary(),
    )


# --------------------------------------------------------------------------- #
# Frames from a bag's artifacts
# --------------------------------------------------------------------------- #

Key = tuple[str, int]  # (chunk_id, reference sweep_id)


def _truth_group(b: GtBox) -> str:
    return f"{b.cls}:{b.motion_state or 'unknown'}"


def build_frames(
    bag_id: str,
    preds_by_source: Mapping[str, Mapping[Key, Sequence[Pred]]],
    canonical_lidar: Optional[str] = None,
    max_offset_ms: float = 25.0,
    chunks: Optional[Sequence[str]] = None,
) -> dict[str, list[Frame]]:
    """Each source's frames: every frame each chunk owns (its owned window,
    wato_common.chunk_spans), in time order, with that source's predictions
    there and, at a labelled instant (wato_common.eval.instants), the ground
    truth and each prediction's range from the ego. Ground truth is matched to
    frames once for all sources. Two labelled instants nearest one frame keep
    the nearer (a frame is one instant)."""
    gt = gt_by_time(bag_id)
    index = read_rows(chunks_index_path(bag_id))
    windows = owned_windows(index)
    out: dict[str, list[Frame]] = {s: [] for s in preds_by_source}
    for row in index:
        cid = row["chunk_id"]
        if chunks is not None and cid not in chunks:
            continue
        lo, hi = windows[cid]
        at: dict[int, Any] = {}
        if gt:
            for inst in labelled_instants(
                bag_id,
                cid,
                canonical_lidar,
                gt,
                int(max_offset_ms * 1e6),
                window=windows[cid],
            ):
                sid = inst.frame.reference_sweep_id
                if sid not in at or _offset(inst) < _offset(at[sid]):
                    at[sid] = inst
        for fr in ProcessedSweeps.load(bag_id, cid).frames(canonical_lidar):
            if not lo <= fr.reference_timestamp_ns < hi:
                continue
            inst = at.get(fr.reference_sweep_id)
            truth = None
            if inst is not None:
                truth = Truth(
                    inst.gts,
                    tuple((b.source, b.instance_id) for b in inst.boxes),
                    tuple(
                        _truth_group(b) if g.cls is not None else None
                        for b, g in zip(inst.boxes, inst.gts)
                    ),
                )
            for source, preds_at in preds_by_source.items():
                preds = list(preds_at.get((cid, fr.reference_sweep_id), ()))
                if inst is not None:
                    preds = [
                        replace(p, range_m=inst.range_of(p.box.cx, p.box.cy))
                        for p in preds
                    ]
                out[source].append(
                    Frame(
                        fr.reference_timestamp_ns,
                        tuple(preds),
                        truth,
                        origin=(cid, inst if inst is not None else fr),
                    )
                )
    for frames in out.values():
        frames.sort(key=lambda f: f.t_ns)
    return out


def _offset(inst) -> int:
    t = inst.boxes[0].timestamp_ns if inst.boxes else inst.frame.reference_timestamp_ns
    return abs(inst.frame.reference_timestamp_ns - t)


def track_preds(bag_id: str) -> dict[Key, list[Pred]]:
    """tracks.parquet's owned rows: undeclared fronts (the tracker's
    undirected convention)."""
    out: dict[Key, list[Pred]] = defaultdict(list)
    for f in tracks.read(bag_id)[0]:
        if f.owned:
            out[(f.chunk_id, f.sweep_id)].append(
                Pred(box_of(f), score=f.score, cls=f.cls, track_id=f.track_id, row=f)
            )
    return out


def refined_preds(bag_id: str, distance_m: float = 2.0) -> dict[Key, list[Pred]]:
    """refined_labels.parquet's owned rows, declaring a front as
    heading_directed says; a box with a front also carries the heading of
    the best-scoring detection_3d box of its class group within distance_m
    in that frame (score ≥ REFERENCE_MIN_SCORE), when the chunk has one."""
    rows = [b for b in refined_labels.read(bag_id) if b.owned]
    dets: dict[str, dict[int, list]] = {}
    for cid in sorted({r.chunk_id for r in rows}):
        by_sweep: dict[int, list] = defaultdict(list)
        if detections_3d.exists(bag_id, cid):
            for d in detections_3d.read(bag_id, cid)[1]:
                if d.score >= REFERENCE_MIN_SCORE and d.cls in CLASS_GROUP:
                    by_sweep[d.sweep_id].append(d)
        dets[cid] = by_sweep
    out: dict[Key, list[Pred]] = defaultdict(list)
    for r in rows:
        ref = None
        if r.heading_directed and r.cls in CLASS_GROUP:
            best = None
            for d in dets[r.chunk_id].get(r.sweep_id, ()):
                if (
                    CLASS_GROUP[d.cls] == CLASS_GROUP[r.cls]
                    and math.hypot(d.cx - r.cx, d.cy - r.cy) <= distance_m
                    and (best is None or d.score > best.score)
                ):
                    best = d
            ref = best.heading if best is not None else None
        out[(r.chunk_id, r.sweep_id)].append(
            Pred(
                box_of(r),
                score=r.confidence,
                cls=r.cls,
                track_id=r.track_id,
                directed=r.heading_directed,
                reference_heading=ref,
                row=r,
            )
        )
    return out


def proposal_preds(
    chunk_id: str,
    rows: Sequence[proposals.Proposal],
    member: Callable[[proposals.Proposal], bool],
) -> dict[Key, list[Pred]]:
    """One chunk's proposal rows (proposals.read) that `member` keeps (e.g.
    one provenance): no identity, undeclared fronts."""
    out: dict[Key, list[Pred]] = defaultdict(list)
    for p in rows:
        if member(p):
            out[(chunk_id, p.sweep_id)].append(
                Pred(box_of(p), score=p.score, cls=p.cls, row=p)
            )
    return out


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #


def _f(v, fmt: str = ".2f") -> str:
    return format(v, fmt) if v is not None else "-"


def _pct(v) -> str:
    return f"{100 * v:.1f}%" if v is not None else "-"


def format_profile(p: dict, label: str) -> list[str]:
    """A profile as the few lines the eval scripts print."""
    lines = []
    g = p["gt"]
    if g is not None:
        h = g["heading"].get("all")
        lines.append(
            f"symptoms [{label}]: {g['instants']} labelled instants, matched within "
            f"{p['distance_m']:g} m; recall {_f(g['recall'])}, precision {_f(g['precision'])}"
        )
        if h:
            lines.append(
                f"  heading: flips {_pct(h['flip_rate'])}, median {_f(h['median_deg'], '.1f')}° "
                f"(mod 180°: {_f(h['median_deg_mod_pi'], '.1f')}°); by front: "
                + ", ".join(
                    f"{k} {_pct(v['flip_rate'])} ({v['n']})"
                    for k, v in g["heading_by_front"].items()
                )
            )
            lines.append(
                "  flips by gt class:motion: "
                + ", ".join(
                    f"{k} {_pct(v['flip_rate'])} ({v['n']})"
                    for k, v in g["heading"].items()
                    if k != "all"
                )
            )
        fp = g["false_positives"]
        lines.append(
            f"  false positives {fp['n']}: Bkg {fp['bkg']}, Loc {fp['loc']}, Dupe {fp['dupe']} (TIDE)"
        )
        j = g["jitter"].get("all")
        if j:
            lines.append(
                f"  jitter vs gt over {j['centre_m']['n']} steps (median gap {j['median_gap_s']:.2f} s): "
                f"centre p50 {_f(j['centre_m']['median'], '.3f')} p90 {_f(j['centre_m']['p90'], '.3f')} m, "
                f"heading p50 {_f(j['heading_deg']['median'], '.1f')} p90 {_f(j['heading_deg']['p90'], '.1f')}°, "
                f"length p90 {_f(j['length_m']['p90'], '.2f')} m, width p90 {_f(j['width_m']['p90'], '.2f')} m"
            )
        o = g["overlaps"]
        lines.append(
            f"  overlaps at labelled instants: {_pct(o['pred']['share_of_frames'])} of instants "
            f"({o['pred']['pairs']} pairs), ground truth {_pct(o['gt']['share_of_frames'])} "
            f"({o['gt']['pairs']} pairs)"
        )
        idn = g["identity"]
        if idn:
            lines.append(
                f"  identity: IDSW {idn['IDSW']} (early termination {idn['early_termination']}, "
                f"wrong association {idn['wrong_association']}), Frag {idn['Frag']}"
            )
    else:
        lines.append(f"symptoms [{label}]: no ground truth")
    w = p["gt_free"]
    fr = w["front"]
    ref = fr["reference_agreement"].get("all")
    lines.append(
        f"  without gt: {w['frames']} frames ({_f(w['frame_period_s'], '.3f')} s apart), "
        f"{w['preds']} boxes; front declared on {_pct(fr['shares'].get(FRONT))}"
        + (
            f", agrees with the detector on {_pct(ref['agree'])} of {ref['n']}"
            if ref
            else ""
        )
    )
    j = w["jitter"].get("all")
    if j:
        c, h = j["centre_second_difference_m"], j["heading_change_deg"]
        lines.append(
            f"  track jitter: centre second difference p50 {_f(c['median'], '.3f')} "
            f"p90 {_f(c['p90'], '.3f')} m/step, heading change p50 {_f(h['median'], '.1f')} "
            f"p90 {_f(h['p90'], '.1f')}°/step, front flips {j['front_flips']}"
        )
    o = w["overlaps"]
    lines.append(
        f"  overlaps: {_pct(o['share_of_frames'])} of frames ({o['pairs']} pairs"
        + (
            ": "
            + ", ".join(f"{k} {n}" for k, n in list(o["by_class_pair"].items())[:4])
            if o["pairs"]
            else ""
        )
        + ")"
    )
    return lines
