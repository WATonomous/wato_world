"""Refining one track's boxes, training-free.

**Parked** (3D Auto Labeling's static path): every frame sees the car from a
different side, and it doesn't move, so each frame's points of the car inside
its box (the returns its lifted instance claims: config parked.points), all
frames together, are one cloud. Its largest dense group is the car; one box
is fit to it by Zhang et al.'s L-shape closeness criterion (parked.fit) and
lowered to the ground where some was measured under it, and every frame gets
it.

**Moving** (and unknown): one size for the whole track, a high percentile over
its densest frames (far frames see one face, so their boxes are small; LISO,
OYSTER). Each frame's box is placed on the observed box's corner nearest the
ego and extends away from it (OYSTER, CPD): the near face is where the points
are. An axis the observed box already spans at full size keeps its observed
centre. Heading is one model per track: a vehicle's detector boxes' modulo pi
(detected_heading), else its velocity's where it moves fast enough (VESPA;
track_heading), else its boxes' own. A vehicle's front is the end it covers more way
towards (way_along); people who stand, and vehicles that hardly move, take the
detector's word (facing_while_standing, front_vote). Centres are smoothed by a
local linear fit (Offline-Poly's sliding window). Moving points are not
stacked: 3DAL found aligning a mover's points by its noisy boxes hurt. A box's
bottom is the ground's height where a ground return was measured under it, else
the track's own (_bottoms).

With config estimate.enabled, estimate.py's one estimate per track replaces
these boxes for every track with a detector box; a mover's starts from them.

With the opt-in size gate (config size_gate), both take a track's shape
only from frames whose box passes OpenBox's too-large gate for the track's
class (ClassSizeGate); with parked.size_gate, a parked box the gate rejects
is refined as a moving track's. proposal_generation's gate is what keeps a
support bled onto a wall out of the tracks; both of these are off by
default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from wato_common.artifacts.ground import GroundGrid
from wato_common.geometry.objects import CLASS_GROUP, largest_group, to_ground
from wato_common.schemas import Box3D
from wato_common.tracking import bev_corners, fit_bev_box, wrap_heading_half_pi
from wato_label_refinement.config import MovingConfig, ParkedConfig


@dataclass(frozen=True)
class Refined:
    boxes: list[Box3D]  # one per input frame, in input order
    heading_directed: list[bool]
    residual_smoothness: Optional[float]
    velocity: np.ndarray  # (N, 2) m/s of the smoothed path, input order
    moves: np.ndarray  # (N,) bool, the frames its velocity gives a heading at


@dataclass(frozen=True)
class Anchor:
    """A box's extent along one axis of a refined heading, about its centre,
    and which end is nearer the ego: what anchored_centre places a box of a
    given size by."""

    lo: float
    hi: float
    near_lo: bool

    def offset(self, size: float) -> float:
        """The refined centre's offset along the axis for that size."""
        if self.hi - self.lo >= size:
            return (self.lo + self.hi) / 2
        return self.lo + size / 2 if self.near_lo else self.hi - size / 2


def one_per_voxel(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """The first point in each voxel_m cell, in input order: a parked car's
    frames see the same surface again and again."""
    q = np.floor(points / voxel_m).astype(np.int64)
    _, first = np.unique(q, axis=0, return_index=True)
    return points[np.sort(first)]


def refine_parked(
    points: np.ndarray,
    ground: Optional[GroundGrid],
    cfg: ParkedConfig,
    cls: Optional[str] = None,
) -> Optional[Box3D]:
    """One box for a parked track from its accumulated points; None when too
    few points for it, or when cfg.size_gate finds the box too big for
    ``cls`` (the pool chained onto a neighbour or a wall)."""
    if points.shape[0] < cfg.min_points:
        return None
    p = one_per_voxel(points, cfg.voxel_m)
    group = p[largest_group(p, cfg.cluster_radius_m)]
    if group.shape[0] < cfg.min_points:
        return None
    box = fit_bev_box(group, cfg.fit)
    if cfg.size_gate.too_big(box, cls):
        return None
    # Over a hole the grid holds the nearest measured cell's height, however
    # far that is: the points' own bottom is the better evidence.
    if ground is not None and not ground.measured_under(bev_corners(box)):
        return box
    return to_ground(box, ground)


def local_linear(
    t_s: np.ndarray, xy: np.ndarray, window_s: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fitted centres, velocities, the velocities' standard errors) at each
    time, by a least-squares line over the samples within ±window_s / 2. A
    sample with no neighbour keeps itself and gets zero velocity; a line
    through fewer than three samples has no residual to judge it by, so an
    infinite standard error."""
    fitted = xy.copy()
    vel = np.zeros_like(xy)
    se = np.full(len(t_s), np.inf)
    for i, t in enumerate(t_s):
        near = np.abs(t_s - t) <= window_s / 2
        dt = t_s[near] - t
        if near.sum() < 2 or np.ptp(dt) <= 0:
            continue
        a = np.column_stack([np.ones(dt.size), dt])
        coef, *_ = np.linalg.lstsq(a, xy[near], rcond=None)
        fitted[i], vel[i] = coef[0], coef[1]
        n = dt.size
        if n > 2:
            # The slope's standard error, x and y pooled (one centre noise).
            rss = float(np.sum((xy[near] - a @ coef) ** 2))
            sigma2 = rss / (2 * (n - 2))
            se[i] = math.sqrt(sigma2 / float(np.sum((dt - dt.mean()) ** 2)))
    return fitted, vel, se


def track_heading(t_s: np.ndarray, vel: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """(N,) directed heading at each time of t_s (ascending) for a track
    whose velocity vel (N, 2) gives its heading at the frames `moving` (at
    least one).

    Each moving frame's velocity heading is turned by pi when it is obtuse to
    the previous moving frame's (3D Auto Labeling's rule for a detection
    against its track), so a reversal keeps the front; the front is then the
    one most moving frames travel towards (LabelFormer's majority vote). A
    frame between moving frames takes the heading interpolated linearly in
    time between them, one before the first or after the last holds it: a
    vehicle turns only while it moves, and a forward-backward smoother of a
    random-walk heading fills a gap in its measurements the same way."""
    idx = np.flatnonzero(moving)
    raw = np.arctan2(vel[idx, 1], vel[idx, 0])
    cont = np.empty(idx.size)
    cont[0] = raw[0]
    for k in range(1, idx.size):
        cont[k] = cont[k - 1] + wrap_heading_half_pi(float(raw[k] - cont[k - 1]))
    agree = np.cos(cont - raw) > 0
    if agree.sum() < (~agree).sum():
        cont += math.pi
    filled = np.interp(t_s, t_s[idx], cont)
    return np.arctan2(np.sin(filled), np.cos(filled))


def detected_heading(
    t_s: np.ndarray, detected: np.ndarray, window_s: float
) -> np.ndarray:
    """(N,) a vehicle's heading at each time of t_s (ascending) from its detector
    boxes, continuous along the track and known modulo pi.

    At each box the mean of the headings within window_s / 2, weighted by their
    scores and taken on doubled angles, as a detector mixes up a vehicle's ends.
    Linear in time between boxes, held past the ends. detected: (N, 2) heading and
    score, NaN without a box; at least one has one.

    The velocity isn't asked: the centres of a vehicle that stands drift with the
    faces seen, in any direction, and a heading that follows them turns round on
    the spot."""
    has = np.isfinite(detected[:, 0])
    twice = 2 * detected[has, 0]
    axis = detected[has, 1, None] * np.column_stack([np.cos(twice), np.sin(twice)])
    at = t_s[has]
    mean = (np.abs(at[:, None] - at) <= window_s / 2) @ axis
    heading = np.unwrap(np.arctan2(mean[:, 1], mean[:, 0])) / 2
    filled = np.interp(t_s, at, heading)
    return np.arctan2(np.sin(filled), np.cos(filled))


def way_along(xy: np.ndarray, heading: np.ndarray) -> float:
    """How far a path (N, 2) goes the way its headings (N,) point, less how far it
    goes the other way. Standing adds nothing to it however long it lasts, where a
    count of frames is decided by the drift of the many that stand."""
    front = np.column_stack([np.cos(heading), np.sin(heading)])
    return float(np.sum(np.diff(xy, axis=0) * (front[:-1] + front[1:]) / 2))


def facing_while_standing(
    t_s: np.ndarray,
    walked: Optional[np.ndarray],
    moving: np.ndarray,
    detected: np.ndarray,
    window_s: float,
) -> np.ndarray:
    """(N,) a person's directed heading at each time of t_s (ascending).

    Where they walk (`moving`), the way they go: track_heading's `walked` (None
    for someone who never does). Elsewhere the detector's: the circular mean of
    its boxes' headings within window_s / 2, weighted by their scores, and linear
    in time where the window holds none. Within window_s / 2 of a walking frame
    the one turns into the other. detected: (N, 2) heading and score of each
    frame's detector box, NaN without one; at least one has one."""
    has = np.isfinite(detected[:, 0])
    way = detected[has, 1, None] * np.column_stack(
        [np.cos(detected[has, 0]), np.sin(detected[has, 0])]
    )
    near = np.abs(t_s[:, None] - t_s[has]) <= window_s / 2
    mean = near @ way
    mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
    known = near.any(1)
    mean = np.column_stack(
        [np.interp(t_s, t_s[known], mean[known, k]) for k in range(2)]
    )
    if walked is None:
        return np.arctan2(mean[:, 1], mean[:, 0])
    since = np.abs(t_s[:, None] - t_s[moving]).min(1)
    walks = np.clip(1 - since / (window_s / 2), 0, 1)[:, None]
    both = walks * np.column_stack([np.cos(walked), np.sin(walked)])
    both += (1 - walks) * mean
    return np.where(moving, walked, np.arctan2(both[:, 1], both[:, 0]))


def knows_people(walks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    """(the share of walking people's detector boxes that point within 45 degrees of
    the way they walk, how many boxes). walks: each person's (headings they walk
    with (K,), detector's (K,)) at the frames they walk and have a box; the share is
    0 without any. Someone who walks shows which way they face, so this is the one
    thing a recording says about the detector's word on those who stand."""
    off = [np.cos(way - seen) for way, seen in walks]
    off = np.concatenate([np.zeros(0), *off])
    share = float(np.mean(off >= math.cos(math.pi / 4))) if off.size else 0.0
    return share, off.size


def front_vote(boxes: list[Box3D], detected: np.ndarray) -> float:
    """Which end of a track's boxes its detector boxes call the front, -1 to 1:
    the mean of cos(detector heading - box heading) weighted by score. 1 is the
    end the boxes point to, -1 the other, 0 undecided or no detector box.
    detected: (N, 2) heading and score, NaN without a box."""
    has = np.isfinite(detected).all(axis=1)
    weight = detected[has, 1].sum()
    if weight <= 0:
        return 0.0
    off = detected[has, 0] - np.array([b.heading for b in boxes])[has]
    return float(np.cos(off) @ detected[has, 1] / weight)


def _undirected_mean(headings: np.ndarray) -> float:
    """Mean of headings defined mod pi (averaged as doubled angles)."""
    return wrap_heading_half_pi(
        0.5 * math.atan2(np.sin(2 * headings).mean(), np.cos(2 * headings).mean())
    )


def axes(heading: float) -> tuple[np.ndarray, np.ndarray]:
    """The box's length (u) and width (v) unit axes in BEV."""
    c, s = math.cos(heading), math.sin(heading)
    return np.array([c, s]), np.array([-s, c])


def anchors(observed: Box3D, heading: float, ego_xy) -> tuple[Anchor, Anchor]:
    """The observed box's anchors along the length and width axes of
    `heading`."""
    u_axis, v_axis = axes(heading)
    centre = np.array([observed.cx, observed.cy])
    rel = bev_corners(observed) - centre
    ego = np.asarray(ego_xy, float) - centre
    out = []
    for axis in (u_axis, v_axis):
        ext = rel @ axis
        lo, hi = float(ext.min()), float(ext.max())
        out.append(Anchor(lo, hi, bool(ego @ axis < (lo + hi) / 2)))
    return out[0], out[1]


def anchored_centre(
    observed: Box3D, length: float, width: float, heading: float, ego_xy
) -> np.ndarray:
    """Where a length x width box at `heading` sits when its corner nearest the
    ego is the observed box's. Along an axis the observed box spans at least
    the refined size, the observed centre is kept."""
    au, av = anchors(observed, heading, ego_xy)
    u_axis, v_axis = axes(heading)
    centre = np.array([observed.cx, observed.cy])
    return centre + au.offset(length) * u_axis + av.offset(width) * v_axis


def _bottoms(
    t: np.ndarray,
    placed: Sequence[Box3D],
    own: np.ndarray,
    trusted: np.ndarray,
    grounds: Sequence[Optional[GroundGrid]],
    window_s: float,
) -> np.ndarray:
    """(N,) each frame's box bottom, all arguments in time order.

    Where a ground return was measured under the placed box, the ground grid's
    height at its centre. Elsewhere the grid only repeats its nearest measured
    cell, tens of metres away for a far object, so the box keeps the track's
    own bottom: the observed boxes' (own) at the trusted frames, smoothed as
    their centres are, linear in time between them and held past the ends."""
    path, _, _ = local_linear(t[trusted], own[trusted, None], window_s)
    out = np.interp(t, t[trusted], path[:, 0])
    for j, (box, ground) in enumerate(zip(placed, grounds)):
        if ground is not None and ground.measured_under(bev_corners(box)):
            out[j] = ground.height_at(np.array([[box.cx, box.cy]]))[0]
    return out


def refine_moving(
    t_ns: np.ndarray,
    boxes: list[Box3D],
    n_points: np.ndarray,
    ego_xy: np.ndarray,
    grounds: Sequence[Optional[GroundGrid]],
    cfg: MovingConfig,
    cls: Optional[str] = None,
    trusted: Optional[np.ndarray] = None,
    detected: Optional[np.ndarray] = None,
) -> Refined:
    """Boxes for a moving (or unknown) track, one per frame in input order.

    ego_xy: (N, 2) ego position at each frame's time; grounds: each frame's
    ground grid (its chunk's, read with_measured) or None; cls
    picks the size percentile and whether the box is corner-anchored or keeps
    its observed centre (cfg.centred_classes); trusted (N,) bool, the frames
    whose boxes may give the track its geometry (all when None or none is):
    its size, heading, velocity and smoothed path. A frame between trusted
    ones is placed on that path, linearly between the trusted frames' smoothed
    centres around it, with the heading and velocity interpolated there; one
    before the first or after the last keeps its own anchored centre,
    smoothed as before, with the track's size and the heading held. SLF
    (slf.py) starts from these boxes and, where accepted, replaces them with
    its own evaluated poses. detected: (N, 2) the heading and score of each
    frame's detector box, NaN without one: a vehicle's heading modulo pi, from
    the trusted frames.
    """
    n = len(boxes)
    order = np.argsort(t_ns, kind="stable")
    ok = (
        np.asarray(trusted, bool)
        if trusted is not None and np.any(trusted)
        else np.ones(n, bool)
    )
    sizing = np.flatnonzero(ok)
    k = max(1, math.ceil(cfg.densest_fraction * sizing.size))
    dense = sizing[np.argsort(n_points[sizing], kind="stable")[-k:]]
    ls = np.array([boxes[i].l for i in dense])
    ws = np.array([boxes[i].w for i in dense])
    hs = np.array([boxes[i].h for i in dense])
    q = cfg.size_percentile_by_class.get(cls, cfg.size_percentile)
    length = float(np.percentile(ls, q))
    width = float(np.percentile(ws, q))
    height = float(np.percentile(hs, q))
    length, width = max(length, width), min(length, width)
    still_heading = _undirected_mean(np.array([boxes[i].heading for i in dense]))

    t = (t_ns[order] - t_ns[order][0]) * 1e-9
    measured = np.array([[boxes[i].cx, boxes[i].cy] for i in order])
    good = ok[order]  # trusted, in time order
    tt = t[good]
    # The velocity at the trusted frames from their centres alone, linear
    # in time between them and held before the first and after the last.
    _, vel_t, vel_se = local_linear(tt, measured[good], cfg.smooth_window_s)
    vel = np.column_stack([np.interp(t, tt, vel_t[:, k]) for k in range(2)])
    speed = np.linalg.norm(vel_t, axis=1)
    # A velocity no larger than its centres' jitter explains is no heading: a
    # parked car whose visible faces change moves its box centre back and
    # forth faster than heading_min_speed_mps (docs/label_refinement_measurements.md).
    moving = np.zeros(n, bool)
    moving[good] = (speed >= cfg.heading_min_speed_mps) & (
        speed >= cfg.heading_speed_z * vel_se
    )
    # One heading model for the whole track: switching frame by frame between
    # the velocity and the boxes' mean turned boxes by tens of degrees and
    # flipped their front at every switch. track_heading fills every frame
    # that isn't a moving one, untrusted frames included.
    directed = bool(moving.any())
    vehicle = CLASS_GROUP.get(cls) == "vehicle"
    seen = np.full((n, 2), np.nan)  # a vehicle's trusted detector boxes
    if vehicle and detected is not None:
        seen[good] = detected[order][good]
    if np.isfinite(seen).any():
        # One that never moves never turns: all its boxes' mean.
        heading = detected_heading(t, seen, cfg.smooth_window_s if directed else np.inf)
    elif directed:
        heading = track_heading(t, vel, moving)
    else:
        heading = np.full(n, still_heading)
    if directed and vehicle and way_along(measured[good], heading[good]) < 0:
        heading = np.arctan2(-np.sin(heading), -np.cos(heading))

    centred = cls in cfg.centred_classes
    anchored = np.array(
        [
            np.array([boxes[i].cx, boxes[i].cy])
            if centred
            else anchored_centre(boxes[i], length, width, float(heading[j]), ego_xy[i])
            for j, i in enumerate(order)
        ]
    )
    # The path: the trusted frames' anchored centres smoothed, and a frame
    # between them placed linearly between their smoothed centres. A frame
    # outside them is smoothed with every frame, as no path reaches it.
    smooth_t, _, _ = local_linear(tt, anchored[good], cfg.smooth_window_s)
    smooth, _, _ = local_linear(t, anchored, cfg.smooth_window_s)
    span = (t >= tt[0]) & (t <= tt[-1])
    smooth[span] = np.column_stack(
        [np.interp(t[span], tt, smooth_t[:, k]) for k in range(2)]
    )
    smooth[good] = smooth_t
    residual = (
        float(np.sqrt(np.mean(np.sum((smooth_t - anchored[good]) ** 2, axis=1))))
        if tt.size > 1
        else None
    )

    placed = [
        Box3D(
            cx=float(cx),
            cy=float(cy),
            cz=0.0,
            w=width,
            l=length,
            h=height,
            heading=float(h) if directed else wrap_heading_half_pi(float(h)),
        )
        for (cx, cy), h in zip(smooth, heading)
    ]
    own = np.array([boxes[i].cz - boxes[i].h / 2 for i in order])
    bottoms = _bottoms(
        t, placed, own, good, [grounds[i] for i in order], cfg.smooth_window_s
    )
    out: list[Optional[Box3D]] = [None] * n
    for j, i in enumerate(order):
        out[i] = replace(placed[j], cz=float(bottoms[j]) + height / 2)
    velocity = np.zeros((n, 2))
    velocity[order] = vel
    moves = np.zeros(n, bool)
    moves[order] = moving
    return Refined(
        boxes=out,
        heading_directed=[directed] * n,
        residual_smoothness=residual,
        velocity=velocity,
        moves=moves,
    )
