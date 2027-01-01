"""Tracks over one chunk's detections, by half a thing (places.py).

A box continues a track only where it lies within half a thing of where that
thing should be now, and the track ends once that place is no longer known to
half a thing. A box within half a thing of a track that has its row in the frame
is that thing seen twice: it starts no track and changes none.

A whole box is the filter's measurement. A strip inside the thing's box moves
nothing; outside, it moves the track by the shift that brings it in. A track of
strips alone is a strip too, until its first whole box.

Independent detections match before detector additions, strong first within
each, and a shared lifted instance lowers a pair's cost. The detector's boxes no
fused row holds take part last in each frame, from association.min_left_over_score
up and whatever their returns (`with_left_over`). They may start a track;
confirmation.min_detector_frames of them prove one.

A track of class-less rows alone takes the kind of the first row that has one,
and is measured as a car until then.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from wato_common.artifacts.proposals import Proposal
from wato_common.geometry.objects import CLASS_GROUP
from wato_common.schemas import Box3D
from wato_common.tracking import BoxKalmanFilter, KalmanNoise, wrap_heading_half_pi
from wato_tracking import places
from wato_tracking.config import AssociationConfig, KindNoise, NoiseConfig
from wato_tracking.detections import DetFrame, Detection
from wato_tracking.places import Place, Size, whole_box

# A strip's noise: the filter's own, which was set for cluster boxes.
STRIP_SIGMA_M = KalmanNoise().meas_pos_sigma
# Faster than this it drives: 3D Auto Labeling's speed for a static object.
DRIVES_MPS = 1.0


@dataclass(frozen=True)
class Observation:
    frame: DetFrame
    det: Detection
    filtered: Box3D  # the Kalman filter's box after this detection
    velocity: tuple[float, float, float]  # the filter's velocity then, m/s
    place: Place  # where the track then was

    @property
    def box(self) -> Box3D:
        """The box the track was updated with: the detector's where it has one."""
        return places.place(self.det).box


class Thing:
    """One track's filter: a strip's box until its first whole box, the whole
    thing's from then on."""

    def __init__(self, d: Detection, cfg: NoiseConfig, direction: int = 1) -> None:
        self.cfg = cfg
        self._direction = direction  # -1: run from the last row to the first
        b = whole_box(d)
        self.whole = b is not None
        self._sizes: list[tuple[float, float, float]] = []  # the detector's
        self._median_of = 0  # how many of _sizes _size is the median of
        self.cls = d.proposal.cls
        self.kf = BoxKalmanFilter(b or d.box, self._noise(self._sigma(d)))
        self._detector(d)

    @property
    def _kind(self) -> KindNoise:
        return self.cfg.noise_of(CLASS_GROUP.get(self.cls or "car", "vehicle"))

    def _sigma(self, d: Detection) -> float:
        """How well the row's box tells the thing's centre."""
        if d.proposal.detector is not None:
            return self._kind.box_sigma_m
        if whole_box(d) is not None:
            return self._kind.own_box_sigma_m
        return STRIP_SIGMA_M

    def _noise(self, sigma: float, dt: Optional[float] = None) -> KalmanNoise:
        n = KalmanNoise(meas_pos_sigma=sigma, init_vel_sigma=self._kind.start_speed_mps)
        # accel_sigma is per step in the filter's model; this keeps the
        # forecast's growth the same whatever the frame rate.
        if dt is not None:
            n = replace(n, accel_sigma=self._accel / math.sqrt(max(dt, 1e-3)))
        return n

    @property
    def _accel(self) -> float:
        """How fast the forecast gets worse: a driving car brakes and turns."""
        moves = math.hypot(*self.kf.x[7:9]) > DRIVES_MPS
        return self._kind.accel_moving if moves else self._kind.accel

    def _detector(self, d: Detection) -> None:
        """The detector's size, and from its first box its own velocity: one
        box says nothing of the speed."""
        b = d.proposal.detector
        if b is not None:
            if not self._sizes:
                self._velocity_from(d)
            self._sizes.append((b.l, b.w, b.h))

    @property
    def size(self) -> Size:
        if not self._sizes:
            return places.mean_size(self.cls)
        return self._median()[:2]

    def _median(self) -> tuple[float, float, float]:
        if self._median_of != len(self._sizes):
            self._median_of = len(self._sizes)
            self._size = tuple(np.median(self._sizes, axis=0).tolist())
        return self._size

    @property
    def box(self) -> Box3D:
        b = self.kf.box
        if not self._sizes:
            return b
        l, w, h = self._median()  # noqa: E741
        return places.replace_box(b, l=l, w=w, h=h)

    @property
    def place(self) -> Place:
        return Place(self.box, self.size, self.whole, self.velocity[:2], self.cls)

    @property
    def velocity(self) -> tuple[float, float, float]:
        return tuple(self.kf.velocity.tolist())

    def _along(self) -> np.ndarray:
        h = self.kf.x[3]
        return np.array([math.cos(h), math.sin(h)])

    def sure(self, dt: float = 0.0) -> bool:
        """Whether the place dt from now is known to half a thing: two standard
        deviations along it are under half its length. Across it would end a
        standing car though it is still there."""
        return 2 * self.sigma(dt) < self.size[0] / 2

    def sigma(self, dt: float = 0.0) -> float:
        P = self.kf.P
        pos, both, vel = P[:2, :2], P[:2, 7:9], P[7:9, 7:9]
        grown = pos + dt * (both + both.T) + dt**2 * vel
        if self.whole:
            u = self._along()
            var = float(u @ grown @ u)
        else:  # a strip's heading isn't the thing's
            var = float(np.linalg.eigvalsh(grown)[-1])
        return math.sqrt(var + self._accel**2 * dt**3 / 3)

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        self.kf.noise = self._noise(STRIP_SIGMA_M, dt)
        self.kf.predict(dt)

    def update(self, d: Detection) -> None:
        self.cls = d.proposal.cls or self.cls
        b = whole_box(d)
        if b is None and self.whole:
            self._see(d.box)
        elif (b is not None) == self.whole:
            self.kf.measured_with(self._sigma(d))
            self.kf.update(b or d.box)
        else:  # the strips' speed stands; the place is now the whole thing's
            old = self.kf
            self.whole = True
            self.kf = BoxKalmanFilter(b, self._noise(self._sigma(d)))
            self.kf.x[7:10] = old.x[7:10]
            self.kf.P[7:10, 7:10] = old.P[7:10, 7:10]
        self._detector(d)

    def _velocity_from(self, d: Detection) -> None:
        det = d.proposal.detector
        for i, v in ((7, det.vx), (8, det.vy)):
            if math.isfinite(v):
                h = np.zeros(10)
                h[i] = 1.0
                self._scalar(
                    h,
                    self._direction * v - self.kf.x[i],
                    self._kind.box_velocity_sigma_mps**2,
                )

    def _see(self, strip: Box3D) -> None:
        """A strip on a whole thing: it moves the thing by the shift that holds
        it, and tells where the thing is to within the play the strip has in it
        (at most half of it either way, taken as two standard deviations), so
        a thing seen in part stays known."""
        by = places.shift(self.box, self.size, strip)
        half = places.half_sides(strip, self.kf.x[3])
        u = self._along()
        for e, s, h_, full in zip((u, np.array([-u[1], u[0]])), by, half, self.size):
            h = np.zeros(10)
            h[:2] = e
            if s:
                self._scalar(h, s, STRIP_SIGMA_M**2)
            var = float(h @ self.kf.P @ h)
            play = max((full - 2 * h_) ** 2 / 16, STRIP_SIGMA_M**2)
            if var > play:
                self._scalar(h, 0.0, 1.0 / (1.0 / play - 1.0 / var))

    def _scalar(self, h: np.ndarray, innovation: float, r: float) -> None:
        P = self.kf.P
        k = P @ h / (h @ P @ h + r)
        self.kf.x = self.kf.x + k * innovation
        self.kf.x[3] = wrap_heading_half_pi(self.kf.x[3])
        self.kf.P = P - np.outer(k, h @ P)


@dataclass
class _Live:
    thing: Thing
    obs: list[Observation]
    key: Optional[str]


def with_left_over(
    frames: list[DetFrame],
    rows: list[Proposal],
    left: dict[int, list[Detection]],
    min_score: float,
    strong_score: float,
) -> list[DetFrame]:
    """The chunk's frames, one per sweep with a row, with the detector's boxes
    no fused row holds (`left`, gaps.unused's) from min_score up. They may start
    a track, and the track's other evidence counts without them."""
    dets = {f.sweep_id: list(f.dets) for f in frames}
    out = []
    for sweep_id, t in {p.sweep_id: p.reference_timestamp_ns for p in rows}.items():
        more = [
            replace(
                d,
                strong=d.detector_score >= strong_score,
                can_birth=True,
                left_over=True,
            )
            for d in left.get(sweep_id, [])
            if d.detector_score >= min_score
        ]
        out.append(DetFrame(sweep_id, t, tuple(dets.get(sweep_id, []) + more)))
    return sorted(out, key=lambda f: (f.t_ns, f.sweep_id))


def one_to_one(cost: np.ndarray) -> list[tuple[int, int]]:
    """The pairs (row, column) of least cost in total; inf: never a pair."""
    r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
    return [(int(a), int(b)) for a, b in zip(r, c) if np.isfinite(cost[a, b])]


def _match(
    dets: list[Detection], live: list[_Live], bonus: float
) -> tuple[list[tuple[int, int]], list[int]]:
    """Pairs (det, track), one to one by 1 − GIoU among those the rule allows,
    a shared lifted instance `bonus` cheaper; and the tracks left."""
    if not dets or not live:
        return [], list(range(len(live)))
    cost = np.full((len(dets), len(live)), np.inf)
    at = [t.thing.place for t in live]
    xy = np.array([[p.box.cx, p.box.cy] for p in at])
    reach = np.array([p.size[0] for p in at])
    for i, d in enumerate(dets):
        new = places.place(d)
        # Within the rule two centres are under a length apart; the larger
        # of the two things', with room for strips longer than the mean.
        near = np.hypot(*(xy - [new.box.cx, new.box.cy]).T)
        for j in np.flatnonzero(near <= 2 * np.maximum(reach, new.size[0])):
            c = places.pair_cost(at[j], new)
            if c is None:
                continue
            cost[i, j] = c
            if d.key is not None and d.key == live[j].key:
                cost[i, j] -= bonus
    pairs = one_to_one(cost)
    taken = {b for _, b in pairs}
    return pairs, [j for j in range(len(live)) if j not in taken]


def _tier(d: Detection) -> tuple[bool, bool, bool]:
    """The order rows are matched in: other sources' before detector
    additions, strong first within each; what no fused row holds last."""
    return d.left_over, d.detector_only, not (d.strong or d.left_over)


def run(
    frames: list[DetFrame], association: AssociationConfig, noise: NoiseConfig
) -> list[list[Observation]]:
    """The tracks over the frames, by creation."""
    done: list[list[Observation]] = []
    live: list[_Live] = []
    last: Optional[int] = None
    for f in frames:
        dt = 0.0 if last is None else (f.t_ns - last) * 1e-9
        last = f.t_ns
        for t in live:
            t.thing.predict(dt)
        live = [t for t in live if t.thing.sure()]
        free, hit = list(live), []

        def seen(d: Detection) -> bool:
            at = places.place(d)
            return any(places.same_thing(t.thing.place, at) for t in hit)

        for tier in sorted({_tier(d) for d in f.dets}):
            dets = [d for d in f.dets if _tier(d) == tier and not seen(d)]
            pairs, unused = _match(dets, free, association.instance_bonus)
            for a, b in pairs:
                t, d = free[b], dets[a]
                t.thing.update(d)
                t.obs.append(_observation(f, d, t.thing))
                t.key = d.key or t.key
                hit.append(t)
            free = [free[b] for b in unused]
            matched = {a for a, _ in pairs}
            new = [d for a, d in enumerate(dets) if a not in matched and d.can_birth]
            for d in sorted(new, key=lambda d: -d.proposal.score):
                if seen(d):
                    continue
                thing = Thing(d, noise)
                born = _Live(thing, [_observation(f, d, thing)], d.key)
                live.append(born)
                hit.append(born)
                done.append(born.obs)
    return done


def _observation(f: DetFrame, d: Detection, thing: Thing) -> Observation:
    return Observation(f, d, thing.box, thing.velocity, thing.place)


def replay(obs: list[Observation], cfg: NoiseConfig, direction: int) -> Thing:
    """The filter after the track's rows in time order (1), or after them from
    the last to the first (-1), when its speed is minus the thing's."""
    line = obs[::direction]
    thing = Thing(line[0].det, cfg, direction)
    for a, b in zip(line[:-1], line[1:]):
        thing.predict(abs(b.frame.t_ns - a.frame.t_ns) * 1e-9)
        thing.update(b.det)
    return thing


@dataclass
class Ends:
    """What is known of a track outside its life: the filter at its last row,
    and run backwards at its first. relink judges its pairs by them."""

    first: Thing
    last: Thing

    @classmethod
    def of(cls, obs: list[Observation], cfg: NoiseConfig) -> "Ends":
        return cls(replay(obs, cfg, -1), replay(obs, cfg, 1))

    def sure(self, before_s: float, after_s: float) -> bool:
        """Whether the place that long before the first row, or after the
        last, is still known to half a thing (0: within its life)."""
        for end, dt in ((self.first, before_s), (self.last, after_s)):
            if dt > 0 and not end.sure(dt):
                return False
        return True
