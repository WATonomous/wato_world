"""One estimate per track: every frame's box from every measurement of it.

A track is one rigid box on one smooth path. Its measurements each say
something about that, with their own error: the detector's whole-object box,
the faces the LiDAR returns reach, the ground under it. This module finds the
size and path that explain all of them together (a maximum a posteriori
estimate; for a fixed size, an iterated Kalman smoother), instead of deciding
size, then position, then smoothing, each once.

A frame's time is when the laser passed the car, not its sweep's stamp: a
VLP-32C takes 50 ms to come round, and which part of a sweep holds the car
changes along the track. Every measurement also keeps its own time, since a car
at the seam between two sweeps is in one of them twice, a rotation apart: it is
compared with the box moved by its velocity to that time.

State: x, y, heading, bottom and velocity per frame, and one log l, w, h.
Every source says where the box's six faces are, so a detector's box and the
returns' extent are the same kind of measurement. Residuals, by the group
whose error scale (Noise) they share:

  seen           a source's side face against the box's, for a face the sensor
                 is in front of
  end, side      the same for faces it isn't, across the length and the width.
                 Returns stop short of a far end by what the laser can't see of
                 it (far_ends), and of a far side by more the fewer there are
                 (Noise.far_side): there the laser looks over the roof
  top            the detector's top face, less how far it sits too high
                 (Noise.detector_top)
  bottom         the detector's bottom face, less how far it sits too high
                 (Noise.detector_bottom), and the ground measured under the box
  roof           the laser beams that hit the vehicle and that passed over it
                 (roof.py), against the box's top. Each is a likelihood, not a
                 distance: a hit above the roof hardly happens, a pass below it
                 does, through the windows
  yaw            the detector's heading, modulo pi
  width          how far the box is from filling the object's outline in an
                 image (outlines.py): from its left edge to its right, in
                 metres at the object
  bearing        how far the box's middle is from the outline's, across the
                 view. Apart from width, since a camera's rotation error
                 shifts an outline and doesn't widen it
  acc            constant velocity, its change a white-noise acceleration
                 (Bar-Shalom), so a gap of any length costs what it should
  slip           the rear axle's speed across the heading: wheels don't go
                 sideways, and only the rear ones always point along the car.
                 The box's middle, which the state is, swings out ahead of it in
                 a turn, by its distance from the axle times the turn rate
                 (Granstrom, Baum & Reuter 2017). Not for a person
  turn, climb    random walks of the heading and the bottom
  sink           the same of a parked vehicle's bottom: the world's own drift
  size           log size about the class mean

A parked track is the same estimate with one place, heading and size for every
frame (Track.still) and no motion to explain: each frame measures the one box
from where the car passed it, and a visible side's drift is what a returns'
error is, not a path. Only its bottom is each frame's own (`sink`). The car
stands still but the world doesn't: poses that sink 1 m while it is passed put
its roof at every height in between, and beams that go over it late would cut
off the top it showed early.

A source's errors persist: a detector that puts a car 0.3 m too far back does
so again 50 ms later, so N frames are not N looks. Each source's error on each
face is a first-order Gauss-Markov process along the track (its scale, and the
time it is remembered over), and the residuals are its innovations, the
measurement differencing of Bryson & Henrikson (1968): a source's level counts
about once per correlation time, its changes from frame to frame fully.
A car's corners are round and a box's aren't: seen from a corner, a box as long
and as wide as the car sticks out of its outline. Outlines are therefore
compared with the box with its corners rounded by ROUNDED_M and its ends BOWED_M
in. The detector's boxes are too long and too wide by a constant
(DETECTOR_EXCESS_M), taken off before anything is compared.

The returns are not asked for the top: their highest one is as far below the
roof as the beams are apart, which `roof` knows and a scale doesn't. Nor for
the bottom: their lowest one is only above it.

Innovations are Student's t with NU degrees of freedom: a box that jumps onto
a hedge or the next car is an outlier, not a pull.

Nothing here is a tuned weight: noise.py measures every scale and
correlation time once, from how the measurements disagree along recordings' own
tracks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import ndtr

NU = 4.0  # Lange, Little & Taylor 1989's value for a robust t of unknown nu
_X, _Y, _PSI, _Z, _VX, _VY = range(6)
_K = 6
_DETECTOR, _RETURNS, _GROUND = range(3)

MEASURED = ("seen", "end", "side", "top", "bottom", "yaw", "width", "bearing")
MODEL = ("acc", "slip", "turn", "climb", "sink", "size")
# What a vehicle's outline lacks of its box (m): its corners are round, by this
# radius, and it is this much longer than its outlines then make it, for bumpers
# are bowed (docs/label_refinement_measurements.md, "Shape and noise come from
# outside").
ROUNDED_M = 0.655
BOWED_M = 0.054
# What the detector's boxes are too long and too wide by (m), taken off before
# anything is compared. The same for every scanner, and not measured with the
# noise: outlines of partly hidden cars are cut, and the detector's boxes then look
# too long.
DETECTOR_EXCESS_M = (0.1735, 0.1574)
ROOF = "roof"
GROUPS = (*MEASURED, *MODEL, ROOF)
# From a car's middle back to its rear axle, of its length: the median of 1,258
# vehicles of model years 2020-2022 in Transport Canada's Canadian Vehicle
# Specifications (5 to 95 %: 0.263 to 0.320).
# They hold cars, vans and pickups; trucks and buses get the same.
REAR_AXLE = 0.284
# How fast the rear axle goes sideways (m/s): its tires' own slip. Tracks don't
# show it; from 0.02 to 0.1 it moves their boxes by millimetres.
SLIP = 0.05
# How fast the world sinks or rises under a parked vehicle (m/s^0.5): the most
# that standing things nearer than 20 m do on the July and November WATO clips
# (docs/label_refinement_measurements.md, "A parked vehicle's bottom").
SINK = 0.04
# The scales no recording's tracks give, set here.
GIVEN = dict(slip=SLIP, sink=SINK)
# The chance that a beam comes back from the vehicle, below its roof and above
# it. Below, windows let some through; above, a rail or an antenna stops a few.
# From 0.7 to 0.97 the heights move by 1.4 cm, from 0.0005 to 0.01 by under a
# millimetre (docs/label_refinement_measurements.md, "The roof from the beams").
HIT_BELOW, HIT_ABOVE = 0.9, 0.002


@dataclass(frozen=True)
class Noise:
    """sigma: each group's scale, in its residual's unit (m, rad; acc in
    m/s^1.5, turn in rad/s^0.5, climb and sink in m/s^0.5, slip in m/s, size
    in log; slip and sink are set, not measured: GIVEN).
    memory_s: the time constant a measured group's error decays with."""

    sigma: dict[str, float]
    memory_s: dict[str, float]
    # (floor m, slope): how far off the returns' far end is, hypot(floor,
    # slope * gap), where two beams next to each other are `gap` apart (far_ends).
    far_end: tuple[float, float]
    # (a, b): n returns' extent across the width is off by exp(a) n^b there.
    far_side: tuple[float, float]
    # The returns' scale on a seen face; sigma["seen"] is the detector's.
    returns_seen: float
    # (a, b): the detector's top is a + b * range (m) above the roof, and its
    # bottom above the ground.
    detector_top: tuple[float, float]
    detector_bottom: tuple[float, float]

    def returns_end(self, gap: np.ndarray) -> np.ndarray:
        """The returns' scale on a far end."""
        return np.hypot(self.far_end[0], self.far_end[1] * gap)

    def returns_side(self, n: np.ndarray) -> np.ndarray:
        """n returns' scale on a far side, never under the detector's."""
        a, b = self.far_side
        return np.maximum(np.exp(a) * np.maximum(n, 1.0) ** b, self.sigma["side"])


@dataclass(frozen=True)
class Outlines:
    """A track's outlines (outlines.Outline), V of them in frame order."""

    frame: np.ndarray  # (V,) int
    camera: np.ndarray  # (V,) int, which camera
    dt: np.ndarray  # (V,) s, the image's time less the frame's (Track.t)
    origin: np.ndarray  # (V, 3)
    normals: np.ndarray  # (V, 2, 3)
    # (V, 2) bool: something nearer covers the object there, so it reaches at
    # least as far as the edge.
    covered: np.ndarray

    @classmethod
    def none(cls) -> "Outlines":
        z = np.zeros(0)
        return cls(
            z.astype(int),
            z.astype(int),
            z,
            np.zeros((0, 3)),
            np.zeros((0, 2, 3)),
            np.zeros((0, 2), bool),
        )

    def past(self, xyz, velocity, psi, size, corner_m=ROUNDED_M):
        """How far a rounded box at each outline's frame sticks out past each
        edge, (V, 2), and what along and across it each edge's normal is, (V,
        2) each. xyz (V, 3) its bottom's middle, psi (V,) its heading."""
        nx, ny, nz = np.moveaxis(self.normals, 2, 0)
        c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
        a, b = nx * c + ny * s, ny * c - nx * s
        at = xyz - self.origin
        at[:, :2] += velocity * self.dt[:, None]
        flat = np.hypot(nx, ny)
        h = (
            np.einsum("vek,vk->ve", self.normals, at)
            + np.abs(a) * ((size[0] - BOWED_M) / 2 - corner_m)
            + np.abs(b) * (size[1] / 2 - corner_m)
            + flat * corner_m
            + np.maximum(nz, 0) * size[2]
        )
        return h, a, b


@dataclass(frozen=True)
class Roof:
    """The beams of a track that say how high it is (roof.py)."""

    frame: np.ndarray  # (B,) int
    z: np.ndarray  # (B,) the top of the beam's light at the vehicle's middle
    hit: np.ndarray  # (B,) bool; else it passed
    # (B,) the scale (m) the chance of a hit falls over at the roof: a spot half
    # on the roof hits it half the time.
    blur: np.ndarray

    @classmethod
    def none(cls) -> "Roof":
        z = np.zeros(0)
        return cls(z.astype(int), z, z.astype(bool), z)

    def surprise(self, top: np.ndarray) -> np.ndarray:
        """-2 log likelihood of each beam under roofs at `top`."""
        return -2 * np.log(self._likelihood((top - self.z) / self.blur))

    def _likelihood(self, u: np.ndarray) -> np.ndarray:
        p = HIT_ABOVE + (HIT_BELOW - HIT_ABOVE) * ndtr(u)
        return np.where(self.hit, p, 1 - p)

    def slope(self, top: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(half the derivative of surprise, the part of half its curvature that
        is never negative): a Newton step that always goes downhill, and not too
        far where the beams already agree with the roof."""
        u = (top - self.z) / self.blur
        toward = np.where(self.hit, 1.0, -1.0)  # the way that makes it likelier
        density = np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi) / self.blur
        g = (HIT_BELOW - HIT_ABOVE) * density / self._likelihood(u)
        return -toward * g, g**2 + g * np.maximum(toward * u, 0) / self.blur


@dataclass(frozen=True)
class Track:
    """One track's measurements, one entry per frame in time order; NaN where
    a frame has none."""

    t: np.ndarray  # (N,) s, strictly increasing: frame_times()
    seen_dt: np.ndarray  # (N,) s, when the laser passed the object, less t
    ego: np.ndarray  # (N, 2) the sensor's position
    det: np.ndarray  # (N, 7) x, y, bottom, heading, l, w, h
    # (M, 3) x, y and time less t (s) of the returns' hull per frame.
    hulls: list[Optional[np.ndarray]]
    n_returns: np.ndarray  # (N,) how many returns the hull is of
    step_rad: np.ndarray  # (N,) between a ring's neighbouring beams
    ground_z: np.ndarray  # (N,) ground height, where measured under the box
    size_mean: np.ndarray  # (3,) the class's l, w, h
    slips: bool  # its velocity may cross its heading (a person's)
    outlines: Outlines = field(default_factory=Outlines.none)
    roof: Roof = field(default_factory=Roof.none)
    still: bool = False  # parked: every frame has the one pose, but its bottom
    # (N, 2, 2) the ways out of the ends something nearer hides from the scanner,
    # zero where one isn't (hidden.py).
    hidden: Optional[np.ndarray] = None

    @property
    def range_m(self) -> np.ndarray:
        """(N,) from the sensor to the detector's box."""
        return np.hypot(*(self.det[:, :2] - self.ego).T)


@dataclass(frozen=True)
class View:
    """What a whole solve takes as given, so its objective doesn't jump."""

    seen: np.ndarray  # (N, 4) facing()
    bound: np.ndarray  # (N, 4) the returns say only how far it reaches at least
    gap: np.ndarray  # (N, 4) far_ends()
    beyond: np.ndarray  # (N, 4) far_ends()
    driven_m: np.ndarray  # (N - 1,) from each frame to the next
    front: float  # 1 where the state's heading points forwards, -1 backwards


@dataclass(frozen=True)
class Solution:
    state: np.ndarray  # (N, 6)
    size: np.ndarray  # (3,) l, w, h
    view: View
    converged: bool


def frame_times(passed: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """(N,) increasing times for a track's states from when the laser passed it
    in each frame and the frames' stamps, increasing too.

    The passes themselves, unless two frames hold the same one (a sweep that
    ends on the car, the next that starts on it): then the later state stands
    half a sweep on. Nothing is lost by it: every measurement keeps its own
    time and is compared with the state moved to it."""
    t = np.array(passed, float)
    for i in range(1, len(t)):
        t[i] = max(t[i], t[i - 1] + (stamps[i] - stamps[i - 1]) / 2)
    return t


def _half_turn(a: np.ndarray) -> np.ndarray:
    return (a + np.pi / 2) % np.pi - np.pi / 2


def detector_median(trk: Track) -> tuple[np.ndarray, np.ndarray]:
    """((x, y, heading, bottom), (l, w, h)): the middle of the detector's
    boxes, the headings' about their doubled angle's mean."""
    d = trk.det[np.isfinite(trk.det[:, 0])]
    x, y, z, _, *size = np.median(d, axis=0)
    double = 2 * d[:, 3]
    mean = 0.5 * math.atan2(np.sin(double).sum(), np.cos(double).sum())
    heading = mean + np.median(_half_turn(d[:, 3] - mean))
    return np.array([x, y, heading, z]), np.array(size)


def _columns(n: int, still: bool) -> np.ndarray:
    """(N, 6) which unknown each frame's state is; the three log sizes follow. A
    still track's frames share one state, after the bottoms they each have."""
    if not still:
        return np.arange(n * _K).reshape(n, _K)
    out = np.tile(np.arange(n, n + _K), (n, 1))
    out[:, _Z] = np.arange(n)
    return out


class _Rows:
    """Residuals and their Jacobian, gathered group by group."""

    def __init__(self, n: int, still: bool) -> None:
        self.at = _columns(n, still)
        self.sizes = int(self.at.max()) + 1
        self.r: list[np.ndarray] = []
        self.group: list[np.ndarray] = []
        self.frame: list[np.ndarray] = []
        self.series: list[np.ndarray] = []
        self.cost: list[np.ndarray] = []
        self._i: list[np.ndarray] = []
        self._j: list[np.ndarray] = []
        self._v: list[np.ndarray] = []
        self._m = 0

    def add(self, group: str, frames, r, d: dict, series=-1, cost=np.nan) -> None:
        """d: {column: derivative}; a column is (offset in frames, state
        index), or an int for a log size. series: which source's which face,
        for a measurement (in frame order). cost: of a group whose residual is
        only its likelihood's slope."""
        m = len(frames)
        if m == 0:
            return
        rows = np.arange(self._m, self._m + m)
        for c, v in d.items():
            col = (
                np.full(m, self.sizes + c)
                if isinstance(c, int)
                else self.at[frames + c[0], c[1]]
            )
            self._i.append(rows)
            self._j.append(col)
            self._v.append(np.broadcast_to(np.asarray(v, float), (m,)))
        self.r.append(np.asarray(r, float))
        self.group.append(np.full(m, GROUPS.index(group)))
        self.frame.append(frames)
        self.series.append(np.full(m, series))
        self.cost.append(np.broadcast_to(np.asarray(cost, float), (m,)))
        self._m += m

    def done(self) -> "Residuals":
        J = sparse.csr_matrix(
            (
                np.concatenate(self._v),
                (np.concatenate(self._i), np.concatenate(self._j)),
            ),
            shape=(self._m, self.sizes + 3),
        )
        return Residuals(
            np.concatenate(self.r),
            J,
            np.concatenate(self.group),
            np.concatenate(self.frame),
            np.concatenate(self.series),
            np.concatenate(self.cost),
        )


@dataclass(frozen=True)
class Residuals:
    r: np.ndarray  # (M,)
    J: sparse.csr_matrix  # (M, 6N + 3); N + 6 + 3 of a still track
    group: np.ndarray  # (M,) index into GROUPS
    frame: np.ndarray  # (M,)
    series: np.ndarray  # (M,) -1 where the errors are independent
    cost: np.ndarray  # (M,) what a roof's beam adds to the objective, else NaN

    def innovations(self, t: np.ndarray, noise: Noise) -> "Residuals":
        """Each measurement less what its source's last error predicts, at
        the scale of the error itself."""
        m = len(self.r)
        at = np.flatnonzero(self.series >= 0)
        at = at[np.lexsort((self.frame[at], self.group[at], self.series[at]))]
        a, b = at[:-1], at[1:]
        same = (self.series[a] == self.series[b]) & (self.group[a] == self.group[b])
        a, b = a[same], b[same]
        memory = np.array([noise.memory_s.get(g, 0.0) for g in GROUPS])[self.group[b]]
        dt = t[self.frame[b]] - t[self.frame[a]]
        rho = np.exp(-dt / np.maximum(memory, 1e-6))
        keep = rho > 0.01  # forgotten: independent, and no needless coupling
        a, b, rho = a[keep], b[keep], rho[keep]
        scale = np.ones(m)
        scale[b] = 1 / np.sqrt(1 - rho**2)
        # Built from its entries, not row by row: a near truck's roof has a row
        # for each of millions of beams.
        row = np.arange(m)
        D = sparse.csr_matrix(
            (
                np.concatenate([scale, -rho * scale[b]]),
                (np.concatenate([row, b]), np.concatenate([row, a])),
            ),
            shape=(m, m),
        )
        D.sort_indices()
        return replace(self, r=D @ self.r, J=D @ self.J)


# A box's side faces: which way along which axis (True: its length's).
FACES = ((1.0, True), (-1.0, True), (1.0, False), (-1.0, False))


def facing(trk: Track, xyh: np.ndarray, size: np.ndarray) -> np.ndarray:
    """(N, 4) bool, the FACES of each frame's box the sensor is in front of."""
    c, s = np.cos(xyh[:, 2]), np.sin(xyh[:, 2])
    gx, gy = trk.ego[:, 0] - xyh[:, 0], trk.ego[:, 1] - xyh[:, 1]
    along, across = c * gx + s * gy, -s * gx + c * gy
    return np.column_stack(
        [sign * (along if a else across) > size[0 if a else 1] / 2 for sign, a in FACES]
    )


def hidden_ends(trk: Track, heading: np.ndarray) -> np.ndarray:
    """(N, 4) bool, the FACES that something nearer hides (Track.hidden): the box
    reaches at least as far as the returns there, and nothing says how much
    further."""
    out = np.zeros((len(heading), 4), bool)
    if trk.hidden is not None:
        axis = np.column_stack([np.cos(heading), np.sin(heading)])
        way = np.einsum("nek,nk->ne", trk.hidden, axis)
        out[:, 0], out[:, 1] = (way > 0).any(1), (way < 0).any(1)
    return out


def far_ends(
    trk: Track, xyh: np.ndarray, size: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """((N, 4) m between two neighbouring beams where the side the sensor is in
    front of meets each end, (N, 4) m that end lies beyond the last return on
    it, in the middle), of the ends among the FACES the sensor isn't in front of;
    zero elsewhere.

    At angle a to the side, beams a step apart meet it step * range / sin(a)
    apart: the last one lands anywhere within that of where the side turns out
    of sight. It turns before the end, for the corner is round: by
    ROUNDED_M * (1 - sin(a)), and the end is bowed. With no side in sight the
    gap is infinite: every return is on the other end."""
    c, s = np.cos(xyh[:, 2]), np.sin(xyh[:, 2])
    gx, gy = trk.ego[:, 0] - xyh[:, 0], trk.ego[:, 1] - xyh[:, 1]
    along, across = c * gx + s * gy, np.abs(c * gy - s * gx)
    off = np.maximum(across - size[1] / 2, 0)
    gap, beyond = np.zeros((len(xyh), 4)), np.zeros((len(xyh), 4))
    for f in (0, 1):
        away = size[0] / 2 - FACES[f][0] * along
        far = away >= 0
        gap[far & (off == 0), f] = np.inf
        m = far & (off > 0)
        r = np.hypot(off[m], away[m])
        gap[m, f] = trk.step_rad[m] * r**2 / off[m]
        beyond[far, f] = ROUNDED_M + BOWED_M / 2 + gap[far, f] / 2
        beyond[m, f] -= ROUNDED_M * off[m] / r
    return gap, beyond


def only_bounds(
    trk: Track, xyh: np.ndarray, size: np.ndarray, gap: np.ndarray
) -> np.ndarray:
    """(N, 4) bool, the FACES that reach at least as far as the returns, which
    say no more: a hidden end, and a far one that hardly a beam lands near."""
    return hidden_ends(trk, xyh[:, 2]) | (gap >= size[0] / 2)


def view(trk: Track, xyh: np.ndarray, size: np.ndarray) -> View:
    # A state's heading is known modulo pi. The detector's boxes know their
    # front: over a track it is one side, whichever way the car drives.
    ahead = np.nansum(np.cos(trk.det[:, 3] - xyh[:, 2]))
    gap, beyond = far_ends(trk, xyh, size)
    bound = only_bounds(trk, xyh, size, gap)
    return View(
        facing(trk, xyh, size),
        bound,
        np.where(bound, 0.0, gap),
        np.where(bound, 0.0, beyond),
        np.hypot(*np.diff(xyh[:, :2], axis=0).T),
        -1.0 if ahead < 0 else 1.0,
    )


def residuals(
    trk: Track, Y: np.ndarray, log_size: np.ndarray, view: View, noise: Noise
) -> Residuals:
    """Every residual at a state, unscaled."""
    seen = view.seen
    n = len(trk.t)
    out = _Rows(n, trk.still)
    s = np.exp(log_size)
    c, sn = np.cos(Y[:, _PSI]), np.sin(Y[:, _PSI])

    def faces(source, k, u, v, dt, reach):
        """The four side faces of frames k from a point on each, (u, v) in the
        axes of the box at the point's time, dt after the frame's ((K,) for one
        point, (K, 4) for one per face), and how far beyond it the source's
        face lies."""
        u, v, dt = (
            np.broadcast_to(e.reshape(len(k), -1), (len(k), 4)) for e in (u, v, dt)
        )
        for f, (sign, along) in enumerate(FACES):
            j = 0 if along else 1
            e, o = (u[:, f], v[:, f]) if along else (v[:, f], u[:, f])
            r = sign * e + reach[:, f] - s[j] / 2
            d = (-c[k], -sn[k], o) if along else (sn[k], -c[k], -o)
            hidden = "end" if along else "side"
            per = np.ones(len(k))
            kinds = [("seen", seen[k, f]), (hidden, ~seen[k, f])]
            if source == _RETURNS:  # a bound asks nothing of a box that reaches it
                per = noise.sigma[hidden] / (
                    noise.returns_end(view.gap[k, f])
                    if along
                    else noise.returns_side(trk.n_returns[k])
                )
                bound = view.bound[k, f]
                kinds = [(g, m & ~bound) for g, m in kinds] + [("seen", bound)]
            for q, (g, m) in enumerate(kinds):
                by = (
                    per[m]
                    if q == 1
                    else noise.sigma["seen"] / noise.returns_seen
                    if source == _RETURNS
                    else 1.0
                )
                if q == 2:
                    by = by * (r[m] > 0)
                out.add(
                    g,
                    k[m],
                    by * r[m],
                    {
                        (0, _X): by * sign * d[0][m],
                        (0, _Y): by * sign * d[1][m],
                        (0, _PSI): by * sign * d[2][m],
                        (0, _VX): by * sign * d[0][m] * dt[m, f],
                        (0, _VY): by * sign * d[1][m] * dt[m, f],
                        j: -by * s[j] / 2,
                    },
                    40 + f if q == 2 else 16 * source + 8 * q + f,
                )

    def bottom(source, k, z):
        out.add("bottom", k, z - Y[k, _Z], {(0, _Z): -1.0}, 16 * source + 5)

    d = np.flatnonzero(np.isfinite(trk.det[:, 0]))
    if d.size:
        dt = trk.seen_dt[d]
        ex = trk.det[d, 0] - Y[d, _X] - Y[d, _VX] * dt
        ey = trk.det[d, 1] - Y[d, _Y] - Y[d, _VY] * dt
        u, v = c[d] * ex + sn[d] * ey, -sn[d] * ex + c[d] * ey
        faces(
            _DETECTOR,
            d,
            u,
            v,
            dt,
            np.stack([trk.det[d, 4]] * 2 + [trk.det[d, 5]] * 2, 1) / 2,
        )
        out.add("yaw", d, _half_turn(trk.det[d, 3] - Y[d, _PSI]), {(0, _PSI): -1.0}, 6)
        a, b = noise.detector_top
        top = trk.det[d, 2] + trk.det[d, 6] - a - b * trk.range_m[d]
        out.add("top", d, top - Y[d, _Z] - s[2], {(0, _Z): -1.0, 2: -s[2]}, 4)
        a, b = noise.detector_bottom
        bottom(_DETECTOR, d, trk.det[d, 2] - a - b * trk.range_m[d])
    h = np.array([i for i, hull in enumerate(trk.hulls) if hull is not None], int)
    if h.size:
        # The return furthest out on each face of the box at its time, and that.
        far = np.empty((h.size, 4, 3))
        for q, i in enumerate(h):
            dt = trk.hulls[i][:, 2]
            rel = trk.hulls[i][:, :2] - Y[i, :2] - Y[i, _VX : _VY + 1] * dt[:, None]
            uv = np.column_stack(
                [
                    c[i] * rel[:, 0] + sn[i] * rel[:, 1],
                    c[i] * rel[:, 1] - sn[i] * rel[:, 0],
                    dt,
                ]
            )
            for f, (sign, along) in enumerate(FACES):
                far[q, f] = uv[np.argmax(sign * uv[:, 0 if along else 1])]
        faces(_RETURNS, h, *np.moveaxis(far, 2, 0), view.beyond[h])
    k = np.flatnonzero(np.isfinite(trk.ground_z))
    bottom(_GROUND, k, trk.ground_z[k])

    k = trk.roof.frame
    if len(k):
        top = Y[k, _Z] + s[2]
        g, curve = trk.roof.slope(top)
        root = np.sqrt(np.maximum(curve, 1e-12))
        # Rows whose normal equations are that slope and that curvature.
        out.add(
            ROOF,
            k,
            g / root,
            {(0, _Z): root, 2: root * s[2]},
            cost=trk.roof.surprise(top),
        )

    o = trk.outlines
    if len(o.frame):
        k = o.frame
        h, a, b = o.past(Y[k][:, [_X, _Y, _Z]], Y[k][:, _VX : _VY + 1], Y[k, _PSI], s)
        nx, ny, nz = np.moveaxis(o.normals, 2, 0)
        turn = np.sign(a) * b * ((s[0] - BOWED_M) / 2 - ROUNDED_M)
        turn -= np.sign(b) * a * (s[1] / 2 - ROUNDED_M)
        slope = {
            (0, _X): nx,
            (0, _Y): ny,
            (0, _Z): nz,
            (0, _PSI): turn,
            (0, _VX): nx * o.dt[:, None],
            (0, _VY): ny * o.dt[:, None],
            0: np.abs(a) * s[0] / 2,
            1: np.abs(b) * s[1] / 2,
            2: np.maximum(nz, 0) * s[2],
        }
        for camera in np.unique(o.camera):
            m = o.camera == camera
            free = m & ~o.covered.any(1)
            for g, w in (("width", (1.0, 1.0)), ("bearing", (-0.5, 0.5))):
                out.add(
                    g,
                    k[free],
                    h[free] @ w,
                    {col: v[free] @ w for col, v in slope.items()},
                    64 + int(camera),
                )
            # With one end covered, an outline has one edge and a bound. An edge
            # is off by the bearing and half the width.
            by = noise.sigma["bearing"] / np.hypot(
                noise.sigma["bearing"], noise.sigma["width"] / 2
            )
            for e in (0, 1):
                for own, short in ((~o.covered[:, e], False), (o.covered[:, e], True)):
                    one = m & o.covered.any(1) & own
                    # A bound asks nothing of a box that reaches it.
                    on = by * (h[one, e] < 0 if short else np.ones(one.sum()))
                    out.add(
                        "bearing",
                        k[one],
                        on * h[one, e],
                        {col: on * v[one, e] for col, v in slope.items()},
                        128 + 4 * int(camera) + 2 * e + short,
                    )

    k = np.arange(n - 1)
    dt = np.diff(trk.t)
    root = np.sqrt(dt)

    def walk(group, p):
        step = (Y[1:, p] - Y[:-1, p]) / root
        out.add(group, k, step, {(1, p): 1 / root, (0, p): -1 / root})

    walk("sink" if trk.still else "climb", _Z)
    if n > 1 and not trk.still:
        walk("turn", _PSI)
        # A white-noise acceleration's exact covariance over dt, whitened: the
        # velocity's change, and the position's given it.
        a = np.sqrt(12.0) / dt**1.5
        for p, v in ((_X, _VX), (_Y, _VY)):
            dv = Y[1:, v] - Y[:-1, v]
            dp = Y[1:, p] - Y[:-1, p] - Y[:-1, v] * dt
            out.add("acc", k, dv / root, {(1, v): 1 / root, (0, v): -1 / root})
            out.add(
                "acc",
                k,
                a * (dp - dt / 2 * dv),
                {
                    (1, p): a,
                    (0, p): -a,
                    (0, v): -a * dt / 2,
                    (1, v): -a * dt / 2,
                },
            )
        if not trk.slips:
            # The axle's way from one frame to the next, across the mean of
            # their headings: nothing on a straight or an arc. A heading that
            # wanders in between takes it aside by an integrated Brownian
            # bridge, of variance (way * turn)^2 dt / 12.
            wander = view.driven_m / dt * noise.sigma["turn"]
            slip = noise.sigma["slip"]
            by = slip / np.sqrt(slip**2 + wander**2 * dt / 12) / dt
            mid = (Y[1:, _PSI] + Y[:-1, _PSI]) / 2
            half = (Y[1:, _PSI] - Y[:-1, _PSI]) / 2
            cm, sm = np.cos(mid), np.sin(mid)
            dx, dy = np.diff(Y[:, _X]), np.diff(Y[:, _Y])
            axle = view.front * REAR_AXLE * s[0]
            along = (cm * dx + sm * dy) / 2
            out.add(
                "slip",
                k,
                by * (cm * dy - sm * dx - 2 * axle * np.sin(half)),
                {
                    (1, _X): -by * sm,
                    (0, _X): by * sm,
                    (1, _Y): by * cm,
                    (0, _Y): -by * cm,
                    (1, _PSI): -by * (along + axle * np.cos(half)),
                    (0, _PSI): -by * (along - axle * np.cos(half)),
                    0: -by * 2 * axle * np.sin(half),
                },
            )
    for j in range(3):
        out.add(
            "size",
            np.zeros(1, int),
            np.array([log_size[j] - math.log(trk.size_mean[j])]),
            {j: 1.0},
        )
    return out.done()


_IS_MEASURED = np.array([g in MEASURED for g in GROUPS])


def _scales(res: Residuals, noise: Noise) -> np.ndarray:
    # A roof's residuals are in units of their own information.
    return np.array([noise.sigma.get(g, 1.0) for g in GROUPS])[res.group]


def _weights(res: Residuals, noise: Noise):
    """(IRLS weight per innovation, the objective): Student's t on what is
    measured, Gaussian on the model, a roof's beams their own."""
    sigma = _scales(res, noise)
    e2 = (res.r / sigma) ** 2
    t = _IS_MEASURED[res.group]
    w = np.where(t, (NU + 1) / (NU + e2), 1.0) / sigma**2
    cost = np.where(t, (NU + 1) * np.log1p(e2 / NU), e2)
    cost = np.where(np.isnan(res.cost), cost, res.cost)
    return w, float(cost.sum())


def _factor(J: sparse.csr_matrix, w: np.ndarray, damp: float):
    """JᵀWJ, factored. The three sizes couple every frame, so they are kept
    last; the rest is ordered by time already."""
    H = (J.T @ J.multiply(w[:, None]).tocsr()).tocsc()
    H = H + sparse.diags(damp * H.diagonal() + 1e-9, format="csc")
    return splu(
        H, permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )


def roof_height(trk: Track, bottom: np.ndarray, size: float, noise: Noise) -> float:
    """The height the beams make likeliest over bottoms (N,), to start from:
    between two beams they are silent, and no slope leads out of there. The
    class's sizes decide among heights they don't tell apart; size without a
    beam."""
    b = trk.roof
    if not len(b.frame):
        return size
    over = replace(b, z=b.z - bottom[b.frame])
    step = float(b.blur.min())
    heights = np.arange(step, max(over.z.max(), trk.size_mean[2]) + 2 * step, step)
    cost = [
        over.surprise(h).sum()
        + (np.log(h / trk.size_mean[2]) / noise.sigma["size"]) ** 2
        for h in heights
    ]
    return float(heights[np.argmin(cost)])


def solve(trk: Track, start: np.ndarray, size: np.ndarray, noise: Noise) -> Solution:
    """The track's estimate from a starting state (N, 4: x, y, heading,
    bottom) and l, w, h, by Levenberg-Marquardt on the reweighted residuals."""
    n = len(trk.t)
    Y = np.zeros((n, _K))
    Y[:, :4] = start
    Y[:, _PSI] = np.unwrap(start[:, 2], period=np.pi)
    if trk.still:
        Y[:, :_Z] = Y[len(Y) // 2, :_Z]
    elif n > 1:
        Y[:, _VX] = np.gradient(start[:, 0], trk.t)
        Y[:, _VY] = np.gradient(start[:, 1], trk.t)
    size = np.array([*size[:2], roof_height(trk, Y[:, _Z], size[2], noise)])
    ls = np.log(size)
    at = view(trk, start, size)
    res = residuals(trk, Y, ls, at, noise).innovations(trk.t, noise)
    w, cost = _weights(res, noise)
    damp, converged = 1e-3, False
    for _ in range(60):
        step = _factor(res.J, w, damp).solve(-(res.J.T @ (w * res.r)))
        Y2 = Y + step[_columns(n, trk.still)]
        ls2 = ls + np.clip(step[-3:], -0.5, 0.5)
        res2 = residuals(trk, Y2, ls2, at, noise).innovations(trk.t, noise)
        w2, cost2 = _weights(res2, noise)
        if cost2 <= cost:
            gain = cost - cost2
            Y, ls, res, w, cost = Y2, ls2, res2, w2, cost2
            damp = max(damp / 5, 1e-9)
            if gain < 1e-5 * (1 + cost):
                converged = True
                break
        else:
            damp *= 8
            if damp > 1e8:
                break
    return Solution(Y, np.exp(ls), at, converged)


def settle(trk: Track, start, size, noise: Noise) -> Solution:
    """solve(), again from where it ended until the faces it was told the
    sensor sees are those of the box it found."""
    sol = solve(trk, start, size, noise)
    for _ in range(4):
        if (facing(trk, sol.state, sol.size) == sol.view.seen).all():
            break
        sol = solve(trk, sol.state[:, :4], sol.size, noise)
    return sol


def spread(trk: Track, sol: Solution, noise: Noise, groups: Sequence[str] = GROUPS):
    """(raw residuals, innovations, each innovation's variance under the
    estimate's own uncertainty, its robust weight): what noise.py re-measures
    the scales from. The variance, a solve per residual, is of `groups` only
    (NaN elsewhere)."""
    raw = residuals(trk, sol.state, np.log(sol.size), sol.view, noise)
    res = raw.innovations(trk.t, noise)
    w, _ = _weights(res, noise)
    H = _factor(res.J, w, 0.0)
    var = np.full(len(res.r), np.nan)
    wanted = np.flatnonzero(np.isin(res.group, [GROUPS.index(g) for g in groups]))
    for at in np.split(wanted, range(512, len(wanted), 512)):
        block = res.J[at].toarray().T
        var[at] = np.einsum("ij,ij->j", block, H.solve(block))
    sigma = _scales(res, noise)
    robust = np.where(
        _IS_MEASURED[res.group], (NU + 1) / (NU + (res.r / sigma) ** 2), 1.0
    )
    return raw, res, var, robust
