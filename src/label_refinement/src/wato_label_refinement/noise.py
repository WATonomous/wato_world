"""How far each measurement of a track is off, measured without labels.

estimate.py weighs a detector's box, the LiDAR returns and the ground against
each other and against a smooth path. Both kinds of scale are measured once per
scanner, from recordings' own tracks (`measure`, the command
`label_refinement measure-noise`), and written to a file (`write`). A run only
reads that file, so a car gets the same box whichever clips it is processed
with:

    scanner: vlp32c
    measured: {...}         # when, by which code, from which clips
    values: {...}           # Noise, but for what is given (estimate.GIVEN)

**Measurements: how two sources disagree.** Where the detector and the returns
both place a face of the same box in the same frame, the difference d of the
two is the difference of their errors, so mean(d^2) = var_1 + var_2. What the
difference shows, and a likelihood over the tracks doesn't, is error that
stays: a source that is 0.5 m short in every frame of a track is perfectly
consistent with itself, and expectation-maximization on the full model ends up
trusting it alone.

**Whose error it is: a third opinion.** One difference can't say. The camera's
outlines (outlines.py) can: three sources with independent errors have three
differences, and

    mean((x_1 - x_3) (x_1 - x_2)) = var_1

for each of them (Grubbs 1948; the "three-cornered hat" of clock comparison).
In an image, all three say how wide the object is across the view: the mask,
the detector's box and the returns. `shares` solves for each source's variance
on each kind of face from every such image. Each scale is then the square root
of its source's share of the difference. Recordings whose tracks, drawn again,
give any share can't say whose error it is, and give no values (`undecided`).
What the camera can't see (the bottom) is split evenly: neither source is
presumed the better one. The detector's bottom also sits too high, by more the
further off it is: that line in range (Noise.detector_bottom) comes out of its
difference from the ground first.

The top has a reference of its own, the laser beams that pass over a vehicle
(roof.py): the detector's is measured against the estimate's, below.

On a far side the returns stop short by an amount that falls as there are more
of them: the difference's scale is fit as a power of their number, the detector
is given its share of what is left at the most returns, and the returns the
whole difference. At a far end they stop short by what geometry says
(estimate.far_ends) and are off by more the further apart the beams land there,
but the detector isn't: its error is its share of all the differences, and the
returns' what that leaves where the beams land close together, and all that the
gap adds.

**Motion and size: expectation-maximization** with the measurement scales held
(Shumway & Stoffer 1982): a track's acceleration, turn and climb, its
heading error, and its size's spread about the class mean are

    sigma_g^2 <- mean over g's residuals of (weight * r^2 + var(r))

under the current estimate, var(r) that estimate's own uncertainty. The
detector's top is measured the same way, with how far it sits above the roof,
a line in range (Noise.detector_top), from the tracks some beam crossed: the
top of any other is the detector's own, and agrees with whatever line there is.
Its bottom's line follows in the same rounds, from the tracks that stand on
measured ground somewhere.

Scales are Student's t scales with estimate.NU degrees of freedom, as the
estimate uses them. memory_s is how long an error is remembered: the decay of
the same differences' correlation from one frame to the next along each track.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import yaml
from scipy.optimize import minimize, nnls

from wato_common.provenance import environment
from wato_common.sweep_times import SweepTimes
from wato_label_refinement import estimate
from wato_label_refinement.estimate import GROUPS, MEASURED, NU, Noise, Solution, Track

BY_DIFFERENCE = ("seen", "bottom")
UNSEEN = ("end", "side")
OUTLINE = ("width", "bearing")
# By expectation-maximization: the rest, but for what is given.
EXPECTED = tuple(
    g
    for g in GROUPS
    if g not in (*BY_DIFFERENCE, *UNSEEN, *OUTLINE, *estimate.GIVEN, estimate.ROOF)
)
# Where the search starts: what two chunks of a WATO drive gave
# (docs/label_refinement_measurements.md, "Whole-track estimate").
START = Noise(
    sigma=dict(
        **estimate.GIVEN, seen=0.036, end=0.060, side=0.018, top=0.17, bottom=0.081, yaw=0.034,
        width=0.14, bearing=0.10, acc=0.39, turn=0.034, climb=0.074, size=0.097,
    ),
    memory_s=dict(seen=0.19, end=0.54, side=0.22, top=0.81, bottom=0.43, yaw=0.63, width=0.52, bearing=0.58),
    far_end=(0.1, 0.8),
    far_side=(-0.59, -0.27),
    returns_seen=0.11,
    detector_top=(0.10, 0.005),
    detector_bottom=(0.03, 0.0015),
)  # fmt: skip
# Too few differences to pool a variance from.
_MIN_COUNT = 30
# A share is measured when its 95 % interval over tracks is narrower than this:
# half of all it could be.
_DECIDED = 0.5


class NoiseValuesError(ValueError):
    """No file of values, or one that lacks some."""


class TooFewTracksError(ValueError):
    """The clips don't show every value."""


def _t_scale(d: np.ndarray) -> float:
    """The scale of a zero-centred Student's t with NU degrees of freedom, by
    its EM (Lange, Little & Taylor 1989)."""
    s2 = float(np.median(d**2)) or float(np.mean(d**2)) or 1e-6
    for _ in range(100):
        new = float(np.mean((NU + 1) / (NU + d**2 / s2) * d**2))
        if abs(new - s2) < 1e-6 * s2:
            break
        s2 = new
    return float(np.sqrt(s2))


def _memory(series: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """The time constant of a first-order Gauss-Markov error, from (times,
    errors) series pooled over tracks: the lag-one correlation about zero
    (an error a track keeps for its whole life is error, not an offset to
    remove), at the series' median spacing."""
    x0 = np.concatenate([e[:-1] for _, e in series])
    x1 = np.concatenate([e[1:] for _, e in series])
    dt = np.concatenate([np.diff(t) for t, _ in series])
    near = dt <= 1.5 * np.median(dt)
    x0, x1, dt = x0[near], x1[near], dt[near]
    rho = float(x0 @ x1) / max(float(np.sqrt((x0 @ x0) * (x1 @ x1))), 1e-12)
    return float(-np.median(dt) / np.log(np.clip(rho, 1e-3, 1 - 1e-6)))


def _lasting_memory(series: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """_memory of the part of the error that lasts: by how much the correlation
    falls from one frame apart to two. What is new in every frame is in both, so
    it drops out of their ratio; _memory takes it for forgetting. Where the ratio
    can't be told, _memory.

    For a far end alone: its rows say nothing but the vehicle's length, one number
    a track. The others also smooth the path from frame to frame, where what is
    new in every frame counts."""
    steps = np.concatenate([np.diff(t) for t, _ in series])
    near = 1.5 * np.median(steps)
    threes = [
        np.column_stack([e[:-2], e[1:-1], e[2:]])[
            np.maximum(np.diff(t)[:-1], np.diff(t)[1:]) <= near
        ]
        for t, e in series
        if len(t) > 2
    ]
    x = np.concatenate([np.zeros((0, 3)), *threes])
    one = float(x[:, 0] @ x[:, 1] + x[:, 1] @ x[:, 2]) / 2
    two = float(x[:, 0] @ x[:, 2])
    if len(x) < _MIN_COUNT or not 0 < two < one:
        return _memory(series)
    return float(-np.median(steps[steps <= near]) / np.log(two / one))


def _velocity(trk: Track, xyh: np.ndarray) -> np.ndarray:
    if len(trk.t) < 2:
        return np.zeros((len(trk.t), 2))
    return np.gradient(xyh[:, :2], trk.t, axis=0)


def disagreements(trk: Track, xyh: np.ndarray, size: np.ndarray) -> dict:
    """{group: [(times, differences, with), ...]} of the detector's faces less the
    returns' along the track, each face its own series; the bottom's are less
    the ground's. with: what they may grow with, the gap between two beams on a
    far end, the range for the bottom, else the number of returns.
    xyh, size: any reasonable box per frame, to tell seen faces from unseen, and
    how fast the object goes."""
    seen = estimate.facing(trk, xyh, size)
    gap, beyond = estimate.far_ends(trk, xyh, size)
    bound = estimate.only_bounds(trk, xyh, size, gap)
    velocity = _velocity(trk, xyh)
    side: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for i, hull in enumerate(trk.hulls):
        if hull is None or not np.isfinite(trk.det[i, 0]):
            continue
        # Along the detector's own axes: a face is a plane across them.
        c, s = np.cos(trk.det[i, 3]), np.sin(trk.det[i, 3])
        rel = hull[:, :2] - trk.det[i, :2]
        # Where they would be had the laser hit them when it passed the object.
        rel += velocity[i] * (trk.seen_dt[i] - hull[:, 2:])
        u, v = c * rel[:, 0] + s * rel[:, 1], c * rel[:, 1] - s * rel[:, 0]
        flip = -1.0 if np.cos(trk.det[i, 3] - xyh[i, 2]) < 0 else 1.0
        for f, (sign, along) in enumerate(estimate.FACES):
            reach = float(np.max(flip * sign * (u if along else v)))
            if bound[i, f]:  # where the returns stop is not where it ends
                continue
            d = trk.det[i, 4 if along else 5] / 2 - reach - beyond[i, f]
            g = "seen" if seen[i, f] else "end" if along else "side"
            x = gap[i, f] if g == "end" else trk.n_returns[i]
            side.setdefault((g, f), []).append((trk.t[i], d, x))
    out: dict[str, list] = {g: [] for g in (*BY_DIFFERENCE, *UNSEEN)}
    for (g, _), rows in side.items():
        out[g].append(tuple(np.array(rows).T))
    d = trk.det[:, 2] - trk.ground_z
    ok = np.isfinite(d)
    if ok.any():
        out["bottom"].append((trk.t[ok], d[ok], trk.range_m[ok]))
    return out


@dataclass(frozen=True)
class Widths:
    """One track's images in which all three sources say how wide it is
    across the view, relative to its outline (m)."""

    t: np.ndarray  # (V,)
    camera: np.ndarray  # (V,)
    detector: np.ndarray  # (V,) the detector's box, corners square
    returns: np.ndarray  # (V,)
    middle: np.ndarray  # (V, 2) the detector's and the returns' middles
    # (V, 2) of the box's length and width, the parts across the view, both
    # edges; their excess over 2 is what a corner radius takes off.
    along: np.ndarray
    # (V, 3) squared, by the face's group: seen, end, side.
    faces: np.ndarray

    @property
    def rounding(self) -> np.ndarray:
        return self.along.sum(1) - 2


def widths(trk: Track, xyh: np.ndarray, size: np.ndarray) -> Widths:
    o = trk.outlines
    hidden = estimate.hidden_ends(trk, xyh[:, 2]).any(1)
    keep = np.array(
        [
            trk.hulls[k] is not None and bool(np.isfinite(trk.det[k, 0]))
            for k in o.frame
        ],
        bool,
    )
    keep &= ~hidden[o.frame] & ~o.covered.any(1)
    o = estimate.Outlines(*(getattr(o, f.name)[keep] for f in fields(o)))
    k = o.frame
    det = trk.det[k]
    v = _velocity(trk, xyh)[k]
    since = replace(o, dt=o.dt - trk.seen_dt[k])  # the detector's box
    past = np.empty((len(k), 2))
    a, b = np.empty((len(k), 2)), np.empty((len(k), 2))
    for i in range(len(k)):
        one = estimate.Outlines(*(getattr(since, f.name)[i : i + 1] for f in fields(o)))
        h, a[i], b[i] = one.past(
            det[i : i + 1, :3], v[i : i + 1], det[i, 3:4], det[i, 4:], 0.0
        )
        past[i] = h[0]
    returns = np.empty((len(k), 2))
    for i, f in enumerate(k):
        hull = trk.hulls[f]
        at = hull[:, :2] + v[i] * (o.dt[i] - hull[:, 2:]) - o.origin[i, :2]
        # The outline's planes are near vertical: the returns' height is the
        # box's middle.
        z = det[i, 2] + det[i, 6] / 2 - o.origin[i, 2]
        returns[i] = (at @ o.normals[i, :, :2].T).max(0) + z * o.normals[i, :, 2]
    seen = estimate.facing(trk, xyh, size)[k]
    flip = np.cos(det[:, 3] - xyh[k, 2]) < 0
    faces = np.zeros((len(k), 3))
    for e in range(2):  # an edge touches one end and one side
        for f, (sign, along) in enumerate(estimate.FACES):
            q = np.where(flip, -1, 1) * (a if along else b)[:, e]
            on = np.where(sign * q > 0, q**2, 0.0)
            faces[:, 0] += on * seen[:, f]
            faces[:, 1 if along else 2] += on * ~seen[:, f]
    return Widths(
        trk.t[k],
        o.camera,
        past.sum(1),
        returns.sum(1),
        np.column_stack([past @ (-0.5, 0.5), returns @ (-0.5, 0.5)]),
        np.column_stack([np.abs(a).sum(1), np.abs(b).sum(1)]),
        faces,
    )


def _robust_line(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """y ~ A x under Student's t errors."""
    w = np.ones(len(y))
    for _ in range(50):
        root = np.sqrt(w)
        x = np.linalg.lstsq(A * root[:, None], y * root, rcond=None)[0]
        r = y - A @ x
        w = (NU + 1) / (NU + r**2 / max(float(np.mean(w * r**2)), 1e-9))
    return x


@dataclass(frozen=True)
class Shares:
    # Of the detector-returns variance, by face group; NaN where the images show
    # neither source any error.
    detector: dict[str, float]
    width: float  # the outline's, of the outline-detector variance
    bearing: float


def shares(found: Sequence[Widths]) -> Shares:
    """Each source's part in what they disagree by (module docstring)."""
    d = np.concatenate([w.detector - estimate.ROUNDED_M * w.rounding for w in found])
    q = np.concatenate([w.returns for w in found])
    m = np.concatenate([w.middle for w in found])
    faces = np.concatenate([w.faces for w in found])

    def held(x):
        return np.clip(x, -3 * _t_scale(x), 3 * _t_scale(x))

    d, q, m = held(d), held(q), np.column_stack([held(m[:, 0]), held(m[:, 1])])
    # Squares of clipped differences: no single image rules the fit.
    var_d, _ = nnls(faces, d * (d - q))
    var_q, _ = nnls(faces, q * (q - d))

    def part(mine: float, other: float) -> float:
        if mine == other == 0:
            return float("nan")
        # Neither source is ever perfect, whatever a small sample says.
        return float(np.clip(mine / max(mine + other, 1e-9), 0.02, 0.98))

    both = float(np.mean(d * q)), float(np.mean(m[:, 0] * m[:, 1]))
    return Shares(
        {g: part(var_d[i], var_q[i]) for i, g in enumerate(("seen", "end", "side"))},
        part(both[0], float(np.mean(d * (d - q)))),
        part(both[1], float(np.mean(m[:, 0] * (m[:, 0] - m[:, 1])))),
    )


def undecided(found: Sequence[Widths], draws: int = 200) -> list[str]:
    """The scales whose share these tracks can't tell, each with its interval:
    drawing the tracks again gives shares further apart than _DECIDED. A share
    close to none or all of the error is a measurement when it stays there."""
    rng = np.random.default_rng(0)
    drawn = []
    for _ in range(draws):
        s = shares([found[i] for i in rng.integers(len(found), size=len(found))])
        drawn.append({**s.detector, "width": s.width, "bearing": s.bearing})
    out = []
    for g in drawn[0]:
        x = np.array([d[g] for d in drawn])
        # A draw that says nothing allows every share.
        low = np.percentile(np.nan_to_num(x, nan=0.0), 2.5)
        high = np.percentile(np.nan_to_num(x, nan=1.0), 97.5)
        if high - low > _DECIDED:
            out.append(f"{g} ({100 * low:.0f} to {100 * high:.0f} %)")
    return out


def _clip(series, scale: float):
    """Series with the outliers a Student's t would discount held at 3 scales."""
    return [(x[0], np.clip(x[1], -3 * scale, 3 * scale)) for x in series]


def _power(d: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """(a, b): the differences' scale as exp(a) n^b, least squares over ten
    equal shares of the frames by returns."""
    parts = np.array_split(np.argsort(n, kind="stable"), 10)
    x = [float(np.log(np.median(n[p]))) for p in parts]
    y = [float(np.log(_t_scale(d[p]))) for p in parts]
    if np.ptp(x) == 0:  # as many returns everywhere: nothing to tell n's part by
        return float(np.mean(y)), 0.0
    b, a = np.polyfit(x, y, 1)
    return float(a), min(float(b), 0.0)


def _widening(d: np.ndarray, gap: np.ndarray) -> tuple[float, float]:
    """(a, b): the differences' scale as hypot(a, b * gap), the likeliest under
    Student's t."""

    def surprise(x):
        s2 = np.exp(2 * x[0]) + np.exp(2 * x[1]) * gap**2
        return float((np.log(s2) + (NU + 1) * np.log1p(d**2 / (NU * s2))).sum())

    a, b = np.exp(minimize(surprise, np.log([0.2, 0.5]), method="Nelder-Mead").x)
    return float(a), float(b)


def _compared(tracks) -> list[Widths]:
    """The tracks' images all three sources are in, or [] where the recording
    has too few."""
    found = [
        w
        for trk, y, size in tracks
        if len(trk.outlines.frame) and len(trk.t) > 1
        for w in [widths(trk, y[:, :3], size)]
        if len(w.t)
    ]
    return found if sum(len(w.t) for w in found) >= 10 * _MIN_COUNT else []


def _third_opinion(tracks):
    """(Shares, (width, bearing) series of the detector's difference from the
    outlines), or (None, None) without images to compare."""
    found = _compared(tracks)
    if not found:
        return None, None
    series: tuple[list, list] = ([], [])
    for w in found:
        for camera in np.unique(w.camera):
            m = w.camera == camera
            series[0].append(
                (w.t[m], (w.detector - estimate.ROUNDED_M * w.rounding)[m])
            )
            series[1].append((w.t[m], w.middle[m, 0]))
    return shares(found), series


def measure(
    tracks: Sequence[tuple[Track, np.ndarray, np.ndarray]], map_: Callable = map
) -> tuple[Noise, list[Solution]]:
    """The noise of these tracks' measurements, and their estimates under it.
    tracks: (measurements, starting x / y / heading / bottom, starting size).
    Raises TooFewTracksError when they don't show every value."""
    if (found := _compared(tracks)) and (unsure := undecided(found)):
        raise TooFewTracksError(
            "these clips don't tell whose error a disagreement is: the share of "
            f"{', '.join(unsure)} is anywhere in its 95 % interval"
        )
    noise, sols, unseen = scales(tracks, map_=map_)
    if unseen:
        raise TooFewTracksError(
            f"too few frames of these clips measure {', '.join(unseen)}"
        )
    return noise, sols


def scales(
    tracks: Sequence[tuple[Track, np.ndarray, np.ndarray]],
    rounds: int = 25,
    map_: Callable = map,
) -> tuple[Noise, list[Solution], list[str]]:
    """measure(), with the groups these tracks don't show, whose scales stay
    START's."""
    unseen: list[str] = []
    sigma, memory = dict(START.sigma), dict(START.memory_s)
    share, views = _third_opinion(tracks)
    returns_seen, below = START.returns_seen, START.detector_bottom
    found = [disagreements(t, y[:, :3], s) for t, y, s in tracks]
    for g in BY_DIFFERENCE:
        series = [x for d in found for x in d[g]]
        if sum(len(x[1]) for x in series) >= _MIN_COUNT:
            if g == "bottom":
                below = _line(np.concatenate([np.array(x[:0:-1]).T for x in series]))
                series = [(t, d - below[0] - below[1] * r, r) for t, d, r in series]
            scale = _t_scale(np.concatenate([x[1] for x in series]))
            part = share.detector[g] if share and g == "seen" else 0.5
            sigma[g] = scale * float(np.sqrt(part))
            if g == "seen":
                returns_seen = scale * float(np.sqrt(1 - part))
            memory[g] = _memory(_clip(series, scale))
        else:
            unseen.append(g)
    if share:
        for g, part, series in (
            ("width", share.width, views[0]),
            ("bearing", share.bearing, views[1]),
        ):
            scale = _t_scale(np.concatenate([x[1] for x in series]))
            sigma[g] = scale * float(np.sqrt(part))
            memory[g] = _memory(_clip(series, scale))
    else:
        unseen += OUTLINE
    far_end, far_side = START.far_end, START.far_side
    for g in UNSEEN:
        series = [x for d in found for x in d[g]]
        if sum(len(x[1]) for x in series) < 10 * _MIN_COUNT:
            unseen.append(g)
            continue
        d, x = (np.concatenate([s[k] for s in series]) for k in (1, 2))
        part = share.detector[g] if share else 0.5
        if g == "end":
            least, slope = _widening(d, x)
            # Neither source is ever perfect.
            own = min(part * _t_scale(d) ** 2, 0.98 * least**2)
            far_end = float(np.sqrt(least**2 - own)), slope
            sigma[g] = float(np.sqrt(own))
            scaled = [(t, d / np.hypot(least, slope * m)) for t, d, m in series]
        else:
            a, b = far_side = _power(d, x)
            sigma[g] = float(np.exp(a) * np.percentile(x, 95) ** b * np.sqrt(part))
            scaled = [(t, d / (np.exp(a) * m**b)) for t, d, m in series]
        lasts = _lasting_memory if g == "end" else _memory
        memory[g] = lasts(_clip(scaled, 1.0))
    given = dict(far_end=far_end, far_side=far_side, returns_seen=returns_seen)
    noise = Noise(
        sigma,
        memory,
        **given,
        detector_top=START.detector_top,
        detector_bottom=below,
    )
    sols: list[Solution] = []
    for _ in range(rounds):
        parts = list(map_(_expect, [(t, y, s, noise) for t, y, s in tracks]))
        sols = [p[0] for p in parts]
        tracks = [
            (t, sol.state[:, :4], sol.size) for (t, _, _), sol in zip(tracks, sols)
        ]
        sigma, memory = dict(noise.sigma), dict(noise.memory_s)
        still: list[str] = []
        for k, g in enumerate(GROUPS):
            stats = [p[1][k] for p in parts if k in p[1]]
            count = sum(n for _, n, _ in stats)
            if g not in EXPECTED:
                continue
            if count < _MIN_COUNT:
                still.append(g)
                continue
            sigma[g] = max(float(np.sqrt(sum(s for s, _, _ in stats) / count)), 1e-3)
            if g in MEASURED:
                memory[g] = _memory(_clip([x for _, _, x in stats], sigma[g]))
        above, up = _follow(noise.detector_top, [p[2]["top"] for p in parts])
        below, down = _follow(noise.detector_bottom, [p[2]["bottom"] for p in parts])
        change = max(
            up / sigma["top"],
            down / sigma["bottom"],
            *(abs(np.log(sigma[g] / noise.sigma[g])) for g in sigma),
        )
        noise = Noise(sigma, memory, **given, detector_top=above, detector_bottom=below)
        if change < 0.05:
            break
    return noise, sols, unseen + still


# --- the file ------------------------------------------------------------------


def write(path: str, noise: Noise, scanner: str, measured: Mapping) -> None:
    """measured: what the values come from, for the file's reader."""
    values = asdict(noise)
    for g in estimate.GIVEN:
        del values["sigma"][g]
    data = dict(
        scanner=scanner,
        measured=dict(
            date=datetime.now(timezone.utc).date().isoformat(),
            commit=environment()["git_commit"],
            **measured,
        ),
        values=_plain(values),
    )
    partial = path + ".tmp"
    with open(partial, "w", encoding="utf-8") as fh:
        fh.write(
            f"# How far off each measurement is with a {scanner}: written by\n"
            "# `./watod run label_refinement measure-noise`. Measure again instead\n"
            "# of editing.\n"
        )
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=None, width=88)
    os.replace(partial, path)


def _plain(x):
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    return [_plain(v) for v in x] if isinstance(x, (tuple, list)) else float(x)


def load(path: Optional[str]) -> Noise:
    """The values of a file write() made (estimate.noise)."""
    if path is None or not os.path.exists(path):
        raise NoiseValuesError(
            "no measured noise: "
            + (f"{path} doesn't exist" if path else "estimate.noise names no file")
            + ". Measure it (./watod run label_refinement measure-noise --bag <bag> "
            "--config <config> --out <file>) and name the file in estimate.noise, or "
            "set estimate.enabled: false."
        )
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    try:
        v = data["values"]
        measured = [g for g in GROUPS if g not in (*estimate.GIVEN, estimate.ROOF)]
        return Noise(
            sigma={**{g: float(v["sigma"][g]) for g in measured}, **estimate.GIVEN},
            memory_s={g: float(v["memory_s"][g]) for g in MEASURED},
            far_end=_pair(v["far_end"]),
            far_side=_pair(v["far_side"]),
            returns_seen=float(v["returns_seen"]),
            detector_top=_pair(v["detector_top"]),
            detector_bottom=_pair(v["detector_bottom"]),
        )
    except (KeyError, TypeError) as exc:
        raise NoiseValuesError(f"{path}: {exc} is missing or malformed") from exc


def _pair(x) -> tuple[float, float]:
    a, b = x
    return float(a), float(b)


def scanner_of(bag_id: str, chunk_ids: Iterable[str]) -> str:
    """The scanner that made the chunks' sweeps, as lidar_preprocessing
    recorded it (wato_common.sensor_model's name)."""
    found = set().union(*(SweepTimes.load(bag_id, c).scanners() for c in chunk_ids))
    if len(found) != 1:
        raise NoiseValuesError(
            f"bag {bag_id!r} was recorded with {', '.join(sorted(found)) or 'nothing'}: "
            "its measurements have no one noise"
        )
    return found.pop()


def _line(points: np.ndarray) -> tuple[float, float]:
    """(a, b) of y ~ a + b * range from (range, y) rows; b is 0 where every
    range is the same."""
    x, y = points.T
    if np.ptp(x) == 0:
        return float(_robust_line(np.ones((len(y), 1)), y)[0]), 0.0
    a, b = _robust_line(np.column_stack([np.ones(len(y)), x]), y)
    return float(a), float(b)


def _follow(line: tuple[float, float], parts: Sequence[np.ndarray]):
    """(line moved by what it leaves of the frames' (range, error), how far it
    moved at most over those ranges, m)."""
    left = np.concatenate(parts)
    if len(left) < _MIN_COUNT:
        return line, 0.0
    a, b = _line(left)
    ends = np.percentile(left[:, 0], [5, 95])
    return (line[0] + a, line[1] + b), float(np.abs(a + b * ends).max())


def _expect(args) -> tuple[Solution, dict, dict]:
    """One track's estimate, per group (sum of expected squared innovations,
    count, (times, errors)), and what noise's lines leave of the detector's top
    and bottom, _off."""
    trk, start, size, noise = args
    sol = estimate.solve(trk, start, size, noise)
    raw, res, var, robust = estimate.spread(trk, sol, noise, EXPECTED)
    out = {}
    for g in EXPECTED:
        k = GROUPS.index(g)
        m = res.group == k
        if not m.any():
            continue
        out[int(k)] = (
            float((robust[m] * res.r[m] ** 2 + var[m]).sum()),
            int(m.sum()),
            (trk.t[raw.frame[m]], raw.r[m]),
        )
    return sol, out, _off(trk, sol, noise)


def _off(trk: Track, sol: Solution, noise: Noise) -> dict[str, np.ndarray]:
    """{"top", "bottom": (range, error) rows of the detector's face against the
    estimate's}: none where only the detector says where that face is."""
    seen = np.isfinite(trk.det[:, 2])
    z, x = sol.state[seen, 3], trk.range_m[seen]
    top = trk.det[seen, 2] + trk.det[seen, 6] - z - sol.size[2]
    out = {}
    for face, off, line, known in (
        ("top", top, noise.detector_top, len(trk.roof.frame) > 0),
        (
            "bottom",
            trk.det[seen, 2] - z,
            noise.detector_bottom,
            np.isfinite(trk.ground_z).any(),
        ),
    ):
        rows = np.column_stack([x, off - line[0] - line[1] * x])
        out[face] = rows if known else rows[:0]
    return out
