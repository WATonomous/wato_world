"""How far each measurement of a track is off, measured without labels.

estimate.py weighs a detector's box, the LiDAR returns and the ground against
each other and against a smooth path. Both kinds of scale come from the
recording's own tracks:

**Measurements: how two sources disagree.** Where the detector and the returns
both place a face of the same box in the same frame, the difference d of the
two is the difference of their errors, so mean(d^2) = var_1 + var_2. One
difference can't say whose error it is, so each is given half: neither source
is presumed the better one. What the difference does show, and a likelihood
over the tracks doesn't, is error that stays: a source that is 0.5 m short in
every frame of a track is perfectly consistent with itself, and expectation-
maximization on the full model ends up trusting it alone.

On a face the sensor isn't in front of, the returns stop short by an amount
that falls as there are more of them: the difference's scale is fit as a power
of their number, the detector is given half of what is left at the most
returns, and the returns the whole difference.

Neither rule can see a bias the two sources don't share but can't be told
apart by: boxes the detector makes too long look the same as returns that stop
short. A third measurement (the camera's silhouette) would be needed
(docs/label_refinement_measurements.md, "Whole-track estimate").

**Motion and size: expectation-maximization** with the measurement scales held
(Shumway & Stoffer 1982): a track's acceleration, slip, turn and climb, its
heading error, and its size's spread about the class mean are

    sigma_g^2 <- mean over g's residuals of (weight * r^2 + var(r))

under the current estimate, var(r) that estimate's own uncertainty.

Scales are Student's t scales with estimate.NU degrees of freedom, as the
estimate uses them. memory_s is how long an error is remembered: the decay of
the same differences' correlation from one frame to the next along each track.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from wato_label_refinement import estimate
from wato_label_refinement.estimate import GROUPS, MEASURED, NU, Noise, Solution, Track

BY_DIFFERENCE = ("seen", "top", "bottom")
UNSEEN = ("end", "side")
# Where the search starts, and the scale of whatever a recording's tracks are
# too few to measure: a WATO drive's own (docs/label_refinement_measurements.md,
# "Whole-track estimate"), measured the same way.
START = Noise(
    sigma=dict(
        seen=0.08, end=0.33, side=0.08, top=0.19, bottom=0.10, yaw=0.05,
        acc=1.1, slip=0.13, turn=0.075, climb=0.10, size=0.29,
    ),
    memory_s=dict(seen=0.2, end=0.5, side=0.2, top=0.8, bottom=0.4, yaw=1.6),
    reach=dict(end=(1.9, -0.45), side=(-0.33, -0.31)),
)  # fmt: skip
# Too few differences to pool a variance from; the start's scale stays.
_MIN_COUNT = 30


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


def disagreements(trk: Track, xyh: np.ndarray, size: np.ndarray) -> dict:
    """{group: [(times, differences, returns), ...]} of the detector's faces less the
    returns' (or the ground's) along the track, each face its own series.
    xyh, size: any reasonable box per frame, to tell seen faces from unseen."""
    seen = estimate.facing(trk, xyh, size)
    side: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for i, hull in enumerate(trk.hulls):
        if hull is None or not np.isfinite(trk.det[i, 0]):
            continue
        # Along the detector's own axes: a face is a plane across them.
        c, s = np.cos(trk.det[i, 3]), np.sin(trk.det[i, 3])
        rel = hull - trk.det[i, :2]
        u, v = c * rel[:, 0] + s * rel[:, 1], c * rel[:, 1] - s * rel[:, 0]
        flip = -1.0 if np.cos(trk.det[i, 3] - xyh[i, 2]) < 0 else 1.0
        for f, (sign, along) in enumerate(estimate.FACES):
            reach = float(np.max(flip * sign * (u if along else v)))
            d = trk.det[i, 4 if along else 5] / 2 - reach
            g = "seen" if seen[i, f] else "end" if along else "side"
            side.setdefault((g, f), []).append((trk.t[i], d, trk.n_returns[i]))
    out: dict[str, list] = {g: [] for g in (*BY_DIFFERENCE, *UNSEEN)}
    for (g, _), rows in side.items():
        out[g].append(tuple(np.array(rows).T))
    for g, d in (
        ("top", trk.det[:, 2] + trk.det[:, 6] - trk.top),
        ("bottom", trk.det[:, 2] - trk.own_z),
        ("bottom", trk.det[:, 2] - trk.ground_z),
    ):
        ok = np.isfinite(d)
        if ok.any():
            out[g].append((trk.t[ok], d[ok], trk.n_returns[ok]))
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


def measure(
    tracks: Sequence[tuple[Track, np.ndarray, np.ndarray]],
    start: Noise = START,
    rounds: int = 25,
    tolerance: float = 0.05,
    map_: Callable = map,
) -> tuple[Noise, list[Solution]]:
    """The noise of these tracks' measurements, and their estimates under it.
    tracks: (measurements, starting x / y / heading / bottom, starting size).
    start gives the scales of whatever these tracks can't: a group no track
    measures twice, or motion no track shows."""
    sigma, memory = dict(start.sigma), dict(start.memory_s)
    found = [disagreements(t, y[:, :3], s) for t, y, s in tracks]
    for g in BY_DIFFERENCE:
        series = [x for d in found for x in d[g]]
        if sum(len(x[1]) for x in series) >= _MIN_COUNT:
            scale = _t_scale(np.concatenate([x[1] for x in series]))
            sigma[g] = scale / float(np.sqrt(2.0))
            memory[g] = _memory(_clip(series, scale))
    reach = dict(start.reach)
    for g in UNSEEN:
        series = [x for d in found for x in d[g]]
        if sum(len(x[1]) for x in series) < 10 * _MIN_COUNT:
            continue
        n = np.concatenate([x[2] for x in series])
        a, b = _power(np.concatenate([x[1] for x in series]), n)
        full = float(np.exp(a) * np.percentile(n, 95) ** b)
        sigma[g], reach[g] = full / float(np.sqrt(2.0)), (a, b)
        memory[g] = _memory(
            _clip([(t, d / (np.exp(a) * m**b)) for t, d, m in series], 1.0)
        )
    noise = Noise(sigma, memory, reach)
    sols: list[Solution] = []
    for _ in range(rounds):
        parts = list(map_(_expect, [(t, y, s, noise) for t, y, s in tracks]))
        sols = [p[0] for p in parts]
        tracks = [
            (t, sol.state[:, :4], sol.size) for (t, _, _), sol in zip(tracks, sols)
        ]
        sigma, memory = dict(noise.sigma), dict(noise.memory_s)
        for k, g in enumerate(GROUPS):
            stats = [p[1][k] for p in parts if k in p[1]]
            count = sum(n for _, n, _ in stats)
            if g in (*BY_DIFFERENCE, *UNSEEN) or count < _MIN_COUNT:
                continue
            sigma[g] = max(float(np.sqrt(sum(s for s, _, _ in stats) / count)), 1e-3)
            if g in MEASURED:
                memory[g] = _memory(_clip([x for _, _, x in stats], sigma[g]))
        change = max(abs(np.log(sigma[g] / noise.sigma[g])) for g in GROUPS)
        noise = Noise(sigma, memory, reach)
        if change < tolerance:
            break
    return noise, sols


def _expect(args) -> tuple[Solution, dict]:
    """One track's estimate, and per group (sum of expected squared
    innovations, count, (times, errors))."""
    trk, start, size, noise = args
    sol = estimate.solve(trk, start, size, noise)
    raw, res, var, robust = estimate.spread(trk, sol, noise)
    out = {}
    for k in np.unique(res.group):
        m = res.group == k
        out[int(k)] = (
            float((robust[m] * res.r[m] ** 2 + var[m]).sum()),
            int(m.sum()),
            (trk.t[raw.frame[m]], raw.r[m]),
        )
    return sol, out
