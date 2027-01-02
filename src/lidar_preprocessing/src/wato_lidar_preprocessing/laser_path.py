"""The car's own path, as the laser agrees on it.

A recorded path is right over long stretches, but within a few seconds it can be
off by more than the laser measures. Sweeps laid on each other are the other way
round: exact over seconds, drifting over minutes. Here the sweeps say how the car
moved from one to the next, and every pose is tied loosely to the recorded one:

1. Pairs. Each sweep is laid on the one before it and on those 0.1, 0.4 and 2 s
   before it by GICP (Segal et al.): every point counts as the small surface its
   neighbours make, so a hedge holds the car as a wall does. Cauchy's weights take
   the force out of points on what moves, as nothing knows yet which do.
2. Straightening. A sweep takes up to a tenth of a second, and what the recorded path
   does within it can be wrong: the sweep is bent then, and every sweep laid on it
   lands wrong. So the path is found from neighbouring sweeps first. Each sweep is
   then straightened with even motion between the new poses. Where the recorded path
   has poses within the sweep it is also straightened with that motion, led through
   the new poses, and the one that fits the sweep before it better stays. That is
   repeated until the path stays too, and only then are all pairs measured. A pose
   stands at the middle of its sweep: at the end, its own error would turn the whole
   sweep and come back in the next round.
3. Graph. All pairs of the recording and the ties are solved together. A pair
   counts by how well its own sweep says it is known. Cauchy's weights take the
   force out of a pair the others contradict.

Neighbouring chunks share sweeps and the graph spans the recording, so its chunks
stay in one world. The path goes beside the recorded one, which stays as it is
(``poses_laser.parquet``: a pose per sweep, and the recorded samples, moved as the
sweeps around them, wherever a sweep wasn't straightened with even motion), and every
later stage reads it in its place (``wato_common.pose_lookup.car_path``).

How well a pair says it is known decides its weight and goes no further: measured,
it was too sure too often (README). Each pose is given in counts instead: how many
pairs hold it, and how many fell away.
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    labelling_dir,
    laser_path_report_path,
    laser_poses_path,
    lidar_sweeps_path,
    local_path,
    poses_path,
)
from wato_common.artifacts import gt_boxes
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.geometry import PoseSample, batch_interpolate_poses
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import LASER_POSES_SCHEMA
from wato_lidar_preprocessing._inputs import load_ego_T_lidar_dict
from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.deskew._core import place, read_returns

log = logging.getLogger(__name__)

# (how far apart a pair's sweeps are, how often one is taken), s. Beside them every
# sweep is laid on the one before it.
_PAIRS = ((0.1, 0.0), (0.4, 0.2), (2.0, 0.4))
_LONGEST_NS = int((_PAIRS[-1][0] + 0.2) * 1e9)
_APART_NS = 1_000_000_000  # a pause: sweeps on both sides are no neighbours

# A sweep's points: one per cell, from where the car's own body ends.
_CELL_M = 0.25
_RANGE_M = (3.0, 70.0)
_NEIGHBOURS = 12  # the small surface around a point
_THICK = 1e-3  # of that surface, against its width (Segal et al.)
_LAID = 4000  # points of the one sweep that are laid on the other
_LAID_FIRST = 2000  # while the sweeps are still being straightened
# How often the path is found anew from neighbours at most, and when it is enough: no
# step between them moves by more than a pair is known to.
_ROUNDS_FIRST = 4
_STAYS_M = 0.01
# Sweeps straightened beyond those a task measures, s: the last one has no neighbour
# to take its motion from.
_MARGIN_NS = 500_000_000
_REACH_M = 0.5  # the furthest apart two points that meet may be
_SECTORS = 36  # around the car, left out in turn to see what the fit hangs on

# What no pair is exact to, however many points it has: 1 cm, and 1 cm at 40 m.
_FLOOR = np.r_[[0.01 / 40.0] * 3, [0.01] * 3]
# How far off the recorded path may be, and for how long one error lasts (s): the
# poses within that time are one opinion, not many, so the tie doesn't depend on the
# scanner's rate. A tighter one pulls the recorded path's slow tilts back in.
_RECORDED = np.r_[[np.radians(1.0)] * 3, [1.0] * 3]
_LASTS_S = 2.0
_CAUCHY = 4.0  # standard errors
_SETTLED = 1e-4  # m and rad, the largest step of the last round
_ROUNDS = 200


@dataclass(frozen=True)
class Sweep:
    chunk_id: str
    path: str
    stamp_ns: int
    t_ns: int  # the middle of its returns
    has_point_time: bool
    world_T_ego: np.ndarray  # recorded, at t_ns
    stretch: int  # sweeps with an untrusted stretch of poses between them differ


@dataclass(frozen=True)
class Scan:
    """A sweep's returns, one per cell, as the scanner saw them."""

    xyz: np.ndarray  # (N, 3) float32, sensor frame
    late_ns: np.ndarray  # (N,) int32, at which time's pose each is placed, less the
    # sweep's stamp


class Cloud:
    """A sweep's points in the car's frame at the middle of its time."""

    def __init__(self, xyz: np.ndarray) -> None:
        self.xyz = xyz  # (N, 3)
        self.tree = cKDTree(xyz)
        order = np.random.default_rng(0).permutation(len(xyz))
        self.laid = order if len(xyz) >= _NEIGHBOURS else order[:0]
        self._normal = np.zeros((len(xyz), 3))
        self._known = np.zeros(len(xyz), bool)

    def normal(self, at: np.ndarray) -> np.ndarray:
        """(M, 3), which way the surface around each of the points `at` faces. Worked
        out when first asked for: most points never meet another's."""
        new = np.unique(at[~self._known[at]])
        if len(new):
            around = self.xyz[self.tree.query(self.xyz[new], _NEIGHBOURS)[1]]
            around = around - around.mean(axis=1, keepdims=True)
            self._normal[new] = np.linalg.eigh(
                np.einsum("nij,nik->njk", around, around)
            )[1][:, :, 0]
            self._known[new] = True
        return self._normal[at]


@dataclass(frozen=True)
class Pair:
    """Sweep j laid on sweep i."""

    i_T_j: np.ndarray  # (4, 4)
    # (6, 6), of an error (turn, shift) applied to i_T_j in i's frame.
    information: np.ndarray


def _inverse(T: np.ndarray) -> np.ndarray:
    """of (..., 4, 4) rigid transforms."""
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = R
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", R, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _small(x: np.ndarray) -> np.ndarray:
    """(..., 6) turn and shift -> (..., 4, 4)."""
    out = np.zeros((*x.shape[:-1], 4, 4))
    turn = Rotation.from_rotvec(x[..., :3].reshape(-1, 3)).as_matrix()
    out[..., :3, :3] = turn.reshape(*x.shape[:-1], 3, 3)
    out[..., :3, 3] = x[..., 3:]
    out[..., 3, 3] = 1.0
    return out


def _as_vector(T: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N, 6), _small's inverse."""
    return np.c_[Rotation.from_matrix(T[:, :3, :3]).as_rotvec(), T[:, :3, 3]]


# --- Pairs -----------------------------------------------------------------------


def one_per_cell(xyz: np.ndarray) -> np.ndarray:
    """Indices of the points to keep, from (N, 3) in the car's frame."""
    away = np.hypot(xyz[:, 0], xyz[:, 1])
    near = np.flatnonzero((away > _RANGE_M[0]) & (away < _RANGE_M[1]))
    at = np.floor(xyz[near] / _CELL_M).astype(np.int64) + (1 << 15)
    key = (at[:, 0] << 32) | (at[:, 1] << 16) | at[:, 2]
    return near[np.sort(np.unique(key, return_index=True)[1])]


def _cost(off: np.ndarray, n: np.ndarray, m: np.ndarray):
    """GICP's cost of each of the (N, 3) offsets between points that lie on surfaces
    with the normals n and m, and what it is made of.

    It is off' (A + B)^-1 off, A = I - (1 - _THICK) nn' the covariance of the one
    surface and B that of the other. Written out, that is half of off's square and
    the squares of its parts along n + m and n - m, each times a weight: (the cost,
    ((axis, weight), (axis, weight)))."""
    c = 1.0 - _THICK
    cos = np.einsum("ni,ni->n", n, m)
    plus, minus = n + m, n - m
    by_plus = c / 8.0 / (1.0 - c / 2.0 * (1.0 + cos))
    by_minus = c / 8.0 / (1.0 - c / 2.0 * (1.0 - cos))
    far2 = (
        0.5 * np.einsum("ni,ni->n", off, off)
        + by_plus * np.einsum("ni,ni->n", plus, off) ** 2
        + by_minus * np.einsum("ni,ni->n", minus, off) ** 2
    )
    return far2, ((plus, by_plus), (minus, by_minus))


def lay(a: Cloud, b: Cloud, guess: np.ndarray, laid: int = _LAID) -> Optional[Pair]:
    """`laid` points of b on a, from a first guess of a_T_b. None where too little of
    b meets a."""
    T, points, normals = guess.copy(), b.xyz[b.laid[:laid]], b.normal(b.laid[:laid])
    for round_ in range(50):
        # Wide at first: the guess may be off by more than what meets in the end.
        reach = max(_REACH_M, 0.75**round_)
        q = points @ T[:3, :3].T + T[:3, 3]
        dist, near = a.tree.query(q, distance_upper_bound=reach)
        met = np.isfinite(dist)
        if met.sum() < 100:
            return None
        q, near = q[met], near[met]
        off = q - a.xyz[near]
        far2, across = _cost(off, a.normal(near), normals[met] @ T[:3, :3].T)
        # Their own scatter is the yardstick, as the surfaces have no unit.
        scatter2 = 1.4826**2 * np.median(far2) + 1e-12
        weight = 1.0 / (1.0 + far2 / (9.0 * scatter2)) ** 2
        # One row per square: how it changes with a turn and a shift, and its size.
        J = np.zeros((5, len(q), 6))
        size = np.zeros((5, len(q)))
        half = np.sqrt(0.5 * weight)
        for k in range(3):
            J[k, :, 3 + k] = half
            J[k, :, (k + 1) % 3] = half * q[:, (k + 2) % 3]
            J[k, :, (k + 2) % 3] = -half * q[:, (k + 1) % 3]
            size[k] = half * off[:, k]
        for k, (axis, by) in enumerate(across, start=3):
            axis = axis * np.sqrt(by * weight)[:, None]
            J[k, :, 3:] = axis
            for c in range(3):
                d, e = (c + 1) % 3, (c + 2) % 3
                J[k, :, c] = q[:, d] * axis[:, e] - q[:, e] * axis[:, d]
            size[k] = np.einsum("ni,ni->n", axis, off)
        rows = J.reshape(-1, 6)
        H, pull = rows.T @ rows, rows.T @ size.ravel()
        step = -np.linalg.solve(H, pull)
        T = _small(step) @ T
        if (
            reach == _REACH_M
            and np.abs(step[:3]).max() < 2e-6
            and np.abs(step[3:]).max() < 1e-4
        ):
            break
    # How much the fit moves when the points in one sector are left out (the
    # jackknife): what hangs on a few of them is known by that much less.
    around = (np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (2 * np.pi)
    sector = (around * _SECTORS).astype(int) % _SECTORS
    if np.bincount(sector).max() > len(q) - 3:
        return None  # all it has lies one way
    pulls, Hs = np.zeros((_SECTORS, 6)), np.zeros((_SECTORS, 6, 6))
    for k in range(_SECTORS):
        out = sector == k
        rows = J[:, out].reshape(-1, 6)
        pulls[k], Hs[k] = rows.T @ size[:, out].ravel(), rows.T @ rows
    moved = np.linalg.solve(H - Hs, pulls[:, :, None])[:, :, 0]
    known = (_SECTORS - 1) / _SECTORS * moved.T @ moved + np.diag(_FLOOR**2)
    return Pair(T, np.linalg.inv(known))


def _fits_better(a: Cloud, b: list[Cloud], pairs: list[Optional[Pair]]) -> int:
    """Which of the clouds b, each laid on a by its pair, meets it better. One
    yardstick for all, and a point that meets nothing costs the most one can."""
    costs = []
    for cloud, pair in zip(b, pairs):
        cost = np.full(min(len(cloud.laid), _LAID_FIRST), np.inf)
        if pair is not None:
            laid = cloud.laid[:_LAID_FIRST]
            R = pair.i_T_j[:3, :3]
            q = cloud.xyz[laid] @ R.T + pair.i_T_j[:3, 3]
            dist, near = a.tree.query(q, distance_upper_bound=_REACH_M)
            met = np.isfinite(dist)
            near = near[met]
            normals = cloud.normal(laid[met]) @ R.T
            cost[met] = _cost(q[met] - a.xyz[near], a.normal(near), normals)[0]
        costs.append(cost)
    met = [np.median(c[np.isfinite(c)]) for c in costs if np.isfinite(c).any()]
    if not met:
        return 0
    scale = 9.0 * 1.4826**2 * min(met) + 1e-12
    return int(np.argmin([(1.0 - 1.0 / (1.0 + c / scale)).mean() for c in costs]))


def choose_pairs(t_ns: np.ndarray) -> set[tuple[int, int]]:
    """(i, j) of the sweeps to lay on each other, from their sorted stamps."""
    t = (t_ns - t_ns[0]) * 1e-9

    def apart(gap: float, every: float) -> set:
        found, due = set(), -np.inf
        for i in range(len(t)):
            if t[i] < due:
                continue
            j = int(np.argmin(np.abs(t - t[i] - gap)))
            if j > i and abs(t[j] - t[i] - gap) < min(0.25 * gap, 0.06):
                found.add((i, j))
                due = t[i] + every - 1e-3
        return found

    steps = {(i, i + 1) for i in range(len(t) - 1) if t_ns[i + 1] - t_ns[i] < _APART_NS}
    return steps.union(*(apart(*p) for p in _PAIRS))


@dataclass(frozen=True)
class _Task:
    cfg: ComponentConfig
    bag_id: str
    lidar_id: str
    sweeps: list[Sweep]  # those to straighten
    pairs: list[tuple[int, int]]  # of them, to measure


def _measure(task: _Task) -> tuple[dict[tuple[int, int], Pair], np.ndarray, int]:
    """(the pairs that fit, which sweeps were straightened with even motion, how
    often the path was found anew before)."""
    sweeps, n = task.sweeps, len(task.sweeps)
    ego_T_lidar = load_ego_T_lidar_dict(task.bag_id, {task.lidar_id})[task.lidar_id]
    clock = task.cfg.clock()
    poses = {
        c: PoseLookup.recorded(task.bag_id, c) for c in {s.chunk_id for s in sweeps}
    }
    stamps = {c: [s.timestamp_ns for s in p.samples] for c, p in poses.items()}
    t_ns = np.array([s.t_ns for s in sweeps], np.int64)
    recorded = np.array([s.world_T_ego for s in sweeps])
    scans: list[Optional[Scan]] = []
    path, even, rounds = recorded, np.zeros(n, bool), 0

    def cloud(i: int, even: np.ndarray, last_time: bool = False) -> Cloud:
        """Sweep i straightened as Step A will, by the path as it is now."""
        s, recorded_at = sweeps[i], stamps[sweeps[i].chunk_id]
        near = slice(max(i - 1, 0), i + 2)
        first = max(np.searchsorted(recorded_at, s.t_ns - _MARGIN_NS) - 1, 0)
        last = np.searchsorted(recorded_at, s.t_ns + _MARGIN_NS) + 1
        motion = _written(
            poses[s.chunk_id].samples[first:last],
            t_ns[near],
            recorded[near],
            path[near],
            even[near],
        ).samples()
        to_ego = _inverse(path[i])
        if i == len(scans):
            returns = read_returns(
                s.path,
                s.has_point_time,
                task.lidar_id,
                clock,
                task.cfg.allow_uncompensated_motion,
            )
            late = clock.placed_ns(returns.offset_ns)
            xyz = place(returns.xyz, s.stamp_ns + late, motion, ego_T_lidar)
            kept = one_per_cell(xyz @ to_ego[:3, :3].T + to_ego[:3, 3])
            scans.append(
                Scan(returns.xyz[kept].astype(np.float32), late[kept].astype(np.int32))
            )
        scan = scans[i]
        if last_time:
            scans[i] = None  # a clip's are some hundred megabytes
        at = s.stamp_ns + scan.late_ns.astype(np.int64)
        xyz = place(scan.xyz, at, motion, ego_T_lidar)
        return Cloud(xyz @ to_ego[:3, :3].T + to_ego[:3, 3])

    def way(i: int, j: int) -> np.ndarray:
        return _inverse(path[i]) @ path[j]

    linked = {
        k
        for k in range(n - 1)
        if sweeps[k].stretch == sweeps[k + 1].stretch
        and t_ns[k + 1] - t_ns[k] < _APART_NS
    }
    steps = [(k, k + 1) for k in sorted(linked)]
    gapless, recorded_motion = _gapless(t_ns), np.zeros(n, bool)
    known = [_knows_within(stamps[s.chunk_id], s.t_ns, t_ns) for s in sweeps]
    while steps and rounds < _ROUNDS_FIRST:
        found, chosen, before = {}, even.copy(), None
        for j in range(n):
            # Even motion needs a path the sweeps have a say in, and no sweep missing.
            ways = [gapless] if rounds else [recorded_motion]
            if rounds and known[j]:
                ways = [recorded_motion, gapless]
            clouds = [cloud(j, e) for e in ways]
            pairs, best = [None] * len(ways), 0
            if j - 1 in linked:
                pairs = [lay(before, c, way(j - 1, j), _LAID_FIRST) for c in clouds]
                best = _fits_better(before, clouds, pairs)
            before = clouds[best]
            chosen[j] = ways[best][j]
            if pairs[best] is not None:
                found[j - 1, j] = pairs[best]
        new = solve(recorded, t_ns, found, steps)[0]
        change = _inverse(_inverse(path[:-1]) @ path[1:]) @ _inverse(new[:-1]) @ new[1:]
        moved = np.linalg.norm(change[:, :3, 3], axis=1).max()
        path, even, rounds = new, chosen, rounds + 1
        log.info(
            "round %d: a step moved by %.3f m, %d of %d sweeps even",
            rounds,
            moved,
            even.sum(),
            n,
        )
        if moved < _STAYS_M:
            break

    by_last: dict[int, list[int]] = {}
    for i, j in task.pairs:
        by_last.setdefault(j, []).append(i)
    longest = max((j - i for i, j in task.pairs), default=0)
    found, clouds = {}, {}
    for j in range(n):
        clouds[j] = cloud(j, even, last_time=True)
        for i in by_last.get(j, ()):
            pair = lay(clouds[i], clouds[j], way(i, j))
            if pair is not None:
                found[i, j] = pair
        clouds.pop(j - longest, None)
    return found, even, rounds


# --- Graph -----------------------------------------------------------------------


def _cross(v: np.ndarray) -> np.ndarray:
    """(N, 3, 3) from (N, 3): _cross(v) @ x is v x x."""
    out = np.zeros((len(v), 3, 3))
    out[:, [2, 0, 1], [1, 2, 0]] = v
    out[:, [1, 2, 0], [2, 0, 1]] = -v
    return out


def _carried(T: np.ndarray) -> np.ndarray:
    """(N, 6, 6): what a small (turn, shift) in T's own frame is in T's parent's."""
    R = T[:, :3, :3]
    out = np.zeros((len(T), 6, 6))
    out[:, :3, :3] = out[:, 3:, 3:] = R
    out[:, 3:, :3] = _cross(T[:, :3, 3]) @ R
    return out


def _changes(off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 6, 6) each: how `off` (_as_vector of an error E) changes with a small x in
    _small(x) E, and in E _small(x). Taken as the identity, they leave a force on the
    path as a whole that no pair exerts, and the tie is loose enough to give way."""
    half = _cross(off[:, :3]) / 2
    before, after = np.zeros((2, len(off), 6, 6))
    before[:, :3, :3], after[:, :3, :3] = np.eye(3) - half, np.eye(3) + half
    before[:, 3:, :3] = -_cross(off[:, 3:])
    before[:, 3:, 3:] = np.eye(3)
    after[:, 3:, 3:] = Rotation.from_rotvec(off[:, :3]).as_matrix()
    return before, after


def solve(
    recorded: np.ndarray,
    t_ns: np.ndarray,
    pairs: dict[tuple[int, int], Pair],
    steps: list[tuple[int, int]],
) -> tuple[np.ndarray, set[tuple[int, int]]]:
    """(N, 4, 4) poses from the recorded ones at t_ns and the pairs between them, and
    the pairs the others contradict by more than `_CAUCHY` of their standard errors,
    which count less than half.
    steps: the (i, i + 1) whose recorded way can be trusted. It is taken as loosely
    as the poses, so that the path leaves a place no pair holds without a step."""
    n, path = len(recorded), recorded.copy()
    once = np.diag(1.0 / _RECORDED**2)
    after = np.minimum(np.diff(t_ns) * 1e-9 / _LASTS_S, 1.0)
    tie = (np.r_[after[:1], after] + np.r_[after, after[-1:]])[:, None, None] / 2 * once
    at = np.arange(n)
    known = [
        *((k, p.i_T_j, p.information) for k, p in sorted(pairs.items())),
        *(
            (k, _inverse(recorded[k[0]]) @ recorded[k[1]], once / after[k[0]])
            for k in steps
        ),
    ]
    i, j = np.array([k for k, _, _ in known]).T
    measured = np.array([T for _, T, _ in known])
    info = np.array([w for _, _, w in known])
    carried = _carried(measured)
    for round_ in range(_ROUNDS):
        off = _as_vector(_inverse(path[i]) @ path[j] @ _inverse(measured))
        far2 = np.einsum("ni,nij,nj->n", off, info, off)
        W = info / (1.0 + far2 / _CAUCHY**2)[:, None, None]
        by_i, by_j = _changes(off)
        by_i, by_j = -by_i, by_j @ carried
        Wi, Wj = W @ by_i, W @ by_j
        from_recorded = _as_vector(_inverse(recorded) @ path)
        rows = np.concatenate([i, i, j, j, at])
        cols = np.concatenate([i, j, i, j, at])
        blocks = np.concatenate(
            [
                np.swapaxes(by_i, 1, 2) @ Wi,
                np.swapaxes(by_i, 1, 2) @ Wj,
                np.swapaxes(by_j, 1, 2) @ Wi,
                np.swapaxes(by_j, 1, 2) @ Wj,
                tie,
            ]
        )
        r, c = np.indices((6, 6))
        N = sp.coo_matrix(
            (
                blocks.ravel(),
                (
                    (6 * rows[:, None, None] + r).ravel(),
                    (6 * cols[:, None, None] + c).ravel(),
                ),
            ),
            (6 * n, 6 * n),
        ).tocsc()
        g = np.einsum("nij,nj->ni", tie, from_recorded)
        np.add.at(g, i, np.einsum("nji,nj->ni", Wi, off))
        np.add.at(g, j, np.einsum("nji,nj->ni", Wj, off))
        step = spsolve(N, -g.ravel()).reshape(n, 6)
        path = path @ _small(step)
        if np.abs(step).max() < _SETTLED:
            log.info("graph: %d poses, %d pairs, %d rounds", n, len(pairs), round_ + 1)
            against = far2[: len(pairs)] > _CAUCHY**2
            return path, {k for k, out in zip(sorted(pairs), against) if out}
    raise RuntimeError(
        f"the path still moves by {np.abs(step).max():.4f} after {_ROUNDS} rounds"
    )


# --- The recording ---------------------------------------------------------------


def _middle_ns(cfg: ComponentConfig, lidar_id: str, row: dict) -> int:
    """When the middle of a sweep's returns is placed, less its stamp: one number for
    the recording, as a scanner turns evenly."""
    returns = read_returns(
        row["lidar_path"],
        bool(row["has_point_time"]),
        lidar_id,
        cfg.clock(),
        cfg.allow_uncompensated_motion,
    )
    at = cfg.clock().placed_ns(returns.offset_ns)
    return int((at.min() + at.max()) / 2) if len(at) else 0


def _load_sweeps(cfg: ComponentConfig, bag_id: str) -> tuple[str, list[Sweep]]:
    """(the LiDAR, its sweeps with a trusted pose, each once, in time order)."""
    lidar_id, found, middle_ns = cfg.frame_sync.canonical_lidar, {}, None
    for chunk in read_rows(chunks_index_path(bag_id)):
        chunk_id = chunk["chunk_id"]
        rows = [r for r in read_rows(lidar_sweeps_path(bag_id, chunk_id)) if r["valid"]]
        ids = {r["lidar_id"] for r in rows}
        if lidar_id is None and len(ids) == 1:
            lidar_id = ids.pop()
        if lidar_id is None and ids:
            raise ValueError(
                f"{bag_id} has {sorted(ids)}: set frame_sync.canonical_lidar to the "
                "one the path is taken from"
            )
        poses = PoseLookup.recorded(bag_id, chunk_id)
        for r in rows:
            if r["lidar_id"] != lidar_id:
                continue
            if middle_ns is None:
                middle_ns = _middle_ns(cfg, lidar_id, r)
            stamp = int(r["header_timestamp_ns"])
            pose = poses.at(stamp + middle_ns)
            if pose.valid and stamp not in found:
                found[stamp] = (chunk_id, r, pose.world_T_ego)
    broken = sorted(
        {
            int(r["timestamp_ns"])
            for c in read_rows(chunks_index_path(bag_id))
            for r in read_rows(poses_path(bag_id, c["chunk_id"]))
            if r.get("interval_drop_reason")
        }
    )
    return lidar_id, [
        Sweep(
            chunk_id,
            r["lidar_path"],
            t,
            t + middle_ns,
            bool(r["has_point_time"]),
            T,
            int(np.searchsorted(broken, t + middle_ns)),
        )
        for t, (chunk_id, r, T) in sorted(found.items())
    ]


def _gapless(t_ns: np.ndarray) -> np.ndarray:
    """(N,) whether none is missing beside each sweep, so that it can be straightened
    with even motion from the one before to the one after."""
    near = np.diff(t_ns) < 1.5 * np.median(np.diff(t_ns))
    return np.r_[False, near] & np.r_[near, False]


def _knows_within(recorded_ns: list[int], middle_ns: int, t_ns: np.ndarray) -> bool:
    """Whether the recorded path has at least two poses within the sweep, wherever it
    begins. With one a sweep it says nothing about the motion inside."""
    at, half = np.asarray(recorded_ns), np.median(np.diff(t_ns)) / 2
    first = np.searchsorted(at, middle_ns - half, side="right") - 1
    last = np.searchsorted(at, middle_ns + half)
    if first < 0 or last >= len(at):
        return False
    return bool(np.diff(at[first : last + 1]).max() <= half)


@dataclass(frozen=True)
class _Path:
    """The path as a later stage reads it."""

    t_ns: np.ndarray  # (M,)
    poses: np.ndarray  # (M, 4, 4)
    source: np.ndarray  # (M,) the recorded sample at or before each

    def samples(self) -> list[PoseSample]:
        return _samples(self.t_ns, self.poses)


def _samples(t_ns: np.ndarray, poses: np.ndarray) -> list[PoseSample]:
    quat = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    return [PoseSample(int(t), T[:3, 3], q) for t, T, q in zip(t_ns, poses, quat)]


def _written(
    samples: list[PoseSample],
    t_ns: np.ndarray,
    recorded: np.ndarray,
    path: np.ndarray,
    even: np.ndarray,
) -> _Path:
    """The path over a chunk's recorded samples: the sweeps' poses (at t_ns, recorded
    there as `recorded`), and between them the recorded samples, each moved by what
    changed at the sweeps around it. Within a sweep that is `even` there are none: the
    car moves evenly from pose to pose."""
    at = np.array([s.timestamp_ns for s in samples], np.int64)
    k = np.clip(np.searchsorted(t_ns, at, side="right"), 1, len(t_ns) - 1)
    nearest = k - (at - t_ns[k - 1] < t_ns[k] - at)
    own = even[nearest] & (at >= t_ns[0]) & (at <= t_ns[-1])
    # The ends stay, so that the path covers what the recorded one did.
    stays = ~own | (np.arange(len(at)) == 0) | (np.arange(len(at)) == len(at) - 1)
    stays &= ~np.isin(at, t_ns)
    at_stays = at[stays]
    old = batch_interpolate_poses(samples, at_stays)
    change = _inverse(recorded) @ path
    moved = old @ batch_interpolate_poses(_samples(t_ns, change), at_stays)
    even = batch_interpolate_poses(_samples(t_ns, path), at_stays)
    moved[own[stays]] = even[own[stays]]
    inside = (t_ns >= at[0]) & (t_ns <= at[-1])
    t = np.r_[at_stays, t_ns[inside]]
    order = np.argsort(t)
    return _Path(
        t[order],
        np.concatenate([moved, path[inside]])[order],
        np.searchsorted(at, t[order], side="right") - 1,
    )


def _rows(rows: list[dict], path: _Path) -> list[dict]:
    """poses.parquet's rows for the path written in their place."""
    out = []
    for s, T, k in zip(path.samples(), path.poses, path.source):
        r = rows[k]
        out.append(
            {
                **r,
                "timestamp_ns": s.timestamp_ns,
                **dict(zip(("x", "y", "z"), T[:3, 3].tolist())),
                **dict(zip(("qx", "qy", "qz", "qw"), s.quat_xyzw.tolist())),
                "world_T_ego_flat": T.ravel().tolist(),
                "source": f"{r['source']} + laser",
            }
        )
    return out


def _counts(
    n: int, pairs: set[tuple[int, int]], fell: dict[str, set[tuple[int, int]]]
) -> dict[str, np.ndarray]:
    """What each of the n sweeps had to go by: how many of its pairs hold it, and
    how many fell away for each reason."""
    out = {}
    for name, these in (
        ("pairs_holding", pairs.difference(*fell.values())),
        *fell.items(),
    ):
        out[name] = np.zeros(n, int)
        for k in these:
            out[name][list(k)] += 1
    return out


def _counted(
    rows: list[dict],
    t_ns: np.ndarray,
    counts: dict[str, np.ndarray],
    steps: list[tuple[int, int]],
) -> list[dict]:
    """The rows with the counts of the sweep nearest to each. One before, after or in
    a gap between the sweeps has none."""
    linked = np.zeros(len(t_ns) + 1, bool)  # [k]: between sweeps k - 1 and k
    linked[[j for _, j in steps]] = True
    out = []
    for r in rows:
        t = r["timestamp_ns"]
        k = int(np.searchsorted(t_ns, t))
        here = linked[k] or (k < len(t_ns) and t_ns[k] == t)
        if linked[k] and t - t_ns[k - 1] < t_ns[k] - t:
            k -= 1
        own = {name: int(v[k]) if here else 0 for name, v in counts.items()}
        out.append({**r, **own, "only_recorded": own["pairs_holding"] == 0})
    return out


# --- What it was made from ---------------------------------------------------------


_COMPONENT = "laser_path"
#: Which LiDAR, and where and when its returns were.
_SETTINGS = (
    "frame_sync.canonical_lidar",
    "sensor_model",
    "filter_nonfinite_points",
    "remove_close_m",
    "synthesize_per_point_times",
    "allow_uncompensated_motion",
    "point_time_unit",
    "header_stamp_at",
    "points_at_stamp",
)


def _chunks(bag_id: str) -> list[str]:
    return [r["chunk_id"] for r in read_rows(chunks_index_path(bag_id))]


def _recipe(cfg: ComponentConfig, bag_id: str) -> made_from.Recipe:
    """One graph, so every chunk's path is made from all of them."""
    inputs = {"calibration": made_from.calibration_id(bag_id, ["lidars"])}
    for c in _chunks(bag_id):
        inputs[f"poses/{c}"] = made_from.file_id(poses_path(bag_id, c))
        inputs[f"lidar_sweeps/{c}"] = made_from.file_id(lidar_sweeps_path(bag_id, c))
    return made_from.Recipe.of(
        cfg, inputs, only=_SETTINGS, remake=f"{_command(bag_id)} --force"
    )


def _command(bag_id: str) -> str:
    return (
        f"./watod run lidar_preprocessing laser-path --bag {bag_id} --config <config>"
    )


def _has(bag_id: str, chunk_id: str, component: str) -> bool:
    name = common_manifest.component_manifest_name(component)
    return os.path.exists(os.path.join(local_path(chunk_root(bag_id, chunk_id)), name))


def _existing(bag_id: str) -> list[str]:
    """Chunks with a laser path, whatever it was made from."""
    return [
        c
        for c in _chunks(bag_id)
        if os.path.exists(local_path(laser_poses_path(bag_id, c)))
    ]


def _finished(bag_id: str) -> bool:
    chunks = _chunks(bag_id)
    return _existing(bag_id) == chunks and all(
        _has(bag_id, c, _COMPONENT) for c in chunks
    )


def _check_made_from(cfg: ComponentConfig, bag_id: str) -> None:
    recipe = _recipe(cfg, bag_id)
    for c in _chunks(bag_id):
        made_from.check(_COMPONENT, bag_id, c, {made_from.OUTPUTS: recipe})


def check_path(cfg: ComponentConfig, bag_id: str) -> None:
    """Raise unless the path the stages are about to read is the one ``cfg`` asks
    for: none of them falls back to the recorded one because a step was missed."""
    if not cfg.laser_path:
        if found := _existing(bag_id):
            raise made_from.OutdatedOutputsError(
                f"bag {bag_id} has the laser's path for chunk(s) {found}, which every "
                "stage would read, but this config keeps the recorded one "
                "(laser_path: false). Use the config it was made with, or ingest the "
                "bag into a new --bag-id."
            )
        return
    if not _finished(bag_id):
        raise FileNotFoundError(
            f"bag {bag_id} has no path from its laser yet, which this config asks "
            f"for (laser_path: true): {_command(bag_id)}. A recording finished "
            "before on the recorded path stays usable as it is: run its later "
            "stages with --from."
        )
    _check_made_from(cfg, bag_id)


def _refuse_if_built_on(cfg: ComponentConfig, bag_id: str, force: bool) -> None:
    """A new path is a new world: labels stay in the old one, and so do the outputs
    of every stage until they are remade."""
    try:
        if _finished(bag_id):
            _check_made_from(cfg, bag_id)
            return  # the same path again
    except made_from.OutdatedOutputsError:
        pass
    drawn = os.path.join(local_path(labelling_dir(bag_id)), "annotator")
    if gt_boxes.exists(bag_id) or os.path.exists(drawn):
        raise ValueError(
            f"bag {bag_id} has labels, drawn on the path it has now: another would "
            "misplace them. Ingest the recording into a new --bag-id, run laser-path "
            "there, then carry the labels over into it with "
            "src/ingest/scripts/convert_labels.py."
        )
    built = [c for c in _chunks(bag_id) if _has(bag_id, c, "lidar_preprocessing")]
    if built and not force:
        raise ValueError(
            f"bag {bag_id} was processed on the path it has now (chunks {built}). "
            "Remake it all with the pipeline's --force lidar_preprocessing, or "
            "ingest the recording into a new --bag-id."
        )


# --- The command -----------------------------------------------------------------


def run_laser_path(
    cfg: ComponentConfig,
    bag_id: str,
    workers: int = 1,
    force: bool = False,
    config_path: str | None = None,
) -> Optional[dict]:
    """Write every chunk's poses_laser.parquet and the bag's laser_path.json, whose
    content is returned; None where ``cfg`` keeps the recorded path."""
    if not cfg.laser_path:
        check_path(cfg, bag_id)
        log.info("laser-path: %s keeps its recorded path (laser_path: false)", bag_id)
        return None
    if _finished(bag_id) and not force:
        check_path(cfg, bag_id)
        log.info("laser-path: %s already has its laser's path", bag_id)
        with open(local_path(laser_path_report_path(bag_id)), encoding="utf-8") as fh:
            return json.load(fh)
    _refuse_if_built_on(cfg, bag_id, force)
    recipe = _recipe(cfg, bag_id)
    lidar_id, sweeps = _load_sweeps(cfg, bag_id)
    if len(sweeps) < 2:
        raise ValueError(f"{bag_id} has {len(sweeps)} sweeps with a trusted pose")
    t_ns = np.array([s.t_ns for s in sweeps], np.int64)
    recorded = np.array([s.world_T_ego for s in sweeps])
    chosen = {
        (i, j) for i, j in choose_pairs(t_ns) if sweeps[i].stretch == sweeps[j].stretch
    }
    # One task per chunk, so the result doesn't depend on the workers. Each also
    # straightens the sweeps before it that its own are laid on.
    starts = [
        i for i, s in enumerate(sweeps) if not i or s.chunk_id != sweeps[i - 1].chunk_id
    ]
    tasks, spans = [], []
    for a, z in zip(starts, [*starts[1:], len(sweeps)]):
        lo = int(np.searchsorted(t_ns, t_ns[a] - _LONGEST_NS - _MARGIN_NS))
        hi = int(np.searchsorted(t_ns, t_ns[z - 1] + _MARGIN_NS, side="right"))
        pairs = [(i - lo, j - lo) for i, j in sorted(chosen) if a <= j < z]
        tasks.append(_Task(cfg, bag_id, lidar_id, sweeps[lo:hi], pairs))
        spans.append(lo)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_measure, tasks))
    else:
        results = [_measure(t) for t in tasks]
    found = {
        (i + lo, j + lo): p
        for lo, (pairs, _, _) in zip(spans, results)
        for (i, j), p in pairs.items()
    }
    steps = [(i, j) for i, j in sorted(chosen) if j == i + 1]
    path, turned_down = solve(recorded, t_ns, found, steps)
    fell = {
        "pairs_without_fit": chosen - found.keys(),
        "pairs_turned_down": turned_down,
    }
    counts = _counts(len(sweeps), chosen, fell)

    even = np.zeros(len(sweeps), bool)
    for a, z, lo, (_, own, _) in zip(
        starts, [*starts[1:], len(sweeps)], spans, results
    ):
        even[a:z] = own[a - lo : z - lo]
    only_recorded: dict[int, bool] = {}
    chunks = _chunks(bag_id)
    for c in chunks:
        made_from.begin(_COMPONENT, bag_id, c)
    for c in chunks:
        rows = read_rows(poses_path(bag_id, c))
        if rows:
            rows = [r for r in rows if r.get("valid", True)]
            recorded_path = PoseLookup.recorded(bag_id, c).samples
            new = _written(recorded_path, t_ns, recorded, path, even)
            rows = _counted(_rows(rows, new), t_ns, counts, steps)
        write_table(rows, LASER_POSES_SCHEMA, laser_poses_path(bag_id, c))
        only_recorded |= {r["timestamp_ns"]: r["only_recorded"] for r in rows}
    at = np.array(sorted(only_recorded))
    alone = np.array([only_recorded[t] for t in at])
    moved = np.linalg.norm(path[:, :3, 3] - recorded[:, :3, 3], axis=1)
    report = {
        "bag_id": bag_id,
        "lidar_id": lidar_id,
        "sweeps": len(sweeps),
        "rounds": [rounds for _, _, rounds in results],
        "sweeps_with_even_motion": int(even.sum()),
        "pairs": len(chosen),
        **{name: len(these) for name, these in fell.items()},
        "poses": len(at),
        "poses_only_recorded": int(alone.sum()),
        "of_those_outside_the_sweeps": int(
            (alone & ((at < t_ns[0]) | (at > t_ns[-1]))).sum()
        ),
        # What was changed, not how far off anything is.
        "moved_m": {
            "p50": round(float(np.median(moved)), 3),
            "max": round(float(moved.max()), 3),
        },
    }
    with open(local_path(laser_path_report_path(bag_id)), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    for c in chunks:
        common_manifest.write(
            component=_COMPONENT,
            bag_id=bag_id,
            chunk_id=c,
            inputs={
                "poses": poses_path(bag_id, c),
                "lidar_sweeps": lidar_sweeps_path(bag_id, c),
            },
            outputs={
                "poses_laser": laser_poses_path(bag_id, c),
                "laser_path": laser_path_report_path(bag_id),
            },
            config_path=config_path,
            extra=made_from.record(_COMPONENT, bag_id, c, {made_from.OUTPUTS: recipe}),
            filename=common_manifest.component_manifest_name(_COMPONENT),
        )
    return report


def summary(report: dict) -> str:
    """The run's last line."""
    return (
        f"laser-path: {report['poses_only_recorded']} of {report['poses']} poses hang "
        "only on the recorded path "
        f"({report['of_those_outside_the_sweeps']} of them before the first or after "
        f"the last sweep); of {report['pairs']} pairs {report['pairs_without_fit']} "
        f"had no fit and {report['pairs_turned_down']} were turned down"
    )
