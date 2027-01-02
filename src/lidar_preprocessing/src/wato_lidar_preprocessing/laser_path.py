"""The car's own path, as the laser agrees on it.

A recorded path is right over long stretches, but within a few seconds it can be
off by more than the laser measures. Sweeps laid on each other are the other way
round: exact over seconds, drifting over minutes. Here the sweeps say how the car
moved from one to the next, and every pose is tied loosely to the recorded one:

1. Pairs. Each sweep is laid on the one before it and on those 0.1, 0.4 and 2 s
   before it by GICP (Segal et al.): every point counts as the small surface its
   neighbours make, so a hedge holds the car as a wall does. Cauchy's weights take
   the force out of points on what moves, as nothing knows yet which do.
2. Graph. All pairs of the recording and the ties are solved together. A pair
   counts by how well its own sweep says it is known. Cauchy's weights take the
   force out of a pair the others contradict.

Neighbouring chunks share sweeps and the graph spans the recording, so its chunks
stay in one world. The path goes beside the recorded one, which stays as it is
(``poses_laser.parquet``: the same samples, each moved by what the graph changed at
the sweeps around it), and every later stage reads it in its place
(``wato_common.pose_lookup.car_path``).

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
from scipy.spatial.transform import Rotation, Slerp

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
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import LASER_POSES_SCHEMA
from wato_lidar_preprocessing._inputs import load_ego_T_lidar_dict
from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.deskew._core import _deskew_sweep

log = logging.getLogger(__name__)

# (how far apart a pair's sweeps are, how often one is taken), s. Beside them every
# sweep is laid on the one before it.
_PAIRS = ((0.1, 0.0), (0.4, 0.2), (2.0, 0.4))
_LONGEST_NS = int((_PAIRS[-1][0] + 0.2) * 1e9)

# A sweep's points: one per cell, from where the car's own body ends.
_CELL_M = 0.25
_RANGE_M = (3.0, 70.0)
_NEIGHBOURS = 12  # the small surface around a point
_THICK = 1e-3  # of that surface, against its width (Segal et al.)
_LAID = 4000  # points of the one sweep that are laid on the other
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
    t_ns: int
    has_point_time: bool
    world_T_ego: np.ndarray  # recorded, at t_ns
    stretch: int  # sweeps with an untrusted stretch of poses between them differ


@dataclass(frozen=True)
class Cloud:
    """A sweep's points in the car's frame at its stamp."""

    xyz: np.ndarray  # (N, 3)
    shape: np.ndarray  # (N, 3, 3), the covariance of the surface around each
    tree: cKDTree
    laid: np.ndarray  # indices of those laid on another sweep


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


def make_cloud(xyz: np.ndarray) -> Cloud:
    """xyz: (N, 3) in the car's frame."""
    away = np.hypot(xyz[:, 0], xyz[:, 1])
    xyz = xyz[(away > _RANGE_M[0]) & (away < _RANGE_M[1])]
    at = np.floor(xyz / _CELL_M).astype(np.int64) + (1 << 15)
    key = (at[:, 0] << 32) | (at[:, 1] << 16) | at[:, 2]
    xyz = xyz[np.sort(np.unique(key, return_index=True)[1])]
    tree = cKDTree(xyz)
    if len(xyz) < _NEIGHBOURS:
        return Cloud(xyz, np.zeros((len(xyz), 3, 3)), tree, np.zeros(0, int))
    around = xyz[tree.query(xyz, _NEIGHBOURS)[1]]
    around = around - around.mean(axis=1, keepdims=True)
    axes = np.linalg.eigh(np.einsum("nij,nik->njk", around, around))[1]
    normal = axes[:, :, 0]
    shape = np.eye(3) - (1.0 - _THICK) * normal[:, :, None] * normal[:, None, :]
    laid = np.random.default_rng(0).permutation(len(xyz))[:_LAID]
    return Cloud(xyz, shape.astype(np.float32), tree, laid)


def lay(a: Cloud, b: Cloud, guess: np.ndarray) -> Optional[Pair]:
    """b on a, from a first guess of a_T_b. None where too little of b meets a."""
    T, points, shape = guess.copy(), b.xyz[b.laid], b.shape[b.laid]
    for round_ in range(50):
        # Wide at first: the guess may be off by more than what meets in the end.
        reach = max(_REACH_M, 0.75**round_)
        q = points @ T[:3, :3].T + T[:3, 3]
        dist, near = a.tree.query(q, distance_upper_bound=reach)
        met = np.isfinite(dist)
        if met.sum() < 100:
            return None
        q, near, R = q[met], near[met], T[:3, :3]
        off = q - a.xyz[near]
        M = np.linalg.inv(a.shape[near] + R @ shape[met] @ R.T)
        far2 = np.einsum("ni,nij,nj->n", off, M, off)
        # Their own scatter is the yardstick, as `shape` has no unit.
        scatter2 = 1.4826**2 * np.median(far2) + 1e-12
        M *= (1.0 / (1.0 + far2 / (9.0 * scatter2)) ** 2)[:, None, None]
        J = np.zeros((len(q), 3, 6))
        J[:, :, 3:] = np.eye(3)
        J[:, [0, 1, 2], [1, 2, 0]] = q[:, [2, 0, 1]]
        J[:, [0, 1, 2], [2, 0, 1]] = -q[:, [1, 2, 0]]
        JM = np.einsum("nji,njk->nik", J, M)
        H = np.einsum("nij,njk->ik", JM, J)
        pull = np.einsum("nij,nj->ni", JM, off)
        step = -np.linalg.solve(H, pull.sum(axis=0))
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
    pulls, Hs = np.zeros((_SECTORS, 6)), np.zeros((_SECTORS, 6, 6))
    np.add.at(pulls, sector, pull)
    np.add.at(Hs, sector, np.einsum("nij,njk->nik", JM, J))
    if np.bincount(sector).max() > len(q) - 3:
        return None  # all it has lies one way
    moved = np.linalg.solve(H - Hs, pulls[:, :, None])[:, :, 0]
    known = (_SECTORS - 1) / _SECTORS * moved.T @ moved + np.diag(_FLOOR**2)
    return Pair(T, np.linalg.inv(known))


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

    steps = {(i, i + 1) for i in range(len(t) - 1) if t[i + 1] - t[i] < 1.0}
    return steps.union(*(apart(*p) for p in _PAIRS))


@dataclass(frozen=True)
class _Task:
    cfg: ComponentConfig
    bag_id: str
    lidar_id: str
    sweeps: list[Sweep]
    first: int  # measures the pairs (i, j) with first <= j < last
    last: int
    pairs: list[tuple[int, int]]


def _measure(task: _Task) -> dict[tuple[int, int], Pair]:
    sweeps = task.sweeps
    ego_T_lidar = load_ego_T_lidar_dict(task.bag_id, {task.lidar_id})[task.lidar_id]
    poses: dict[str, PoseLookup] = {}
    clouds: dict[int, Cloud] = {}

    def cloud(i: int) -> Cloud:
        if i not in clouds:
            s = sweeps[i]
            if s.chunk_id not in poses:
                poses[s.chunk_id] = PoseLookup.recorded(task.bag_id, s.chunk_id)
            # Step A's own placing, back in the car's frame at the stamp: the
            # recorded path enters only over the sweep's own tenth of a second.
            placed = _deskew_sweep(
                raw_path=s.path,
                header_timestamp_ns=s.t_ns,
                has_point_time=s.has_point_time,
                lidar_id=task.lidar_id,
                clock=task.cfg.clock(),
                pose_samples=poses[s.chunk_id].samples,
                ego_T_lidar=ego_T_lidar,
                pw=None,
                allow_uncompensated_motion=task.cfg.allow_uncompensated_motion,
            )[0]
            T = _inverse(s.world_T_ego)
            xyz = np.column_stack([placed["x"], placed["y"], placed["z"]])
            clouds[i] = make_cloud(xyz @ T[:3, :3].T + T[:3, 3])
        return clouds[i]

    def guess(i: int, j: int) -> np.ndarray:
        """Over the steps between them, as far as they are measured."""
        T = np.eye(4)
        for k in range(i, j):
            step = found.get((k, k + 1))
            T = T @ (
                step.i_T_j
                if step
                else _inverse(sweeps[k].world_T_ego) @ sweeps[k + 1].world_T_ego
            )
        return T

    found: dict[tuple[int, int], Pair] = {}
    by_last: dict[int, list[int]] = {}
    for i, j in task.pairs:
        by_last.setdefault(j, []).append(i)
    for j in range(task.first, task.last):
        for i in sorted(by_last.get(j, ()), reverse=True):  # the step first
            pair = lay(cloud(i), cloud(j), guess(i, j))
            if pair is not None:
                found[i, j] = pair
        for k in [k for k in clouds if sweeps[j].t_ns - sweeps[k].t_ns > _LONGEST_NS]:
            del clouds[k]
    return found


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


def _load_sweeps(cfg: ComponentConfig, bag_id: str) -> tuple[str, list[Sweep]]:
    """(the LiDAR, its sweeps with a trusted pose, each once, in time order)."""
    lidar_id, found = cfg.frame_sync.canonical_lidar, {}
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
            t = int(r["header_timestamp_ns"])
            pose = poses.at(t)
            if r["lidar_id"] == lidar_id and pose.valid and t not in found:
                found[t] = (chunk_id, r, pose.world_T_ego)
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
            bool(r["has_point_time"]),
            T,
            int(np.searchsorted(broken, t)),
        )
        for t, (chunk_id, r, T) in sorted(found.items())
    ]


def _moved(rows: list[dict], t_ns: np.ndarray, change: np.ndarray) -> list[dict]:
    """poses.parquet rows, each moved by `change` ((N, 4, 4), new world from the
    recorded pose's own frame) at the sweeps around it."""
    at = np.array([r["timestamp_ns"] for r in rows], np.int64)
    t = (t_ns - t_ns[0]) * 1e-9
    u = np.clip((at - t_ns[0]) * 1e-9, t[0], t[-1])
    D = np.zeros((len(at), 4, 4))
    D[:, 3, 3] = 1.0
    D[:, :3, :3] = Slerp(t, Rotation.from_matrix(change[:, :3, :3]))(u).as_matrix()
    D[:, :3, 3] = np.column_stack([np.interp(u, t, change[:, k, 3]) for k in range(3)])
    old = np.array([r["world_T_ego_flat"] for r in rows]).reshape(-1, 4, 4)
    out = []
    for r, T in zip(rows, old @ D):
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()
        out.append(
            {
                **r,
                **dict(zip(("x", "y", "z"), T[:3, 3].tolist())),
                **dict(zip(("qx", "qy", "qz", "qw"), quat.tolist())),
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
    # One task per chunk. Each also measures the steps of the seconds before it: a
    # long pair starts from them.
    starts = [
        i for i, s in enumerate(sweeps) if not i or s.chunk_id != sweeps[i - 1].chunk_id
    ]
    tasks = []
    for a, z in zip(starts, [*starts[1:], len(sweeps)]):
        before = int(np.searchsorted(t_ns, t_ns[a] - _LONGEST_NS))
        pairs = [(i, j) for i, j in chosen if a <= j < z]
        pairs += [(i, i + 1) for i in range(before, a - 1) if (i, i + 1) in chosen]
        tasks.append(_Task(cfg, bag_id, lidar_id, sweeps, before, z, pairs))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_measure, tasks))
    else:
        results = [_measure(t) for t in tasks]
    found = {k: p for r in results for k, p in r.items()}
    steps = [(i, j) for i, j in sorted(chosen) if j == i + 1]
    path, turned_down = solve(recorded, t_ns, found, steps)
    fell = {
        "pairs_without_fit": chosen - found.keys(),
        "pairs_turned_down": turned_down,
    }
    counts = _counts(len(sweeps), chosen, fell)

    change = _inverse(recorded) @ path
    only_recorded: dict[int, bool] = {}
    chunks = _chunks(bag_id)
    for c in chunks:
        made_from.begin(_COMPONENT, bag_id, c)
    for c in chunks:
        rows = read_rows(poses_path(bag_id, c))
        if rows:
            rows = _counted(_moved(rows, t_ns, change), t_ns, counts, steps)
        write_table(rows, LASER_POSES_SCHEMA, laser_poses_path(bag_id, c))
        only_recorded |= {r["timestamp_ns"]: r["only_recorded"] for r in rows}
    at = np.array(sorted(only_recorded))
    alone = np.array([only_recorded[t] for t in at])
    moved = np.linalg.norm(path[:, :3, 3] - recorded[:, :3, 3], axis=1)
    report = {
        "bag_id": bag_id,
        "lidar_id": lidar_id,
        "sweeps": len(sweeps),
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
