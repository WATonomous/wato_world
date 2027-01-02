"""The car's own path, as the laser agrees on it.

A recorded path is right over long stretches, but within a few seconds it can be
off by more than the laser measures. Sweeps laid on each other are the other way
round: exact over seconds, drifting over minutes. Here the sweeps say how the car
moved from one to the next, and every pose is tied loosely to the recorded one:

1. Pairs. Each sweep is laid on the one before it and on those 0.1, 0.4 and 2 s
   before it: point to plane, with Tukey's weights against what moves, as nothing
   knows yet which points do.
2. Graph. All pairs of the recording and the ties are solved together. A pair
   counts with its own information matrix: where the laser can't hold a direction
   (an open field, a long wall) it says nothing about it, and the recorded path
   decides, pose by pose and from each sweep to the next. Cauchy's weights take the
   force out of a pair the others contradict.

Neighbouring chunks share sweeps and the graph spans the recording, so its chunks
stay in one world. The path goes beside the recorded one (``poses_laser.parquet``,
POSES_SCHEMA, the same samples): the recorded samples, each moved by what the graph
changed at the sweeps around it. Nothing reads it yet.

Every second a pair 3 s apart is measured too and kept out of the graph. Both paths
are compared with those that hold every direction (``laser_path.json``).
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from wato_common.artifact_store import (
    chunks_index_path,
    laser_path_report_path,
    laser_poses_path,
    lidar_sweeps_path,
    local_path,
    poses_path,
)
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import POSES_SCHEMA
from wato_lidar_preprocessing._inputs import load_ego_T_lidar_dict
from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.deskew._core import _deskew_sweep

log = logging.getLogger(__name__)

# (how far apart a pair's sweeps are, how often one is taken), s. Beside them every
# sweep is laid on the one before it.
_PAIRS = ((0.1, 0.0), (0.4, 0.2), (2.0, 0.4))
_HELD_BACK = (3.0, 1.0)
_LONGEST_NS = int((_HELD_BACK[0] + 0.2) * 1e9)

# A sweep's points: one per cell, from where the car's own body ends. The wider cells
# only fill in where the smallest find no plane: far out the rings are further apart
# than those, and a row of points from one ring isn't a plane.
_CELLS_M = (0.25, 0.5, 1.0)
_RANGE_M = (3.0, 70.0)
_NEIGHBOURS = 12
_PER_DIRECTION = 1000  # points taken of each of the seven ways a plane can face

# What no pair is exact to, however many points it has: 1 cm, and 1 cm at 40 m. The
# points' own scatter averages out over thousands; the planes' errors don't.
_FLOOR = np.r_[[0.01 / 40.0] * 3, [0.01] * 3]
# A point holds a direction only if its plane faces it by more than this (cos 80
# degrees, X-ICP's noise filter; Tuna et al.). Normals are off by a few degrees, and
# between sparse rings in the same way in every sweep: on an open road thousands of
# them together claim the car stood still. And it needs more points, each counted by
# how much it faces it, than share one plane: those are one opinion.
_FACES = 0.1736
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
    """A sweep's points that lie on a plane with those around them, in the car's
    frame at its stamp."""

    xyz: np.ndarray  # (N, 3)
    normal: np.ndarray  # (N, 3)
    cell: np.ndarray  # (N,) m, the cell it is from
    tree: cKDTree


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


def _planes(xyz: np.ndarray, cell: float, known: Optional[cKDTree]) -> tuple:
    """(points, normals) of the planes through one point per cell, away from those
    already known."""
    at = np.floor(xyz / cell).astype(np.int64) + (1 << 15)
    key = (at[:, 0] << 32) | (at[:, 1] << 16) | at[:, 2]
    xyz = xyz[np.sort(np.unique(key, return_index=True)[1])]
    new = xyz
    if known is not None:
        new = xyz[known.query(xyz, distance_upper_bound=cell)[0] > cell]
    if len(xyz) < _NEIGHBOURS or not len(new):
        return new[:0], new[:0]
    dist, near = cKDTree(xyz).query(new, _NEIGHBOURS)
    around = xyz[near] - xyz[near].mean(axis=1, keepdims=True)
    spread, axes = np.linalg.eigh(
        np.einsum("nij,nik->njk", around, around) / _NEIGHBOURS
    )
    flat = (
        (spread[:, 0] < 0.02 * spread[:, 1])  # a plane, not a bush
        & (spread[:, 0] < 0.06**2)
        & (spread[:, 1] > (cell / 2) ** 2)  # nor a row
        & (dist[:, -1] < 6 * cell)
    )
    return new[flat], axes[flat, :, 0]


def make_cloud(xyz: np.ndarray) -> Cloud:
    """xyz: (N, 3) in the car's frame."""
    away = np.hypot(xyz[:, 0], xyz[:, 1])
    xyz = xyz[(away > _RANGE_M[0]) & (away < _RANGE_M[1])]
    points, normals, cells = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    for cell in _CELLS_M:
        known = cKDTree(points) if len(points) else None
        new, normal = _planes(xyz, cell, known)
        points, normals = np.r_[points, new], np.r_[normals, normal]
        cells = np.r_[cells, np.full(len(new), cell)]
    return Cloud(points, normals, cells, cKDTree(points))


def _evenly(cloud: Cloud) -> np.ndarray:
    """Indices of points, as many facing up as each 30 degrees sideways: the
    road would outvote the few walls that hold the car along it."""
    sideways = np.degrees(np.arctan2(cloud.normal[:, 1], cloud.normal[:, 0])) % 180.0
    facing = np.where(np.abs(cloud.normal[:, 2]) > 0.8, 6, sideways // 30.0 % 6)
    rng = np.random.default_rng(0)
    return np.concatenate(
        [
            rng.permutation(np.flatnonzero(facing == k))[:_PER_DIRECTION]
            for k in range(7)
        ]
    )


def lay(a: Cloud, b: Cloud, guess: np.ndarray) -> Optional[Pair]:
    """b on a, from a first guess of a_T_b. None where too little of b meets a. In a
    direction too few planes face, the guess stays."""
    points = b.xyz[_evenly(b)]
    if not len(a.xyz):
        return None
    T = guess.copy()
    for round_ in range(50):
        # Wide at first: the road fits at once, and next to it a wall that is still
        # 30 cm off would count as an outlier.
        reach = 0.75**round_
        q = points @ T[:3, :3].T + T[:3, 3]
        dist, near = a.tree.query(q)
        met = dist < np.maximum(a.cell[near], reach)
        if met.sum() < 100:
            return None
        q, n = q[met], a.normal[near[met]]
        off = ((q - a.xyz[near[met]]) * n).sum(axis=1)
        scale = max(0.01, reach / 3, 1.4826 * float(np.median(np.abs(off))))
        weight = np.clip(1.0 - (off / (3.0 * scale)) ** 2, 0.0, None) ** 2
        # A turn in m at the points' own range, so that it compares with a shift.
        unit = np.r_[[1.0 / np.sqrt((q**2).sum(axis=1).mean())] * 3, [1.0] * 3]
        J = np.c_[np.cross(q, n), n] * unit
        H = (J * weight[:, None]).T @ J
        _, axes = np.linalg.eigh(H)
        along = J @ axes
        facing = np.abs(along) / np.linalg.norm(J, axis=1, keepdims=True)
        facing[facing < _FACES] = 0.0
        held = (weight[:, None] * along**2 * (facing > 0)).sum(axis=0) / scale**2
        known = weight @ facing > _NEIGHBOURS
        # Back to the guess where nothing holds it, to the planes' best elsewhere.
        from_guess = _as_vector((T @ _inverse(guess))[None])[0] / unit
        step = -axes[:, ~known] @ (axes[:, ~known].T @ from_guess)
        V = axes[:, known]
        pull = V.T @ ((J * weight[:, None]).T @ off + H @ step)
        step = (step - V @ np.linalg.solve(V.T @ H @ V, pull)) * unit
        T = _small(step) @ T
        if (
            reach < 0.03
            and np.abs(step[:3]).max() < 2e-6
            and np.abs(step[3:]).max() < 1e-4
        ):
            break
    axes = axes[:, known] / unit[:, None]
    info = (axes * held[known]) @ axes.T
    # (info^-1 + floor^2)^-1, where info may say nothing about some directions.
    return Pair(T, info - info @ np.linalg.solve(info + np.diag(_FLOOR**-2), info))


def choose_pairs(t_ns: np.ndarray) -> tuple[set, set]:
    """((i, j) for the graph, (i, j) held back), from the sweeps' sorted stamps."""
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
    graph = steps.union(*(apart(*p) for p in _PAIRS))
    return graph, apart(*_HELD_BACK) - graph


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
                poses[s.chunk_id] = PoseLookup.load(task.bag_id, s.chunk_id)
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


def _carried(T: np.ndarray) -> np.ndarray:
    """(N, 6, 6): what a small (turn, shift) in T's own frame is in T's parent's."""
    R, p = T[:, :3, :3], T[:, :3, 3]
    cross = np.zeros((len(T), 3, 3))
    cross[:, [2, 0, 1], [1, 2, 0]] = p
    cross[:, [1, 2, 0], [2, 0, 1]] = -p
    out = np.zeros((len(T), 6, 6))
    out[:, :3, :3] = out[:, 3:, 3:] = R
    out[:, 3:, :3] = cross @ R
    return out


def solve(
    recorded: np.ndarray,
    t_ns: np.ndarray,
    pairs: dict[tuple[int, int], Pair],
    steps: list[tuple[int, int]],
) -> np.ndarray:
    """(N, 4, 4) poses from the recorded ones at t_ns and the pairs between them.
    steps: the (i, i + 1) whose recorded way can be trusted. It is taken as loosely
    as the poses, so that the path leaves a place the laser can't hold without a
    step."""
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
        Wc = W @ carried
        from_recorded = _as_vector(_inverse(recorded) @ path)
        rows = np.concatenate([i, i, j, j, at])
        cols = np.concatenate([i, j, i, j, at])
        blocks = np.concatenate(
            [
                W,
                -Wc,
                -np.swapaxes(Wc, 1, 2),
                np.swapaxes(carried, 1, 2) @ Wc,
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
        np.add.at(g, i, -np.einsum("nij,nj->ni", W, off))
        np.add.at(g, j, np.einsum("nji,nj->ni", Wc, off))
        step = spsolve(N, -g.ravel()).reshape(n, 6)
        path = path @ _small(step)
        if np.abs(step).max() < _SETTLED:
            log.info("graph: %d poses, %d pairs, %d rounds", n, len(pairs), round_ + 1)
            return path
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
        poses = PoseLookup.load(bag_id, chunk_id)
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


def _holds_all(pair: Pair) -> bool:
    return np.linalg.matrix_rank(pair.information * np.outer(_FLOOR, _FLOOR)) == 6


def _off(path: np.ndarray, held: dict[tuple[int, int], Pair]) -> dict:
    """How far a path is off the pairs the car drove over 1 m in."""
    drove = {k: p for k, p in held.items() if np.linalg.norm(p.i_T_j[:3, 3]) > 1.0}
    if not drove:
        return {}
    i, j = np.array(list(drove)).T
    T = np.array([p.i_T_j for p in drove.values()])
    off = np.abs(_as_vector(_inverse(path[i]) @ path[j] @ _inverse(T)))
    turn = np.degrees(np.linalg.norm(off[:, :3], axis=1))
    return {
        name: {f"p{q}": round(float(np.percentile(v, q)), 4) for q in (50, 90)}
        for name, v in (
            ("along_m", off[:, 3]),
            ("sideways_m", off[:, 4]),
            ("up_m", off[:, 5]),
            ("turn_deg", turn),
        )
    }


def run_laser_path(cfg: ComponentConfig, bag_id: str, workers: int = 1) -> dict:
    """Write every chunk's poses_laser.parquet and the bag's laser_path.json, whose
    content is returned."""
    lidar_id, sweeps = _load_sweeps(cfg, bag_id)
    if len(sweeps) < 2:
        raise ValueError(f"{bag_id} has {len(sweeps)} sweeps with a trusted pose")
    t_ns = np.array([s.t_ns for s in sweeps], np.int64)
    recorded = np.array([s.world_T_ego for s in sweeps])
    graph, held = (
        {(i, j) for i, j in p if sweeps[i].stretch == sweeps[j].stretch}
        for p in choose_pairs(t_ns)
    )
    # One task per chunk. Each also measures the steps of the seconds before it: a
    # long pair starts from them.
    starts = [
        i for i, s in enumerate(sweeps) if not i or s.chunk_id != sweeps[i - 1].chunk_id
    ]
    tasks = []
    for a, z in zip(starts, [*starts[1:], len(sweeps)]):
        before = int(np.searchsorted(t_ns, t_ns[a] - _LONGEST_NS))
        pairs = [(i, j) for i, j in graph | held if a <= j < z]
        pairs += [(i, i + 1) for i in range(before, a - 1) if (i, i + 1) in graph]
        tasks.append(_Task(cfg, bag_id, lidar_id, sweeps, before, z, pairs))
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_measure, tasks))
    else:
        results = [_measure(t) for t in tasks]
    found = {k: p for r in results for k, p in r.items()}
    steps = [(i, j) for i, j in sorted(graph) if j == i + 1]
    path = solve(recorded, t_ns, {k: p for k, p in found.items() if k in graph}, steps)
    # A direction a pair can't hold is its first guess there, which checks nothing.
    checks = {k: p for k, p in found.items() if k in held and _holds_all(p)}

    change = _inverse(recorded) @ path
    for chunk in read_rows(chunks_index_path(bag_id)):
        rows = read_rows(poses_path(bag_id, chunk["chunk_id"]))
        write_table(
            _moved(rows, t_ns, change) if rows else [],
            POSES_SCHEMA,
            laser_poses_path(bag_id, chunk["chunk_id"]),
        )
    moved = np.linalg.norm(path[:, :3, 3] - recorded[:, :3, 3], axis=1)
    report = {
        "bag_id": bag_id,
        "lidar_id": lidar_id,
        "sweeps": len(sweeps),
        "pairs": len(graph),
        "pairs_without_a_fit": len(graph - found.keys()),
        "held_back_pairs": len(held),
        "held_back_pairs_that_hold": len(checks),
        "recorded_off_over_3_s": _off(recorded, checks),
        "laser_off_over_3_s": _off(path, checks),
        "moved_m": {
            "p50": round(float(np.median(moved)), 3),
            "max": round(float(moved.max()), 3),
        },
    }
    with open(local_path(laser_path_report_path(bag_id)), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
