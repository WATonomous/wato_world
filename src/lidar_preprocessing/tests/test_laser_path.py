"""laser_path.py: the path the sweeps agree on."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from wato_common.artifact_store import (
    calibration_path,
    chunks_index_path,
    lidar_sweep_path,
    lidar_sweeps_path,
    laser_path_report_path,
    laser_poses_path,
    local_path,
    poses_path,
)
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.schemas import CHUNK_SCHEMA, LIDAR_SWEEPS_SCHEMA, POSES_SCHEMA
from wato_lidar_preprocessing import laser_path
from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.laser_path import Pair, choose_pairs, lay, make_cloud

# Boxes beside the street, (low corner, high corner): what holds a car along it.
HOUSES = [((12.0 * k, 5.0, 0.0), (12.0 * k + 4.0, 8.0, 3.0)) for k in range(-6, 12)]


T_NS = np.arange(100) * 100_000_000
STEPS = [(i, i + 1) for i in range(99)]


def _pose(x=0.0, y=0.0, z=0.0, yaw=0.0) -> np.ndarray:
    return laser_path._small(np.array([0.0, 0.0, yaw, x, y, z]))


def _scan(pose: np.ndarray, rng, boxes=(), noise=0.02, rings=0.0) -> np.ndarray:
    """What a scanner 1.8 m over a level road between two walls sees from `pose`,
    in the car's frame. rings: m, how far each ring's ranges are off, always."""
    up = np.radians(np.linspace(-25, 15, 40))
    ring = np.random.default_rng(1).normal(0, rings, 40)
    around = np.radians(np.arange(0, 360, 0.8) + rng.uniform(0, 0.8))
    ring = np.tile(ring, len(around))
    up, around = (v.ravel() for v in np.meshgrid(up, around))
    ray = np.c_[np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)]
    d = ray @ pose[:3, :3].T
    o = pose[:3, 3] + [0.0, 0.0, 1.8]
    with np.errstate(divide="ignore", invalid="ignore"):
        hits = [np.where(d[:, 2] < 0, -o[2] / d[:, 2], np.inf)]
        for wall in (8.0, -8.0):
            r = (wall - o[1]) / d[:, 1]
            hits.append(np.where(r > 0, r, np.inf))
        for low, high in boxes:
            a, b = (np.array(low) - o) / d, (np.array(high) - o) / d
            near, far = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
            hits.append(np.where((near < far) & (near > 0), near, np.inf))
    r = np.min(hits, axis=0)
    seen = r < 70
    r = r[seen] + rng.normal(0, noise, seen.sum()) + ring[seen]
    return ray[seen] * r[:, None] + [0.0, 0.0, 1.8]


def _exact(path: np.ndarray, pairs, sd=0.01) -> dict:
    """Pairs that say what `path` says."""
    info = np.diag(1.0 / laser_path._FLOOR**2) * (0.01 / sd) ** 2
    return {
        (i, j): Pair(laser_path._inverse(path[i]) @ path[j], info.copy())
        for i, j in pairs
    }


def _drive(n=100, speed=10.0) -> np.ndarray:
    """n poses 0.1 s apart, round a gentle bend."""
    yaw = 0.02 * np.arange(n)
    step = 0.1 * speed * np.c_[np.cos(yaw), np.sin(yaw)]
    xy = np.r_[[[0.0, 0.0]], np.cumsum(step, axis=0)[:-1]]
    return np.array([_pose(x, y, 0.0, a) for (x, y), a in zip(xy, yaw)])


def _wander(path: np.ndarray, size: float) -> np.ndarray:
    """A recorded path that is right on the whole and off by `size` over seconds."""
    t = np.arange(len(path)) * 0.1
    off = np.c_[np.sin(t * 2.0), np.sin(t * 1.3 + 1), np.sin(t * 1.7 + 2)] * size
    out = path.copy()
    out[:, :3, 3] += off
    return out


def _over_2_s(path, truth) -> np.ndarray:
    """(N, 3) m: how far the way driven over 2 s is off."""
    inv = laser_path._inverse
    way = inv(path[:-20]) @ path[20:]
    return (way @ inv(inv(truth[:-20]) @ truth[20:]))[:, :3, 3]


def test_a_sweep_is_laid_on_another_to_a_centimetre():
    rng = np.random.default_rng(0)
    there = _pose(2.0, 0.3, 0.05, 0.03)
    a, b = (make_cloud(_scan(p, rng, HOUSES)) for p in (_pose(), there))
    pair = lay(a, b, _pose(1.7, 0.1))
    assert np.abs(pair.i_T_j[:3, 3] - there[:3, 3]).max() < 0.01
    assert np.abs(laser_path._as_vector(pair.i_T_j[None])[0, 2] - 0.03) < 1e-3
    # Held in every direction.
    assert np.sqrt(np.diag(np.linalg.inv(pair.information)))[3:].max() < 0.02


@pytest.mark.parametrize("noise, rings", [(0.01, 0.0), (0.03, 0.0), (0.005, 0.02)])
def test_a_bare_corridor_says_nothing_about_the_way_along_it(noise, rings):
    rng = np.random.default_rng(0)
    a, b = (make_cloud(_scan(_pose(x), rng, (), noise, rings)) for x in (0.0, 2.0))
    pair = lay(a, b, _pose(1.7, 0.1))
    assert abs(pair.i_T_j[1, 3]) < 0.01
    assert abs(pair.i_T_j[0, 3] - 1.7) < 0.05  # the guess
    along, sideways = pair.information[3, 3], pair.information[4, 4]
    assert along < 1.0 / 0.4**2
    assert sideways > 1.0 / 0.05**2


def test_in_a_corridor_the_recorded_path_decides_along_and_the_laser_across():
    rng = np.random.default_rng(0)
    truth = np.array([_pose(1.0 * k) for k in range(12)])
    recorded = truth.copy()
    recorded[:, 0, 3] += 0.3 * np.sin(np.arange(12))
    recorded[:, 1, 3] += 0.3 * np.sin(np.arange(12) * 1.3)
    clouds = [make_cloud(_scan(p, rng)) for p in truth]
    pairs = {
        (i, j): lay(
            clouds[i], clouds[j], laser_path._inverse(recorded[i]) @ recorded[j]
        )
        for i in range(12)
        for j in (i + 1, i + 4)
        if j < 12
    }
    path = laser_path.solve(
        recorded, T_NS[: len(recorded)], pairs, [(i, i + 1) for i in range(11)]
    )
    assert np.ptp(path[:, 1, 3]) < 0.03 < 0.5 < np.ptp(recorded[:, 1, 3])
    assert np.abs(path[:, 0, 3] - recorded[:, 0, 3]).max() < 0.05


def test_leaving_what_the_laser_holds_takes_no_step():
    truth = np.array([_pose(1.0 * k) for k in range(60)])
    recorded = truth.copy()
    recorded[:, 0, 3] += 0.4 * np.sin(np.arange(60) * 0.2)
    graph, _ = choose_pairs(np.arange(60) * 100_000_000)
    pairs = _exact(truth, graph)
    for k, p in pairs.items():
        if k[1] > 30:  # from here on nothing stands beside the road
            p.information[3] = p.information[:, 3] = 0.0
    path = laser_path.solve(recorded, T_NS[: len(recorded)], pairs, STEPS[:59])
    off = (np.diff(path[:, 0, 3]), np.diff(recorded[:, 0, 3]))
    assert np.abs(off[0][:30] - 1.0).max() < 0.01
    assert np.abs(off[0][30:] - off[1][30:]).max() < 0.03


def test_the_path_follows_the_pairs_over_seconds_and_the_recording_over_all():
    truth = _drive()
    recorded = _wander(truth, 0.3)
    graph, _ = choose_pairs(np.arange(100) * 100_000_000)
    path = laser_path.solve(
        recorded, T_NS[: len(recorded)], _exact(truth, graph), STEPS
    )
    assert np.abs(_over_2_s(recorded, truth)).max() > 0.4
    assert np.abs(_over_2_s(path, truth)).max() < 0.02
    assert np.abs((path - truth)[:, :3, 3]).max() < 0.25


def test_a_pair_something_moving_spoilt_is_outvoted():
    truth = _drive()
    recorded = _wander(truth, 0.1)
    graph, _ = choose_pairs(np.arange(100) * 100_000_000)
    pairs = _exact(truth, graph)
    spoilt = max(p for p in pairs if p[1] - p[0] == 20 and p[0] < 50)
    good = laser_path.solve(recorded, T_NS[: len(recorded)], pairs, STEPS)
    wrong = pairs[spoilt].i_T_j.copy()
    wrong[0, 3] += 0.06
    pairs[spoilt] = Pair(wrong, pairs[spoilt].information)
    path = laser_path.solve(recorded, T_NS[: len(recorded)], pairs, STEPS)
    assert np.abs(_over_2_s(path, truth) - _over_2_s(good, truth)).max() < 0.02


def test_the_tie_does_not_depend_on_the_rate():
    truth = _drive()
    recorded = _wander(truth, 0.3)
    paths = []
    for every in (1, 2):
        own, t = truth[::every], T_NS[::every]
        # The same knowledge of each second, in half as many pairs.
        pairs = _exact(own, [(i, i + 1) for i in range(len(own) - 1)], sd=0.1)
        for k, p in pairs.items():
            pairs[k] = Pair(p.i_T_j, p.information / every)
        steps = STEPS[: len(own) - 1]
        paths.append(laser_path.solve(recorded[::every], t, pairs, steps))
    assert np.abs(paths[0][::2] - paths[1])[:, :3, 3].max() < 0.03


def test_a_path_that_already_agrees_stays():
    truth = _drive()
    graph, _ = choose_pairs(np.arange(100) * 100_000_000)
    path = laser_path.solve(truth, T_NS, _exact(truth, graph), STEPS)
    assert np.abs(path - truth).max() < 1e-6


@pytest.mark.parametrize("rate", [10, 20])
def test_pairs_go_by_time_and_every_sweep_hangs_on_the_next(rate):
    graph, held = choose_pairs((np.arange(10 * rate) * 1e9 / rate).astype(np.int64))
    apart = np.array([(j - i) / rate for i, j in graph])
    gaps = np.array([1 / rate, 0.1, 0.4, 2.0])
    assert (np.abs(apart[:, None] - gaps).min(axis=1) < 0.06).all()
    assert all((np.abs(apart - g) < 0.06).sum() > 15 for g in gaps)
    assert {(i, i + 1) for i in range(10 * rate - 1)} <= graph
    assert all(abs((j - i) / rate - 3.0) < 0.06 for i, j in held)
    assert not graph & held


def test_nothing_is_paired_across_a_pause():
    t = np.r_[np.arange(30), np.arange(30) + 500] * 100_000_000
    graph, held = choose_pairs(t)
    assert all((i < 30) == (j < 30) for i, j in graph | held)


def _write_bag(tmp_path, monkeypatch, truth, recorded, gap_at=None):
    """A bag of two chunks that share their middle sweeps."""
    monkeypatch.setenv("ARTIFACT_ROOT_URI", str(tmp_path))
    rng = np.random.default_rng(0)
    n, t = len(truth), 1_000_000_000 + np.arange(len(truth)) * 100_000_000
    scans = [_scan(p, rng, HOUSES) for p in truth]
    path = local_path(calibration_path("bag"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lidar = {"frame_id": "top", "ego_T_lidar": np.eye(4).tolist()}
    calibration = {
        "calibration_version": "test",
        "ego_frame": "base_link",
        "cameras": {},
        "lidars": {"top": lidar},
        "static_transforms": {},
        "checks": {"sanity": "ok", "notes": ""},
    }
    with open(path, "w") as fh:
        json.dump(calibration, fh)
    chunks = {"0000": range(0, 2 * n // 3), "0001": range(n // 3, n)}
    write_table(
        [
            {
                "bag_id": "bag",
                "chunk_id": c,
                **{f"t_{k}_ns": int(t[r[0]]) for k in ("start", "overlap_start")},
                **{f"t_{k}_ns": int(t[r[-1]]) for k in ("end", "overlap_end")},
            }
            for c, r in chunks.items()
        ],
        CHUNK_SCHEMA,
        chunks_index_path("bag"),
    )
    for c, r in chunks.items():
        poses, sweeps = [], []
        for k, i in enumerate(r):
            T, file = recorded[i], local_path(lidar_sweep_path("bag", c, "top", k))
            quat = laser_path.Rotation.from_matrix(T[:3, :3]).as_quat()
            poses.append(
                {
                    "bag_id": "bag",
                    "chunk_id": c,
                    "timestamp_ns": int(t[i]),
                    **dict(zip(("x", "y", "z"), T[:3, 3].tolist())),
                    **dict(zip(("qx", "qy", "qz", "qw"), quat.tolist())),
                    "world_T_ego_flat": T.ravel().tolist(),
                    "source": "/odom",
                    "valid": True,
                    "interval_drop_reason": "pose_jump" if i == gap_at else None,
                }
            )
            os.makedirs(os.path.dirname(file), exist_ok=True)
            x, y, z = scans[i].T.astype(np.float32)
            np.savez(file, x=x, y=y, z=z)
            sweeps.append(
                {
                    "bag_id": "bag",
                    "chunk_id": c,
                    "lidar_id": "top",
                    "sweep_id": k,
                    "lidar_path": file,
                    "header_timestamp_ns": int(t[i]),
                    "has_point_time": False,
                    "valid": True,
                }
            )
        write_table(poses, POSES_SCHEMA, poses_path("bag", c))
        write_table(sweeps, LIDAR_SWEEPS_SCHEMA, lidar_sweeps_path("bag", c))


def _read(chunk_id) -> dict[int, np.ndarray]:
    rows = read_rows(laser_poses_path("bag", chunk_id))
    return {r["timestamp_ns"]: np.reshape(r["world_T_ego_flat"], (4, 4)) for r in rows}


# Each scan is taken at one instant.
CFG = ComponentConfig(points_at_stamp=True)


def test_the_command_writes_one_world_beside_the_recorded_path(tmp_path, monkeypatch):
    truth = np.array([_pose(0.5 * k, 0.0) for k in range(36)])
    recorded = _wander(truth, 0.2)
    _write_bag(tmp_path, monkeypatch, truth, recorded)
    before = [read_rows(poses_path("bag", c)) for c in ("0000", "0001")]
    report = laser_path.run_laser_path(CFG, "bag")
    first, second = _read("0000"), _read("0001")
    shared = first.keys() & second.keys()
    assert len(shared) == 12
    assert max(np.abs(first[t] - second[t]).max() for t in shared) < 1e-9
    path = np.array([v for _, v in sorted({**first, **second}.items())])
    assert np.abs(_over_2_s(recorded, truth)).max() > 0.1
    assert np.abs(_over_2_s(path, truth)).max() < 0.02
    assert [read_rows(poses_path("bag", c)) for c in ("0000", "0001")] == before
    with open(local_path(laser_path_report_path("bag"))) as fh:
        assert json.load(fh) == report
    laser, old = report["laser_off_over_3_s"], report["recorded_off_over_3_s"]
    assert laser["along_m"]["p90"] < 0.02 < old["along_m"]["p90"]


def test_a_step_in_the_recorded_path_is_not_bridged(tmp_path, monkeypatch):
    truth = np.array([_pose(0.5 * k, 0.0) for k in range(36)])
    recorded = truth.copy()
    recorded[18:, 1, 3] += 5.0  # the source moved its map
    _write_bag(tmp_path, monkeypatch, truth, recorded, gap_at=17)
    laser_path.run_laser_path(CFG, "bag")
    path = np.array([v for _, v in sorted({**_read("0000"), **_read("0001")}.items())])
    assert np.abs(path - recorded)[:, :3, 3].max() < 0.02
    rows = read_rows(laser_poses_path("bag", "0000"))
    assert [r["interval_drop_reason"] for r in rows].count("pose_jump") == 1
