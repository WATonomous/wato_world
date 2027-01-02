"""laser_path.py: the path the sweeps agree on."""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest

from wato_common import manifest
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
from wato_common.artifacts import gt_boxes
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.made_from import OutdatedOutputsError
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import CHUNK_SCHEMA, LIDAR_SWEEPS_SCHEMA, POSES_SCHEMA
from wato_lidar_preprocessing import laser_path, pipeline
from wato_lidar_preprocessing.config import ComponentConfig, load_config
from wato_lidar_preprocessing.laser_path import Cloud, Pair, choose_pairs, lay

# Boxes beside the street, (low corner, high corner): what holds a car along it.
HOUSES = [((12.0 * k, 5.0, 0.0), (12.0 * k + 4.0, 8.0, 3.0)) for k in range(-6, 12)]


T_NS = np.arange(100) * 100_000_000
STEPS = [(i, i + 1) for i in range(99)]


def make_cloud(xyz: np.ndarray) -> Cloud:
    return Cloud(xyz[laser_path.one_per_cell(xyz)])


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


def _solve(*args) -> np.ndarray:
    return laser_path.solve(*args)[0]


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


def test_sweeps_with_nothing_in_common_make_no_pair():
    cloud = make_cloud(_scan(_pose(), np.random.default_rng(0), HOUSES))
    empty = make_cloud(np.zeros((0, 3)))
    assert lay(cloud, cloud, _pose(200.0)) is None
    assert lay(cloud, empty, _pose()) is None
    assert lay(empty, cloud, _pose()) is None


def test_points_that_all_lie_one_way_make_no_pair():
    """One sector holds them all, so nothing says what the fit hangs on."""
    rng = np.random.default_rng(0)
    wall = make_cloud(np.c_[rng.uniform(40, 41, 5000), rng.uniform(1, 3, (5000, 2))])
    assert lay(wall, wall, _pose()) is None


def test_leaving_what_the_laser_holds_takes_no_step():
    truth = np.array([_pose(1.0 * k) for k in range(60)])
    recorded = truth.copy()
    recorded[:, 0, 3] += 0.4 * np.sin(np.arange(60) * 0.2)
    graph = choose_pairs(np.arange(60) * 100_000_000)
    pairs = _exact(truth, graph)
    for k, p in pairs.items():
        if k[1] > 30:  # from here on nothing stands beside the road
            p.information[3] = p.information[:, 3] = 0.0
    path = _solve(recorded, T_NS[: len(recorded)], pairs, STEPS[:59])
    off = (np.diff(path[:, 0, 3]), np.diff(recorded[:, 0, 3]))
    assert np.abs(off[0][:30] - 1.0).max() < 0.01
    assert np.abs(off[0][30:] - off[1][30:]).max() < 0.03


def test_the_path_follows_the_pairs_over_seconds_and_the_recording_over_all():
    truth = _drive()
    recorded = _wander(truth, 0.3)
    graph = choose_pairs(np.arange(100) * 100_000_000)
    path = _solve(recorded, T_NS[: len(recorded)], _exact(truth, graph), STEPS)
    assert np.abs(_over_2_s(recorded, truth)).max() > 0.4
    assert np.abs(_over_2_s(path, truth)).max() < 0.02
    assert np.abs((path - truth)[:, :3, 3]).max() < 0.25


def test_pairs_that_disagree_do_not_push_the_whole_path_away():
    """Each is off by a little: whatever that does over seconds, the recorded path
    alone says where the whole lies."""
    truth = _drive()
    graph = choose_pairs(T_NS)
    pairs = _exact(truth, graph)
    rng = np.random.default_rng(0)
    for k, p in pairs.items():
        error = rng.normal(0, [1e-3] * 3 + [0.01] * 3)
        error[1] += 5e-4  # as the rings on a level road are, always the same way
        pairs[k] = Pair(laser_path._small(error) @ p.i_T_j, p.information)
    path = _solve(truth, T_NS, pairs, STEPS)
    assert np.abs((path - truth)[:, :3, 3].mean(axis=0)).max() < 0.02


def test_a_pair_something_moving_spoilt_is_outvoted():
    truth = _drive()
    recorded = _wander(truth, 0.1)
    graph = choose_pairs(np.arange(100) * 100_000_000)
    pairs = _exact(truth, graph)
    spoilt = max(p for p in pairs if p[1] - p[0] == 20 and p[0] < 50)
    good = _solve(recorded, T_NS[: len(recorded)], pairs, STEPS)
    wrong = pairs[spoilt].i_T_j.copy()
    wrong[0, 3] += 0.06
    pairs[spoilt] = Pair(wrong, pairs[spoilt].information)
    path, turned_down = laser_path.solve(recorded, T_NS, pairs, STEPS)
    assert np.abs(_over_2_s(path, truth) - _over_2_s(good, truth)).max() < 0.02
    assert turned_down == {spoilt}


def test_a_pose_says_how_many_pairs_it_had_to_go_by():
    pairs = {(0, 1), (1, 2), (0, 2), (2, 3)}
    fell = {"pairs_without_fit": {(2, 3)}, "pairs_turned_down": {(0, 2)}}
    counts = laser_path._counts(5, pairs, fell)
    assert counts["pairs_holding"].tolist() == [1, 2, 1, 0, 0]
    assert counts["pairs_without_fit"].tolist() == [0, 0, 1, 1, 0]
    assert counts["pairs_turned_down"].tolist() == [1, 0, 1, 0, 0]
    # Sweeps at 0, 10, 20, then a pause, 90 and 100: poses on, between and off them.
    t_ns = np.array([0, 10, 20, 90, 100])
    at = [-5, 0, 4, 7, 20, 50, 90, 104]
    rows = laser_path._counted(
        [{"timestamp_ns": t} for t in at],
        t_ns,
        counts,
        [(0, 1), (1, 2), (3, 4)],
    )
    assert [r["pairs_holding"] for r in rows] == [0, 1, 1, 2, 1, 0, 0, 0]
    assert [r["only_recorded"] for r in rows] == [r["pairs_holding"] == 0 for r in rows]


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
        paths.append(_solve(recorded[::every], t, pairs, steps))
    assert np.abs(paths[0][::2] - paths[1])[:, :3, 3].max() < 0.03


def test_a_path_that_already_agrees_stays():
    truth = _drive()
    graph = choose_pairs(np.arange(100) * 100_000_000)
    path = _solve(truth, T_NS, _exact(truth, graph), STEPS)
    assert np.abs(path - truth).max() < 1e-6


@pytest.mark.parametrize("rate", [10, 20])
def test_pairs_go_by_time_and_every_sweep_hangs_on_the_next(rate):
    graph = choose_pairs((np.arange(10 * rate) * 1e9 / rate).astype(np.int64))
    apart = np.array([(j - i) / rate for i, j in graph])
    gaps = np.array([1 / rate, 0.1, 0.4, 2.0])
    assert (np.abs(apart[:, None] - gaps).min(axis=1) < 0.06).all()
    assert all((np.abs(apart - g) < 0.06).sum() > 15 for g in gaps)
    assert {(i, i + 1) for i in range(10 * rate - 1)} <= graph


def test_nothing_is_paired_across_a_pause():
    t = np.r_[np.arange(30), np.arange(30) + 500] * 100_000_000
    graph = choose_pairs(t)
    assert all((i < 30) == (j < 30) for i, j in graph)


def _poses(rows, chunk_id) -> list[dict]:
    """poses.parquet's rows from (ns, pose)."""
    out = []
    for t, T in rows:
        quat = laser_path.Rotation.from_matrix(T[:3, :3]).as_quat()
        out.append(
            {
                "bag_id": "bag",
                "chunk_id": chunk_id,
                "timestamp_ns": int(t),
                **dict(zip(("x", "y", "z"), T[:3, 3].tolist())),
                **dict(zip(("qx", "qy", "qz", "qw"), quat.tolist())),
                "world_T_ego_flat": T.ravel().tolist(),
                "source": "/odom",
                "valid": True,
                "interval_drop_reason": None,
            }
        )
    return out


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
        poses, sweeps = _poses([(t[i], recorded[i]) for i in r], c), []
        for i, row in zip(r, poses):
            row["interval_drop_reason"] = "pose_jump" if i == gap_at else None
        for k, i in enumerate(r):
            file = local_path(lidar_sweep_path("bag", c, "top", k))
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


def _turning_scan(at, rng) -> tuple[np.ndarray, np.ndarray]:
    """A sweep that takes 0.1 s: (points as the scanner saw them, each one's time
    less the sweep's end, s). at: the car's pose at a time before the end, s."""
    slices, points, times = 50, [], []
    for k in range(slices):
        late = -0.1 * (1.0 - (k + 0.5) / slices)
        seen = _scan(at(late), rng, HOUSES)
        around = np.arctan2(seen[:, 1], seen[:, 0]) % (2 * np.pi)
        now = (around * slices / (2 * np.pi)).astype(int) == k
        points.append(seen[now])
        times.append(np.full(now.sum(), late))
    return np.concatenate(points), np.concatenate(times)


def _bag_with_lag(monkeypatch, tmp_path, lag):
    """One chunk of a car that turns, its recorded path at 100 Hz. lag: of the
    recorded heading at a time (s), rad."""
    true = lambda s: _pose(6.0 * s, 0.4 * s * s / 2, 0.0, 0.3 * s)  # noqa: E731
    _write_bag(tmp_path, monkeypatch, [_pose()] * 3, [_pose()] * 3)
    at = np.arange(0, 2.0, 0.01)
    rows = [(1e9 + s * 1e9, true(s) @ _pose(yaw=lag(s))) for s in at]
    write_table(
        [dict(read_rows(chunks_index_path("bag"))[0])],
        CHUNK_SCHEMA,
        chunks_index_path("bag"),
    )
    write_table(_poses(rows, "0000"), POSES_SCHEMA, poses_path("bag", "0000"))
    rng, sweeps = np.random.default_rng(0), []
    for k, end in enumerate(np.arange(0.2, 1.95, 0.1)):
        file = local_path(lidar_sweep_path("bag", "0000", "top", k))
        xyz, late = _turning_scan(lambda d: true(end + d), rng)
        x, y, z = xyz.T.astype(np.float32)
        np.savez(file, x=x, y=y, z=z, t_offset_us=late)
        sweeps.append(
            {
                "bag_id": "bag",
                "chunk_id": "0000",
                "lidar_id": "top",
                "sweep_id": k,
                "lidar_path": file,
                "header_timestamp_ns": int(1e9 + end * 1e9),
                "has_point_time": True,
                "valid": True,
            }
        )
    write_table(sweeps, LIDAR_SWEEPS_SCHEMA, lidar_sweeps_path("bag", "0000"))
    return true


def _read(chunk_id) -> dict[int, np.ndarray]:
    rows = read_rows(laser_poses_path("bag", chunk_id))
    return {r["timestamp_ns"]: np.reshape(r["world_T_ego_flat"], (4, 4)) for r in rows}


# Each scan is taken at one instant.
CFG = ComponentConfig(points_at_stamp=True, laser_path=True)


@pytest.fixture
def bag(tmp_path, monkeypatch):
    """(the truth, the recorded path) of a bag ingest is done with."""
    truth = np.array([_pose(0.5 * k, 0.0) for k in range(36)])
    recorded = _wander(truth, 0.2)
    _write_bag(tmp_path, monkeypatch, truth, recorded)
    return truth, recorded


@pytest.fixture
def measured(monkeypatch):
    """Pairs out of thin air, for tests of what is done around them."""
    monkeypatch.setattr(
        laser_path, "_measure", lambda task: ({}, np.zeros(len(task.sweeps), bool), 0)
    )


def test_the_command_writes_one_world_beside_the_recorded_path(bag):
    truth, recorded = bag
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
    assert (report["poses"], report["poses_only_recorded"]) == (36, 0)
    assert "0 of 36 poses hang only on the recorded path" in laser_path.summary(report)
    assert all(
        r["pairs_holding"] > 1 for r in read_rows(laser_poses_path("bag", "0000"))
    )
    # Every later stage reads it, and ingest's stays to be had.
    t = min(first)
    assert np.allclose(PoseLookup.load("bag", "0000").at(t).world_T_ego, first[t])
    assert np.allclose(
        PoseLookup.recorded("bag", "0000").at(t).world_T_ego, recorded[0]
    )
    laser_path.check_path(CFG, "bag")


def test_a_recorded_heading_that_lags_does_not_bend_the_path(tmp_path, monkeypatch):
    """The November 24 recording's does, once a second: up to 1 degree within a
    sweep, then it catches up. Every sweep laid on the bent one landed wrong."""

    def lag(s):
        return -np.radians(4.0) * max(0.0, min(s - 0.92, 0.08)) / 0.08 * (s < 1.0)

    true = _bag_with_lag(monkeypatch, tmp_path, lag)
    cfg = CFG.model_copy(update={"points_at_stamp": False})
    report = laser_path.run_laser_path(cfg, "bag")
    poses = PoseLookup.load("bag", "0000")
    at = np.arange(0.3, 1.7, 0.01)
    path = np.array([poses.at(int(1e9 + s * 1e9)).world_T_ego for s in at])
    truth = np.array([true(s) for s in at])
    # The way over a tenth of a second, wherever it starts: the way within a sweep.
    inv = laser_path._inverse
    off = inv(inv(truth[:-10]) @ truth[10:]) @ inv(path[:-10]) @ path[10:]
    assert np.abs(off[:, :3, 3]).max() < 0.04
    assert np.degrees(np.abs(laser_path._as_vector(off)[:, 2])).max() < 0.25
    assert report["rounds"][0] > 1 and report["sweeps_with_even_motion"] > 0


def test_a_recorded_path_with_one_pose_a_sweep_says_nothing_within_it():
    sweeps = np.arange(20) * 100_000_000
    knows = laser_path._knows_within
    rng = np.random.default_rng(0)
    for begins in range(0, 100_000_000, 7_000_000):
        once = sweeps + begins + rng.integers(-1000, 1000, 20)
        assert not any(knows(once, t, sweeps) for t in sweeps[2:-2])
        often = np.arange(begins, sweeps[-1], 10_000_000)
        assert all(knows(often, t, sweeps) for t in sweeps[2:-2])
    dropped = often[(often < sweeps[9]) | (often > sweeps[10])]
    assert not knows(dropped, sweeps[9] + 50_000_000, sweeps)
    assert not knows(often, sweeps[-1], sweeps)  # it ends within the sweep


def test_the_written_path_has_the_sweeps_poses_and_keeps_its_ends():
    at = np.arange(0, 1_000, 10)
    drive = np.array([_pose(0.01 * t) for t in at])
    recorded = laser_path._samples(at, drive)
    t_ns = np.array([95, 195, 295, 595, 695])  # sweeps are missing in between
    before = np.array([_pose(0.01 * t) for t in t_ns])
    path = before.copy()
    path[:, 1, 3] = [0.1, 0.3, 0.1, 0.1, 0.1]
    even = np.array([False, True, False, False, False])
    out = laser_path._written(recorded, t_ns, before, path, even)
    assert (np.diff(out.t_ns) > 0).all()
    assert (out.t_ns[0], out.t_ns[-1]) == (0, 990)
    y = dict(zip(out.t_ns.tolist(), out.poses[:, 1, 3]))
    # Within an even sweep nothing but its own pose, elsewhere the recorded samples,
    # moved as the sweeps around them.
    assert [t for t in y if 95 <= t <= 295] == [
        *(95, 100, 110, 120, 130, 140, 195, 250, 260, 270, 280, 290, 295)
    ]
    assert y[195] == pytest.approx(0.3)
    assert y[120] == pytest.approx(0.1 + 0.2 * 0.25)
    assert [t for t in y if 295 < t < 595] == list(range(300, 595, 10))
    assert np.allclose([y[0], y[400], y[990]], 0.1)
    # A chunk that begins within an even sweep begins on the path between the poses.
    later = laser_path._written(recorded[17:], t_ns, before, path, even)
    assert later.t_ns[:2].tolist() == [170, 195]
    assert later.poses[0][1, 3] == pytest.approx(0.1 + 0.2 * 0.75)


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


def test_where_the_laser_says_nothing_the_output_says_so(bag, measured):
    _, recorded = bag
    report = laser_path.run_laser_path(CFG, "bag")
    assert report["poses_only_recorded"] == report["poses"] == 36
    assert report["pairs_without_fit"] == report["pairs"] > 0
    rows = read_rows(laser_poses_path("bag", "0000"))
    assert all(r["only_recorded"] and r["pairs_without_fit"] > 0 for r in rows)
    assert np.allclose(_read("0000")[1_000_000_000], recorded[0])


def test_no_stage_falls_back_to_the_recorded_path(bag, measured):
    with pytest.raises(FileNotFoundError, match="laser-path --bag bag"):
        pipeline.run(CFG, bag_id="bag")
    laser_path.run_laser_path(CFG, "bag")
    laser_path.check_path(CFG, "bag")
    os.remove(local_path(laser_poses_path("bag", "0001")))
    with pytest.raises(FileNotFoundError):
        laser_path.check_path(CFG, "bag")


def test_a_config_that_keeps_the_recorded_path_does(bag, measured):
    keeps = CFG.model_copy(update={"laser_path": False})
    assert laser_path.run_laser_path(keeps, "bag") is None
    assert not os.path.exists(local_path(laser_poses_path("bag", "0000")))
    laser_path.check_path(keeps, "bag")
    laser_path.run_laser_path(CFG, "bag")
    with pytest.raises(OutdatedOutputsError, match="laser_path: false"):
        laser_path.check_path(keeps, "bag")


def test_the_path_is_kept_until_what_it_is_made_from_changes(bag, measured):
    made = laser_path.run_laser_path(CFG, "bag")
    path = local_path(laser_poses_path("bag", "0000"))
    os.utime(path, (1, 1))
    assert laser_path.run_laser_path(CFG, "bag") == made
    assert os.stat(path).st_mtime == 1
    # One chunk's poses, and both chunks' paths are out of date.
    rows = read_rows(poses_path("bag", "0001"))
    rows[0]["x"] += 1.0
    write_table(rows, POSES_SCHEMA, poses_path("bag", "0001"))
    with pytest.raises(OutdatedOutputsError, match="poses/0001 has changed"):
        laser_path.run_laser_path(CFG, "bag")
    laser_path.run_laser_path(CFG, "bag", force=True)
    laser_path.check_path(CFG, "bag")


def test_what_was_built_on_the_recorded_path_is_not_moved_under(bag, measured):
    manifest.write(
        component="lidar_preprocessing",
        bag_id="bag",
        chunk_id="0000",
        filename=manifest.component_manifest_name("lidar_preprocessing"),
    )
    with pytest.raises(ValueError, match="processed on the path it has now"):
        laser_path.run_laser_path(CFG, "bag")
    gt_boxes.write("bag", [], [])
    with pytest.raises(ValueError, match="has labels"):
        laser_path.run_laser_path(CFG, "bag", force=True)
    assert not os.path.exists(local_path(laser_poses_path("bag", "0000")))


def test_labels_drawn_on_the_laser_path_do_not_stop_the_same_path(bag, measured):
    laser_path.run_laser_path(CFG, "bag")
    gt_boxes.write("bag", [], [])
    laser_path.run_laser_path(CFG, "bag", force=True)


def test_every_recording_of_the_car_gets_it_and_nuscenes_does_not():
    configs = pathlib.Path(__file__).parents[1] / "config"
    on = {p.name: load_config(str(p)).laser_path for p in configs.glob("*.yaml")}
    assert on == {name: ".wato" in name for name in on}
