"""Tests for deskew.py (Step A — motion compensation + world projection)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from wato_common.artifact_store import (
    calibration_path,
    ensure_local_dir,
    lidar_proc_dir,
    lidar_proc_index_path,
    lidar_sweeps_path,
    lidar_world_path,
    local_path,
    poses_path,
)
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.schemas import LIDAR_SWEEPS_SCHEMA, POSES_SCHEMA
from wato_common.sensor_model import get_sensor_model
from wato_lidar_preprocessing.config import ComponentConfig, FrameSyncParams
from wato_lidar_preprocessing.deskew import _assign_frame_ids, process_chunk


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", str(tmp_path))
    return tmp_path


def _write_calibration(bag_id: str, tx: float = 0.0):
    """Write a calibration.json with a known ego_T_lidar (pure translation)."""
    calib = {
        "calibration_version": "test",
        "ego_frame": "base_link",
        "cameras": {},
        "lidars": {
            "LIDAR_TOP": {
                "frame_id": "velodyne",
                "ego_T_lidar": np.eye(4).tolist(),  # identity — lidar == ego
            }
        },
        "static_transforms": {},
        "checks": {"sanity": "ok", "notes": ""},
    }
    path = local_path(calibration_path(bag_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(calib, fh)


def _write_poses(bag_id: str, chunk_id: str, poses: list[dict]):
    write_table(poses, POSES_SCHEMA, poses_path(bag_id, chunk_id))


def _write_sweep_index(bag_id: str, chunk_id: str, rows: list[dict]):
    write_table(rows, LIDAR_SWEEPS_SCHEMA, lidar_sweeps_path(bag_id, chunk_id))


def _write_raw_sweep(bag_id: str, chunk_id: str, sweep_id: int, **arrays):
    from wato_common.artifact_store import lidar_sweep_path

    path = local_path(lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", sweep_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def _flat(T):
    return T.flatten().tolist()


def test_static_transform_no_motion(tmp_env):
    """All poses identical → world-frame points should equal sensor-frame points."""
    bag_id, chunk_id = "bag0", "chunk0"
    _write_calibration(bag_id)

    T_identity = np.eye(4)
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(T_identity),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    # Sweep: 3 points in sensor frame at z=1.
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y = np.zeros(3, dtype=np.float32)
    z = np.ones(3, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 3,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 3.2,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()
    results = process_chunk(cfg, bag_id, chunk_id)
    assert len(results) == 1

    world_data = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    np.testing.assert_allclose(world_data["x"], [1.0, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(world_data["y"], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(world_data["z"], [1.0, 1.0, 1.0], atol=1e-6)


def test_translation_applied(tmp_env):
    """Ego translates by (10, 0, 0) → world-frame x should shift by 10."""
    bag_id, chunk_id = "bag1", "chunk0"
    _write_calibration(bag_id)

    T_shifted = np.eye(4)
    T_shifted[0, 3] = 10.0
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 10.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(T_shifted),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    x = np.array([1.0, 2.0], dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 2.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()
    process_chunk(cfg, bag_id, chunk_id)
    world_data = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    np.testing.assert_allclose(world_data["x"], [11.0, 12.0], atol=1e-6)
    np.testing.assert_allclose(world_data["y"], [0.0, 0.0], atol=1e-6)


def test_skips_pose_invalid_sweeps(tmp_env):
    """Sweeps whose time has no trusted pose are skipped, not clamped."""
    bag_id, chunk_id = "bag_pose_invalid", "chunk0"
    _write_calibration(bag_id)

    # Two identical poses at t=100 and t=200 — the interpolator would happily
    # clamp a sweep at t=0 to the first sample, which is exactly what the
    # pose check must prevent.
    T_identity = np.eye(4)
    poses = [
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": t,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": _flat(T_identity),
            "source": "odom",
            "valid": True,
        }
        for t in (100, 200)
    ]
    _write_poses(bag_id, chunk_id, poses)

    from wato_common.artifact_store import lidar_sweep_path

    # Sweep 0 predates the poses (pose-invalid); sweep 1 is within range.
    for sweep_id, ts in ((0, 0), (1, 150)):
        _write_raw_sweep(
            bag_id,
            chunk_id,
            sweep_id,
            x=np.array([1.0], dtype=np.float32),
            y=np.zeros(1, dtype=np.float32),
            z=np.zeros(1, dtype=np.float32),
        )

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": sweep_id,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", sweep_id),
                "header_timestamp_ns": ts,
                "record_timestamp_ns": ts,
                "num_points": 1,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
            for sweep_id, ts in ((0, 0), (1, 150))
        ],
    )

    cfg = ComponentConfig()
    results = process_chunk(cfg, bag_id, chunk_id)

    # Only sweep 1 is deskewed; sweep 0 produced no world NPZ.
    assert [r.sweep_id for r in results] == [1]
    assert not os.path.exists(local_path(lidar_world_path(bag_id, chunk_id, 0)))

    # Sweep 0 is recorded as an explicit valid=False row with a pose reason.
    meta = {
        r["sweep_id"]: r for r in read_rows(lidar_proc_index_path(bag_id, chunk_id))
    }
    assert meta[0]["valid"] is False
    assert meta[0]["drop_reason"].startswith("pose_invalid: outside_pose_span")
    assert meta[1]["valid"] is True


def test_drops_nonfinite_points(tmp_env):
    """NaN/Inf in raw xyz must be filtered before deskew; output count reduced."""
    bag_id, chunk_id = "bag_nan", "chunk0"
    _write_calibration(bag_id)
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(np.eye(4)),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    # 5 points, 2 of which are non-finite.
    x = np.array([1.0, np.nan, 2.0, np.inf, 3.0], dtype=np.float32)
    y = np.zeros(5, dtype=np.float32)
    z = np.zeros(5, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 5,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 3.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results[0].n_points == 3  # 2 dropped
    world_data = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    assert world_data["x"].shape[0] == 3
    np.testing.assert_allclose(world_data["x"], [1.0, 2.0, 3.0], atol=1e-6)


def test_empty_poses_writes_empty_index(tmp_env):
    """Chunk with no valid poses must still write a (zero-row) lidar_proc_index."""
    bag_id, chunk_id = "bag_no_pose", "chunk0"
    _write_calibration(bag_id)
    # Write a row but mark it invalid → no usable poses.
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(np.eye(4)),
        "source": "odom",
        "valid": False,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    cfg = ComponentConfig()
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results == []

    from wato_common.artifact_store import lidar_proc_index_path
    from wato_common.io.parquet_io import read_rows

    rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    assert rows == []


def test_deskewed_flag_true_when_times_synthesized(tmp_env):
    bag_id, chunk_id = "bag2", "chunk0"
    _write_calibration(bag_id)
    T = np.eye(4)
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(T),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])
    _write_raw_sweep(
        bag_id,
        chunk_id,
        0,
        x=np.ones(2, dtype=np.float32),
        y=np.zeros(2, dtype=np.float32),
        z=np.zeros(2, dtype=np.float32),
    )
    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )
    cfg = ComponentConfig()  # synthesize_per_point_times defaults to True
    results = process_chunk(cfg, bag_id, chunk_id)
    # No time field, but times were synthesized from azimuth: deskewed.
    assert results[0].deskewed is True
    assert read_rows(lidar_proc_index_path(bag_id, chunk_id))[0]["deskewed"] is True


def _rot_x(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


# Each case mounts the lidar at some position+orientation relative to the ego
# frame and asks: where does sensor-frame (1, 0, 0) land in world frame, given
# the ego is at the world origin with identity rotation?  Answer is computed
# manually to keep the test independent of the deskew implementation.
_EXTRINSIC_CASES: list[dict] = [
    {
        "id": "pure_translation_forward_2m",
        "R": np.eye(3),
        "t": np.array([2.0, 0.0, 0.0]),
        "expected_world": np.array([3.0, 0.0, 0.0]),  # (1+2, 0, 0)
    },
    {
        "id": "pure_translation_up_1.8m",
        "R": np.eye(3),
        "t": np.array([0.0, 0.0, 1.8]),
        "expected_world": np.array([1.0, 0.0, 1.8]),
    },
    {
        "id": "rotation_yaw_90",
        "R": _rot_z(np.pi / 2),
        "t": np.zeros(3),
        # Sensor +X rotates to ego +Y.
        "expected_world": np.array([0.0, 1.0, 0.0]),
    },
    {
        "id": "rotation_pitch_minus_90",
        "R": _rot_y(-np.pi / 2),
        "t": np.zeros(3),
        # R_y(-π/2) @ (1,0,0) = (0, 0, 1) — sensor forward becomes ego +Z.
        "expected_world": np.array([0.0, 0.0, 1.0]),
    },
    {
        "id": "yaw_90_plus_translation",
        "R": _rot_z(np.pi / 2),
        "t": np.array([2.0, 0.0, 1.8]),
        # Sensor (1,0,0) → ego (0,1,0); + (2,0,1.8) → (2,1,1.8).
        "expected_world": np.array([2.0, 1.0, 1.8]),
    },
    {
        "id": "realistic_roof_mount",
        # 5° roll about X, mounted 1.5 m forward and 1.8 m up on the roof.
        "R": _rot_x(np.deg2rad(5.0)),
        "t": np.array([1.5, 0.0, 1.8]),
        "expected_world": np.array([1.0, 0.0, 0.0]) + np.array([1.5, 0.0, 1.8]),
    },
]


@pytest.mark.parametrize("case", _EXTRINSIC_CASES, ids=lambda c: c["id"])
def test_non_identity_ego_T_lidar(tmp_env, case):
    """Sensor-frame (1, 0, 0) should land at the manually-computed world point.

    Sweeps the realistic shapes of `ego_T_lidar` (pure translation, pure
    rotation, combined, and a typical roof-mount) so a sign or convention
    error in calibration handling is caught regardless of which dimension
    drifts.
    """
    bag_id = f"bag_ex_{case['id']}"
    chunk_id = "chunk0"

    ego_T_lidar = np.eye(4)
    ego_T_lidar[:3, :3] = case["R"]
    ego_T_lidar[:3, 3] = case["t"]

    calib = {
        "calibration_version": "test",
        "ego_frame": "base_link",
        "cameras": {},
        "lidars": {"LIDAR_TOP": {"frame_id": "v", "ego_T_lidar": ego_T_lidar.tolist()}},
        "static_transforms": {},
        "checks": {"sanity": "ok", "notes": ""},
    }
    calib_p = local_path(calibration_path(bag_id))
    os.makedirs(os.path.dirname(calib_p), exist_ok=True)
    with open(calib_p, "w") as fh:
        json.dump(calib, fh)

    # Ego at world origin, identity rotation.
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(np.eye(4)),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    _write_raw_sweep(
        bag_id,
        chunk_id,
        0,
        x=np.array([1.0], dtype=np.float32),
        y=np.zeros(1, dtype=np.float32),
        z=np.zeros(1, dtype=np.float32),
    )

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 1,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()
    process_chunk(cfg, bag_id, chunk_id)

    world = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    actual = np.array([world["x"][0], world["y"][0], world["z"][0]])
    np.testing.assert_allclose(actual, case["expected_world"], atol=1e-6)


def test_motion_compensation_with_per_point_timestamps(tmp_env):
    """Moving pose + per-point timestamps: the actual motion-comp path.

    Two poses, ego translates +10 m on X over 200 ms.  Two points share the
    same sensor-frame xyz but different `t_offset_us` (start vs. end of the
    sweep).  After deskew their world-frame X must differ by ~10 m, proving
    that batch_interpolate_poses handed each point a different pose.
    """
    bag_id, chunk_id = "bag_motion", "chunk0"
    _write_calibration(bag_id)

    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[0, 3] = 10.0
    poses = [
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": 0,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": _flat(T0),
            "source": "odom",
            "valid": True,
        },
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": 200_000_000,
            "x": 10.0,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": _flat(T1),
            "source": "odom",
            "valid": True,
        },
    ]
    _write_poses(bag_id, chunk_id, poses)

    # Two points, both at sensor-frame (1, 0, 0).  point 0 is at the sweep
    # start (t=0 s), point 1 is at the sweep end (t=0.2 s).
    x = np.array([1.0, 1.0], dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    t_offset_us = np.array(
        [0.0, 0.2], dtype=np.float32
    )  # config default unit = "seconds"
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z, t_offset_us=t_offset_us)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": True,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results[0].deskewed is True

    world = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    # Point 0 (t=0): world ego at origin → sensor (1,0,0) → world (1,0,0).
    # Point 1 (t=0.2 s): world ego at (10,0,0) → sensor (1,0,0) → world (11,0,0).
    np.testing.assert_allclose(world["x"], [1.0, 11.0], atol=1e-6)
    np.testing.assert_allclose(world["y"], [0.0, 0.0], atol=1e-6)


def test_deskew_raises_when_no_per_point_time_and_synthesis_disabled(tmp_env):
    """deskew refuses to silently fall back to header-pose-per-sweep.

    When a raw NPZ lacks t_offset_us AND synthesize_per_point_times=False
    AND allow_uncompensated_motion=False (defaults for strict mode), the
    sweep records a deskew_failed row instead of producing motion-uncomp
    output that smears statics across voxels.

    A silent fallback would hide the smear, so the case is refused.
    """
    bag_id, chunk_id = "bag_strict", "chunk0"
    _write_calibration(bag_id)
    _write_poses(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "timestamp_ns": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
                "world_T_ego_flat": _flat(np.eye(4)),
                "source": "odom",
                "valid": True,
            }
        ],
    )

    x = np.ones(2, dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_proc_index_path, lidar_sweep_path
    from wato_common.io.parquet_io import read_rows

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig(
        synthesize_per_point_times=False,
        allow_uncompensated_motion=False,  # default — strict
    )
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results == []
    rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    assert len(rows) == 1
    assert rows[0]["valid"] is False
    assert "uncompensated" in (rows[0]["drop_reason"] or "")


def test_deskew_allows_uncompensated_motion_when_opted_in(tmp_env):
    """allow_uncompensated_motion=True bypasses the strict check.

    For users with stationary ego or who knowingly accept smear, the
    opt-out lets deskew use the header-pose-per-sweep fallback.
    """
    bag_id, chunk_id = "bag_optout", "chunk0"
    _write_calibration(bag_id)
    _write_poses(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "timestamp_ns": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
                "world_T_ego_flat": _flat(np.eye(4)),
                "source": "odom",
                "valid": True,
            }
        ],
    )

    x = np.ones(2, dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig(
        synthesize_per_point_times=False,
        allow_uncompensated_motion=True,
    )
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results, "with allow_uncompensated_motion=True the sweep should deskew"
    assert results[0].deskewed is False  # has_point_time was False


def test_synthesize_t_offset_from_azimuth_ccw_full_rotation():
    """Azimuth-based per-point time synthesis for a CCW rotating LiDAR.

    A CCW sensor's points at azimuth phi were fired at t = phi/(2π)*T_sweep.
    Four points at cardinal directions over a 1-second sweep should map to
    t = 0, 0.25, 0.5, 0.75 seconds.
    """
    from wato_common.sweep_times import from_azimuth

    xyz = np.array(
        [
            [1.0, 0.0, 0.0],  # phi = 0      → t = 0
            [0.0, 1.0, 0.0],  # phi = π/2    → t = 0.25 s
            [-1.0, 0.0, 0.0],  # phi = π      → t = 0.5  s
            [0.0, -1.0, 0.0],  # phi = -π/2   → t = 0.75 s (wraps to +3π/2)
        ]
    )
    t_ns = from_azimuth(xyz, sweep_duration_ns=1_000_000_000.0, rotation_dir="ccw")
    expected_ns = np.array([0.0, 0.25e9, 0.5e9, 0.75e9])
    np.testing.assert_allclose(t_ns, expected_ns, atol=1.0)


def test_synthesize_t_offset_anchored_at_phi_start():
    """phi_start = phi[0]: the sweep starts where the first point fired.

    NuScenes LIDAR_TOP starts scanning at azimuth ≈ -π (back of vehicle),
    NOT azimuth = 0.  The synthesis must anchor t=0 to phi[0], not to
    azimuth = 0, otherwise per-point times are offset by up to half a
    sweep duration and motion compensation goes in the wrong direction.
    """
    from wato_common.sweep_times import from_azimuth

    # First point at phi = -π (back), then sweeping CCW.
    xyz = np.array(
        [
            [-1.0, 0.0, 0.0],  # phi = π (or -π)  → t = 0      (sweep start)
            [0.0, -1.0, 0.0],  # phi = -π/2       → t = 0.25 s
            [1.0, 0.0, 0.0],  # phi = 0          → t = 0.5  s
            [0.0, 1.0, 0.0],  # phi = π/2        → t = 0.75 s
        ]
    )
    t_ns = from_azimuth(xyz, sweep_duration_ns=1_000_000_000.0, rotation_dir="ccw")
    # First point is t=0 by definition (it's the anchor).
    assert t_ns[0] == 0.0
    # CCW from phi_start = π (treating -π as +π for the wrap):
    # phi=-π/2 → CCW delta = (-π/2 - π) mod 2π = π/2 → t = 0.25 s
    # phi=0    → CCW delta = (0 - π) mod 2π   = π    → t = 0.5  s
    # phi=π/2  → CCW delta = (π/2 - π) mod 2π = 3π/2 → t = 0.75 s
    expected_ns = np.array([0.0, 0.25e9, 0.5e9, 0.75e9])
    np.testing.assert_allclose(t_ns, expected_ns, atol=1.0)


def test_synthesize_t_offset_from_azimuth_cw_reverses():
    """CW rotation: t increases in the opposite azimuth direction."""
    from wato_common.sweep_times import from_azimuth

    xyz = np.array(
        [
            [1.0, 0.0, 0.0],  # phi = 0      → t = 0
            [0.0, -1.0, 0.0],  # phi = -π/2   → t = 0.25 s (CW)
            [-1.0, 0.0, 0.0],  # phi = π      → t = 0.5  s
            [0.0, 1.0, 0.0],  # phi = π/2    → t = 0.75 s (CW)
        ]
    )
    t_ns = from_azimuth(xyz, sweep_duration_ns=1_000_000_000.0, rotation_dir="cw")
    expected_ns = np.array([0.0, 0.25e9, 0.5e9, 0.75e9])
    np.testing.assert_allclose(t_ns, expected_ns, atol=1.0)


def test_synthesis_eliminates_intra_sweep_smear_for_static_wall(tmp_env):
    """End-to-end: missing per-point times + moving ego smear statics; synthesis removes it.

    With one pose for the whole sweep, points fired at different intra-sweep
    times land at the wrong world positions, leaking buildings into
    dynamic_map.npz.

    Setup: ego moves +10 m/s on X over a 1-second sweep (extreme to make the
    effect crisp).  Two LiDAR-frame points at azimuth 0 (front) and azimuth
    π (back) hit a static wall.  Because they're observed half a sweep
    apart, ego has moved 5 m between them in reality.

    Without synthesis (synthesize_per_point_times=False): both points get the
    header pose at t=0, so the deskewed world X differs by exactly the
    lidar-frame offsets — the smear is visible.

    With synthesis: the azimuth-π point gets the mid-sweep pose, which puts
    the ego 5 m ahead, exactly compensating the lidar-frame offset.  Both
    deskewed world positions converge.
    """
    bag_id, chunk_id = "bag_synth", "chunk0"
    _write_calibration(bag_id)

    # Ego at (0,0,0) at t=0, at (10,0,0) one sweep later.  The sweep period
    # is the sensor profile's (vlp32c: 50 ms), so the pose ramp spans that
    # and the mid-sweep point sees ego at (5,0,0).
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[0, 3] = 10.0
    poses = [
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": 0,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": _flat(T0),
            "source": "odom",
            "valid": True,
        },
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": 50_000_000,
            "x": 10.0,
            "y": 0.0,
            "z": 0.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": _flat(T1),
            "source": "odom",
            "valid": True,
        },
    ]
    _write_poses(bag_id, chunk_id, poses)

    # Two LiDAR-frame points: one at azimuth 0 (front, t=0), one at azimuth
    # π (back, mid-sweep).  Both hit the same true world position (5, 0, 0).
    # - At t=0:  ego at (0,0,0); wall at world (5,0,0) → sensor (5,0,0).
    # - At mid-sweep: ego at (5,0,0); same wall → sensor (0,0,0) which would
    #   technically be at the lidar, so use a slightly offset wall position
    #   for the back-azimuth point that ALSO lives at world (5,0,0)... but
    #   azimuth π means the point is BEHIND the lidar at lidar-frame
    #   (-r, 0, 0).  Ego at (5,0,0) + sensor (-r, 0, 0) = world (5-r, 0, 0).
    #   For that to equal world (5, 0, 0), r=0 — pathological.
    # Instead, place wall_back at sensor (-5, 0, 0) at mid-sweep:
    #   world = ego(5,0,0) + sensor(-5,0,0) = (0,0,0).
    # So front-wall world = (5,0,0); back-wall world = (0,0,0).  Both
    # static; with synthesis they should land at these distinct positions.
    # Without it (single t=0 pose), back-wall world = ego(0,0,0) +
    # sensor(-5,0,0) = (-5,0,0) — wrong by 5 m on x.
    x = np.array([5.0, -5.0], dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z)

    from wato_common.artifact_store import lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                # has_point_time=False is the case this test exercises.
                "has_point_time": False,
                "min_range_m": 5.0,
                "max_range_m": 5.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    # synthesize_per_point_times=True. Both the sweep period and
    # the rotation direction come from the sensor_model profile; for this
    # symmetric phi∈{0,π} pair cw and ccw both place the back point mid-sweep.
    cfg = ComponentConfig(synthesize_per_point_times=True)
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results, "deskew should have processed one sweep"

    world = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    # Point 0 at azimuth 0, t=0: ego at (0,0,0) + sensor (5,0,0) = world (5,0,0).
    # Point 1 at azimuth π, mid-sweep: ego at (5,0,0) + sensor (-5,0,0) = (0,0,0).
    np.testing.assert_allclose(world["x"], [5.0, 0.0], atol=1e-3)

    # SANITY: without synthesis, point 1 lands at world (-5,0,0) because both
    # points share the t=0 pose at world origin.  Re-run with the flag off.
    bag2, chunk2 = "bag_synth_off", "chunk0"
    _write_calibration(bag2)
    _write_poses(bag2, chunk2, poses)
    _write_raw_sweep(bag2, chunk2, 0, x=x, y=y, z=z)
    ensure_local_dir(lidar_proc_dir(bag2, chunk2))
    _write_sweep_index(
        bag2,
        chunk2,
        [
            {
                "bag_id": bag2,
                "chunk_id": chunk2,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag2, chunk2, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 5.0,
                "max_range_m": 5.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )
    cfg_off = ComponentConfig(
        synthesize_per_point_times=False,
        # Opt out of the strict-error gate — this test explicitly wants to
        # observe the smear, which is what allow_uncompensated_motion permits.
        allow_uncompensated_motion=True,
    )
    process_chunk(cfg_off, bag2, chunk2)
    world_off = np.load(local_path(lidar_world_path(bag2, chunk2, 0)))
    (
        np.testing.assert_allclose(world_off["x"], [5.0, -5.0], atol=1e-3),
        (
            "without synthesis, the back-azimuth point should land at world "
            "x=-5 (sensor (-5,0,0) + ego (0,0,0)), demonstrating the smear bug"
        ),
    )


def test_point_time_unit_mismatch_records_failure(tmp_env):
    """t_offset_us in microseconds but config says 'seconds' → sanity check fires.

    Per-sweep failure is caught and surfaces as a valid=False row, not a crash.
    """
    bag_id, chunk_id = "bag_unitmismatch", "chunk0"
    _write_calibration(bag_id)
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(np.eye(4)),
        "source": "odom",
        "valid": True,
    }
    _write_poses(bag_id, chunk_id, [pose_row])

    # 100_000 stored in a "seconds" field is 100_000 s = 1e14 ns of offset
    # — far above the 1 s sanity limit.
    x = np.ones(2, dtype=np.float32)
    y = np.zeros(2, dtype=np.float32)
    z = np.zeros(2, dtype=np.float32)
    t_offset_us = np.array([0.0, 100_000.0], dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, x=x, y=y, z=z, t_offset_us=t_offset_us)

    from wato_common.artifact_store import lidar_proc_index_path, lidar_sweep_path
    from wato_common.io.parquet_io import read_rows

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": True,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )

    cfg = ComponentConfig()  # default point_time_unit = "seconds"
    results = process_chunk(cfg, bag_id, chunk_id)
    # No DeskewResult appended (failed sweep), but a valid=False row exists.
    assert results == []
    rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    assert len(rows) == 1
    assert rows[0]["valid"] is False
    assert "point_time_unit" in (rows[0]["drop_reason"] or "")


# ---------------------------------------------------------------------------
# Frame-id assignment — multi-lidar canonical-frame grouping.
# Tested as a pure function so we don't need to fabricate real sweeps.
# ---------------------------------------------------------------------------


def _row(lidar_id: str, ts_ns: int, *, valid: bool = True) -> dict:
    return {
        "lidar_id": lidar_id,
        "reference_timestamp_ns": ts_ns,
        "valid": valid,
    }


def test_assign_frame_ids_single_lidar_sequential():
    """canonical_lidar=None → per-lidar sequential frame_ids by timestamp."""
    rows = [
        _row("LIDAR_TOP", 0),
        _row("LIDAR_TOP", 100_000_000),
        _row("LIDAR_TOP", 200_000_000),
    ]
    _assign_frame_ids(rows, FrameSyncParams(canonical_lidar=None))
    assert [r["frame_id"] for r in rows] == [0, 1, 2]


def test_assign_frame_ids_invalid_rows_get_none():
    rows = [
        _row("LIDAR_TOP", 0, valid=False),
        _row("LIDAR_TOP", 100_000_000),
        _row("LIDAR_TOP", 200_000_000),
    ]
    _assign_frame_ids(rows, FrameSyncParams(canonical_lidar=None))
    assert rows[0]["frame_id"] is None
    # The two valid rows form a sequence on their own.
    assert rows[1]["frame_id"] == 0
    assert rows[2]["frame_id"] == 1


def test_assign_frame_ids_canonical_with_tolerance():
    """Non-canonical sweeps within tolerance share canonical's frame_id."""
    # 3-LiDAR rig.  Frame 0 fires near t=0; frame 1 fires near t=100ms.
    # Center is canonical.  NE/NW arrive ~10ms after center (within 25ms).
    rows = [
        _row("lidar_ne", 10_000_000),  # +10 ms from canonical@0
        _row("lidar_cc", 0),
        _row("lidar_nw", -8_000_000),  # -8 ms from canonical@0
        _row("lidar_cc", 100_000_000),
        _row("lidar_ne", 105_000_000),  # +5 ms from canonical@100ms
        _row("lidar_nw", 130_000_000),  # +30 ms from canonical@100ms → outside ±25ms
    ]
    _assign_frame_ids(
        rows,
        FrameSyncParams(canonical_lidar="lidar_cc", tolerance_ms=25.0),
    )
    by_lidar_ts = {
        (r["lidar_id"], r["reference_timestamp_ns"]): r["frame_id"] for r in rows
    }
    # Canonical sweeps get sequential frame_ids.
    assert by_lidar_ts[("lidar_cc", 0)] == 0
    assert by_lidar_ts[("lidar_cc", 100_000_000)] == 1
    # Within-tolerance non-canonical inherit.
    assert by_lidar_ts[("lidar_ne", 10_000_000)] == 0
    assert by_lidar_ts[("lidar_nw", -8_000_000)] == 0
    assert by_lidar_ts[("lidar_ne", 105_000_000)] == 1
    # Outside tolerance → None (orphan).
    assert by_lidar_ts[("lidar_nw", 130_000_000)] is None


def test_assign_frame_ids_canonical_missing_falls_back(caplog):
    """canonical_lidar configured but not in chunk → log warning + per-lidar fallback."""
    rows = [
        _row("lidar_ne", 0),
        _row("lidar_ne", 100_000_000),
        _row("lidar_nw", 0),
    ]
    with caplog.at_level("WARNING", logger="wato_lidar_preprocessing.deskew"):
        _assign_frame_ids(
            rows,
            FrameSyncParams(canonical_lidar="lidar_cc", tolerance_ms=25.0),
        )
    assert "not present in chunk" in caplog.text
    # Each lidar gets its own sequential frame_ids.
    by_lidar_ts = {
        (r["lidar_id"], r["reference_timestamp_ns"]): r["frame_id"] for r in rows
    }
    assert by_lidar_ts[("lidar_ne", 0)] == 0
    assert by_lidar_ts[("lidar_ne", 100_000_000)] == 1
    assert by_lidar_ts[("lidar_nw", 0)] == 0


def test_process_chunk_populates_frame_id(tmp_env):
    """End-to-end: deskew populates frame_id in lidar_proc_index.parquet."""
    bag_id, chunk_id = "bag_frameid", "chunk0"
    _write_calibration(bag_id)
    pose_row = {
        "bag_id": bag_id,
        "chunk_id": chunk_id,
        "timestamp_ns": 0,
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": 0.0,
        "qw": 1.0,
        "world_T_ego_flat": _flat(np.eye(4)),
        "source": "odom",
        "valid": True,
    }
    # Poses span all three sweeps: one outside the span would be skipped.
    _write_poses(
        bag_id, chunk_id, [pose_row, {**pose_row, "timestamp_ns": 200_000_000}]
    )

    from wato_common.artifact_store import lidar_proc_index_path, lidar_sweep_path

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))

    sweep_rows = []
    for sid in range(3):
        _write_raw_sweep(
            bag_id,
            chunk_id,
            sid,
            x=np.ones(1, dtype=np.float32),
            y=np.zeros(1, dtype=np.float32),
            z=np.zeros(1, dtype=np.float32),
        )
        sweep_rows.append(
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": sid,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", sid),
                "header_timestamp_ns": sid * 100_000_000,
                "record_timestamp_ns": 0,
                "num_points": 1,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 1.0,
                "valid": True,
                "drop_reason": None,
            }
        )
    _write_sweep_index(bag_id, chunk_id, sweep_rows)

    cfg = ComponentConfig()  # canonical_lidar=None → per-lidar sequential
    process_chunk(cfg, bag_id, chunk_id)

    rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    assert [r["frame_id"] for r in rows] == [0, 1, 2]


# ---------------------------------------------------------------------------
# All-zero time field and header stamp position
# ---------------------------------------------------------------------------
def _moving_sweep(
    bag_id: str, chunk_id: str, *, t_offset_us=None, has_point_time: bool
):
    """Ego moving +x at 200 m/s (10 m per 50 ms sweep), poses at -50/0/+50 ms.

    One sweep stamped at t=0 with a point at azimuth 0 (sensor (5,0,0)) and one
    at azimuth pi (sensor (-5,0,0)), half a rotation apart.
    """
    from wato_common.artifact_store import lidar_sweep_path

    _write_calibration(bag_id)
    poses = []
    for t_ms, x in ((-50, -10.0), (0, 0.0), (50, 10.0)):
        T = np.eye(4)
        T[0, 3] = x
        poses.append(
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "timestamp_ns": t_ms * 1_000_000,
                "x": x,
                "y": 0.0,
                "z": 0.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
                "world_T_ego_flat": _flat(T),
                "source": "odom",
                "valid": True,
            }
        )
    _write_poses(bag_id, chunk_id, poses)
    arrays = {
        "x": np.array([5.0, -5.0], dtype=np.float32),
        "y": np.zeros(2, dtype=np.float32),
        "z": np.zeros(2, dtype=np.float32),
    }
    if t_offset_us is not None:
        arrays["t_offset_us"] = np.asarray(t_offset_us, dtype=np.float32)
    _write_raw_sweep(bag_id, chunk_id, 0, **arrays)
    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": 2,
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": has_point_time,
                "min_range_m": 5.0,
                "max_range_m": 5.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )


def _world_x(bag_id: str, chunk_id: str) -> np.ndarray:
    return np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))["x"]


def _one_sweep_standing(bag_id: str, **arrays) -> None:
    """One sweep of a car that stands at the world's origin."""
    n = len(arrays["x"])
    _moving_sweep(bag_id, "c", t_offset_us=[-0.05, 0.0], has_point_time=True)
    rows = read_rows(poses_path(bag_id, "c"))
    for row in rows:
        row.update(x=0.0, world_T_ego_flat=_flat(np.eye(4)))
    _write_poses(bag_id, "c", rows)
    sweeps = read_rows(lidar_sweeps_path(bag_id, "c"))
    sweeps[0].update(num_points=n, has_ring="ring" in arrays)
    _write_sweep_index(bag_id, "c", sweeps)
    _write_raw_sweep(bag_id, "c", 0, t_offset_us=np.linspace(-0.05, 0, n), **arrays)


def test_returns_lie_in_the_direction_they_were_fired_in(tmp_env, caplog):
    """A VLP-32C firing recorded in its first direction comes out turned, and a
    cloud that can't be checked comes out as it is, with one line saying so."""
    sensor = get_sensor_model("vlp32c")
    az = np.radians(
        10.0
        - sensor.azimuth_res_deg * np.arange(300)[:, None]
        + np.array(sensor.beam_azimuth_deg)
    ).reshape(-1)
    arrays = {
        "x": (20 * np.cos(az)).astype(np.float32),
        "y": (20 * np.sin(az)).astype(np.float32),
        "z": np.zeros(len(az), np.float32),
    }
    cfg = ComponentConfig(sensor_model={"profile": "vlp32c"})
    _one_sweep_standing("b_rings", ring=np.tile(np.arange(32), 300), **arrays)
    _one_sweep_standing("b_plain", **arrays)
    with caplog.at_level("INFO"):
        process_chunk(cfg, "b_rings", "c")
        process_chunk(cfg, "b_plain", "c")

    def turned(bag_id: str) -> np.ndarray:
        with np.load(local_path(lidar_world_path(bag_id, "c", 0))) as d:
            return np.degrees(np.arctan2(d["y"], d["x"]) - az)

    fired = np.array(sensor.beam_fired_us) / sensor.firing_cycle_us
    np.testing.assert_allclose(
        (turned("b_rings").reshape(-1, 32) + 180) % 360 - 180,
        np.tile(-sensor.azimuth_res_deg * (fired - fired.mean()), (300, 1)),
        atol=1e-4,
    )
    np.testing.assert_allclose((turned("b_plain") + 180) % 360 - 180, 0, atol=1e-4)
    said = [r.getMessage() for r in caplog.records if "LIDAR_TOP" in r.getMessage()]
    assert len(said) == 2
    assert "corrected" in said[0] and "can't be checked" in said[1]


def test_sweep_start_stamp_puts_first_point_at_the_stamp(tmp_env):
    _moving_sweep("b_start", "c", has_point_time=False)
    process_chunk(ComponentConfig(header_stamp_at="sweep_start"), "b_start", "c")
    # Azimuth-0 point at t=0 (ego x=0), azimuth-pi point at +25 ms (ego x=5).
    np.testing.assert_allclose(_world_x("b_start", "c"), [5.0, 0.0], atol=1e-3)


def test_sweep_end_stamp_counts_times_back_from_the_stamp(tmp_env):
    _moving_sweep("b_end", "c", has_point_time=False)
    process_chunk(ComponentConfig(header_stamp_at="sweep_end"), "b_end", "c")
    # First-fired point one rotation before the stamp (-50 ms, ego x=-10),
    # the azimuth-pi point half a rotation before it (-25 ms, ego x=-5).
    np.testing.assert_allclose(_world_x("b_end", "c"), [-5.0, -10.0], atol=1e-3)


def test_all_zero_time_field_is_treated_as_missing(tmp_env):
    _moving_sweep("b_zero", "c", t_offset_us=[0.0, 0.0], has_point_time=True)
    results = process_chunk(ComponentConfig(header_stamp_at="sweep_end"), "b_zero", "c")
    # Same answer as a sweep with no time field at all.
    np.testing.assert_allclose(_world_x("b_zero", "c"), [-5.0, -10.0], atol=1e-3)
    assert results[0].deskewed is True


def test_all_zero_time_field_without_synthesis_is_not_deskewed(tmp_env):
    _moving_sweep("b_zero_off", "c", t_offset_us=[0.0, 0.0], has_point_time=True)
    cfg = ComponentConfig(
        synthesize_per_point_times=False, allow_uncompensated_motion=True
    )
    results = process_chunk(cfg, "b_zero_off", "c")
    # Every point at the header pose (ego x=0).
    np.testing.assert_allclose(_world_x("b_zero_off", "c"), [5.0, -5.0], atol=1e-3)
    assert results[0].deskewed is False


def test_all_zero_time_field_without_synthesis_or_opt_out_fails_the_sweep(tmp_env):
    _moving_sweep("b_zero_err", "c", t_offset_us=[0.0, 0.0], has_point_time=True)
    cfg = ComponentConfig(synthesize_per_point_times=False)
    assert process_chunk(cfg, "b_zero_err", "c") == []
    row = read_rows(lidar_proc_index_path("b_zero_err", "c"))[0]
    assert row["valid"] is False and "missing or all zero" in row["drop_reason"]


def test_real_time_field_wins_over_stamp_position(tmp_env):
    # A non-zero field is used as-is (offsets from the stamp), whatever
    # header_stamp_at says.
    _moving_sweep("b_real", "c", t_offset_us=[0.0, 0.025], has_point_time=True)
    process_chunk(ComponentConfig(header_stamp_at="sweep_end"), "b_real", "c")
    np.testing.assert_allclose(_world_x("b_real", "c"), [5.0, 0.0], atol=1e-3)


def test_negative_real_times_about_a_sweep_end_stamp(tmp_env):
    # The VLS-128 driver (timestamp_first_packet: false) stamps a cloud at its
    # last firing and writes `time` as offsets in [-0.103, 0] s from the stamp.
    # They are used as they are, whatever header_stamp_at says, and give the
    # points the azimuth synthesis puts a sweep-end stamp's at when they agree.
    _moving_sweep("b_neg", "c", t_offset_us=[-0.050, -0.025], has_point_time=True)
    results = process_chunk(
        ComponentConfig(header_stamp_at="sweep_start"), "b_neg", "c"
    )
    np.testing.assert_allclose(_world_x("b_neg", "c"), [-5.0, -10.0], atol=1e-3)
    assert results[0].deskewed is True


def _one_sweep_chunk(bag_id: str, chunk_id: str, **arrays) -> None:
    """A single raw LIDAR_TOP sweep at an identity pose (lidar == ego == world)."""
    from wato_common.artifact_store import lidar_sweep_path

    _write_calibration(bag_id)
    _write_poses(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "timestamp_ns": 0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
                "world_T_ego_flat": _flat(np.eye(4)),
                "source": "odom",
                "valid": True,
            }
        ],
    )
    _write_raw_sweep(bag_id, chunk_id, 0, **arrays)
    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    _write_sweep_index(
        bag_id,
        chunk_id,
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": int(arrays["x"].shape[0]),
                "has_ring": False,
                "has_intensity": "intensity" in arrays,
                "has_point_time": False,
                "min_range_m": 0.0,
                "max_range_m": 10.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
    )


def _near_sweep():
    # Inside the 1 m square: (0.5, 0.2) and (-0.9, 0.9) at any height.
    # Outside it: |x| or |y| >= 1, including one exactly on the edge.
    x = np.array([0.5, 2.0, -0.9, 0.5, 1.0, np.nan, 4.0], dtype=np.float32)
    y = np.array([0.2, 0.0, 0.9, 3.0, 0.0, 0.0, 1.0], dtype=np.float32)
    z = np.array([-0.4, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    intensity = np.arange(7, dtype=np.float32) * 10.0
    return dict(x=x, y=y, z=z, intensity=intensity)


def test_drops_returns_close_to_the_sensor_with_their_attributes(tmp_env):
    """remove_close_m drops the devkit square in the sensor frame; intensity
    and the point count stay aligned with the kept points."""
    bag_id, chunk_id = "bag_close", "chunk0"
    _one_sweep_chunk(bag_id, chunk_id, **_near_sweep())

    cfg = ComponentConfig(remove_close_m=1.0)
    results = process_chunk(cfg, bag_id, chunk_id)
    # Kept: (2,0), (0.5,3), (1,0) on the edge, (4,1); dropped: 2 close + NaN.
    assert results[0].n_points == 4
    world = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    np.testing.assert_allclose(world["x"], [2.0, 0.5, 1.0, 4.0])
    np.testing.assert_allclose(world["y"], [0.0, 3.0, 0.0, 1.0])
    np.testing.assert_allclose(world["intensity"], [10.0, 30.0, 40.0, 60.0])
    meta = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    assert meta[0]["n_points_total"] == 4


def test_remove_close_zero_keeps_close_returns(tmp_env):
    bag_id, chunk_id = "bag_keep_close", "chunk0"
    _one_sweep_chunk(bag_id, chunk_id, **_near_sweep())
    cfg = ComponentConfig(remove_close_m=0.0)
    results = process_chunk(cfg, bag_id, chunk_id)
    assert results[0].n_points == 6  # only the NaN goes


def test_points_already_at_the_stamp_are_placed_by_its_pose(tmp_env):
    _moving_sweep("b_at", "c", has_point_time=False)
    cfg = ComponentConfig(header_stamp_at="sweep_end", points_at_stamp=True)
    results = process_chunk(cfg, "b_at", "c")
    np.testing.assert_allclose(_world_x("b_at", "c"), [5.0, -5.0], atol=1e-3)
    assert results[0].deskewed
    # The rays still started where the sensor was: 25 ms before the stamp.
    origin = np.load(local_path(lidar_world_path("b_at", "c", 0)))["origin"]
    np.testing.assert_allclose(origin[:2], [-5.0, 0.0], atol=1e-3)
