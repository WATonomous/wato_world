"""Tests for ground.py (Step C — per-sweep ground mask aggregation + height grid).

Step C no longer runs Patchwork++ — that was moved to deskew.py to operate on
sensor-frame data per sweep.  Step C reads world_*.npz files written by
deskew (which include a `ground_mask` key when Patchwork++ was available)
and aggregates them into ground.npz.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from wato_common.artifact_store import (
    ground_path,
    lidar_proc_index_path,
    lidar_world_path,
    local_path,
    poses_path,
    static_map_path,
)
from wato_common.io.parquet_io import write_table
from wato_common.schemas import POSES_SCHEMA, PROCESSED_SWEEPS_SCHEMA
from wato_common.artifacts import ArtifactFormatError
from wato_common.artifacts import ground as ground_artifact
from wato_lidar_preprocessing.config import ComponentConfig, PatchworkParams
from wato_lidar_preprocessing.ground import _build_height_grid, process_chunk
from wato_lidar_preprocessing.ground._core import _on_the_road, _one_per_cell


def test_flat_plane_height_grid():
    """Flat z=0 ground → height grid should be approximately zero."""
    rng = np.random.default_rng(42)
    xy = rng.uniform(-10, 10, size=(500, 2))
    z = np.zeros(500)
    xyz = np.column_stack([xy, z])

    hg, ng, origin = _build_height_grid(xyz, cell_size=1.0)
    assert hg.shape[0] > 0 and hg.shape[1] > 0
    np.testing.assert_allclose(hg, 0.0, atol=1e-5)


def test_tilted_plane_height_grid():
    """Tilted plane z = 0.1*x → grid should reflect the slope."""
    xs = np.linspace(0, 9, 50)
    ys = np.zeros(50)
    zs = 0.1 * xs
    xyz = np.column_stack([xs, ys, zs])

    hg, ng, origin = _build_height_grid(xyz, cell_size=1.0)
    # Each column i should have z ≈ 0.1 * i (coarsely).
    for col in range(min(hg.shape[1], 5)):
        expected_z = 0.1 * col
        np.testing.assert_allclose(hg[0, col], expected_z, atol=0.15)


def test_empty_input_returns_valid_grid():
    hg, ng, origin = _build_height_grid(np.empty((0, 3)), cell_size=1.0)
    assert hg.shape == (1, 1)
    assert ng.shape == (1, 1, 3)


def test_height_grid_axis_convention():
    """Locks in (row=y, col=x) layout.

    A point at (x=3, y=0) must end up in column 3, row 0 (with cell_size=1.0
    and origin at (0, 0)).  This is the contract every downstream consumer
    of `height_grid` relies on; if the binned_statistic_2d transpose is ever
    accidentally removed, this test catches it.
    """
    pts = np.array(
        [
            [0.0, 0.0, 5.0],  # (x=0, y=0)  → cell (row=0, col=0)
            [3.0, 0.0, 7.0],  # (x=3, y=0)  → cell (row=0, col=3)
            [0.0, 4.0, 9.0],  # (x=0, y=4)  → cell (row=4, col=0)
        ]
    )
    hg, _, origin = _build_height_grid(pts, cell_size=1.0)
    # origin is the lower-left in (x, y) world units.
    np.testing.assert_allclose(origin, [0.0, 0.0])
    # Sample our seed points back out at their predicted (row, col).
    assert hg[0, 0] == np.float32(5.0)
    assert hg[0, 3] == np.float32(7.0)
    assert hg[4, 0] == np.float32(9.0)


def test_normals_unit_length():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 5, size=(200, 2))
    z = np.zeros(200)
    xyz = np.column_stack([xy, z])
    _, ng, _ = _build_height_grid(xyz, cell_size=1.0)
    norms = np.linalg.norm(ng.reshape(-1, 3), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_normals_are_per_metre_at_sub_metre_cells():
    """A 4% / 2% grade on 0.25 m cells gives the plane's normal, not one 4x
    too flat (gradient taken per cell instead of per metre)."""
    g = np.arange(0.025, 10.0, 0.05)
    x, y = np.meshgrid(g, g)
    xyz = np.column_stack([x.ravel(), y.ravel(), 0.04 * x.ravel() + 0.02 * y.ravel()])
    _, ng, _ = _build_height_grid(xyz, cell_size=0.25)
    expected = np.array([-0.04, -0.02, 1.0]) / np.linalg.norm([-0.04, -0.02, 1.0])
    np.testing.assert_allclose(
        ng.reshape(-1, 3), np.tile(expected, (ng.shape[0] * ng.shape[1], 1)), atol=1e-4
    )


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", str(tmp_path))
    return tmp_path


def _write_world_sweep_with_mask(
    bag_id: str,
    chunk_id: str,
    sweep_id: int,
    xyz: np.ndarray,
    ground_mask: np.ndarray | None,
    origin=(0.0, 0.0, 0.0),
):
    path = local_path(lidar_world_path(bag_id, chunk_id, sweep_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kwargs = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
    if origin is not None:
        kwargs["origin"] = np.asarray(origin, dtype=np.float64)
    if ground_mask is not None:
        kwargs["ground_mask"] = ground_mask
    np.savez_compressed(path, **kwargs)


def _write_static_map_covering_all(
    bag_id: str,
    chunk_id: str,
    all_xyz: np.ndarray,
    voxel_size: float = 0.15,
):
    """Write a static_map.npz with an EMPTY dynamic-voxel set.

    Ground tests that don't care about the dynamic intersection use this to
    pass every candidate ground point through the filter (nothing to drop).
    """
    from wato_lidar_preprocessing.voxel import voxel_indices

    origin = np.zeros(3, dtype=np.float64) if all_xyz.size == 0 else all_xyz.min(axis=0)
    if all_xyz.shape[0] > 0:
        keys = np.unique(voxel_indices(all_xyz, origin, voxel_size, chunk_id=chunk_id))
    else:
        keys = np.empty(0, dtype=np.int64)
    path = local_path(static_map_path(bag_id, chunk_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        xyz=all_xyz,
        origin=origin,
        voxel_size=np.float32(voxel_size),
        static_voxel_keys=keys,
        dynamic_voxel_keys=np.empty(0, dtype=np.int64),
    )


def _write_proc_index(bag_id: str, chunk_id: str, sweep_ids: list[int]):
    rows = []
    for sid in sweep_ids:
        rows.append(
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "sweep_id": sid,
                "lidar_id": "LIDAR_TOP",
                "reference_timestamp_ns": sid * 100_000_000,
                "n_points_total": 0,
                "n_points_static": 0,
                "n_points_dynamic": 0,
                "world_path": lidar_world_path(bag_id, chunk_id, sid),
                "dynamic_mask_path": "",
                "has_intensity": False,
                "deskewed": True,
            }
        )
    write_table(rows, PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(bag_id, chunk_id))
    _write_poses(bag_id, chunk_id, [0.0, 0.01])


def _write_poses(bag_id: str, chunk_id: str, heights: list[float]):
    rows = [
        {
            "bag_id": bag_id,
            "chunk_id": chunk_id,
            "timestamp_ns": i * 100_000_000,
            "x": float(i),
            "y": 0.0,
            "z": z,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "qw": 1.0,
            "world_T_ego_flat": np.eye(4).flatten().tolist(),
            "source": "odom",
            "valid": True,
        }
        for i, z in enumerate(heights)
    ]
    write_table(rows, POSES_SCHEMA, poses_path(bag_id, chunk_id))


def test_aggregates_per_sweep_ground_masks(tmp_env):
    """Sweeps with ground_mask → ground.npz contains masked points + height grid."""
    bag_id, chunk_id = "bag_g0", "chunk0"
    rng = np.random.default_rng(7)
    # Each sweep: 100 ground points at z≈0 (inside Patchwork++'s first zone
    # from the sensor at the origin), 50 obstacle points at z=2.
    n_per_sweep = 3
    all_pts: list[np.ndarray] = []
    for sid in range(n_per_sweep):
        ground_xy = rng.uniform(-8, 8, size=(100, 2))
        ground_z = rng.normal(0.0, 0.02, size=100)
        ground = np.column_stack([ground_xy, ground_z])
        obstacle_xy = rng.uniform(-5, 5, size=(50, 2))
        obstacle = np.column_stack([obstacle_xy, np.full(50, 2.0)])
        xyz = np.concatenate([ground, obstacle])
        mask = np.concatenate([np.ones(100, bool), np.zeros(50, bool)])
        _write_world_sweep_with_mask(bag_id, chunk_id, sid, xyz, mask)
        all_pts.append(
            xyz[mask]
        )  # ground points only — those need to pass intersection
    _write_proc_index(bag_id, chunk_id, list(range(n_per_sweep)))
    _write_static_map_covering_all(bag_id, chunk_id, np.concatenate(all_pts))

    cfg = ComponentConfig()
    result = process_chunk(cfg, bag_id, chunk_id)
    assert result.status == "ok"
    assert result.n_ground == 300
    assert result.n_nonground == 150

    data = np.load(local_path(ground_path(bag_id, chunk_id)))
    assert data["height_grid"].shape[0] > 0
    assert data["height_grid"].shape[1] > 0
    # Ground is at z≈0, so most height_grid cells should be near zero.
    np.testing.assert_allclose(np.median(data["height_grid"]), 0.0, atol=0.1)
    assert str(data["status"]) == "ok"


def test_no_masks_writes_sentinel(tmp_env):
    """World NPZs without ground_mask → sentinel ground.npz with status flag."""
    bag_id, chunk_id = "bag_g_no_mask", "chunk0"
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    _write_world_sweep_with_mask(bag_id, chunk_id, 0, xyz, ground_mask=None)
    _write_proc_index(bag_id, chunk_id, [0])
    _write_static_map_covering_all(bag_id, chunk_id, xyz)

    cfg = ComponentConfig()
    result = process_chunk(cfg, bag_id, chunk_id)
    assert result.status == "skipped_no_ground_mask"
    assert result.n_ground == 0

    data = np.load(local_path(ground_path(bag_id, chunk_id)))
    assert data["ground_xyz"].shape == (0, 3)
    assert str(data["status"]) == "skipped_no_ground_mask"


def test_empty_proc_index_writes_sentinel(tmp_env):
    """No proc_index rows → 'empty' status sentinel."""
    bag_id, chunk_id = "bag_g_empty", "chunk0"
    write_table([], PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(bag_id, chunk_id))

    cfg = ComponentConfig()
    result = process_chunk(cfg, bag_id, chunk_id)
    assert result.status == "empty"
    assert result.n_ground == 0


def _write_dynamic_voxel_set(
    bag_id: str,
    chunk_id: str,
    dynamic_xyz: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
):
    """Write a static_map.npz with dynamic_voxel_keys derived from dynamic_xyz."""
    from wato_lidar_preprocessing.voxel import voxel_indices as _voxel_indices

    if dynamic_xyz.shape[0] > 0:
        keys = _voxel_indices(dynamic_xyz, origin, voxel_size, chunk_id=chunk_id)
        keys = np.unique(keys)
    else:
        keys = np.empty(0, dtype=np.int64)
    path = local_path(static_map_path(bag_id, chunk_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        xyz=np.empty((0, 3), dtype=np.float64),
        origin=origin,
        voxel_size=np.float32(voxel_size),
        static_voxel_keys=np.empty(0, dtype=np.int64),
        dynamic_voxel_keys=keys,
    )


def test_intersection_drops_dynamic_ground_points(tmp_env):
    """Ground points whose voxel ended up dynamic must be dropped from ground.npz.

    Setup: one sweep with two ground-flagged points.  One falls in a voxel
    classify marked DYNAMIC and is filtered out (n_dropped_dynamic reports
    it); the other is in no particular voxel class (ground voxels are
    typically free-only under skip_endpoint) and passes through.
    """
    bag_id, chunk_id = "bag_g_inter", "chunk0"
    # Two ground points; only the second is in the dynamic voxel set.
    survivor_pt = np.array([[5.0, 5.0, 0.0]])
    dynamic_pt = np.array([[-5.0, -5.0, 0.0]])
    sweep_xyz = np.concatenate([survivor_pt, dynamic_pt], axis=0)
    ground_mask = np.array([True, True])  # both flagged ground by Patchwork++
    _write_world_sweep_with_mask(bag_id, chunk_id, 0, sweep_xyz, ground_mask)
    _write_proc_index(bag_id, chunk_id, [0])

    # dynamic_voxel_keys contains only dynamic_pt's voxel.  Voxel size 1 m so
    # the two points land in clearly distinct voxels.
    _write_dynamic_voxel_set(
        bag_id,
        chunk_id,
        dynamic_pt,
        voxel_size=1.0,
        origin=sweep_xyz.min(axis=0),
    )

    cfg = ComponentConfig(voxel_size_m=1.0)
    result = process_chunk(cfg, bag_id, chunk_id)
    assert result.status == "ok"
    assert result.n_ground == 1, "only the non-dynamic-voxel point should survive"
    assert result.n_dropped_dynamic == 1

    data = np.load(local_path(ground_path(bag_id, chunk_id)))
    np.testing.assert_allclose(data["ground_xyz"], survivor_pt)


def test_ground_voxels_not_in_any_class_pass_through(tmp_env):
    """Regression: ground points must NOT be required to sit in STATIC voxels.

    Under skip_endpoint, ground voxels never receive endpoint hits and can
    never be classified static, so a keep-if-static intersection would drop
    ~all ground points (98% on real bags).  With an empty dynamic set, every
    ground point must survive even though none are in static voxels.
    """
    bag_id, chunk_id = "bag_g_passthrough", "chunk0"
    rng = np.random.default_rng(11)
    xy = rng.uniform(-8, 8, size=(200, 2))
    xyz = np.column_stack([xy, np.zeros(200)])
    _write_world_sweep_with_mask(bag_id, chunk_id, 0, xyz, np.ones(200, dtype=bool))
    _write_proc_index(bag_id, chunk_id, [0])

    # static_voxel_keys deliberately empty; dynamic_voxel_keys empty too.
    path = local_path(static_map_path(bag_id, chunk_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        xyz=np.empty((0, 3), dtype=np.float64),
        origin=xyz.min(axis=0),
        voxel_size=np.float32(0.15),
        static_voxel_keys=np.empty(0, dtype=np.int64),
        dynamic_voxel_keys=np.empty(0, dtype=np.int64),
    )

    result = process_chunk(ComponentConfig(), bag_id, chunk_id)
    assert result.status == "ok"
    assert (
        result.n_ground == 200
    ), f"all ground points must survive an empty dynamic set; kept {result.n_ground}"
    assert result.n_dropped_dynamic == 0


def test_intersection_raises_on_legacy_static_map(tmp_env):
    """Legacy static_map.npz without dynamic_voxel_keys → loud KeyError
    pointing at the re-run command, not silent passthrough."""
    bag_id, chunk_id = "bag_g_legacy", "chunk0"
    rng = np.random.default_rng(3)
    xy = rng.uniform(-5, 5, size=(50, 2))
    z = np.zeros(50)
    xyz = np.column_stack([xy, z])
    mask = np.ones(50, dtype=bool)
    _write_world_sweep_with_mask(bag_id, chunk_id, 0, xyz, mask)
    _write_proc_index(bag_id, chunk_id, [0])

    path = local_path(static_map_path(bag_id, chunk_id))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, xyz=xyz, origin=np.zeros(3), voxel_size=np.float32(0.15))

    cfg = ComponentConfig()
    with pytest.raises(KeyError, match="re-run lidar_preprocessing with --force"):
        process_chunk(cfg, bag_id, chunk_id)


def test_intersection_raises_on_missing_static_map(tmp_env):
    """No static_map.npz at all → FileNotFoundError, not a silent skip."""
    bag_id, chunk_id = "bag_g_no_static", "chunk0"
    rng = np.random.default_rng(3)
    xy = rng.uniform(-5, 5, size=(10, 2))
    z = np.zeros(10)
    xyz = np.column_stack([xy, z])
    mask = np.ones(10, dtype=bool)
    _write_world_sweep_with_mask(bag_id, chunk_id, 0, xyz, mask)
    _write_proc_index(bag_id, chunk_id, [0])

    cfg = ComponentConfig()
    with pytest.raises(FileNotFoundError, match="run Step B"):
        process_chunk(cfg, bag_id, chunk_id)


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("pypatchworkpp"),
    reason="pypatchworkpp not installed",
)
def test_deskew_estimates_ground_in_sensor_frame(tmp_env):
    """End-to-end: deskew runs Patchwork++ on a synthetic flat plane and
    ground.process_chunk aggregates the resulting masks."""
    import json
    from wato_common.artifact_store import (
        calibration_path,
        ensure_local_dir,
        lidar_proc_dir,
        lidar_sweep_path,
        lidar_sweeps_path,
        poses_path,
    )
    from wato_common.schemas import LIDAR_SWEEPS_SCHEMA, POSES_SCHEMA
    from wato_lidar_preprocessing.deskew import process_chunk as deskew_chunk

    bag_id, chunk_id = "bag_e2e", "chunk0"
    # Calibration: identity ego_T_lidar.
    calib = {
        "calibration_version": "test",
        "ego_frame": "base_link",
        "cameras": {},
        "lidars": {
            "LIDAR_TOP": {
                "frame_id": "v",
                "ego_T_lidar": np.eye(4).tolist(),
            }
        },
        "static_transforms": {},
        "checks": {"sanity": "ok", "notes": ""},
    }
    p = local_path(calibration_path(bag_id))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        json.dump(calib, fh)

    # Identity pose.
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
        "world_T_ego_flat": np.eye(4).flatten().tolist(),
        "source": "odom",
        "valid": True,
    }
    write_table([pose_row], POSES_SCHEMA, poses_path(bag_id, chunk_id))

    # Synthetic flat plane: 2000 ground points + 100 obstacle points.
    rng = np.random.default_rng(7)
    xy = rng.uniform(-20, 20, size=(2000, 2)).astype(np.float32)
    z = rng.normal(-1.8, 0.02, size=2000).astype(
        np.float32
    )  # ground at sensor_height below sensor
    xy2 = rng.uniform(-5, 5, size=(100, 2)).astype(np.float32)
    z2 = np.full(100, 0.0, dtype=np.float32)
    x = np.concatenate([xy[:, 0], xy2[:, 0]])
    y = np.concatenate([xy[:, 1], xy2[:, 1]])
    z_all = np.concatenate([z, z2])

    sw_path = local_path(lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0))
    os.makedirs(os.path.dirname(sw_path), exist_ok=True)
    np.savez_compressed(sw_path, x=x, y=y, z=z_all)

    ensure_local_dir(lidar_proc_dir(bag_id, chunk_id))
    write_table(
        [
            {
                "bag_id": bag_id,
                "chunk_id": chunk_id,
                "lidar_id": "LIDAR_TOP",
                "sweep_id": 0,
                "lidar_path": lidar_sweep_path(bag_id, chunk_id, "LIDAR_TOP", 0),
                "header_timestamp_ns": 0,
                "record_timestamp_ns": 0,
                "num_points": x.shape[0],
                "has_ring": False,
                "has_intensity": False,
                "has_point_time": False,
                "min_range_m": 1.0,
                "max_range_m": 25.0,
                "valid": True,
                "drop_reason": None,
            }
        ],
        LIDAR_SWEEPS_SCHEMA,
        lidar_sweeps_path(bag_id, chunk_id),
    )

    cfg = ComponentConfig()
    deskew_chunk(cfg, bag_id, chunk_id)

    # World NPZ should contain a ground_mask (Patchwork++ ran).
    world = np.load(local_path(lidar_world_path(bag_id, chunk_id, 0)))
    assert "ground_mask" in world
    assert world["ground_mask"].sum() > 1000  # most ground points detected
    world_xyz = np.column_stack([world["x"], world["y"], world["z"]])
    _write_static_map_covering_all(bag_id, chunk_id, world_xyz)

    result = process_chunk(cfg, bag_id, chunk_id)
    assert result.status == "ok"
    # Ground past Patchwork++'s first zone (12.125 m here) stays out of the grid,
    # and is the road around it, out to the corners of the plane.
    r = np.hypot(
        world_xyz[:, 0] - world["origin"][0], world_xyz[:, 1] - world["origin"][1]
    )
    near = r < cfg.patchwork.inner_zone_m
    assert result.n_ground == int((world["ground_mask"] & near).sum()) > 500
    assert result.n_beyond_inner_zone == int((world["ground_mask"] & ~near).sum())
    # One pose alone has no height to go by.
    assert result.n_far_road_cells == 0
    _write_poses(bag_id, chunk_id, [0.0, 0.01])
    result = process_chunk(cfg, bag_id, chunk_id)
    far = ground_artifact.read(bag_id, chunk_id, with_measured=True).far_road
    assert result.n_far_road_cells == len(far) > 300
    np.testing.assert_allclose(far[:, 2], -1.8, atol=0.15)
    assert np.hypot(far[:, 0], far[:, 1]).max() > 20


def _road(cx: float, cy: float, half: float, step: float = 0.2) -> np.ndarray:
    g = np.arange(-half, half + 1e-9, step)
    x, y = np.meshgrid(cx + g, cy + g)
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def test_patchwork_inner_zone_is_its_first_zone_boundary():
    """Patchwork++'s min_range_z2_ = (7 min_range + max_range) / 8."""
    assert PatchworkParams(min_range=1.0, max_range=90.0).inner_zone_m == 12.125
    assert PatchworkParams(min_range=2.7, max_range=80.0).inner_zone_m == 12.3625


def _rect(cx: float, cy: float, length: float, width: float) -> np.ndarray:
    return np.array([cx, cy]) + 0.5 * np.array(
        [[-length, -width], [length, -width], [length, width], [-length, width]]
    )


def test_a_trucks_side_seen_from_afar_is_never_the_road(tmp_env):
    """A parked truck: the near sweep sees the road around it but never under
    it; a sweep 30 m away labels a line of returns along its side, 3 m up, as
    ground (Patchwork++ runs no height check past its first zone). That sweep
    may show the road it sees, but its line connects to no road, so nothing
    under the truck may come from it, whoever asks (nuScenes 0061:
    label_refinement boxes 3 m up)."""
    bag_id, chunk_id = "bag_g_truck", "chunk0"
    near = _road(0.0, 0.0, 8.0)
    under_truck = (np.abs(near[:, 0] - 10.0) <= 1.0) & (np.abs(near[:, 1]) <= 1.0)
    near = near[~under_truck]
    line = np.column_stack([np.arange(9.2, 10.81, 0.1), np.zeros(17), np.full(17, 3.0)])
    far_road = _road(40.0, 0.0, 8.0)
    # Road the far sweep sees from past its first zone, up to the truck.
    between = _road(20.0, 0.0, 6.0)
    between = between[between[:, 0] > 11.0]
    far = np.concatenate([far_road, between, line])
    _write_world_sweep_with_mask(
        bag_id, chunk_id, 0, near, np.ones(len(near), bool), origin=(0.0, 0.0, 1.8)
    )
    _write_world_sweep_with_mask(
        bag_id, chunk_id, 1, far, np.ones(len(far), bool), origin=(40.0, 0.0, 1.8)
    )
    _write_proc_index(bag_id, chunk_id, [0, 1])
    _write_static_map_covering_all(bag_id, chunk_id, np.concatenate([near, far]))

    result = process_chunk(ComponentConfig(), bag_id, chunk_id)
    assert result.status == "ok"
    grid = ground_artifact.read(bag_id, chunk_id, with_measured=True)
    assert abs(float(grid.height_at(np.array([[10.0, 0.0]]))[0])) < 0.05
    assert result.n_beyond_inner_zone == len(line) + len(between)
    # The line is among the returns asked about, and is what was left out.
    assert np.abs(grid.far_road[:, 2]).max() < 1e-6
    assert grid.road_under(_rect(10.0, 0.0, 1.6, 0.8), far=True) is None
    assert grid.road_under(_rect(20.0, 0.0, 4.0, 2.0), far=True) == pytest.approx(0)
    assert result.n_ground == len(near) + len(far_road)


def test_a_far_sweep_gives_each_cell_one_return_of_its_road():
    """The middle of the returns within a kerb of the lowest: neither the noise's
    lowest nor the bonnet over it."""
    road = np.array([[0.1, 0.1, z] for z in (0.04, 0.0, 0.02)])
    bonnet = np.array([[0.1, 0.2, z] for z in (0.9, 0.91, 0.92, 0.93)])
    other = np.array([[-0.1, 0.1, 1.0]])
    got = _one_per_cell(np.concatenate([bonnet, road, other]), 0.25)
    np.testing.assert_array_equal(got, [[-0.1, 0.1, 1.0], [0.1, 0.1, 0.02]])
    assert _one_per_cell(np.empty((0, 3)), 0.25).shape == (0, 3)


def test_the_far_road_leaves_the_near_one_as_it_was(tmp_env):
    """A hill at 4 %, seen near one sweep and from afar by another whose returns
    are 5 cm high. The grid is the same with and without the far sweep, and the
    far road holds only the cells the near sweep has nothing in."""
    near, far = _road(0.0, 0.0, 8.0), _road(8.0, 0.0, 12.0)
    for p in (near, far):
        p[:, 2] = 0.04 * p[:, 0]
    far[:, 2] += 0.05
    grids = []
    for chunk_id, sweeps in (("alone", [near]), ("both", [near, far])):
        for sid, xyz in enumerate(sweeps):
            _write_world_sweep_with_mask(
                "bag_g_far",
                chunk_id,
                sid,
                xyz,
                np.ones(len(xyz), bool),
                origin=(33.0 * sid, 0.0, 1.8),
            )
        _write_proc_index("bag_g_far", chunk_id, list(range(len(sweeps))))
        _write_static_map_covering_all("bag_g_far", chunk_id, near)
        process_chunk(ComponentConfig(), "bag_g_far", chunk_id)
        grids.append(ground_artifact.read("bag_g_far", chunk_id, with_measured=True))
    alone, both = grids
    for name in ("height_grid", "normal_grid", "grid_origin", "measured"):
        np.testing.assert_array_equal(getattr(alone, name), getattr(both, name))
    assert len(alone.far_road) == 0 < len(both.far_road)
    x, y, z = both.far_road.T
    # Cells of the same lattice, past the grid's edge or unseen inside it.
    cell = (both.far_road[:, :2] - both.grid_origin) / both.cell_size - 0.5
    np.testing.assert_allclose(cell, np.round(cell), atol=1e-6)
    ix, iy = np.round(cell).astype(int).T
    h, w = both.measured.shape
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    assert not both.measured[iy[inside], ix[inside]].any()
    np.testing.assert_allclose(z, 0.04 * x + 0.05, atol=0.01)
    # Nothing from further than far_road_m (35 m) from its own sensor.
    assert np.hypot(x - 33.0, y).max() <= 35.0 + both.cell_size


def test_poses_without_height_give_no_far_road(tmp_env, caplog):
    """nuScenes' z is 0 throughout: a place on a slope is at another height seen
    from further away, so only the near road is known."""
    bag_id, chunk_id = "bag_g_flat", "chunk0"
    near, far = _road(0.0, 0.0, 8.0), _road(14.0, 0.0, 6.0)
    for sid, xyz in enumerate((near, far)):
        _write_world_sweep_with_mask(
            bag_id,
            chunk_id,
            sid,
            xyz,
            np.ones(len(xyz), bool),
            origin=(33.0 * sid, 0.0, 1.8),
        )
    _write_proc_index(bag_id, chunk_id, [0, 1])
    _write_static_map_covering_all(bag_id, chunk_id, near)
    assert process_chunk(ComponentConfig(), bag_id, chunk_id).n_far_road_cells > 0
    _write_poses(bag_id, chunk_id, [1.5, 1.5, 1.5])
    with caplog.at_level("INFO"):
        result = process_chunk(ComponentConfig(), bag_id, chunk_id)
    assert result.n_far_road_cells == 0
    assert result.n_ground == len(near)
    assert "every pose has the same height" in caplog.text


def test_a_ground_mask_without_its_sensor_origin_raises(tmp_env):
    """Ground is kept by its distance to the sensor: a world sweep with a
    ground mask but no origin predates deskew writing one."""
    bag_id, chunk_id = "bag_g_no_origin", "chunk0"
    xyz = _road(0.0, 0.0, 2.0)
    _write_world_sweep_with_mask(
        bag_id, chunk_id, 0, xyz, np.ones(len(xyz), bool), origin=None
    )
    _write_proc_index(bag_id, chunk_id, [0])
    _write_static_map_covering_all(bag_id, chunk_id, xyz)
    with pytest.raises(ArtifactFormatError, match="origin"):
        process_chunk(ComponentConfig(), bag_id, chunk_id)


def _street(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """An exact road: level, then climbing at 8 % from x = 0, with a 0.15 m
    kerb at y = 5."""
    return np.maximum(x, 0.0) * 0.08 + 0.15 * (y > 5.0)


def test_the_grid_is_the_road_and_never_a_cars_roof(tmp_env):
    """Patchwork++ calls a car's bonnet and roof ground (level patches). One
    car is parked, so no return shows the road under it; another passed over
    road that is also seen without it. The grid has to be the exact road, the
    hill and the kerb included."""
    bag_id, chunk_id = "bag_g_roof", "chunk0"
    g = np.arange(-7.9, 8.0, 0.2)  # all within the first zone
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    road = np.column_stack([x, y, _street(x, y)])
    parked = (np.abs(x - 4.0) <= 2.2) & (np.abs(y + 3.0) <= 0.9)
    passing = (np.abs(x + 4.0) <= 2.2) & (np.abs(y - 1.0) <= 0.9)

    def top(on, cx):
        bonnet = x[on] - cx > 1.0
        return np.column_stack(
            [x[on], y[on], _street(x[on], y[on]) + np.where(bonnet, 0.9, 1.5)]
        )

    # The passing car's returns outnumber the road's two to one there.
    cars = np.concatenate([top(parked, 4.0), top(passing, -4.0), top(passing, -4.0)])
    xyz = np.concatenate([road[~parked], cars])
    _write_world_sweep_with_mask(
        bag_id, chunk_id, 0, xyz, np.ones(len(xyz), bool), origin=(0.0, 0.0, 1.8)
    )
    _write_proc_index(bag_id, chunk_id, [0])
    _write_static_map_covering_all(bag_id, chunk_id, xyz)

    result = process_chunk(ComponentConfig(), bag_id, chunk_id)
    grid = ground_artifact.read(bag_id, chunk_id, with_measured=True)
    seen = road[~parked]
    np.testing.assert_allclose(grid.height_at(seen), seen[:, 2], atol=0.04)
    assert result.n_off_road == len(cars)
    # Nobody saw the road under the parked car, and the grid says so.
    under = np.array([[3.0, -3.5], [5.0, -3.5], [5.0, -2.5], [3.0, -2.5]])
    assert not grid.measured_under(under)
    assert abs(float(grid.height_at(np.array([[4.0, -3.0]]))[0]) - 0.32) < 0.2


def test_a_street_seen_at_several_heights_keeps_every_return():
    """Pose drift over a chunk layers the street's returns: each is within a
    kerb of the next, the top is not within a kerb of the bottom. Dropping the
    top layers would pull the grid under the street."""
    x, y = (
        a.ravel() for a in np.meshgrid(np.arange(0.1, 4, 0.2), np.arange(0.1, 4, 0.2))
    )
    layers = [np.column_stack([x, y, np.full(x.size, z)]) for z in (0.0, 0.1, 0.2, 0.3)]
    roof = np.column_stack([x[:50], y[:50], np.full(50, 1.5)])
    xyz = np.concatenate([*layers, roof])
    kept = _on_the_road(xyz, np.zeros(len(xyz), int), 0.2)
    assert kept[: 4 * x.size].all()
    assert not kept[4 * x.size :].any()


def test_a_pose_jump_does_not_cost_the_shorter_side_of_the_road():
    """Poses that jump 1.4 m in height split the road in two. The vehicle
    drove both, so both are road; the car roof one sweep also saw is not."""
    y, x = (a.ravel() for a in np.mgrid[0.1:4:0.2, 0.1:10:0.2])
    before = np.column_stack([x, y, np.zeros(x.size)])
    after = np.column_stack([x[x < 4] + 10, y[x < 4], np.full((x < 4).sum(), 1.4)])
    roof = np.column_stack([x[x < 2] + 15, y[x < 2], np.full((x < 2).sum(), 2.9)])
    xyz = np.concatenate([before, after, roof])
    sweep = np.repeat([0, 1], [len(before), len(after) + len(roof)])
    kept = _on_the_road(xyz, sweep, 0.2)
    assert kept[: -len(roof)].all()
    assert not kept[-len(roof) :].any()
