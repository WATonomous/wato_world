"""A made-up drive past parked vehicles, written as the pipeline writes it: an
angle put into the calibration must come out again, and nothing else."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pytest

from wato_common.artifact_store import (
    chunks_index_path,
    lidar_proc_dir,
    lidar_proc_index_path,
    local_path,
    poses_path,
)
from wato_common.artifacts import (
    calibration,
    depth,
    detections_3d,
    frame_index,
    lidar_sweeps,
    masklets,
)
from wato_common.artifacts.calibration import Calibration, CameraCalibration
from wato_common.geometry import invert_se3
from wato_common.io.parquet_io import write_table
from wato_common.schemas import (
    CHUNK_SCHEMA,
    POSES_SCHEMA,
    PROCESSED_SWEEPS_SCHEMA,
    Box3D,
    FrameIndexRow,
    ProcessedSweepMeta,
)
from wato_semantic_lifting import camera_angles

BAG, CHUNK, CAM = "b", "0000", "CAM_LEFT"
W, H, F = 640, 400, 500.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
# Looking along ego +y: optical x = ego x, y = -ego z, z = ego y.
EGO_T_CAM = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
SPEED, STEP_S, FRAMES = 6.0, 0.2, 90


def _road(t_s: float) -> float:
    """How far the car has driven: 2 to 10 m/s. At one constant speed a late
    image and a pan look nearly alike."""
    return SPEED * t_s + 8.0 * np.sin(t_s / 2)


SIZE = (4.0, 0.6, 1.6)  # l along the road, w, h


def _vehicles() -> np.ndarray:
    """Centres of three rows of parked vehicles beside the road, each row
    higher than the one before it."""
    xs = np.arange(-6.0, SPEED * STEP_S * FRAMES + 6.0, 7.0)
    rows = [(9.0, -1.0, 0.0), (15.0, 1.0, 2.0), (24.0, 4.0, 4.5)]
    return np.array([(x + dx, y, z) for y, z, dx in rows for x in xs])


def _picture(cam_T_world, centres):
    """(depth map, vehicle index per pixel) of the vehicles' near faces."""
    far = np.full((H, W), 50.0, np.float32)
    who = np.full((H, W), -1)
    for k in np.argsort(-centres[:, 1]):
        x, y, z = centres[k]
        near = y - 0.4 * SIZE[1]
        corners = np.array(
            [[x + s * SIZE[0] / 2, near, z + s * SIZE[2] / 2] for s in (-1, 1)]
        )
        p = corners @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
        u, v = (
            np.sort(p[:, 0] / p[:, 2] * F + W / 2),
            np.sort(p[:, 1] / p[:, 2] * F + H / 2),
        )
        box = np.s_[
            max(int(np.ceil(v[0])), 0) : max(int(v[1]) + 1, 0),
            max(int(np.ceil(u[0])), 0) : max(int(u[1]) + 1, 0),
        ]
        far[box], who[box] = p[0, 2], k
    return far, who


@pytest.fixture(
    scope="module", params=[0.0, 0.03], ids=["on time", "images 30 ms late"]
)
def drive(request, tmp_path_factory):
    """The recording's artifact root; its images are stamped late by the param."""
    root = tmp_path_factory.mktemp("drive")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("ARTIFACT_ROOT_URI", f"file://{root}")
        _stage(late_s=request.param)
    return root


def _stage(late_s: float) -> None:
    ids = {"bag_id": BAG, "chunk_id": CHUNK}
    end = int((FRAMES + 5) * STEP_S * 1e9)
    span = {"t_start_ns": 0, "t_end_ns": end}
    span |= {"t_overlap_start_ns": 0, "t_overlap_end_ns": end}
    write_table([ids | span], CHUNK_SCHEMA, chunks_index_path(BAG))
    pose = dict(y=0.0, z=0.0, qx=0.0, qy=0.0, qz=0.0, qw=1.0, source="/odom")
    write_table(
        [
            ids
            | pose
            | dict(timestamp_ns=t, x=_road(t * 1e-9), valid=True)
            | dict(world_T_ego_flat=[0.0] * 16, interval_drop_reason=None)
            for t in range(0, end, 50_000_000)
        ],
        POSES_SCHEMA,
        poses_path(BAG, CHUNK),
    )
    camera = CameraCalibration(CAM, K, EGO_T_CAM, width=W, height=H)
    calibration.write(BAG, Calibration(cameras={CAM: camera}, lidars={}, version="v0"))
    os.makedirs(local_path(lidar_proc_dir(BAG, CHUNK)), exist_ok=True)

    rng = np.random.default_rng(0)
    centres = _vehicles()
    # Returns on every vehicle's near face, kept off its very edge.
    on_face = rng.uniform(-0.49, 0.49, (len(centres), 60, 2))
    returns = np.stack(
        [
            centres[:, None, 0] + on_face[..., 0] * SIZE[0],
            np.repeat(centres[:, 1:2] - 0.4 * SIZE[1], 60, 1),
            centres[:, None, 2] + on_face[..., 1] * SIZE[2],
        ],
        -1,
    ).reshape(-1, 3)
    index, sweeps, frames, boxes, seen = [], [], [], [], {}
    for s in range(FRAMES):
        t = int((s + 2) * STEP_S * 1e9)
        world_T_ego = np.eye(4)
        world_T_ego[0, 3] = _road(t * 1e-9)
        cam_T_world = invert_se3(world_T_ego @ EGO_T_CAM)
        far, who = _picture(cam_T_world, centres)
        depth.write_frame(
            BAG,
            CHUNK,
            CAM,
            s,
            depth.DepthFrame(far, 1.0, 0.0, 9, 9, 0.1, depth.FitStatus.OK),
        )
        for k in np.unique(who[who >= 0]):
            masklets.write_mask(BAG, CHUNK, f"m{k}", s, who == k)
            seen.setdefault(int(k), []).append(s)
        near = np.abs(returns[:, 0] - world_T_ego[0, 3]) < 25
        p = returns[near] @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
        u = np.round(p[:, :2] / p[:, 2:] * F + [W / 2, H / 2]).astype(int)
        inside = ((u >= 0) & (u < [W, H])).all(1)
        # The LiDAR doesn't see through the rows in front either.
        clear = np.ones(len(p), bool)
        clear[inside] = far[u[inside, 1], u[inside, 0]] >= p[inside, 2] - 0.5
        xyz = returns[near][clear]
        world = lidar_sweeps.write_world(
            BAG,
            CHUNK,
            s,
            lidar_sweeps.WorldSweep(*xyz.T, ground_mask=np.zeros(len(xyz), bool)),
        )
        dynamic = lidar_sweeps.write_dynamic_mask(
            BAG, CHUNK, s, np.zeros(len(xyz), bool)
        )
        sweeps.append(
            ProcessedSweepMeta(
                **ids,
                sweep_id=s,
                lidar_id="lidar",
                reference_timestamp_ns=t,
                n_points_total=len(xyz),
                n_points_static=len(xyz),
                n_points_dynamic=0,
                world_path=world,
                dynamic_mask_path=dynamic,
                has_intensity=False,
                deskewed=True,
            ).model_dump()
        )
        index.append(
            FrameIndexRow(
                **ids,
                frame_id=f"f{s}",
                sweep_id=s,
                lidar_id="lidar",
                lidar_path="",
                reference_timestamp_ns=t,
                cam_id=CAM,
                image_path=f"/img/{s:06d}.jpg",
                camera_seq=s,
                camera_timestamp_ns=t + int(late_s * 1e9),
                valid_camera=True,
                valid_pose=True,
            )
        )
        frames.append(
            detections_3d.DetectorFrame(s, s, t, "ok", None, (s,), 1, (t,), np.eye(4))
        )
        length, width, height = SIZE
        boxes += [
            detections_3d.Detection3D(
                f"d{s}_{k}", s, s, t, *centres[k], width, length, height, 0.0, 0.0, 0.0,
                0, "car", 0.9, *[0.0] * 9,
            )
            for k in np.flatnonzero(np.abs(centres[:, 0] - world_T_ego[0, 3]) < 25)
        ]  # fmt: skip
    write_table(sweeps, PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(BAG, CHUNK))
    frame_index.write(BAG, CHUNK, index)
    detections_3d.write(BAG, CHUNK, frames, boxes)
    masklets.write(
        BAG,
        CHUNK,
        [
            masklets.MaskletRecord(f"m{k}", CAM, "car", 0.9, tuple(s))
            for k, s in seen.items()
        ],
    )


@pytest.fixture
def measured(drive, monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{drive}")

    def run(error=(0.0, 0.0, 0.0)):
        """Measure with the camera turned by `error` from where it is."""
        cal = Calibration.load(BAG)
        turned = EGO_T_CAM.copy()
        turned[:3, :3] @= camera_angles.rotation(error)
        camera = replace(cal.camera(CAM), ego_T_cam=turned)
        path = tmp_path / "turned.json"
        path.write_text(json.dumps(replace(cal, cameras={CAM: camera}).to_dict()))
        out = tmp_path / "out"
        report = camera_angles.run(BAG, str(path), out_dir=str(out))
        return report["cameras"][CAM], out

    return run


def test_right_angles_are_left_alone(measured):
    result, out = measured()
    assert result["change"] == {}
    assert not (out / "calibration_candidate.json").exists()


@pytest.mark.parametrize("axis", camera_angles.AXES)
def test_a_turned_camera_is_turned_back(measured, axis):
    k = camera_angles.AXES.index(axis)
    error = np.zeros(3)
    error[k] = 1.5
    result, out = measured(error)
    assert set(result["change"]) == {axis}
    assert result["change"][axis] == pytest.approx(1.5, abs=0.2)
    candidate = calibration.Calibration.from_dict(
        json.loads((out / "calibration_candidate.json").read_text())
    )
    left = EGO_T_CAM[:3, :3].T @ candidate.camera(CAM).ego_T_cam[:3, :3]
    assert np.degrees(np.arccos((np.trace(left) - 1) / 2)) < 0.2
    assert np.array_equal(candidate.camera(CAM).K, K)
    assert np.array_equal(candidate.camera(CAM).ego_T_cam[:3, 3], EGO_T_CAM[:3, 3])


def test_interval_reaches_along_a_ridge():
    """Tilt and roll make up for each other: along that ridge the best roll
    differs by 4 deg from object to object, so its mean over 40 is known to
    +-1.2 deg, which is wider than the first box searched."""
    own = np.random.default_rng(0).normal(0, 4.0, 40)
    own -= own.mean()

    class Ridge:
        cam_id, half, turn_s, n = CAM, np.arange(40) % 2, 0.1, np.ones(40)

        def scores(self, params):
            tilt, pan, roll, late, own_late = params.T
            rest = (tilt + 0.3 * roll) ** 2 + pan**2 + late**2 + own_late**2
            return -rest[:, None] - 0.01 * (roll[:, None] - own) ** 2

        coarse = property(lambda self: self.scores(camera_angles._COARSE))

    params, refits = camera_angles.fit(Ridge(), camera_angles.AXES, np.ones(40))
    lo, hi = camera_angles.interval(refits)
    half_width = 1.96 * own.std() / np.sqrt(40)
    assert abs(params[2]) < 0.1 and abs(params[0]) < 0.05
    assert (hi[2] - lo[2]) / 2 == pytest.approx(half_width, rel=0.15)


def test_a_fit_that_does_not_settle_says_so(caplog):
    rng = np.random.default_rng(0)

    class Noise:
        cam_id, turn_s, n = CAM, 0.1, np.ones(4)
        coarse = np.zeros((len(camera_angles._COARSE), 4))

        def scores(self, params):
            return rng.normal(size=(len(params), 4))

    camera_angles.fit(Noise(), camera_angles.AXES, np.ones(4))
    assert f"{CAM}: a fit did not settle" in caplog.text


def test_the_number_of_workers_changes_no_digit(drive, monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{drive}")
    # As on a machine that sets nothing: run() itself must keep the math of a
    # camera to one thread, since how threads share it can move the last digits.
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    masks, _ = camera_angles.collect(BAG, Calibration.load(BAG))[CAM]
    two = {CAM: (masks, None), "CAM_TWIN": (masks, None)}
    monkeypatch.setattr(camera_angles, "collect", lambda *_: dict(two))
    alone, both = (
        camera_angles.run(BAG, out_dir=str(tmp_path), workers=n)["cameras"]
        for n in (1, 2)
    )
    assert alone == both
    assert alone[CAM] == alone["CAM_TWIN"]


def test_too_few_vehicles_give_no_number(measured, monkeypatch):
    monkeypatch.setattr(camera_angles, "MIN_OBJECTS", 1000)
    result, _ = measured((0.0, 1.5, 0.0))
    assert "not_enough" in result
    assert result["change"] == {}


def test_without_depth_maps_nothing_is_recommended(measured, monkeypatch):
    monkeypatch.setattr(depth, "count", lambda *_: 0)
    result, _ = measured((0.0, 1.5, 0.0))
    assert result["change"] == {}
    assert "no depth maps to check it" in result["axes"]["pan"]["why"]


def test_an_object_is_followed_by_its_own_motion():
    def box(x, y):
        return Box3D(cx=x, cy=y, cz=0, w=2, l=4, h=1.5, heading=0)

    driving = [(k * 0.1, box(k, 0), "a") for k in range(30)]
    parked = [(k * 0.1, box(15, 5), "b") for k in range(30) if k not in (12, 13)]
    glimpsed = [(0.0, box(90, 0), "c")]
    found = {t[0][1]: t for t in camera_angles.follow(driving + parked + glimpsed)}
    assert {name: len(track) for name, track in found.items()} == {"a": 30, "b": 28}
    assert np.allclose([v for v, _ in found["a"]], [10.0, 0.0])
    assert np.allclose([v for v, _ in found["b"]], 0.0)
