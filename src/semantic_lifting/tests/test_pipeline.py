"""End to end over one staged chunk: every upstream artifact semantic_lifting
reads, written in the format its producer writes."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pytest

from wato_common import made_from, manifest
from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    depth_2d_path,
    frame_index_path,
    lidar_proc_index_path,
    lidar_proc_dir,
    lidar_world_path,
    local_path,
    poses_path,
)
from wato_common.artifacts import (
    ArtifactFormatError,
    calibration,
    depth,
    frame_index,
    lidar_sweeps,
    lifted_candidates,
    lifted_labels,
    masklets,
)
from wato_common.artifacts.calibration import (
    Calibration,
    CameraCalibration,
    LidarCalibration,
)
from wato_common.io.parquet_io import write_table
from wato_common.schemas import (
    CHUNK_SCHEMA,
    POSES_SCHEMA,
    PROCESSED_SWEEPS_SCHEMA,
    FrameIndexRow,
    ProcessedSweepMeta,
)
from wato_semantic_lifting.config import ComponentConfig
from wato_semantic_lifting.pipeline import run

MS = 1_000_000
BAG, CHUNK, CAM, SEQ, SWEEP = "b", "0000", "CAM_FRONT", 7, 3
W, H = 64, 48
# Camera looking along ego +x: optical z = ego x, x = -ego y, y = -ego z.
EGO_T_CAM = [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
# World == ego (identity pose). Points 0-2 land inside the mask, 3 beside it,
# 4 behind the camera.
POINTS = np.array(
    [[10.0, 0.0, 0.0], [10.0, 0.5, 0.0], [10.0, -0.5, 0.2], [10.0, 3.0, 0.0],
     [-5.0, 0.0, 0.0]]
)  # fmt: skip


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _stage_chunk(
    cams: tuple[tuple[str, float], ...] = ((CAM, 0.8),),
    depth_m: float = 10.0,
    points: np.ndarray = POINTS,
    ground_mask: bool = True,
    ground: tuple[int, ...] = (),
    focal: float = 50.0,
    ring: np.ndarray | None = None,
) -> None:
    """One sweep of `points`; per (camera, det_score) one frame, all cameras
    looking along ego +x, a masklet m_<camera> over the pixels points 0-2 land
    on, and a depth map of depth_m everywhere (None: no depth artifact).
    The sweep's ground_mask marks the points in `ground` (ground_mask=False:
    the sweep has none). focal: the cameras',
    px. ring: the points', all one by default."""
    write_table(
        [
            {
                "bag_id": BAG,
                "chunk_id": CHUNK,
                "t_start_ns": 0,
                "t_end_ns": 200 * MS,
                "t_overlap_start_ns": 0,
                "t_overlap_end_ns": 200 * MS,
            }
        ],
        CHUNK_SCHEMA,
        chunks_index_path(BAG),
    )
    pose = {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
    write_table(
        [
            {
                "bag_id": BAG,
                "chunk_id": CHUNK,
                "timestamp_ns": t * MS,
                **pose,
                "world_T_ego_flat": np.eye(4).flatten().tolist(),
                "source": "/odom",
                "valid": True,
                "interval_drop_reason": None,
            }
            for t in (0, 200)
        ],
        POSES_SCHEMA,
        poses_path(BAG, CHUNK),
    )
    frame_index.write(
        BAG,
        CHUNK,
        [
            FrameIndexRow(
                frame_id=f"f{i}",
                bag_id=BAG,
                chunk_id=CHUNK,
                sweep_id=SWEEP,
                lidar_id="lidar_top",
                lidar_path="",
                reference_timestamp_ns=100 * MS,
                cam_id=cam,
                image_path=f"/img/{cam}/{SEQ:06d}.jpg",
                camera_seq=SEQ,
                camera_timestamp_ns=100 * MS,
                valid_camera=True,
                valid_pose=True,
            )
            for i, (cam, _) in enumerate(cams)
        ],
    )
    calibration.write(
        BAG,
        Calibration(
            cameras={
                cam: CameraCalibration(
                    cam_id=cam,
                    K=np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]]),
                    ego_T_cam=np.array(EGO_T_CAM, float),
                )
                for cam, _ in cams
            },
            lidars={"lidar_top": LidarCalibration("lidar_top", np.eye(4))},
        ),
    )

    os.makedirs(local_path(lidar_proc_dir(BAG, CHUNK)), exist_ok=True)
    is_ground = np.zeros(len(points), bool)
    is_ground[list(ground)] = True
    world_uri = lidar_sweeps.write_world(
        BAG,
        CHUNK,
        SWEEP,
        lidar_sweeps.WorldSweep(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            origin=np.zeros(3),
            ring=np.zeros(len(points), np.uint16) if ring is None else ring,
            ground_mask=is_ground if ground_mask else None,
        ),
    )
    mask_uri = lidar_sweeps.write_dynamic_mask(
        BAG, CHUNK, SWEEP, np.zeros(len(points), dtype=bool)
    )
    write_table(
        [
            ProcessedSweepMeta(
                bag_id=BAG,
                chunk_id=CHUNK,
                sweep_id=SWEEP,
                lidar_id="lidar_top",
                reference_timestamp_ns=100 * MS,
                n_points_total=len(points),
                n_points_static=len(points),
                n_points_dynamic=0,
                world_path=world_uri,
                dynamic_mask_path=mask_uri,
                has_intensity=False,
                deskewed=True,
            ).model_dump()
        ],
        PROCESSED_SWEEPS_SCHEMA,
        lidar_proc_index_path(BAG, CHUNK),
    )

    mask = np.zeros((H, W), dtype=bool)
    mask[16:33, 20:45] = True
    records = []
    for cam, det_score in cams:
        if depth_m is not None:
            depth.write_frame(
                BAG,
                CHUNK,
                cam,
                SEQ,
                depth.DepthFrame(
                    depth_m=np.full((H, W), depth_m, dtype=np.float16),
                    disp_scale=1.0,
                    disp_shift=0.0,
                    n_anchors=10,
                    n_inliers=10,
                    rmse_inliers_m=0.1,
                    fit_status=depth.FitStatus.OK,
                ),
            )
        masklets.write_mask(BAG, CHUNK, f"m_{cam}", SEQ, mask)
        records.append(
            masklets.MaskletRecord(
                masklet_id=f"m_{cam}",
                cam_id=cam,
                cls="vehicle",
                score=det_score,
                frames_present=(SEQ,),
                det_score=det_score,
            )
        )
    masklets.write(BAG, CHUNK, records)


def test_points_inside_a_mask_are_labeled():
    _stage_chunk()
    run(ComponentConfig(), bag_id=BAG)

    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.sweep_id == SWEEP
    assert stats.n_points_total == len(POINTS)
    assert stats.n_points_labeled == stats.n_points_in_any_mask == 3
    assert stats.n_points_failed_visibility == 0
    assert stats.n_cameras_used == 1

    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP, n_points=len(POINTS))
    assert labels.point_indices.tolist() == [0, 1, 2]
    assert labels.classes.tolist() == ["vehicle"] * 3
    assert labels.instance_ids.tolist() == [f"m_{CAM}"] * 3
    (inst,) = lifted_labels.read_instances(BAG, CHUNK)
    assert inst.masklet_ids == (f"m_{CAM}",) and inst.n_points_labeled == 3


def test_competing_mask_survives_lifting_even_when_it_wins_no_unique_labels():
    _stage_chunk()
    records = masklets.read(BAG, CHUNK)
    competitor = replace(records[0], masklet_id="competitor", det_score=0.2)
    # A smaller hypothesis covers the same physical returns as the larger
    # high-score mask. Neither area nor score can erase it before refinement.
    mask = np.zeros((H, W), bool)
    mask[20:27, 28:36] = True
    masklets.write_mask(BAG, CHUNK, competitor.masklet_id, SEQ, mask)
    masklets.write(BAG, CHUNK, records + [competitor])
    run(ComponentConfig(), bag_id=BAG)

    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP)
    assert labels.instance_ids.tolist() == [f"m_{CAM}"] * 3
    assert labels.n_supporting_cameras.tolist() == [1] * 3
    claims = lifted_candidates.read_sweep(BAG, CHUNK, SWEEP, n_points=len(POINTS))
    assert claims.point_indices.tolist() == [0, 0, 1, 1, 2, 2]
    assert set(claims.instance_ids) == {f"m_{CAM}", "competitor"}
    assert claims.confidences.tolist() == [1.0] * 6
    instances = {
        inst.instance_id: inst for inst in lifted_labels.read_instances(BAG, CHUNK)
    }
    assert set(instances) == {f"m_{CAM}", "competitor"}
    assert instances["competitor"].n_points_labeled == 3


def test_lifting_uses_the_calibrated_raw_image_distortion():
    # Optical x/z = .4. Brown k1=.5 gives xd=.432, u=53.6→pixel 54.
    # Ignoring distortion would hit pixel 52, which has no instance mask.
    _stage_chunk(points=np.array([[10.0, -4.0, 0.0]]))
    c = Calibration.load(BAG)
    cam = replace(
        c.camera(CAM), distortion=(0.5, 0, 0, 0, 0), distortion_model="plumb_bob"
    )
    calibration.write(BAG, replace(c, cameras={CAM: cam}))
    mask = np.zeros((H, W), bool)
    mask[24, 54] = True
    masklets.write_mask(BAG, CHUNK, f"m_{CAM}", SEQ, mask)
    run(ComponentConfig(), bag_id=BAG)
    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP)
    assert labels.point_indices.tolist() == [0]


def test_points_behind_a_nearer_surface_take_no_label():
    """The mask covers points 0-2, but the depth map has a surface at 5 m in
    front of them (10 m): the mask belongs to that surface, not to them."""
    _stage_chunk(depth_m=5.0)
    run(ComponentConfig(), bag_id=BAG)

    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.n_points_in_any_mask == 3
    assert stats.n_points_labeled == 0
    assert stats.n_points_failed_visibility == 3
    assert lifted_labels.read_sweep(BAG, CHUNK, SWEEP).point_indices.size == 0
    assert lifted_candidates.read_sweep(BAG, CHUNK, SWEEP).point_indices.size == 0


def test_points_behind_a_nearer_lidar_return_take_no_label():
    """A return at 5 m on point 0's line of sight hides points 0-2 (10 m) from
    the camera, though the depth map (10 m everywhere) doesn't show it."""
    near = np.vstack([POINTS, [[5.0, 0.0, 0.0]]])
    _stage_chunk(points=near)
    run(ComponentConfig(), bag_id=BAG)
    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP, n_points=len(near))
    assert labels.point_indices.tolist() == [5]


def test_the_window_is_as_wide_as_the_sweeps_beam_step():
    """A return of a car at 50 m, and one of a pole at 10 m, 8 px beside it. At 0.4
    degrees a beam (7.2 px) the pole could reach there unseen, so the car's
    return counts as hidden. At 0.2 (3.6 px) it could not, so it is seen. The
    step is the one of the returns behind the camera."""
    focal = 1030.0
    points = np.array([[50.0, 0.0, 0.0], [10.0, -8 * 10 / focal, 0.0]])
    found = {}
    for step in (0.4, 0.2):
        a = np.radians(np.arange(120, 240, step))
        behind = 20 * np.column_stack([np.cos(a), np.sin(a), 0 * a])
        _stage_chunk(
            points=np.vstack([points, behind]),
            depth_m=60.0,
            focal=focal,
            ring=np.array([1, 1] + [0] * len(a), np.uint16),
        )
        run(ComponentConfig(), bag_id=BAG, force=True)
        labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP)
        found[step] = labels.point_indices.tolist()
    assert found == {0.4: [1], 0.2: [0, 1]}


def test_a_return_outside_every_mask_still_hides_points_inside_one():
    """Point 0 (20 m) lands just inside the mask's left edge (pixel 21); a
    return at 5 m lands one z-buffer cell to its left (pixel 15), outside the
    mask. It hides point 0 all the same: an occluder needs no label, so the
    z-buffer holds every projected return. The depth map (30 m everywhere)
    is behind both."""
    points = np.array([[20.0, 4.4, 0.0], [5.0, 1.7, 0.0]])
    _stage_chunk(points=points, depth_m=30.0)
    run(ComponentConfig(), bag_id=BAG)

    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.n_points_in_any_mask == 1
    assert stats.n_points_failed_visibility == 1
    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP, n_points=len(points))
    assert labels.point_indices.size == 0


def test_a_far_depth_map_surface_does_not_occlude():
    """The depth map puts a surface at 20 m in front of points 0-2 (40 m).
    Past the map's trusted range that is its own error, not an object, and no
    LiDAR return is in front of them."""
    far = POINTS.copy()
    far[:4] *= 4.0  # same pixels, four times as far
    _stage_chunk(points=far, depth_m=20.0)
    run(ComponentConfig(), bag_id=BAG)
    assert lifted_labels.read_sweep(BAG, CHUNK, SWEEP).point_indices.tolist() == [
        0,
        1,
        2,
    ]


def test_ground_inside_a_mask_takes_no_label():
    """Point 2 lands inside the mask but is Patchwork++ ground: a mask reaching
    past an object's lower edge, or covering the road, doesn't make the road
    its class. It isn't a visibility failure either: it was never a candidate."""
    _stage_chunk(ground=(2,))
    run(ComponentConfig(), bag_id=BAG)

    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.n_points_in_any_mask == stats.n_points_labeled == 2
    assert stats.n_points_failed_visibility == 0
    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP, n_points=len(POINTS))
    assert labels.point_indices.tolist() == [0, 1]


def test_a_sweep_without_a_ground_mask_stops_the_run():
    _stage_chunk(ground_mask=False)
    with pytest.raises(ArtifactFormatError, match="ground_mask"):
        run(ComponentConfig(), bag_id=BAG)


def test_a_sweep_without_rings_stops_the_run():
    """Nothing says how far apart its beams are."""
    _stage_chunk()
    world = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK).world(SWEEP)
    lidar_sweeps.write_world(BAG, CHUNK, SWEEP, replace(world, ring=None))
    with pytest.raises(ArtifactFormatError, match="no ring"):
        run(ComponentConfig(), bag_id=BAG)


def test_two_cameras_on_one_object_agree():
    _stage_chunk(cams=(("CAM_A", 0.6), ("CAM_B", 0.9)))
    run(ComponentConfig(), bag_id=BAG)

    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP)
    # Too little evidence to merge (3 shared points < min_shared_points): the
    # higher-scoring camera's masklet names the points.
    assert labels.instance_ids.tolist() == ["m_CAM_B"] * 3
    assert labels.confidences.tolist() == [1.0] * 3
    assert labels.n_supporting_cameras.tolist() == [2] * 3
    assert labels.n_disagreeing_cameras.tolist() == [0] * 3
    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.n_cameras_used == 2 and stats.n_points_disagreement == 0


def test_one_objects_masklets_merge_into_one_instance():
    _stage_chunk(cams=(("CAM_B", 0.9), ("CAM_A", 0.6)))
    cfg = ComponentConfig()
    cfg.instances.min_shared_points = 3
    run(cfg, bag_id=BAG)

    labels = lifted_labels.read_sweep(BAG, CHUNK, SWEEP)
    assert labels.instance_ids.tolist() == ["m_CAM_A"] * 3  # the smaller id
    (inst,) = lifted_labels.read_instances(BAG, CHUNK)
    assert inst.instance_id == "m_CAM_A" and inst.cls == "vehicle"
    assert inst.masklet_ids == ("m_CAM_A", "m_CAM_B")
    assert inst.cam_ids == ("CAM_A", "CAM_B")
    assert (inst.n_points_labeled, inst.n_sweeps) == (3, 1)


def test_a_car_one_camera_tracks_twice_and_another_calls_a_truck_is_one_instance():
    _stage_chunk(cams=(("CAM_A", 0.9), ("CAM_B", 0.4)))
    a, b = (
        replace(r, cls=cls)
        for r, cls in zip(masklets.read(BAG, CHUNK), ("car", "truck"))
    )
    again = replace(a, masklet_id="m_CAM_A2", det_score=0.5)
    masklets.write_mask(
        BAG,
        CHUNK,
        again.masklet_id,
        SEQ,
        masklets.read_mask(BAG, CHUNK, "m_CAM_A", SEQ),
    )
    masklets.write(BAG, CHUNK, [a, b, again])
    cfg = ComponentConfig()
    cfg.instances.min_shared_points = 3
    run(cfg, bag_id=BAG)

    (inst,) = lifted_labels.read_instances(BAG, CHUNK)
    assert inst.cls == "car" and inst.n_points_labeled == 3
    assert inst.masklet_ids == ("m_CAM_A", "m_CAM_A2", "m_CAM_B")
    claims = lifted_candidates.read_sweep(BAG, CHUNK, SWEEP, n_points=len(POINTS))
    assert claims.point_indices.tolist() == [0, 1, 2]
    assert claims.confidences.tolist() == [1.0] * 3


def _drop_depth(cam):
    os.remove(local_path(depth_2d_path(BAG, CHUNK, cam, SEQ)))


def test_a_frame_without_depth_is_skipped():
    """One camera's fit failed; the other's frame is lifted."""
    _stage_chunk(cams=(("CAM_A", 0.8), ("CAM_B", 0.8)))
    _drop_depth("CAM_B")
    run(ComponentConfig(), bag_id=BAG)
    (stats,) = lifted_labels.read_stats(BAG, CHUNK)
    assert stats.n_cameras_used == 1 and stats.n_points_labeled == 3


def test_masks_without_any_depth_stop_the_run():
    """It used to write a chunk with no instances and call it done."""
    _stage_chunk(depth_m=None)
    with pytest.raises(FileNotFoundError, match="perception_2d depth --bag b"):
        run(ComponentConfig(), bag_id=BAG)
    assert not lifted_labels.exists(BAG, CHUNK)


def _perceived(**extra):
    manifest.write(
        component="perception_2d",
        bag_id=BAG,
        chunk_id=CHUNK,
        extra=extra,
        filename=manifest.component_manifest_name("perception_2d"),
    )


def test_depth_maps_lost_since_the_depth_pass_stop_the_run():
    _stage_chunk(cams=(("CAM_A", 0.8), ("CAM_B", 0.8)))
    _drop_depth("CAM_B")
    _perceived(**{depth.MAPS_WRITTEN: {"CAM_A": 1, "CAM_B": 1}})
    with pytest.raises(FileNotFoundError, match="CAM_B.*0 of 1"):
        run(ComponentConfig(), bag_id=BAG)
    # As many as the pass wrote: CAM_B's fit failed.
    _perceived(**{depth.MAPS_WRITTEN: {"CAM_A": 1, "CAM_B": 0}})
    run(ComponentConfig(), bag_id=BAG)


def test_labels_made_from_other_masks_are_not_reused():
    _stage_chunk()
    _perceived(
        **made_from.record("perception_2d", BAG, CHUNK, {"masks": made_from.Recipe({})})
    )
    run(ComponentConfig(), bag_id=BAG)
    run(ComponentConfig(), bag_id=BAG)
    _perceived(
        **made_from.record("perception_2d", BAG, CHUNK, {"masks": made_from.Recipe({})})
    )
    with pytest.raises(made_from.OutdatedOutputsError, match="masks has changed"):
        run(ComponentConfig(), bag_id=BAG)


def test_a_missing_world_sweep_stops_the_run():
    _stage_chunk()
    os.remove(local_path(lidar_world_path(BAG, CHUNK, SWEEP)))
    with pytest.raises(FileNotFoundError):
        run(ComponentConfig(), bag_id=BAG)
    assert not lifted_labels.exists(BAG, CHUNK)


def test_each_chunk_gets_a_manifest_of_its_inputs_and_outputs():
    _stage_chunk()
    run(ComponentConfig(), bag_id=BAG)
    path = os.path.join(
        os.path.dirname(local_path(frame_index_path(BAG, CHUNK))),
        "manifest_semantic_lifting.json",
    )
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    assert manifest["component"] == "semantic_lifting"
    assert manifest["inputs"]["frame_index"]["sha256"]
    assert manifest["inputs"]["manifest_perception_2d"]["present"] is False
    assert set(manifest["outputs"]) == {
        "lifted_labels",
        "lifted_candidates",
        "lifted_instances",
        "lifted_stats",
    }


def test_complete_chunks_are_skipped_unless_forced(monkeypatch):
    _stage_chunk()
    run(ComponentConfig(), bag_id=BAG)
    import wato_semantic_lifting.pipeline as pipeline

    calls = []
    monkeypatch.setattr(pipeline, "_process_chunk", lambda *a: calls.append(a))
    run(ComponentConfig(), bag_id=BAG)
    assert calls == []
    run(ComponentConfig(), bag_id=BAG, force=True)
    assert len(calls) == 1


def _frustum() -> list[tuple[int, str]]:
    c = lifted_candidates.read_sweep(BAG, CHUNK, SWEEP)
    return sorted(
        zip(c.frustum_point_indices.tolist(), c.frustum_instance_ids.tolist())
    )


def test_frustum_holds_hidden_points_the_claims_leave_out():
    """A return at 5 m on point 0's line of sight hides points 0-2: they are
    no claims, but they are in the mask's rectangle, so in its frustum."""
    near = np.vstack([POINTS, [[5.0, 0.0, 0.0]]])
    _stage_chunk(points=near)
    run(ComponentConfig(), bag_id=BAG)
    claims = lifted_candidates.read_sweep(BAG, CHUNK, SWEEP, n_points=len(near))
    assert claims.point_indices.tolist() == [5]
    # Point 3 lies beside the rectangle, point 4 behind the camera.
    assert _frustum() == [(i, f"m_{CAM}") for i in (0, 1, 2, 5)]


def test_frustum_is_the_rectangle_not_the_mask():
    """Point 0's pixel is a hole in the mask: no claim, still in the frustum."""
    _stage_chunk()
    mask = np.zeros((H, W), bool)
    mask[16:33, 20:45] = True
    mask[23:26, 31:34] = False  # around point 0's pixel (32, 24) only
    masklets.write_mask(BAG, CHUNK, f"m_{CAM}", SEQ, mask)
    run(ComponentConfig(), bag_id=BAG)
    claims = lifted_candidates.read_sweep(BAG, CHUNK, SWEEP)
    assert claims.point_indices.tolist() == [1, 2]
    assert _frustum() == [(i, f"m_{CAM}") for i in (0, 1, 2)]


def test_ground_never_enters_the_frustum():
    _stage_chunk(ground=(1,))
    run(ComponentConfig(), bag_id=BAG)
    assert _frustum() == [(0, f"m_{CAM}"), (2, f"m_{CAM}")]


def test_merged_masklets_share_one_frustum_row_per_point():
    _stage_chunk(cams=(("CAM_A", 0.8), ("CAM_B", 0.6)))
    cfg = ComponentConfig()
    cfg.instances.min_shared_points = 3
    run(cfg, bag_id=BAG)
    assert _frustum() == [(i, "m_CAM_A") for i in (0, 1, 2)]


def test_an_instance_without_claims_has_no_frustum():
    """A nearer depth-map surface hides every point: no instance is listed,
    so no frustum rows either."""
    _stage_chunk(depth_m=5.0)
    run(ComponentConfig(), bag_id=BAG)
    assert lifted_labels.read_instances(BAG, CHUNK) == []
    assert _frustum() == []


def test_a_frame_without_depth_records_no_frustum():
    _stage_chunk(cams=(("CAM_A", 0.8), ("CAM_B", 0.8)))
    _drop_depth("CAM_B")
    run(ComponentConfig(), bag_id=BAG)
    assert {name for _, name in _frustum()} == {"m_CAM_A"}
    (instance,) = lifted_labels.read_instances(BAG, CHUNK)
    assert instance.masklet_ids == ("m_CAM_A",)


def test_a_record_that_cannot_be_saved_fails_the_run():
    """The outputs are written; without the record nothing says what made them."""
    _stage_chunk()
    blocked = local_path(f"{chunk_root(BAG, CHUNK)}/manifest_semantic_lifting.json.tmp")
    os.makedirs(blocked)
    with pytest.raises(
        RuntimeError, match="manifest_semantic_lifting.json.*IsADirectoryError"
    ):
        run(ComponentConfig(), bag_id=BAG)
    os.rmdir(blocked)
    with pytest.raises(made_from.OutdatedOutputsError, match="left no manifest"):
        run(ComponentConfig(), bag_id=BAG)
