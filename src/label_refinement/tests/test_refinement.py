"""label_refinement's per-track refinement, and the pipeline on staged chunks.

Staged scene, one LiDAR, 10 frames at 10 Hz, ego at the origin, ground at z 0
(as one chunk, or as two sharing frame 5):
  P  a parked 4.4 x 1.8 m car at (10, 5); each frame sees one face of it
     (its rear in the first half, its left side in the second), so each
     frame's box covers that face only; its rows carry masklet m0, whose
     lifted instance claims those returns
  M  a 4.4 x 1.8 m car driving +x at 10 m/s along y = -6; each frame sees its
     near (left) side, 0.3 m deep
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    lidar_proc_dir,
    lidar_proc_index_path,
    lidar_sweep_path,
    lidar_sweeps_path,
    local_path,
    poses_path,
    tracks_path,
)
from wato_common.artifacts import (
    detections_3d,
    ground,
    lidar_sweeps,
    lifted_candidates,
    lifted_labels,
    refined_labels,
    tracks,
)
from wato_common.artifacts.detector_box import DetectorBox
from wato_common.artifacts.tracks import TrackFrame, TrackSummary
from wato_common.geometry.objects import ClassSizeGate
from wato_common.io.parquet_io import write_table
from wato_common import made_from, manifest
from wato_common.made_from import OutdatedOutputsError
from wato_common.schemas import (
    LIDAR_SWEEPS_SCHEMA,
    POSES_SCHEMA,
    PROCESSED_SWEEPS_SCHEMA,
    Box3D,
    ProcessedSweepMeta,
)
from wato_common.tracking import fit_bev_box, points_in_box
from wato_label_refinement import noise, pipeline, refine
from wato_label_refinement.config import (
    ComponentConfig,
    EstimateConfig,
    MovingConfig,
    ParkedConfig,
    SlfConfig,
)
from wato_label_refinement.pipeline import gather, run

BAG, CHUNK = "b", "0000"
MS = 1_000_000
N = 10
PHASE3 = ComponentConfig(slf=SlfConfig(enabled=False))
NOISE_FILE = str(Path(__file__).parents[1] / "config" / "noise.wato.yaml")


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _face(x0, x1, y0, y1, seed, n=60):
    rng = np.random.default_rng(seed)
    return rng.uniform([x0, y0, 0.3], [x1, y1, 1.5], size=(n, 3))


def _parked_face(k):
    # Rear face (x 7.8-8.1) first, then the left side (y 5.6-5.9).
    if k < N // 2:
        return _face(7.8, 8.1, 4.1, 5.9, k)
    return _face(7.8, 12.2, 5.6, 5.9, k)


def _mover_face(k):
    x = -10.0 + k  # 10 m/s at 10 Hz
    return _face(x - 2.2, x + 2.2, -5.4, -5.1, 100 + k)


def _t(k):
    return (100 + 100 * k) * MS


def _stage_claims(chunk, sid, claims):
    """semantic_lifting's lifted candidates of one sweep: {instance: point
    indices it claims}, each inside its own frustum."""
    idx = np.concatenate(list(claims.values())).astype(np.int32)
    ids = np.concatenate([np.full(len(v), k) for k, v in claims.items()])
    lifted_candidates.write_sweep(
        BAG,
        chunk,
        sid,
        lifted_candidates.SweepCandidates(
            idx, ids, np.full(len(idx), 0.9, np.float32), idx, ids
        ),
    )


def _stage_raw(chunk, sid, stamp_ns, xyz, t=1e-9):
    """The raw sweep of a sensor at the origin, and its lidar_sweeps row. Its
    returns were fired t (s) after its stamp: all but at it."""
    at = local_path(lidar_sweep_path(BAG, chunk, "lidar_top", sid))
    os.makedirs(os.path.dirname(at), exist_ok=True)
    t = np.broadcast_to(np.asarray(t, float), len(xyz))
    uri = lidar_sweeps.write_raw(
        BAG, chunk, "lidar_top", sid, lidar_sweeps.RawSweep(*xyz.T, t_offset_us=t)
    )
    return dict(
        bag_id=BAG, chunk_id=chunk, lidar_id="lidar_top", sweep_id=sid, lidar_path=uri,
        header_timestamp_ns=stamp_ns, record_timestamp_ns=stamp_ns, num_points=len(xyz),
        has_ring=False, has_intensity=False, has_point_time=True,
    )  # fmt: skip


def _record_clock(chunk):
    """lidar_preprocessing's manifest, as far as it says how sweeps are timed."""
    settings = {
        "sensor_model.profile": "vlp32c",
        "header_stamp_at": "sweep_end",
        "synthesize_per_point_times": True,
        "point_time_unit": "seconds",
        "filter_nonfinite_points": True,
        "remove_close_m": 0.0,
        "points_at_stamp": False,
    }
    name = manifest.component_manifest_name("lidar_preprocessing")
    with open(local_path(f"{chunk_root(BAG, chunk)}/{name}"), "w") as fh:
        made = {"outputs": {"run_id": "1", "settings": settings}}
        json.dump({"made_from": made}, fh)


def _road(z):
    """A ground return in every cell of the staged grid."""
    x, y = np.meshgrid(np.arange(-48.75, 50, 2.5), np.arange(-48.75, 50, 2.5))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def _stage_chunk(
    chunk, ks, owned, ground_z=0.0, masklets=False, neighbour=False, measured=True
):
    """Chunk `chunk` sees frames ks (its sweeps numbered from 0); returns its
    track frames, owned where owned(k). measured: ground returns cover the grid,
    else only its corner did and the rest is filled from there. neighbour: another parked car's right
    side 0.2 m beside P's left (y 6.1-6.4), no track's and no lift's."""
    os.makedirs(local_path(lidar_proc_dir(BAG, chunk)), exist_ok=True)
    normals = np.zeros((40, 40, 3), np.float32)
    normals[..., 2] = 1.0
    ground.write(
        BAG,
        chunk,
        ground.GroundGrid(
            np.full((40, 40), ground_z, np.float32),
            normals,
            np.array([-50.0, -50.0]),
            2.5,
        ),
        _road(ground_z) if measured else np.array([[-49.0, -49.0, ground_z]]),
    )
    meta, frames, raw = [], [], []
    for sid, k in enumerate(ks):
        p, m = _parked_face(k), _mover_face(k)
        near = [_face(7.8, 12.2, 6.1, 6.4, 200 + k)] if neighbour else []
        xyz = np.concatenate([p, m, *near])
        uri = lidar_sweeps.write_world(
            BAG,
            chunk,
            sid,
            lidar_sweeps.WorldSweep(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                origin=np.zeros(3),
                ground_mask=np.zeros(len(xyz), bool),
            ),
        )
        raw.append(_stage_raw(chunk, sid, _t(k), xyz))
        _stage_claims(chunk, sid, {"m0": np.arange(len(p))})
        meta.append(
            ProcessedSweepMeta(
                bag_id=BAG,
                chunk_id=chunk,
                sweep_id=sid,
                lidar_id="lidar_top",
                frame_id=sid,
                reference_timestamp_ns=_t(k),
                n_points_total=len(xyz),
                n_points_static=len(xyz),
                n_points_dynamic=0,
                world_path=uri,
                dynamic_mask_path=lidar_sweeps.write_dynamic_mask(
                    BAG, chunk, sid, np.zeros(len(xyz), bool)
                ),
                has_intensity=False,
                deskewed=True,
            ).model_dump()
        )
        for tid, pts in (("0000-0", p), ("0000-1", m)):
            b = fit_bev_box(pts)
            frames.append(
                TrackFrame(
                    track_id=tid,
                    chunk_id=chunk,
                    sweep_id=sid,
                    reference_timestamp_ns=_t(k),
                    proposal_id=f"fused-{sid:06d}-{tid[-1]}",
                    cx=b.cx,
                    cy=b.cy,
                    cz=b.cz,
                    w=b.w,
                    l=b.l,
                    h=b.h,
                    heading=b.heading,
                    cls="car",
                    score=0.5,
                    owned=owned(tid, k),
                    confident=True,
                    supporting_cam_ids=("CAM_A",) if masklets else (),
                    # The parked car is a lift; the mover only with masklets.
                    supporting_masklet_ids=(
                        (f"m{tid[-1]}",) if masklets or tid == "0000-0" else ()
                    ),
                )
            )
    write_table(meta, PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(BAG, chunk))
    write_table(raw, LIDAR_SWEEPS_SCHEMA, lidar_sweeps_path(BAG, chunk))
    _record_clock(chunk)
    lifted_labels.write_instances(
        BAG,
        chunk,
        [
            lifted_labels.LiftedInstance(
                f"m{i}", "car", (f"m{i}",), ("CAM_A",), 60 * len(ks), len(ks)
            )
            for i in "01"
        ],
    )
    write_table(
        [
            dict(
                bag_id=BAG,
                chunk_id=chunk,
                timestamp_ns=t * MS,
                x=0.0,
                y=0.0,
                z=0.0,
                qx=0.0,
                qy=0.0,
                qz=0.0,
                qw=1.0,
                world_T_ego_flat=np.eye(4).flatten().tolist(),
                source="/odom",
                valid=True,
                interval_drop_reason=None,
            )
            for t in (0, 2000)
        ],
        POSES_SCHEMA,
        poses_path(BAG, chunk),
    )
    return frames


def _write_tracks(frames):
    def summary(tid, state):
        return TrackSummary(
            track_id=tid,
            n_frames=N,
            first_timestamp_ns=_t(0),
            last_timestamp_ns=_t(N - 1),
            motion_state=state,
            cls="car",
            n_strong=N,
            n_confident=N,
            frac_two_source=0.0,
            frac_lidar_mos=0.0,
            net_displacement_m=0.0,
            centre_var_m2=0.0,
            median_points=60.0,
        )

    tracks.write(
        BAG, frames, [summary("0000-0", "parked"), summary("0000-1", "moving")]
    )


def _stage():
    # The mover's last frame is another chunk's to label.
    _write_tracks(
        _stage_chunk(CHUNK, range(N), lambda tid, k: tid == "0000-0" or k < N - 1)
    )


def _stage_two_chunks():
    # Chunk 0000 sees frames 0-5, chunk 0001 frames 5-9 (as its sweeps 0-4),
    # standing on ground 0.5 m higher; 0001 labels frame 5 on.
    _write_tracks(
        _stage_chunk("0000", range(6), lambda tid, k: k < 5)
        + _stage_chunk("0001", range(5, N), lambda tid, k: True, ground_z=0.5)
    )


def test_parked_car_gets_one_box_from_every_frames_points():
    _stage()
    run(PHASE3, bag_id=BAG)
    out = refined_labels.read(BAG)
    parked = [b for b in out if b.track_id == "0000-0"]
    assert len(parked) == N and len({(b.cx, b.cy) for b in parked}) == 1
    p = parked[0]
    assert p.size_source == "aggregate" and not p.heading_directed
    # Rear and side together give the car's footprint, not one face.
    assert p.l == pytest.approx(4.4, abs=0.3) and p.w == pytest.approx(1.8, abs=0.3)
    assert (p.cx, p.cy) == pytest.approx((10.0, 5.0), abs=0.3)
    assert p.cz - p.h / 2 == pytest.approx(0.0, abs=1e-6)  # down to the ground


def test_moving_car_gets_one_size_its_heading_and_its_far_side_back():
    _stage()
    run(PHASE3, bag_id=BAG)
    moving = sorted(
        (b for b in refined_labels.read(BAG) if b.track_id == "0000-1"),
        key=lambda b: b.sweep_id,
    )
    assert [b.owned for b in moving] == [True] * (N - 1) + [False]
    assert all(
        b.heading_directed and b.heading == pytest.approx(0.0, abs=0.05) for b in moving
    )
    # Every box is as long as the car. No frame saw more than the 0.3 m-deep
    # side, so the width is that and the box stays on the points.
    assert all(b.l == pytest.approx(4.4, abs=0.3) for b in moving)
    m = moving[N // 2]
    assert m.cx == pytest.approx(-10.0 + N // 2, abs=0.3)
    assert (m.cy - m.w / 2, m.cy + m.w / 2) == pytest.approx((-5.4, -5.1), abs=0.1)
    assert m.residual_smoothness is not None and m.residual_smoothness < 0.2


def test_a_track_across_two_chunks_is_refined_whole():
    _stage_two_chunks()
    run(PHASE3, bag_id=BAG)
    out = refined_labels.read(BAG)
    parked = [b for b in out if b.track_id == "0000-0"]
    # Every row, both chunks' copies of frame 5 included, gets one box: the
    # rear seen by chunk 0000 and the side by 0001 make one footprint.
    assert len(parked) == N + 1 and len({(b.cx, b.cy, b.cz) for b in parked}) == 1
    assert parked[0].l == pytest.approx(4.4, abs=0.3)
    assert parked[0].w == pytest.approx(1.8, abs=0.3)
    moving = [b for b in out if b.track_id == "0000-1"]
    assert len({(b.w, b.l, b.h) for b in moving}) == 1
    at5 = [b for b in moving if b.reference_timestamp_ns == _t(5)]
    assert sorted((b.chunk_id, b.owned) for b in at5) == [
        ("0000", False),
        ("0001", True),
    ]
    assert at5[0].cx == at5[1].cx and at5[0].cz == at5[1].cz
    # Each frame sits on its own chunk's ground.
    bottom = {b.chunk_id: b.cz - b.h / 2 for b in moving if b.owned}
    assert bottom == pytest.approx({"0000": 0.0, "0001": 0.5}, abs=1e-6)


def test_boxes_off_the_measured_ground_keep_their_own_bottoms():
    # The grid says 3 m everywhere, from one return in its far corner.
    _write_tracks(
        _stage_chunk(CHUNK, range(N), lambda tid, k: True, ground_z=3.0, measured=False)
    )
    run(PHASE3, bag_id=BAG)
    observed = {(f.track_id, f.sweep_id): f.cz - f.h / 2 for f in tracks.read(BAG)[0]}
    out = refined_labels.read(BAG)
    assert {b.size_source for b in out} == {"aggregate", "percentile"}
    for b in out:
        assert b.cz - b.h / 2 == pytest.approx(
            observed[(b.track_id, b.sweep_id)], abs=0.1
        )


# A camera at the ego, 1.5 m up, looking at the mover's side (bearing ~243°).
CAM_POS = np.array([0.0, 0.0, 1.5])
CAM_K = np.array([[300.0, 0.0, 600.0], [0.0, 300.0, 400.0], [0.0, 0.0, 1.0]])
CAM_W, CAM_H = 1200, 800


def _ego_T_cam():
    z = np.array([-0.5, -1.0, 0.0]) / math.sqrt(1.25)
    y = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = CAM_POS
    return t


def _true_box(tid, k):
    if tid == "0000-0":
        return np.array([7.8, 3.2, 0.0]), np.array([12.2, 6.8, 1.5])  # parked
    x = -10.0 + k
    return np.array([x - 2.2, -6.9, 0.0]), np.array([x + 2.2, -5.1, 1.5])


def _stage_camera():
    from wato_common.artifacts import calibration, frame_index, masklets
    from wato_common.artifacts.calibration import (
        Calibration,
        CameraCalibration,
        LidarCalibration,
    )
    from wato_common.schemas import FrameIndexRow

    calibration.write(
        BAG,
        Calibration(
            cameras={
                "CAM_A": CameraCalibration(
                    "CAM_A", CAM_K, _ego_T_cam(), width=CAM_W, height=CAM_H
                )
            },
            lidars={"lidar_top": LidarCalibration("lidar_top", np.eye(4))},
        ),
    )
    frame_index.write(
        BAG,
        CHUNK,
        [
            FrameIndexRow(
                frame_id=f"{k}",
                bag_id=BAG,
                chunk_id=CHUNK,
                sweep_id=k,
                lidar_id="lidar_top",
                lidar_path="",
                reference_timestamp_ns=_t(k),
                cam_id="CAM_A",
                image_path=f"/img/{k:06d}.jpg",
                camera_seq=k,
                camera_timestamp_ns=_t(k),
                valid_camera=True,
                valid_pose=True,
            )
            for k in range(N)
        ],
    )
    # Each car's silhouette, every pixel's ray tested against its true box.
    uu, vv = np.meshgrid(np.arange(CAM_W) + 0.5, np.arange(CAM_H) + 0.5)
    d = (
        np.stack(
            [
                (uu - CAM_K[0, 2]) / CAM_K[0, 0],
                (vv - CAM_K[1, 2]) / CAM_K[1, 1],
                np.ones_like(uu),
            ],
            -1,
        )
        @ _ego_T_cam()[:3, :3].T
    )
    for tid in ("0000-0", "0000-1"):
        for k in range(N):
            lo, hi = _true_box(tid, k)
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (lo - CAM_POS) / d, (hi - CAM_POS) / d
            near = np.nanmax(np.minimum(t1, t2), -1)
            far = np.nanmin(np.maximum(t1, t2), -1)
            masklets.write_mask(
                BAG, CHUNK, f"m{tid[-1]}", k, far >= np.maximum(near, 0)
            )
    masklets.write(
        BAG,
        CHUNK,
        [
            masklets.MaskletRecord(f"m{i}", "CAM_A", "car", 0.9, tuple(range(N)))
            for i in "01"
        ],
    )


def test_slf_gives_the_mover_the_width_its_lidar_never_saw():
    _write_tracks(_stage_chunk(CHUNK, range(N), lambda tid, k: True, masklets=True))
    _stage_camera()
    run(ComponentConfig(slf=SlfConfig(enabled=True)), bag_id=BAG)
    moving = [b for b in refined_labels.read(BAG) if b.track_id == "0000-1"]
    m = moving[N // 2]
    # Phase 3 left it 0.3 m wide (no frame saw more than the near side).
    assert m.size_source == "slf"
    assert m.w == pytest.approx(1.8, abs=0.4) and m.l == pytest.approx(4.4, abs=0.5)
    # Still on its near side's points, grown away from the ego.
    assert m.cy + m.w / 2 == pytest.approx(-5.1, abs=0.25)
    assert m.residual_silhouette is not None and m.residual_silhouette < 0.3


def test_anchored_centre_extends_away_from_the_ego():
    # Observed: the rear face of a car ahead (x 9.9-10.1, y -0.9-0.9); ego at
    # the origin. A 4 m box keeps the face and grows away: centre x = 11.9.
    face = Box3D(cx=10.0, cy=0.0, cz=0.75, w=0.2, l=1.8, heading=math.pi / 2, h=1.5)
    c = refine.anchored_centre(face, 4.0, 1.8, 0.0, (0.0, 0.0))
    assert c == pytest.approx((11.9, 0.0), abs=1e-6)
    # Ego on the far side: it grows the other way.
    c = refine.anchored_centre(face, 4.0, 1.8, 0.0, (20.0, 0.0))
    assert c == pytest.approx((8.1, 0.0), abs=1e-6)


def test_local_linear_recovers_a_constant_velocity():
    t = np.linspace(0, 2, 21)
    xy = np.column_stack([3.0 * t, -1.0 * t]) + np.random.default_rng(0).normal(
        0, 0.02, (21, 2)
    )
    fitted, vel, _ = refine.local_linear(t, xy, 1.0)
    assert np.allclose(vel[5:-5], [3.0, -1.0], atol=0.15)
    assert np.abs(fitted - np.column_stack([3.0 * t, -t])).max() < 0.05


def test_too_few_points_leave_a_parked_track_to_the_moving_path():
    assert refine.refine_parked(np.zeros((5, 3)), None, ParkedConfig()) is None


def _grid(z, measured_x_below):
    """1 m cells over x, y in [-10, 40), all at height z, with ground returns
    only at x < measured_x_below."""
    measured = np.zeros((50, 50), bool)
    measured[:, : measured_x_below + 10] = True
    normals = np.zeros((50, 50, 3), np.float32)
    normals[..., 2] = 1.0
    return ground.GroundGrid(
        np.full((50, 50), z, np.float32),
        normals,
        np.array([-10.0, -10.0]),
        1.0,
        measured,
    )


def test_a_moving_track_leaves_the_grid_where_its_ground_was_not_measured():
    """A car driving 0 -> 30 m uphill, the ground measured up to x = 10: the
    grid's 0 m past there is the last measured cell's, so the box follows the
    track's own bottoms, which its smoothing takes the noise out of."""
    n = 61
    t = np.arange(n) * 0.1
    x = 5.0 * t
    road = 0.1 * x
    noise = np.random.default_rng(5).normal(0, 0.1, n)
    boxes = [
        Box3D(cx=xi, cy=0, cz=r + e + 0.75, w=1.8, l=4.0, h=1.5, heading=0.0)
        for xi, r, e in zip(x, road, noise)
    ]
    r = refine.refine_moving(
        (t * 1e9).astype(np.int64),
        boxes,
        np.full(n, 50),
        np.zeros((n, 2)),
        [_grid(0.0, 10)] * n,
        MovingConfig(),
    )
    bottom = np.array([b.cz - b.h / 2 for b in r.boxes])
    # Measured ground under some of its 4 m footprint, then none.
    np.testing.assert_allclose(bottom[x < 11.5], 0.0, atol=1e-6)
    far = x > 12.5
    assert np.abs(bottom[far] - road[far]).max() < 0.15
    assert np.std(bottom[far] - road[far]) < 0.6 * np.std(noise[far])


def test_an_untrusted_frames_bottom_comes_from_the_trusted_ones():
    boxes = [
        Box3D(cx=0, cy=0, cz=0.75, w=1.8, l=4.0, h=1.5, heading=0.0) for _ in range(10)
    ]
    boxes[5] = replace(boxes[5], cz=4.0)  # boxed on a wall
    trusted = np.arange(10) != 5
    r = refine.refine_moving(
        np.arange(10) * 100 * MS,
        boxes,
        np.full(10, 50),
        np.zeros((10, 2)),
        [None] * 10,
        MovingConfig(),
        trusted=trusted,
    )
    assert [b.cz - b.h / 2 for b in r.boxes] == pytest.approx([0.0] * 10, abs=1e-6)


@pytest.mark.parametrize("measured_x_below,bottom", [(30, -1.0), (5, 0.3)])
def test_a_parked_box_is_lowered_only_to_measured_ground(measured_x_below, bottom):
    rng = np.random.default_rng(6)
    pts = rng.uniform([18.0, -0.9, 0.3], [22.0, 0.9, 1.5], (600, 3))
    box = refine.refine_parked(pts, _grid(-1.0, measured_x_below), ParkedConfig())
    assert box.cz - box.h / 2 == pytest.approx(bottom, abs=0.05)
    assert box.cz + box.h / 2 == pytest.approx(1.5, abs=0.05)


def test_size_is_a_high_percentile_of_the_densest_frames():
    boxes = [
        Box3D(cx=float(i), cy=0, cz=0.8, w=1.0, l=2.0 + 0.2 * i, h=1.5, heading=0.0)
        for i in range(10)
    ]
    n_points = np.arange(10)  # later frames are denser and longer
    r = refine.refine_moving(
        np.arange(10) * 100 * MS,
        boxes,
        n_points,
        np.zeros((10, 2)),
        [None] * 10,
        MovingConfig(),
    )
    lengths = [2.0 + 0.2 * i for i in range(5, 10)]
    assert r.boxes[0].l == pytest.approx(np.percentile(lengths, 90))
    assert len({b.l for b in r.boxes}) == 1


def test_a_stray_frame_does_not_stretch_a_parked_car():
    """Each frame's points inside its own box, merged: one frame whose box
    took a neighbour parked 3.5 m away adds the neighbour's points, which
    don't chain to the car, so the car's box keeps its width."""
    rng = np.random.default_rng(4)

    def surface(cx, cy, n=400):
        """A 4.4 x 1.8 m car's sides and roof, connected as its returns are."""
        u = rng.uniform(-2.2, 2.2, n)
        side = np.column_stack(
            [u, rng.choice([-0.9, 0.9], n), rng.uniform(0.2, 1.5, n)]
        )
        roof = np.column_stack([u, rng.uniform(-0.9, 0.9, n), np.full(n, 1.5)])
        return np.vstack([side, roof]) + [cx, cy, 0.0]

    # The neighbour, seen in one frame, has fewer distinct points than the car.
    xyz = np.vstack([surface(10.0, 5.0), surface(10.0, 8.5, n=150)])
    car = Box3D(cx=10.0, cy=5.0, cz=0.8, w=1.8, l=4.4, h=1.5, heading=0.0)
    stray = Box3D(cx=10.0, cy=8.5, cz=0.8, w=1.8, l=4.4, h=1.5, heading=0.0)
    cfg = ParkedConfig()
    crops = [xyz[points_in_box(xyz, b, cfg.box_margin_m)] for b in [car] * 9 + [stray]]
    box = refine.refine_parked(np.concatenate(crops), None, cfg)
    assert box.cy == pytest.approx(5.0, abs=0.1)
    assert box.w == pytest.approx(1.8, abs=0.1)


def test_velocity_standard_error_measures_the_centres_jitter():
    t = np.linspace(0, 2, 41)
    line = np.column_stack([1.0 * t, np.zeros_like(t)])
    _, _, exact = refine.local_linear(t, line, 1.0)
    assert np.all(exact[1:-1] < 1e-9)
    noisy = line + np.random.default_rng(1).normal(0, 0.3, line.shape)
    _, _, se = refine.local_linear(t, noisy, 1.0)
    # sigma / sqrt(sum dt^2) for the 21 samples 0.05 s apart within ±0.5 s.
    dt = np.linspace(-0.5, 0.5, 21)
    assert np.median(se) == pytest.approx(0.3 / np.sqrt(np.sum(dt**2)), rel=0.1)
    _, _, two = refine.local_linear(np.array([0.0, 0.1]), line[:2], 1.0)
    assert np.all(np.isinf(two))


def _jittering(n, speed_mps, jitter_m, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.05
    return t, [
        Box3D(
            cx=float(speed_mps * ti + rng.normal(0, jitter_m)),
            cy=float(rng.normal(0, jitter_m)),
            cz=0.75,
            w=1.8,
            l=4.5,
            h=1.5,
            heading=0.0,
        )
        for ti in t
    ]


@pytest.mark.parametrize("z,expect_directed", [(0.0, True), (3.0, False)])
def test_a_parked_cars_jitter_gives_no_heading_once_judged_against_its_noise(
    z, expect_directed
):
    """A parked car whose visible faces change jitters its box centre; the
    local fit's speed then passes heading_min_speed_mps at many frames."""
    t, boxes = _jittering(80, 0.0, 0.3, 2)
    cfg = MovingConfig(heading_speed_z=z)
    r = refine.refine_moving(
        (t * 1e9).astype(np.int64),
        boxes,
        np.full(80, 50),
        np.zeros((80, 2)),
        [None] * 80,
        cfg,
    )
    assert any(r.heading_directed) is expect_directed


def test_a_slow_real_mover_keeps_its_velocity_heading():
    t, boxes = _jittering(80, 1.0, 0.05, 3)
    cfg = MovingConfig(heading_speed_z=3.0)
    r = refine.refine_moving(
        (t * 1e9).astype(np.int64),
        boxes,
        np.full(80, 50),
        np.zeros((80, 2)),
        [None] * 80,
        cfg,
    )
    assert np.mean(r.heading_directed) > 0.9
    assert np.median([abs(b.heading) for b in r.boxes]) < np.radians(5)


def _drive(t, xy, heading, jitter_m=0.02, seed=0):
    """A track's observed boxes at times t (s): centres xy (N, 2) plus
    jitter, each box at its own (one-face fit) heading."""
    rng = np.random.default_rng(seed)
    return [
        Box3D(
            cx=float(x + rng.normal(0, jitter_m)),
            cy=float(y + rng.normal(0, jitter_m)),
            cz=0.75,
            w=1.8,
            l=4.5,
            h=1.5,
            heading=float(h),
        )
        for (x, y), h in zip(xy, heading)
    ]


def _refine_path(t, boxes):
    n = len(boxes)
    return refine.refine_moving(
        (t * 1e9).astype(np.int64),
        boxes,
        np.full(n, 50),
        np.zeros((n, 2)),
        [None] * n,
        MovingConfig(),
    )


def _off_deg(boxes, heading):
    return np.degrees(
        np.abs([math.remainder(b.heading - heading, 2 * math.pi) for b in boxes])
    )


def test_a_stop_holds_the_heading_through_it():
    """A car driving -x stops for 4 s, its boxes there fit length and width
    swapped, then drives on: every frame keeps the direction it drives, front
    included, instead of switching to the boxes' heading at the stop."""
    t = np.arange(80) * 0.1
    x = np.where(t < 2, -5 * t, np.where(t < 6, -10.0, -10 - 5 * (t - 6)))
    still = (t >= 2) & (t < 6)
    r = _refine_path(
        t, _drive(t, np.column_stack([x, 0 * t]), np.where(still, math.pi / 2, 0.0))
    )
    assert all(r.heading_directed)
    assert _off_deg(r.boxes, math.pi).max() < 3


def test_a_reversing_car_keeps_its_front():
    """Forward 3 s, a stop, then 1.5 s in reverse: the reverse's velocity
    points backwards, but the car's front stays the one it drove towards."""
    t = np.arange(55) * 0.1
    x = np.where(t < 3, 3 * t, np.where(t < 4, 9.0, 9 - (t - 4)))
    r = _refine_path(t, _drive(t, np.column_stack([x, 0 * t]), np.zeros_like(t)))
    assert all(r.heading_directed)
    # Not turned round; the 1 m/s reverse's own velocity noise is a few degrees.
    assert _off_deg(r.boxes, 0.0).max() < 10


def test_a_car_pulling_away_has_that_heading_while_parked():
    """Parked 3 s (its boxes' heading 90° off), then it drives off at 0.3 rad:
    a car turns only while it moves, so its parked frames take that heading."""
    t = np.arange(50) * 0.1
    s = np.where(t < 3, 0.0, 4 * (t - 3))
    xy = np.column_stack([s * math.cos(0.3), s * math.sin(0.3)])
    r = _refine_path(t, _drive(t, xy, np.where(t < 3, 0.3 + math.pi / 2, 0.3)))
    assert all(r.heading_directed)
    assert _off_deg(r.boxes, 0.3).max() < 3


def test_track_heading_interpolates_between_moving_frames():
    t = np.arange(30) * 0.1
    vel = np.zeros((30, 2))
    vel[:10] = [1.0, 0.0]
    vel[20:] = [0.0, 1.0]
    moving = np.zeros(30, bool)
    moving[:10] = moving[20:] = True
    h = refine.track_heading(t, vel, moving)
    assert h[:10] == pytest.approx(0.0)
    assert h[20:] == pytest.approx(math.pi / 2)
    assert h[10:20] == pytest.approx(np.interp(t[10:20], [0.9, 2.0], [0, math.pi / 2]))


def test_track_heading_takes_the_front_most_moving_frames_travel_towards():
    """Twelve frames travel -x and eight +x (a reversal): every frame takes
    the -x front, the one most of them travel towards."""
    t = np.arange(20) * 0.1
    vel = np.where((np.arange(20) < 12)[:, None], [[-1.0, 0.0]], [[1.0, 0.0]])
    h = refine.track_heading(t, vel, np.ones(20, bool))
    assert np.abs(np.cos(h) + 1).max() < 1e-9  # all -x, the majority's front


def test_frames_too_big_for_the_class_give_no_size():
    """Three bled frames, 40 m long and the densest (the bleed adds points),
    would set the 90th percentile; untrusted, the size is the car's."""
    boxes = [
        Box3D(cx=float(i), cy=0, cz=0.8, w=1.8, l=4.4, h=1.5, heading=0.0)
        for i in range(7)
    ] + [
        Box3D(cx=float(i), cy=0, cz=5.0, w=2.8, l=40.0, h=10.0, heading=0.0)
        for i in range(7, 10)
    ]
    args = (
        np.arange(10) * 100 * MS,
        boxes,
        np.arange(10),
        np.zeros((10, 2)),
        [None] * 10,
        MovingConfig(),
    )
    assert refine.refine_moving(*args, cls="car").boxes[0].l == pytest.approx(40.0)
    trusted = np.array([True] * 7 + [False] * 3)
    r = refine.refine_moving(*args, cls="car", trusted=trusted)
    assert {(b.l, b.w, b.h) for b in r.boxes} == {(4.4, 1.8, 1.5)}
    # No frame trusted: every frame still sizes the track.
    none = refine.refine_moving(*args, cls="car", trusted=np.zeros(10, bool))
    assert none.boxes[0].l == pytest.approx(40.0)


def test_a_parked_pool_too_big_for_its_class_is_left_to_the_moving_path():
    """A car's returns chained at 0.5 m onto a wall: the pool's largest group
    is car and wall, 15 m long, too long for a car or a truck."""
    rng = np.random.default_rng(5)
    car = rng.uniform([-2.2, -0.9, 0.2], [2.2, 0.9, 1.5], size=(300, 3))
    wall = np.column_stack(
        [np.linspace(-2.2, 12.8, 400), np.full(400, 1.1), rng.uniform(0.2, 3, 400)]
    )
    pool = np.vstack([car, wall])
    box = refine.refine_parked(pool, None, ParkedConfig(), "car")
    assert max(box.l, box.w) > 14.0  # off by default
    gated = ParkedConfig(size_gate=ClassSizeGate())
    assert refine.refine_parked(pool, None, gated, "car") is None
    # A bus may be that long; a truck may not.
    assert refine.refine_parked(pool, None, gated, "bus") is not None
    assert refine.refine_parked(pool, None, gated, "truck") is None


def test_a_neighbours_returns_in_the_grown_boxes_stay_out_of_the_parked_pool():
    _write_tracks(_stage_chunk(CHUNK, range(N), lambda tid, k: True, neighbour=True))
    frames, _ = tracks.read(BAG)
    args = (BAG, CHUNK, frames, {"0000-0"}, ParkedConfig().box_margin_m, None, 0.05)
    region = gather(*args, parked_points="region").pools["0000-0"][0]
    own = gather(*args).pools["0000-0"][0]
    # Every frame's box grown by the margin reaches the neighbour, 0.2 m away
    # (chained to the car at the 0.5 m cluster radius); its lift doesn't.
    assert (region[:, 1] > 6.0).any()
    assert not (own[:, 1] > 6.0).any()
    box = refine.refine_parked(own, None, ParkedConfig())
    assert box.w == pytest.approx(1.8, abs=0.15)
    assert refine.refine_parked(region, None, ParkedConfig()).w > 1.95


def test_what_moves_or_is_another_objects_is_no_part_of_a_parked_car():
    _write_tracks(_stage_chunk(CHUNK, range(N), lambda tid, k: True, masklets=True))
    frames, _ = tracks.read(BAG)
    args = (BAG, CHUNK, frames, {"0000-0"}, ParkedConfig().box_margin_m, None, 0.05)
    before = gather(*args, measured={"0000-0": "car"})
    n = {k: r.n for k, r in before.returns.items()}
    # Of P's 60 returns a frame, the mover's mask takes the first 10 as well,
    # and the next 10 move.
    own = np.arange(60)
    for sid in range(N):
        _stage_claims(CHUNK, sid, {"m0": own, "m1": own[:10]})
        moves = np.zeros(120, bool)
        moves[10:20] = True
        lidar_sweeps.write_dynamic_mask(BAG, CHUNK, sid, moves)
    for points in ("lifted", "region"):
        after = gather(
            *args, parked_points=points, measured={"0000-0": "car", "0000-1": "car"}
        )
        assert len(after.pools["0000-0"][0]) < 0.75 * len(before.pools["0000-0"][0])
        seen = {k: r.n for k, r in after.returns.items()}
        assert all(
            seen["0000-0", CHUNK, k] == n["0000-0", CHUNK, k] - 20 for k in range(N)
        )
        # They are only as much the mover's: its own returns are untouched.
        assert all(seen["0000-1", CHUNK, k] == 60 for k in range(N))


def test_untrusted_frames_add_no_points_to_the_parked_pool():
    from wato_label_refinement.pipeline import trusted_frames

    _stage()
    frames, _ = tracks.read(BAG)
    parked = [f for f in frames if f.track_id == "0000-0"]
    cfg = ComponentConfig(slf=SlfConfig(enabled=False), size_gate=ClassSizeGate())
    pool = gather(BAG, CHUNK, frames, {"0000-0"}, cfg.parked.box_margin_m, None, 0.05)
    one = gather(
        BAG,
        CHUNK,
        frames,
        {"0000-0"},
        cfg.parked.box_margin_m,
        None,
        0.05,
        untrusted={("0000-0", CHUNK, f.sweep_id) for f in parked[1:]},
    )
    assert 0 < len(one.pools["0000-0"][0]) < len(pool.pools["0000-0"][0])
    # trusted_frames: per frame against the track's class; all when none is.
    assert trusted_frames(cfg, parked, "car").all()
    huge = [replace(f, l=12.0) if i < 3 else f for i, f in enumerate(parked)]
    assert trusted_frames(cfg, huge, "car").tolist() == [False] * 3 + [True] * (
        len(parked) - 3
    )
    assert trusted_frames(cfg, huge, "bus").all()
    assert trusted_frames(cfg, huge[:3], "car").all()
    # Off by default: every frame is trusted.
    assert trusted_frames(PHASE3, huge, "car").all()


def _fence_track(untrusted):
    """A car driving +x at 5 m/s along y = 0, 30 frames at 10 Hz; the
    `untrusted` frames' boxes lie on a fence 3 m to its side, 0.1 m thin
    (a lift no LiDAR segment backs, boxed on the fence in front of it)."""
    boxes = [
        Box3D(cx=0.5 * i, cy=-3.0, cz=0.8, w=0.1, l=1.2, h=1.6, heading=0.0)
        if i in untrusted
        else Box3D(cx=0.5 * i, cy=0.0, cz=0.8, w=1.8, l=4.4, h=1.5, heading=0.0)
        for i in range(30)
    ]
    trusted = np.array([i not in untrusted for i in range(30)])
    args = (
        np.arange(30) * 100 * MS,
        boxes,
        np.full(30, 50),
        np.column_stack([np.arange(30) * 0.5, np.full(30, -20.0)]),
        [None] * 30,
        MovingConfig(),
    )
    return args, trusted


def test_untrusted_frames_between_trusted_ones_take_the_tracks_path():
    gap = set(range(10, 20))
    args, trusted = _fence_track(gap)
    r = refine.refine_moving(*args, cls="car", trusted=trusted)
    assert {(b.l, b.w, b.h) for b in r.boxes} == {(4.4, 1.8, 1.5)}
    for i in gap:
        assert r.boxes[i].cy == pytest.approx(0.0, abs=1e-6)
        assert r.boxes[i].cx == pytest.approx(r.boxes[9].cx + 0.5 * (i - 9), abs=0.05)
        assert math.cos(r.boxes[i].heading) == pytest.approx(1.0)
        assert r.velocity[i] == pytest.approx([5.0, 0.0], abs=1e-6)
    # Every frame trusted: the fence frames pull the path towards the fence.
    all_in = refine.refine_moving(*args, cls="car")
    assert min(b.cy for b in all_in.boxes) < -1.0


def test_untrusted_frames_after_the_last_trusted_one_keep_their_own_centre():
    """No motion model bounds an extrapolation: a tail frame keeps its own
    anchored centre, but with the track's size and heading."""
    tail = set(range(25, 30))
    args, trusted = _fence_track(tail)
    r = refine.refine_moving(*args, cls="car", trusted=trusted)
    assert {(b.l, b.w, b.h) for b in r.boxes} == {(4.4, 1.8, 1.5)}
    assert all(math.cos(b.heading) == pytest.approx(1.0) for b in r.boxes)
    assert r.boxes[29].cy < -2.0
    assert r.boxes[20].cy == pytest.approx(0.0, abs=1e-6)


def test_frames_without_lidar_evidence_are_untrusted():
    from wato_label_refinement.pipeline import trusted_frames

    _stage()
    frames, _ = tracks.read(BAG)
    parked = [f for f in frames if f.track_id == "0000-0"]
    some = [replace(f, confident=i % 2 == 0) for i, f in enumerate(parked)]
    assert trusted_frames(PHASE3, some, "car").tolist() == [
        i % 2 == 0 for i in range(len(parked))
    ]
    off = ComponentConfig(slf=SlfConfig(enabled=False))
    off.frames.confident_only = False
    assert trusted_frames(off, some, "car").all()
    # A track with no confident frame (confirmation off) uses every frame.
    none = [replace(f, confident=False) for f in parked]
    assert trusted_frames(PHASE3, none, "car").all()


def test_labels_made_with_other_settings_are_not_reused():
    _stage()
    run(PHASE3, bag_id=BAG)
    other = PHASE3.model_copy(deep=True)
    other.slf.max_views += 1  # SLF is off
    run(other, bag_id=BAG)
    other.moving.size_percentile = 80.0
    with pytest.raises(OutdatedOutputsError, match="size_percentile was 90.0"):
        run(other, bag_id=BAG)


ESTIMATED = PHASE3.model_copy(
    update={
        "estimate": EstimateConfig(
            enabled=True, outlines=False, workers=1, noise=NOISE_FILE
        )
    }
)


def _with_detector(f, k):
    """The mover's frame with the detector's whole-car box beside it."""
    return replace(
        f,
        detector=DetectorBox(
            source="fusion_detector",
            id=f"d{k}",
            cx=-10.0 + k,
            cy=-6.0,
            cz=0.8,
            w=1.8,
            l=4.4,
            h=1.6,
            heading=0.0,
            vx=10.0,
            vy=0.0,
            cls="car",
            score=0.9,
        ),
    )


def _mover_and_parked(frames):
    return [
        _with_detector(f, k) if f.track_id == "0000-1" else f
        for k, f in (
            (round((f.reference_timestamp_ns - _t(0)) / 1e8), f) for f in frames
        )
    ]


def test_the_estimate_replaces_the_movers_boxes_only():
    frames = _stage_chunk(CHUNK, range(N), lambda tid, k: True)
    _write_tracks(_mover_and_parked(frames))
    run(PHASE3, bag_id=BAG)
    before = {(b.track_id, b.sweep_id): b for b in refined_labels.read(BAG)}
    run(ESTIMATED, bag_id=BAG, force=True)
    after = {(b.track_id, b.sweep_id): b for b in refined_labels.read(BAG)}
    assert after.keys() == before.keys()
    for (tid, k), b in after.items():
        if tid == "0000-0":  # parked, from its pooled points
            assert b == before[(tid, k)]
            continue
        assert b.size_source == "estimate" and b.heading_directed
        assert b.heading == pytest.approx(0.0, abs=0.1)
        assert b.cx == pytest.approx(-10.0 + k, abs=0.4)
        # The returns saw 0.3 m of its width; the detector all of it.
        assert b.w > before[(tid, k)].w + 0.5


def test_a_parked_car_the_detector_saw_is_estimated_at_one_place():
    frames = _stage_chunk(CHUNK, range(N), lambda tid, k: True)
    parked = DetectorBox(
        source="fusion_detector", id="p", cx=10.05, cy=4.95, cz=0.8, w=1.85, l=4.45,
        h=1.6, heading=math.pi, vx=0.0, vy=0.0, cls="car", score=0.9,
    )  # fmt: skip
    _write_tracks(
        [
            replace(f, detector=parked) if f.track_id == "0000-0" else f
            for f in _mover_and_parked(frames)
        ]
    )
    run(ESTIMATED, bag_id=BAG)
    boxes = [b for b in refined_labels.read(BAG) if b.track_id == "0000-0"]
    b = boxes[0]
    assert len({(x.cx, x.cy, x.l, x.w, x.h, x.heading) for x in boxes}) == 1
    # Its bottom is each frame's own; in a world that holds still it hardly moves.
    assert np.ptp([x.cz - x.h / 2 for x in boxes]) < 0.05
    assert b.size_source == "estimate" and not b.heading_directed
    assert (b.cx, b.cy) == pytest.approx((10.0, 5.0), abs=0.15)
    assert (b.l, b.w) == pytest.approx((4.4, 1.8), abs=0.2)
    assert b.heading == pytest.approx(0.0, abs=0.05)


def test_returns_are_timed_when_they_were_fired():
    # The laser passed the mover 40 ms before each sweep's stamp.
    frames = _stage_chunk(CHUNK, range(N), lambda tid, k: True)
    for sid in range(N):
        xyz = np.concatenate([_parked_face(sid), _mover_face(sid)])
        _stage_raw(CHUNK, sid, _t(sid), xyz, np.repeat([-0.01, -0.04], 60))
    g = gather(
        BAG, CHUNK, frames, set(), 0.3, "lidar_top", 0.05, measured={"0000-1": "car"}
    )
    assert len(g.returns) == N
    for key, r in g.returns.items():
        assert g.passed[key] == pytest.approx(-0.04) == pytest.approx(r.t)
        np.testing.assert_allclose(r.hull[:, 2], -0.04)
    for key, (b,) in g.beams.items():
        assert key[0] == "0000-1" and 0 < b.on.sum() <= g.returns[key].n
        np.testing.assert_allclose(b.t[b.on], -0.04, rtol=1e-6)


@pytest.mark.parametrize("lost", ["record", "raw sweep"])
def test_without_the_returns_times_there_is_no_estimate(lost):
    frames = _stage_chunk(CHUNK, range(N), lambda tid, k: True)
    _write_tracks(_mover_and_parked(frames))
    if lost == "record":
        name = manifest.component_manifest_name("lidar_preprocessing")
        os.remove(local_path(f"{chunk_root(BAG, CHUNK)}/{name}"))
    else:
        os.remove(local_path(lidar_sweep_path(BAG, CHUNK, "lidar_top", 3)))
    with pytest.raises((ValueError, FileNotFoundError), match="re-run"):
        run(ESTIMATED, bag_id=BAG)


def test_a_track_without_a_detector_box_is_not_estimated():
    _stage()
    run(PHASE3, bag_id=BAG)
    before = refined_labels.read(BAG)
    run(ESTIMATED, bag_id=BAG, force=True)
    assert refined_labels.read(BAG) == before


@pytest.mark.parametrize("points", ["lifted", "region"])
def test_an_estimate_made_before_a_lifting_rerun_is_not_reused(points):
    """It leaves out what other objects claim, whichever returns a parked
    track's own box is fit to."""

    def rerun_lifting():
        made = {made_from.OUTPUTS: made_from.Recipe({})}
        path = f"{chunk_root(BAG, CHUNK)}/manifest_semantic_lifting.json"
        record = made_from.record("semantic_lifting", BAG, CHUNK, made)
        manifest.save(local_path(path), record)

    _stage()
    cfg = ESTIMATED.model_copy(deep=True)
    cfg.parked.points = points
    rerun_lifting()
    run(cfg, bag_id=BAG)
    run(cfg, bag_id=BAG)
    rerun_lifting()
    with pytest.raises(OutdatedOutputsError, match="semantic_lifting"):
        run(cfg, bag_id=BAG)


@pytest.mark.parametrize("path", [None, "/nowhere.yaml"])
def test_a_run_without_measured_noise_stops_at_once(path, monkeypatch):
    _stage()
    cfg = ESTIMATED.model_copy(deep=True)
    cfg.estimate.noise = path
    monkeypatch.setattr(pipeline, "load_bag", None)  # nothing is read before
    with pytest.raises(noise.NoiseValuesError, match="measure-noise"):
        run(cfg, bag_id=BAG)
    assert not refined_labels.exists(BAG)


def test_labels_made_with_other_noise_values_are_not_reused(tmp_path):
    _stage()
    cfg = ESTIMATED.model_copy(deep=True)
    mine = tmp_path / "mine.yaml"
    mine.write_text(Path(NOISE_FILE).read_text())
    run(cfg, bag_id=BAG)
    cfg.estimate.noise = str(mine)
    run(cfg, bag_id=BAG)  # the same values under another name
    mine.write_text(mine.read_text().replace("returns_seen: 0.", "returns_seen: 1."))
    with pytest.raises(OutdatedOutputsError, match="noise values"):
        run(cfg, bag_id=BAG)


def test_measuring_leaves_out_every_instant_of_a_clip(tmp_path, monkeypatch):
    _write_tracks(
        _mover_and_parked(
            _stage_chunk("0000", range(6), lambda tid, k: k < 5)
            + _stage_chunk("0001", range(5, N), lambda tid, k: True)
        )
    )
    spans = [("0000", _t(0), _t(5)), ("0001", _t(5), _t(9))]
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(chunk_id=c, t_overlap_start_ns=a, t_overlap_end_ns=z)
                for c, a, z in spans
            ]
        ),
        local_path(chunks_index_path(BAG)),
    )
    frames, out = [], str(tmp_path / "noise.yaml")

    def measure(found, map_):
        frames.append([len(trk.t) for trk, _, _ in found])
        return noise.START, []

    monkeypatch.setattr(noise, "measure", measure)
    pipeline.measure_noise(ESTIMATED, [BAG], out)
    assert noise.load(out) == noise.START
    # The instant both clips see goes too.
    pipeline.measure_noise(ESTIMATED, [BAG], out, [(BAG, "0000")])
    assert frames == [[N], [N - 6]]
    with pytest.raises(ValueError, match="no chunk"):
        pipeline.measure_noise(ESTIMATED, [BAG], out, [(BAG, "0077")])


def test_the_estimate_needs_tracks_that_carry_detector_boxes():
    _stage()
    path = local_path(tracks_path(BAG))
    table = pq.read_table(path)
    pq.write_table(
        table.select([c for c in table.column_names if not c.startswith("det_")]), path
    )
    run(PHASE3, bag_id=BAG)  # the default doesn't read them
    with pytest.raises(ValueError, match="re-run tracking"):
        run(ESTIMATED, bag_id=BAG, force=True)


def test_a_record_that_cannot_be_saved_fails_the_run():
    """The outputs are written; without the record nothing says what made them."""
    _stage()
    blocked = local_path(
        f"{chunk_root(BAG, '0000')}/manifest_label_refinement.json.tmp"
    )
    os.makedirs(blocked)
    with pytest.raises(
        RuntimeError, match="manifest_label_refinement.json.*IsADirectoryError"
    ):
        run(PHASE3, bag_id=BAG)
    os.rmdir(blocked)
    with pytest.raises(OutdatedOutputsError, match="left no manifest"):
        run(PHASE3, bag_id=BAG)


def _detector_frames(chunk, model_xyz):
    """detection_3d's frames of a chunk: sweep_id -> where the model's frame
    stood in the world (None: it skipped that frame)."""

    def frame(sid, at):
        pose = np.eye(4)
        pose[:3, 3] = at if at is not None else 0.0
        return detections_3d.DetectorFrame(
            sweep_id=sid,
            frame_id=sid,
            reference_timestamp_ns=_t(sid),
            status=detections_3d.OK if at is not None else detections_3d.NO_POINTS,
            input_sweep_ids=(sid,) if at is not None else (),
            world_T_model=pose if at is not None else None,
        )

    detections_3d.write(BAG, chunk, [frame(*i) for i in model_xyz.items()], [])


def test_each_box_says_whether_the_detector_could_see_it():
    """The parked car stands at (10, 5). Judged per frame, by the centre."""
    _stage()
    _detector_frames(
        CHUNK,
        {0: (0, 0, 0), 1: (-43, 5, 0), 2: (-45, 5, 0), 3: (0, 0, 9), 4: None},
    )
    run(PHASE3, bag_id=BAG)
    within = {
        b.sweep_id: b.within_detector_range
        for b in refined_labels.read(BAG)
        if b.track_id == "0000-0"
    }
    assert [within[k] for k in range(5)] == [True, True, False, False, None]
    assert within[5] is None  # detection_3d has no such frame


def test_without_detector_output_no_box_is_called_within():
    _stage()
    run(PHASE3, bag_id=BAG)
    assert {b.within_detector_range for b in refined_labels.read(BAG)} == {None}


def test_each_chunks_row_of_an_instant_is_judged_in_its_own_frame():
    _stage_two_chunks()
    _detector_frames("0000", {5: (0, 0, 0)})
    _detector_frames("0001", {0: (200, 0, 0)})
    run(PHASE3, bag_id=BAG)
    at = {
        b.chunk_id: b.within_detector_range
        for b in refined_labels.read(BAG)
        if b.track_id == "0000-0" and b.reference_timestamp_ns == _t(5)
    }
    assert at == {"0000": True, "0001": False}


def test_labels_are_not_reused_after_a_detector_rerun():
    _stage()
    run(PHASE3, bag_id=BAG)
    made = {made_from.OUTPUTS: made_from.Recipe({})}
    path = f"{chunk_root(BAG, CHUNK)}/manifest_detection_3d.json"
    record = made_from.record("detection_3d", BAG, CHUNK, made)
    manifest.save(local_path(path), record)
    with pytest.raises(OutdatedOutputsError, match="detection_3d"):
        run(PHASE3, bag_id=BAG)
