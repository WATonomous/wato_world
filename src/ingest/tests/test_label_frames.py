"""Labels carried from the poses they were drawn on to another ingest's.

The old poses are the new ones in another frame, stepping once at 1.0 s: what
a SLAM correction does to a map-frame stream."""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wato_common.artifact_store import (
    chunks_index_path,
    laser_poses_path,
    poses_path,
)
from wato_common.artifacts import gt_boxes
from wato_common.artifacts.gt_boxes import GtBox
from wato_common.geometry import PoseSample
from wato_common.io.parquet_io import write_table
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import CHUNK_SCHEMA, POSES_SCHEMA
from wato_ingest import label_frames
from wato_ingest.annotate import store as label_store
from wato_ingest.label_frames import AT_STEP, INTERPOLATED, LabelFrameError
from wato_ingest.pose_steps import pose_steps

MS = 1_000_000
OLD, NEW = "drive_map", "drive_odom"
STAMPS = [t * MS for t in range(0, 2_001, 50)]
STEP_MS = 1_000


def _T(x, y, z, yaw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = (x, y, z)
    return T


def _new(t_ns):
    s = t_ns / 1e9
    return _T(8.0 * s, 0.5 * s, 0.0, 0.1 * s)


def _old_T_new(t_ns):
    return _T(5.0, 2.0, 0.3, 0.4) if t_ns < STEP_MS * MS else _T(6.2, 2.9, 0.1, 0.42)


def _old(t_ns):
    return _old_T_new(t_ns) @ _new(t_ns)


def _sample(t, T):
    return PoseSample(t, T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())


def _write_poses(bag, pose, path=poses_path):
    rows = []
    for t in STAMPS:
        s = _sample(t, pose(t))
        rows.append(
            dict(
                bag_id=bag,
                chunk_id="0000",
                timestamp_ns=t,
                **dict(zip("xyz", map(float, s.translation))),
                **dict(zip(("qx", "qy", "qz", "qw"), map(float, s.quat_xyzw))),
                world_T_ego_flat=[float(v) for v in pose(t).ravel()],
                source="t",
                valid=True,
                interval_drop_reason=None,
            )
        )
    write_table(rows, POSES_SCHEMA, path(bag, "0000"))
    write_table(
        [
            dict(
                bag_id=bag,
                chunk_id="0000",
                t_start_ns=0,
                t_end_ns=STAMPS[-1],
                t_overlap_start_ns=0,
                t_overlap_end_ns=STAMPS[-1],
            )
        ],
        CHUNK_SCHEMA,
        chunks_index_path(bag),
    )


@pytest.fixture(autouse=True)
def two_ingests(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")
    _write_poses(OLD, _old)
    _write_poses(NEW, _new)


# One parked car, in the new frame; where it is on the old poses at t.
CAR = _T(20.0, 4.0, 0.8, 1.0)


def _drawn(t_ns):
    T = _old_T_new(t_ns) @ CAR
    return (*map(float, T[:3, 3]), math.atan2(T[1, 0], T[0, 0]))


def _gt(t_ms, instance="0000-1"):
    x, y, z, heading = _drawn(t_ms * MS)
    return GtBox(
        source="annotator",
        timestamp_ns=t_ms * MS,
        instance_id=instance,
        cx=x,
        cy=y,
        cz=z,
        w=2.0,
        l=4.5,
        h=1.6,
        heading=heading,
        cls="car",
        source_class="car",
        motion_state="parked",
        visibility=4,
        ignore_region=False,
        unsure=False,
    )


def _store(statuses):
    """statuses: {t_ms: status} of the one car."""
    s = label_store.new_store(
        OLD, "0000", "lidar", [(i, t, True) for i, t in enumerate(STAMPS)]
    )
    s["objects"]["1"] = dict(
        cls_name="car",
        size=[4.5, 2.0, 1.6],
        motion_override=None,
        origin="new",
        front_unverified=False,
        owner=None,
    )
    s["next_obj_id"] = 2
    for t_ms, status in statuses.items():
        x, y, z, yaw = _drawn(t_ms * MS)
        s["boxes"][str(STAMPS.index(t_ms * MS))] = {
            "1": dict(
                x=x,
                y=y,
                z=z,
                yaw=yaw,
                status=status,
                visibility=4,
                unsure=False,
                note="",
                by=None,
            )
        }
    label_store.validate(s)
    return s


def _tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            with open(os.path.join(d, f), "rb") as fh:
                out[os.path.join(d, f)] = fh.read()
    return out


def test_the_streams_step_once_where_the_correction_is():
    (step,) = pose_steps(
        [_sample(t, _old(t)) for t in STAMPS], [_sample(t, _new(t)) for t in STAMPS]
    )
    assert (step.t_before_ns, step.t_after_ns) == (950 * MS, 1_000 * MS)
    # At the car, not at the frame's origin.
    E = np.linalg.inv(_old_T_new(0) @ _new(1_000 * MS)) @ _old(1_000 * MS)
    assert step.translation_m == pytest.approx(np.linalg.norm(E[:3, 3]))
    assert step.rotation_deg == pytest.approx(math.degrees(0.02))


def test_a_parked_car_is_one_place_again_after_converting():
    times = [100, 500, 900, 1_100, 1_500, 1_925]  # 1.925 s: between samples
    gt_boxes.write(OLD, [_gt(t) for t in times])
    label_frames.convert_bag(OLD, NEW)
    old, new = gt_boxes.read(OLD), gt_boxes.read(NEW)
    assert np.ptp([b.cx for b in old]) > 0.5
    for b in new:
        assert (b.cx, b.cy, b.cz, b.heading) == pytest.approx((20.0, 4.0, 0.8, 1.0))
        assert b.unsure is False
    keep = ("w", "l", "h", "instance_id", "timestamp_ns", "motion_state", "visibility")
    for a, b in zip(old, new):
        assert all(getattr(a, k) == getattr(b, k) for k in keep)


def test_boxes_drawn_at_the_step_are_marked_for_redrawing():
    gt_boxes.write(OLD, [_gt(t) for t in (900, 950, 1_000, 1_050)])
    report = label_frames.convert_bag(OLD, NEW)
    assert [b.unsure for b in gt_boxes.read(NEW)] == [False, True, True, False]
    assert [r["timestamp_ns"] // MS for r in report["redraw"]] == [950, 1_000]
    assert report["redraw_by_reason"] == {AT_STEP: 2}
    with open(label_frames.report_path(NEW), encoding="utf-8") as fh:
        assert json.load(fh) == report


def test_a_box_interpolated_across_the_step_is_marked_in_store_and_gt():
    store = _store(
        {600: "edited", 700: "interp", 800: "accepted", 900: "interp", 1_200: "edited"}
    )
    label_store.save(label_store.store_path(OLD, "0000"), store)
    gt_boxes.write(OLD, [_gt(t) for t in (600, 700, 800, 900, 1_200)])
    report = label_frames.convert_bag(OLD, NEW)
    assert report["redraw_by_reason"] == {INTERPOLATED: 1}
    out = label_store.load(label_store.store_path(NEW, "0000"))
    assert out["bag_id"] == NEW
    marked = {
        out["frames"][sid]["t_ns"] // MS
        for sid, b in out["boxes"].items()
        if b["1"]["unsure"]
    }
    assert marked == {900}
    assert [b.timestamp_ns // MS for b in gt_boxes.read(NEW) if b.unsure] == [900]


def test_the_old_bag_is_only_read(tmp_path):
    label_store.save(label_store.store_path(OLD, "0000"), _store({600: "edited"}))
    gt_boxes.write(OLD, [_gt(600)])
    before = _tree(tmp_path / "raw" / OLD)
    label_frames.convert_bag(OLD, NEW)
    assert _tree(tmp_path / "raw" / OLD) == before


def test_existing_labels_are_never_replaced(tmp_path):
    gt_boxes.write(OLD, [_gt(600)])
    with pytest.raises(LabelFrameError, match="onto itself"):
        label_frames.convert_bag(OLD, OLD)
    label_frames.convert_bag(OLD, NEW)
    before = _tree(tmp_path)
    with pytest.raises(LabelFrameError, match="already has labels"):
        label_frames.convert_bag(OLD, NEW)
    assert _tree(tmp_path) == before


def test_labels_outside_both_ingests_stop_before_anything_is_written():
    late = GtBox(**{**_gt(600).__dict__, "timestamp_ns": 9_000 * MS})
    gt_boxes.write(OLD, [_gt(600), late])
    with pytest.raises(LabelFrameError, match="no chunk has both"):
        label_frames.convert_bag(OLD, NEW)
    assert not gt_boxes.exists(NEW)


def test_a_backed_up_store_can_be_converted_in_place_of_the_bags(tmp_path):
    path = str(tmp_path / "backup.json")
    label_store.save(path, _store({600: "edited"}))
    report = label_frames.convert_bag(OLD, NEW, [path])
    assert report["stores"] == 1 and report["gt_boxes"] == 0
    assert os.path.exists(label_store.store_path(NEW, "0000"))


def test_a_label_inside_a_stretch_the_old_poses_mark_untrusted_still_converts():
    reasons = ["pose_jump_40mps" if t == 950 * MS else None for t in STAMPS]
    old = PoseLookup([_sample(t, _old(t)) for t in STAMPS], reasons)
    new = PoseLookup([_sample(t, _new(t)) for t in STAMPS])
    T = label_frames.FrameChange([(old, new)]).at(960 * MS)
    np.testing.assert_allclose(T, np.linalg.inv(_old_T_new(0)), atol=1e-9)


def _laser(t_ns):
    """The recorded path, corrected a little differently at every instant."""
    s = t_ns / 1e9
    lean = Rotation.from_euler("xyz", [0.01 * math.sin(s), 0.02, 0.01 * s])
    D = _T(0.3 * math.sin(3 * s), 0.2, 0.5 * math.cos(s), 0.0)
    D[:3, :3] = lean.as_matrix()
    return _new(t_ns) @ D


def test_labels_go_to_the_laser_path_and_back_to_a_millimetre():
    """One recording, ingested again and given its laser's path: every box moves with
    the car, none is taken for spoilt by a step, and the way back ends where it began."""
    _write_poses("laser", _new)
    _write_poses("laser", _laser, laser_poses_path)
    boxes = [_gt(t, instance=f"0000-{t}") for t in range(0, 2_001, 130)]
    _write_poses(OLD, _new)  # drawn on a recorded path without a step
    gt_boxes.write(OLD, boxes)
    label_frames.convert_bag(OLD, "laser")
    there = gt_boxes.read(OLD), gt_boxes.read("laser")
    assert there[0] == boxes  # the drawn ones are left alone
    assert not any(b.unsure for b in there[1])
    for drawn, moved in zip(*there):
        t = drawn.timestamp_ns
        poses = (PoseLookup.load(OLD, "0000"), PoseLookup.load("laser", "0000"))
        in_car = [
            np.linalg.inv(p.at(t).world_T_ego) @ [b.cx, b.cy, b.cz, 1.0]
            for p, b in zip(poses, (drawn, moved))
        ]
        assert np.abs(in_car[0] - in_car[1]).max() < 1e-6
    assert max(abs(a.cz - b.cz) for a, b in zip(*there)) > 0.1

    _write_poses("back", _new)
    label_frames.convert_bag("laser", "back")
    for a, b in zip(boxes, gt_boxes.read("back")):
        assert np.hypot(np.hypot(a.cx - b.cx, a.cy - b.cy), a.cz - b.cz) < 1e-3
        assert abs(a.heading - b.heading) < 1e-3
