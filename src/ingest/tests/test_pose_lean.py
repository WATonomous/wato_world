"""A pose stream recorded level takes its lean from a second one that has it.

The drive: 50 Hz poses with roll and pitch 0 on /odom, the full pose on /tf
every 500 ms, as the nuScenes converter writes them. No rosbag:
`poses.messages` is monkeypatched."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydantic
import pytest
import yaml
from scipy.spatial.transform import Rotation

from wato_common.artifact_store import local_path, poses_path
from wato_common.geometry import PoseSample
from wato_common.io.parquet_io import read_rows
from wato_common.pose_lookup import PoseLookup
from wato_ingest.config import IngestConfig, load_config
from wato_ingest.decoders import poses
from wato_ingest.decoders.poses import PoseRequirementError
from wato_ingest.pose_lean import LeanError, add_lean, check_agreement, is_level

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
MS = 1_000_000


def _quat(yaw, pitch=0.0, roll=0.0):
    return Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_quat()


def _sample(t_ms, yaw, pitch=0.0, roll=0.0, x=0.0):
    return PoseSample(int(t_ms * MS), np.array([x, 0.0, 0.0]), _quat(yaw, pitch, roll))


def _angles(s):
    """yaw, pitch, roll in degrees."""
    return Rotation.from_quat(s.quat_xyzw).as_euler("ZYX", degrees=True)


def _lean(samples, full, bracket_ms=1000):
    return add_lean(samples, full, max_bracket_ns=bracket_ms * MS)


# --- the lean itself ---------------------------------------------------------


def test_the_lean_is_filled_in_between_two_full_poses():
    full = [_sample(0, 30, pitch=1, roll=2), _sample(500, 34, pitch=3, roll=-2)]
    out = _lean([_sample(0, 30), _sample(125, 31), _sample(500, 34)], full)
    assert _angles(out[0]) == pytest.approx([30, 1, 2], abs=1e-6)
    assert _angles(out[1]) == pytest.approx([31, 1.5, 1], abs=0.02)
    assert _angles(out[2]) == pytest.approx([34, 3, -2], abs=1e-6)


def test_x_y_z_and_yaw_stay_the_level_streams():
    # The yaw between two full poses is not on the line between them.
    full = [_sample(0, 0, pitch=2), _sample(500, 10, pitch=2)]
    level = _sample(250, 9, x=7.5)
    (out,) = _lean([level], full)
    assert _angles(out) == pytest.approx([9, 2, 0], abs=1e-6)
    assert out.translation.tolist() == [7.5, 0.0, 0.0]
    assert out.timestamp_ns == level.timestamp_ns


@pytest.mark.parametrize("a, now, b", [(179, 180, -179), (-178, 179, 176)])
def test_yaw_through_180_degrees_leaves_the_lean_alone(a, now, b):
    full = [_sample(0, a, pitch=3, roll=1), _sample(500, b, pitch=3, roll=1)]
    (out,) = _lean([_sample(250, now)], full)
    yaw, pitch, roll = _angles(out)
    assert abs((yaw - now + 180) % 360 - 180) < 1e-6
    assert (pitch, roll) == pytest.approx((3, 1), abs=1e-6)


def test_a_parked_things_height_no_longer_depends_on_the_lean():
    # 30 m ahead, on the road the car leans on: level, it is 1.9 m too high.
    lean = _sample(0, 40, pitch=3.7)
    seen = Rotation.from_quat(lean.quat_xyzw).inv().apply([30.0, 0.0, 0.0])
    (out,) = _lean([_sample(0, 40)], [lean])
    assert Rotation.from_quat(out.quat_xyzw).apply(seen) == pytest.approx([30, 0, 0])
    level = Rotation.from_quat(_quat(40)).apply(seen)
    assert abs(level[2]) > 1.4


@pytest.mark.parametrize(
    "t_ms, bracket_ms, why",
    [
        (-1, 1000, "no full pose before"),
        (501, 1000, "no full pose after"),
        (250, 400, "500 ms apart"),
    ],
)
def test_a_pose_without_a_lean_around_it_stops(t_ms, bracket_ms, why):
    full = [_sample(0, 0, pitch=1), _sample(500, 0, pitch=1)]
    with pytest.raises(LeanError, match=why):
        _lean([_sample(t_ms, 0)], full, bracket_ms)


# --- the two streams must be the same poses ----------------------------------


def _drive(stamps):
    return PoseLookup([_sample(t, 178 + t / 100, x=t / 100) for t in stamps])


def test_the_streams_are_compared_at_every_full_pose_in_reach():
    # No shared stamps, and the yaw passes 180 degrees on the way.
    poses_ = _drive(range(0, 1001, 20))
    full = [_sample(t, 178 + t / 100, 3, 1, x=t / 100) for t in (-50, 10, 510, 1050)]
    got = check_agreement(poses_, full)
    assert got.compared == 2  # nothing is extrapolated
    assert got.max_place_m < 1e-6 and got.max_yaw_deg < 1e-3


@pytest.mark.parametrize("x_off, yaw_off", [(0.2, 0.0), (0.0, 0.5), (0.0, 180.0)])
def test_streams_that_disagree_stop(x_off, yaw_off):
    full = [_sample(510, 183.1 + yaw_off, 3, 1, x=5.1 + x_off)]
    with pytest.raises(LeanError, match="disagree"):
        check_agreement(_drive(range(0, 1001, 20)), full)


def test_level_means_every_pose_is_exactly_flat():
    assert is_level([_sample(0, 10), _sample(20, 11)])
    assert not is_level([_sample(0, 10), _sample(20, 11, roll=0.001)])
    assert not is_level([_sample(0, 0)])  # a SLAM's first pose


# --- ingest --------------------------------------------------------------------


def _header(t_ms, frame):
    t = int(t_ms * MS)
    return SimpleNamespace(
        frame_id=frame, stamp=SimpleNamespace(sec=t // 10**9, nanosec=t % 10**9)
    )


def _xyzw(q):
    return SimpleNamespace(**dict(zip("xyzw", map(float, q))))


def _odom(t_ms, roll=0.0):
    msg = type("Odometry", (), {})()
    msg.topic, msg.t_ms, msg.header = "/odom", t_ms, _header(t_ms, "map")
    msg.child_frame_id = "base_link"
    p = SimpleNamespace(x=t_ms / 100, y=0.0, z=0.0)
    q = _xyzw(_quat(t_ms / 100, roll=roll))
    msg.pose = SimpleNamespace(pose=SimpleNamespace(position=p, orientation=q))
    v = SimpleNamespace(x=10.0, y=0.0, z=0.0)
    msg.twist = SimpleNamespace(twist=SimpleNamespace(linear=v))
    return msg


def _tf(t_ms, x_off=0.0, parent="map"):
    """A TF message with the car's full pose, and a sensor's that is not."""
    msg = type("TFMessage", (), {})()
    msg.topic, msg.t_ms = "/tf", t_ms
    msg.transforms = [
        SimpleNamespace(
            header=_header(t_ms, par),
            child_frame_id=child,
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=t_ms / 100 + x_off, y=0.0, z=0.0),
                rotation=_xyzw(_quat(t_ms / 100, pitch=3, roll=1)),
            ),
        )
        for par, child in (("base_link", "LIDAR_TOP"), (parent, "base_link"))
    ]
    return msg


LEVEL = [_odom(t) for t in range(0, 4001, 20)]
FULL = [_tf(t) for t in range(-490, 4600, 500)]


@pytest.fixture
def bag(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")
    state = {"msgs": LEVEL + FULL}

    @contextmanager
    def fake(bag_path, *, storage_id="", topics=None, t_start_ns=None, t_end_ns=None):
        yield iter(
            (m.topic, m, 0)
            for m in state["msgs"]
            if m.topic in topics
            and (t_start_ns is None or t_start_ns <= m.t_ms * MS <= t_end_ns)
        )

    monkeypatch.setattr(poses, "messages", fake)
    return state


def _cfg(lean=True) -> IngestConfig:
    data = yaml.safe_load((CONFIG_DIR / "ingest.yaml").read_text())
    if not lean:
        del data["topics"]["pose_lean"]
        del data["pose_requirements"]["max_lean_bracket_ms"]
    return IngestConfig.model_validate(data)


def _extract(cfg, t0_ms=1500, t1_ms=2500):
    return poses.extract(
        "bag", "b", "0000", t_start_ns=t0_ms * MS, t_end_ns=t1_ms * MS, cfg=cfg
    )


def test_ingest_writes_poses_that_lean(bag):
    res = _extract(_cfg())
    rows = read_rows(poses_path("b", "0000"))
    assert len(rows) == res.rows_written > 100
    for r in rows:
        want = [r["timestamp_ns"] / MS / 100, 3, 1]
        q = [r[k] for k in ("qx", "qy", "qz", "qw")]
        assert Rotation.from_quat(q).as_euler("ZYX", degrees=True) == pytest.approx(
            want, abs=1e-6
        )
        T = np.array(r["world_T_ego_flat"]).reshape(4, 4)
        assert T[:3, :3] == pytest.approx(Rotation.from_quat(q).as_matrix(), abs=1e-9)
        assert T[0, 3] == r["x"] == pytest.approx(want[0])
    assert res.lean.compared >= 6 and res.lean.max_place_m < 0.01


def test_a_level_stream_without_the_second_topic_is_refused(bag):
    with pytest.raises(PoseRequirementError, match="topics.pose_lean"):
        _extract(_cfg(lean=False))
    assert not Path(local_path(poses_path("b", "0000"))).exists()


def test_ingest_stops_when_the_lean_is_missing_somewhere(bag):
    bag["msgs"] = LEVEL + [m for m in FULL if not 1500 < m.t_ms < 2600]
    with pytest.raises(PoseRequirementError, match="ms apart"):
        _extract(_cfg())
    bag["msgs"] = LEVEL
    with pytest.raises(PoseRequirementError, match="its lean is unknown"):
        _extract(_cfg())
    assert not Path(local_path(poses_path("b", "0000"))).exists()


def test_ingest_stops_when_the_streams_disagree(bag):
    bag["msgs"] = LEVEL + [_tf(m.t_ms, x_off=0.5) for m in FULL]
    with pytest.raises(PoseRequirementError, match="disagree"):
        _extract(_cfg())
    bag["msgs"] = LEVEL + FULL + [_tf(700, parent="odom")]
    with pytest.raises(PoseRequirementError, match="several frames"):
        _extract(_cfg())


def test_a_stream_with_its_own_lean_keeps_it(bag):
    bag["msgs"] = [_odom(m.t_ms, roll=2) for m in LEVEL] + FULL
    with pytest.raises(PoseRequirementError, match="of its own"):
        _extract(_cfg())
    assert _extract(_cfg(lean=False)).lean is None
    r = read_rows(poses_path("b", "0000"))[0]
    assert r["qx"] != 0


def test_the_topic_and_its_bracket_go_together():
    data = yaml.safe_load((CONFIG_DIR / "ingest.yaml").read_text())
    del data["pose_requirements"]["max_lean_bracket_ms"]
    with pytest.raises(pydantic.ValidationError, match="go together"):
        IngestConfig.model_validate(data)


def test_only_nuscenes_poses_need_a_second_stream_for_their_lean():
    assert load_config(str(CONFIG_DIR / "ingest.yaml")).topics.pose_lean == "/tf"
    for p in CONFIG_DIR.glob("ingest.wato*.yaml"):
        assert load_config(str(p)).topics.pose_lean is None, p.name
