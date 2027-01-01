"""The driver's two direction faults, on a made-up scanner that turns evenly past
a flat wall."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.artifacts.lidar_sweeps import RawSweep
from wato_common.sensor_model import get_sensor_model
from wato_lidar_preprocessing.deskew._beam_directions import (
    DirectionFaults,
    correct_directions,
)

WALL_M = 20.0


def _scan(
    profile: str,
    *,
    firings: int = 600,
    first: int = 0,
    third_late: bool = False,
    no_turn: bool = False,
    start_deg: float = 40.0,
    wall_deg: float = 0.0,
    missing_packets: tuple[int, ...] = (),
    share_returned: float = 1.0,
) -> RawSweep:
    """A turning scanner beside a wall, WALL_M away towards wall_deg: every return at the range
    its true direction meets the wall, in the direction the driver records.
    first: which firing of its packet the cloud starts with."""
    sensor = get_sensor_model(profile)
    step = -sensor.azimuth_res_deg
    firing = first + np.arange(firings)
    firing = firing[~np.isin(firing // 3, missing_packets)]
    turn = step * np.array(sensor.beam_fired_us) / sensor.firing_cycle_us
    aside = np.array(sensor.beam_azimuth_deg)
    true = np.radians(start_deg + step * firing[:, None] + turn + aside)
    recorded = true.copy()
    if third_late:
        recorded[firing % 3 == 2] -= np.radians(step)
    if no_turn:
        recorded -= np.radians(turn)

    with np.errstate(divide="ignore"):
        rng = WALL_M / np.cos(true - np.radians(wall_deg))
    rng[(rng < 0) | (rng > 60)] = np.nan
    lost = np.random.default_rng(0).random(rng.shape) > share_returned
    rng[lost] = np.nan
    n = rng.size
    return RawSweep(
        x=(rng * np.cos(recorded)).reshape(n).astype(np.float32),
        y=(rng * np.sin(recorded)).reshape(n).astype(np.float32),
        z=np.zeros(n, np.float32),
        intensity=np.zeros(n, np.float32),
        ring=np.tile(np.arange(sensor.beams, dtype=np.uint16), len(firing)),
    )


def _off_wall(raw: RawSweep) -> float:
    """Largest distance [m] of a return from the plane through all of them."""
    xy = np.column_stack([raw.x, raw.y]).astype(np.float64)
    xy = xy[np.isfinite(xy).all(axis=1)]
    xy -= xy.mean(axis=0)
    return float(np.abs(xy @ np.linalg.eigh(xy.T @ xy)[1][:, 0]).max())


def _heading(raw: RawSweep) -> np.ndarray:
    return np.degrees(np.arctan2(raw.y.astype(np.float64), raw.x))


FAULTS = [("vls128", {"third_late": True}), ("vlp32c", {"no_turn": True})]


@pytest.mark.parametrize("profile, fault", FAULTS)
@pytest.mark.parametrize(
    "cloud",
    [
        {},
        {"first": 1},
        {"first": 2},
        {"missing_packets": (0, 40, 41, 90)},
        {"share_returned": 0.3},
        {"first": 2, "missing_packets": (1, 60), "share_returned": 0.5},
        {"start_deg": 220.0, "wall_deg": 180.0},
        {"start_deg": 150.0},
    ],
    ids=[
        "whole",
        "second",
        "third",
        "packets",
        "returns",
        "all",
        "across_180",
        "mostly_empty",
    ],
)
def test_a_faulty_drivers_wall_comes_back_flat(profile, fault, cloud):
    bad = _scan(profile, **fault, **cloud)
    right = _scan(profile, **cloud)
    fixed, found = correct_directions(bad, get_sensor_model(profile))

    assert found.any and found.checked
    assert _off_wall(right) < 1e-4
    assert _off_wall(bad) > 0.03
    assert _off_wall(fixed) < 1e-3
    for name in ("z", "intensity", "ring"):
        assert getattr(fixed, name) is getattr(bad, name)
    np.testing.assert_allclose(
        np.hypot(fixed.x, fixed.y), np.hypot(bad.x, bad.y), rtol=1e-6
    )


@pytest.mark.parametrize("profile, fault", FAULTS)
def test_the_clouds_mean_direction_stays(profile, fault):
    """The mounting was measured on clouds with the error's mean in them."""
    bad = _scan(profile, **fault, firings=300, start_deg=55.0)
    fixed, _ = correct_directions(bad, get_sensor_model(profile))
    assert np.isfinite(bad.x).all()
    assert abs((_heading(fixed) - _heading(bad)).mean()) < 1e-4


@pytest.mark.parametrize("profile", ["vls128", "vlp32c", "hdl32e"])
@pytest.mark.parametrize("missing", [(), (40, 41)])
def test_a_right_drivers_cloud_is_left_alone(profile, missing):
    right = _scan(profile, missing_packets=missing, share_returned=0.6)
    kept, found = correct_directions(right, get_sensor_model(profile))
    assert kept is right
    assert found == DirectionFaults(True, 0, False)


def test_beams_written_at_the_sensor_dont_hide_the_turn():
    """nuScenes writes a quarter of its beams so, each in any direction."""
    right = _scan("hdl32e")
    none = np.random.default_rng(3).random(right.n_points) < 0.25
    right.x[none], right.y[none] = np.random.default_rng(4).normal(
        0, 1e-4, (2, none.sum())
    )
    kept, found = correct_directions(right, get_sensor_model("hdl32e"))
    assert kept is right and found == DirectionFaults(True, 0, False)


@pytest.mark.parametrize("profile, fault", FAULTS)
def test_a_corrected_cloud_is_not_corrected_again(profile, fault):
    sensor = get_sensor_model(profile)
    once, _ = correct_directions(_scan(profile, **fault), sensor)
    twice, found = correct_directions(once, sensor)
    assert twice is once and not found.any


def test_a_packet_the_driver_gave_up_on():
    """Its firing keeps zeros where the last bank of lasers belongs."""
    bad = _scan("vls128", third_late=True)
    clean, clean_found = correct_directions(bad, get_sensor_model("vls128"))
    hole = slice(128 * 301 + 96, 128 * 302)
    for a in (bad.x, bad.y, bad.ring):
        a[hole] = 0
    fixed, found = correct_directions(bad, get_sensor_model("vls128"))
    assert found == clean_found
    assert (fixed.x[hole] == 0).all() and (fixed.y[hole] == 0).all()
    rest = np.ones(len(bad.x), bool)
    rest[hole] = False
    np.testing.assert_array_equal(fixed.x[rest], clean.x[rest])


def test_points_moved_for_the_cars_driving_are_left_alone():
    """Near returns moved by driving fit neither the turn nor its absence."""
    moved = _scan("hdl32e")
    near = np.random.default_rng(1).uniform(3.0, 40.0, len(moved.x))
    az = np.radians(_heading(moved))
    moved.x[:] = near * np.cos(az)
    moved.y[:] = near * np.sin(az) + 0.3
    kept, found = correct_directions(moved, get_sensor_model("hdl32e"))
    assert kept is moved and found.turn_missing is None


@pytest.mark.parametrize("how", ["no_ring", "dense", "shuffled", "empty"])
def test_a_cloud_that_is_not_firings_by_rings_stays(how):
    raw = _scan("vlp32c", no_turn=True, share_returned=0.8)
    pick = np.arange(raw.n_points)
    if how == "dense":
        pick = np.flatnonzero(np.isfinite(raw.x))
        pick = pick[: len(pick) // 32 * 32]
    elif how == "shuffled":
        pick = np.random.default_rng(0).permutation(pick)
    elif how == "empty":
        pick = pick[:0]
    raw = RawSweep(
        x=raw.x[pick],
        y=raw.y[pick],
        z=raw.z[pick],
        ring=None if how == "no_ring" else raw.ring[pick],
    )
    kept, found = correct_directions(raw, get_sensor_model("vlp32c"))
    assert kept is raw and found == DirectionFaults()


def test_a_scanner_without_firing_times_is_checked_for_late_firings_only():
    sensor = get_sensor_model("vlp16")
    assert not sensor.beam_fired_us
    az = np.radians(40.0 - sensor.azimuth_res_deg * np.arange(300).repeat(16))
    raw = RawSweep(
        x=(20 * np.cos(az)).astype(np.float32),
        y=(20 * np.sin(az)).astype(np.float32),
        z=np.zeros(len(az), np.float32),
        ring=np.tile(np.arange(16, dtype=np.uint16), 300),
    )
    kept, found = correct_directions(raw, sensor)
    assert kept is raw and found == DirectionFaults(True, 0, None)


@pytest.mark.parametrize("profile", ["vlp32c", "vls128", "hdl32e"])
def test_beam_tables_cover_every_ring_once(profile):
    sensor = get_sensor_model(profile)
    assert len(sensor.beam_fired_us) == len(sensor.beam_azimuth_deg) == sensor.beams
    assert min(sensor.beam_fired_us) == 0
    assert max(sensor.beam_fired_us) < sensor.firing_cycle_us
    together = {"vlp32c": 2, "vls128": 8, "hdl32e": 1}[profile]
    times, count = np.unique(sensor.beam_fired_us, return_counts=True)
    assert (count == together).all() and len(times) * together == sensor.beams
