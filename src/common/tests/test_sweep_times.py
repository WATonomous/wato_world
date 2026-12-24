"""When a sweep's returns were fired."""

import numpy as np
import pytest

from wato_common.artifacts.lidar_sweeps import RawSweep
from wato_common.sweep_times import (
    AZIMUTH,
    POINT_TIME,
    NoPointTimesError,
    SweepClock,
    from_azimuth,
)

CLOCK = SweepClock("vlp32c", header_stamp_at="sweep_end")
TURN_NS = 50e6  # a VLP-32C's at 20 Hz


def _sweep(degrees=363.0, start=130.0, lasers=(0.0, 4.2, -4.2, 1.4), t=None):
    """(raw sweep, each return's true time before the stamp, ns) of a scanner
    turning clockwise, whose lasers point a little to either side."""
    turned = np.repeat(np.arange(0, degrees, 0.2), len(lasers))
    az = np.radians(start - turned - np.tile(lasers, len(turned) // len(lasers)))
    true = (turned / 360 - 1) * TURN_NS
    x, y = 10 * np.cos(az), 10 * np.sin(az)
    return RawSweep(x, y, 0 * x, t_offset_us=None if t is None else t(true)), true


def test_the_azimuth_gives_the_scanners_own_times():
    # Seam included: the sweep covers three degrees twice.
    raw, true = _sweep()
    own, _ = _sweep(t=lambda ns: ns * 1e-9)
    every = np.ones(raw.n_points, bool)
    a, how = CLOCK.offsets_ns(raw, every, "lidar", False)
    b, own_how = CLOCK.offsets_ns(own, every, "lidar", True)
    assert (how, own_how) == (AZIMUTH, POINT_TIME)
    np.testing.assert_allclose(b, true)
    # A laser that points 4.2 degrees aside is timed 0.6 ms off, never a turn.
    assert np.abs(a - b).max() < 4.3 / 360 * TURN_NS


def test_a_wide_stretch_without_returns_is_crossed_forwards():
    # Beside the car's body a scanner may see nothing for more than half a turn.
    raw, true = _sweep()
    seen = (true < true[0] + 60 / 360 * TURN_NS) | (
        true > true[0] + 260 / 360 * TURN_NS
    )
    offset, _ = CLOCK.offsets_ns(raw, seen, "lidar", False)
    assert np.abs(offset - true[seen]).max() < 4.3 / 360 * TURN_NS


def test_away_from_the_seam_the_time_is_the_azimuths():
    raw, _ = _sweep(degrees=350.0, lasers=(0.0,))
    xyz = np.column_stack([raw.x, raw.y, raw.z])
    phi = np.arctan2(raw.y, raw.x)
    want = ((phi[0] - phi) % (2 * np.pi)) / (2 * np.pi) * TURN_NS
    np.testing.assert_array_equal(from_azimuth(xyz, TURN_NS, "cw"), want)


def test_times_count_from_the_first_kept_return():
    raw, _ = _sweep(lasers=(0.0,))
    raw.x[:100] = np.nan
    keep = CLOCK.kept(raw)
    assert keep.sum() == raw.n_points - 100
    offset, _ = CLOCK.offsets_ns(raw, keep, "lidar", False)
    assert offset[0] == -TURN_NS


def test_an_all_zero_time_field_is_no_time():
    raw, _ = _sweep(t=np.zeros_like)
    every = np.ones(raw.n_points, bool)
    assert CLOCK.offsets_ns(raw, every, "lidar", True)[1] == AZIMUTH
    strict = SweepClock("vlp32c", synthesize_per_point_times=False)
    with pytest.raises(NoPointTimesError):
        strict.offsets_ns(raw, every, "lidar", True)


def test_a_wrong_time_unit_is_an_error():
    raw, _ = _sweep(t=lambda ns: ns * 1e-3)
    with pytest.raises(ValueError, match="point_time_unit"):
        CLOCK.offsets_ns(raw, np.ones(raw.n_points, bool), "lidar", True)
    with pytest.raises(ValueError, match="point_time_unit must be one of"):
        SweepClock("vlp32c", point_time_unit="ms")
