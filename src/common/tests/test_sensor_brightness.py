"""SensorModel.intensity_as_trained: brightness on the training scanner's scale."""

from __future__ import annotations

import numpy as np
import pytest

from wato_common.sensor_model import TRAINING_SCANNER, get_sensor_model

MEASURED = ["vlp32c", "vls128"]
RANGES = [0.0, 9.9, 12.0, 15.0, 17.0, 19.5, 25.0, 30.0, 36.0, 54.0]


def test_the_training_scanner_is_unchanged():
    i = np.arange(256, dtype=np.float32)
    out = get_sensor_model(TRAINING_SCANNER).intensity_as_trained(i, np.full(256, 30.0))
    np.testing.assert_array_equal(out, i)


@pytest.mark.parametrize("profile", MEASURED)
@pytest.mark.parametrize("range_m", RANGES)
def test_brighter_stays_brighter(profile, range_m):
    i = np.arange(256, dtype=np.float32)
    out = get_sensor_model(profile).intensity_as_trained(i, np.full(256, range_m))
    assert out.dtype == np.float32
    assert (np.diff(out[:100]) >= -1e-4).all()
    assert (out >= 0).all() and out[:100].max() < 100
    np.testing.assert_array_equal(out[100:], i[100:])  # retroreflectors
    if range_m < 10.0 or profile == "vls128":  # its curve didn't help
        np.testing.assert_allclose(out, i, atol=1e-3)


@pytest.mark.parametrize("profile", MEASURED)
def test_the_scale_has_no_step_in_distance_and_holds_past_the_last_measured(profile):
    m = get_sensor_model(profile)
    r = np.arange(0.0, 60.0, 0.05)
    for i in (5.0, 25.0, 60.0):
        out = m.intensity_as_trained(np.full(r.size, i, np.float32), r)
        assert np.abs(np.diff(out)).max() < 1.0
        assert np.ptp(out[r >= 49.0]) == 0.0


def test_a_scanner_never_measured_says_so():
    with pytest.raises(ValueError, match="vlp16.*never measured"):
        get_sensor_model("vlp16").intensity_as_trained(np.ones(1), np.ones(1))
