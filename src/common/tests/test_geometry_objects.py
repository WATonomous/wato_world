"""ClassSizeGate (OpenBox's too-large gate) and the class size table."""

import pytest

from wato_common.geometry.objects import CLASS_MEAN_SIZE_M, ClassSizeGate
from wato_common.schemas import Box3D


def _box(l: float, w: float, h: float) -> Box3D:  # noqa: E741
    return Box3D(cx=0.0, cy=0.0, cz=0.0, l=l, w=w, h=h, heading=0.0)


def test_each_dimension_against_its_class_mean():
    gate = ClassSizeGate()
    car_l, car_w, car_h = CLASS_MEAN_SIZE_M["car"]
    assert not gate.too_big(_box(car_l * 1.5, car_w * 1.5, car_h * 1.5), "car")
    assert gate.too_big(_box(car_l * 1.51, car_w, car_h), "car")
    assert gate.too_big(_box(car_l, car_w * 1.51, car_h), "car")
    assert gate.too_big(_box(car_l, car_w, car_h * 1.51), "car")


def test_length_is_the_longer_side():
    # A car fit across its heading (l < w) is the same car.
    gate = ClassSizeGate()
    assert not gate.too_big(_box(1.9, 4.6, 1.6), "car")
    # Its 3 m-wide footprint is too wide for a car whichever side is "w".
    assert gate.too_big(_box(3.0, 4.6, 1.6), "car")
    assert gate.too_big(_box(4.6, 3.0, 1.6), "car")


def test_the_reported_giant_boxes_fail_and_their_class_matters():
    gate = ClassSizeGate()
    # Nov 24 VLS-128 parked aggregates (l, w, h): a car on a wall and a
    # "truck" on a building.
    assert gate.too_big(_box(41.36, 2.76, 10.30), "car")
    assert gate.too_big(_box(37.67, 18.54, 10.40), "truck")
    # A 12 m bus is a bus, not a car.
    assert not gate.too_big(_box(12.14, 2.9, 3.4), "bus")
    assert gate.too_big(_box(12.14, 2.9, 3.4), "car")


@pytest.mark.parametrize("cls", [None, "traffic_cone"])
def test_no_class_or_no_mean_size_passes(cls):
    assert not ClassSizeGate().too_big(_box(40.0, 20.0, 10.0), cls)


def test_null_ratio_disables():
    assert not ClassSizeGate(max_ratio=None).too_big(_box(40.0, 20.0, 10.0), "car")


def test_config_overrides_load_from_yaml_lists():
    gate = ClassSizeGate.model_validate(
        {"max_ratio": 2.0, "class_size_m": {"car": [4.0, 2.0, 1.5]}}
    )
    assert not gate.too_big(_box(8.0, 4.0, 3.0), "car")
    assert gate.too_big(_box(8.1, 4.0, 3.0), "car")
    with pytest.raises(ValueError):
        ClassSizeGate(max_ratio=0.0)
