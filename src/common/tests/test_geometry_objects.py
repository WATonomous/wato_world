"""ClassSizeGate (OpenBox's too-large gate), the class size table and largest_group."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from wato_common.geometry.objects import (
    CLASS_MEAN_SIZE_M,
    ClassSizeGate,
    largest_group,
)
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


def _from_pairs(xyz, radius):
    """The largest connected component of the graph of all pairs within the
    radius; argmax takes the one numbered first, by its lowest row."""
    n = len(xyz)
    pairs = cKDTree(xyz).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), tuple(pairs.T)), shape=(n, n))
    labels = connected_components(graph, directed=False)[1]
    return np.flatnonzero(labels == np.bincount(labels).argmax())


@pytest.mark.parametrize("seed", range(30))
def test_largest_group_is_the_largest_component_of_the_pairs(seed):
    """Loose points, two things apart, and points on a lattice, where pairs lie
    at the radius exactly."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([2, 3, 10, 50, 400, 1500]))
    xyz = rng.uniform(0, n ** (1 / 3) * rng.choice([0.5, 0.9, 1.3]), (n, 3))
    if seed % 3 == 1:
        xyz[n // 2 :] += [40.0, 0, 0]
    if seed % 3 == 2:
        xyz = np.round(xyz * 2) / 2
    for radius in (0.5, 1.0, 2.0):
        np.testing.assert_array_equal(
            largest_group(xyz, radius), _from_pairs(xyz, radius)
        )


def test_largest_group_takes_the_lowest_row_on_a_tie():
    xyz = np.array([[9.0, 0, 0], [0, 0, 0], [9.5, 0, 0], [0.5, 0, 0]])
    assert largest_group(xyz, 1.0).tolist() == [0, 2]
    assert largest_group(xyz[:1], 1.0).tolist() == [0]
    assert largest_group(xyz[:0], 1.0).tolist() == []


def test_largest_group_of_a_truck_beside_the_scanner():
    """34,000 returns on a truck's side and front, a wall 2.5 m behind it and a
    few strays: listed, the truck's pairs within 2 m would take gigabytes."""
    rng = np.random.default_rng(0)
    side = rng.uniform([0, 0, 0.3], [9, 0.05, 3.5], (30000, 3))
    front = rng.uniform([0, 0, 0.3], [0.05, 2.5, 3.5], (4000, 3))
    wall = rng.uniform([-4, 5, 0], [14, 5.1, 4], (4000, 3))
    stray = rng.uniform([-30, -30, 0], [-5, -5, 3], (60, 3))
    order = rng.permutation(38060)
    xyz = np.concatenate([side, front, wall, stray])[order]
    np.testing.assert_array_equal(
        largest_group(xyz, 2.0), np.flatnonzero(order < 34000)
    )
