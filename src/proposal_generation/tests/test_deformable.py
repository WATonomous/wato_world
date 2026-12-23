"""OpenBox's cleanup of a pedestrian's or bicycle's support (deformable.py)."""

from pathlib import Path

import numpy as np
import pytest

from wato_common.geometry.objects import CLASS_MEAN_SIZE_M
from wato_common.schemas import Box3D
from wato_proposal_generation.config import DeformableConfig, LiftedConfig, load_config
from wato_proposal_generation.deformable import (
    class_box,
    cleanup,
    extend_to_class_mean,
    statistical_inliers,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def _cloud():
    """A 0.3 m blob of 48 points, an outlier 0.7 m off it and one 3 m off,
    and two duplicates of point 5."""
    i = np.arange(48)
    blob = np.column_stack(
        [
            (i % 4) * 0.1 + 0.013 * np.sin(i),
            (i // 4 % 4) * 0.1 + 0.011 * np.cos(3 * i),
            (i // 16) * 0.1,
        ]
    )
    return np.vstack([blob, [[1.0, 0.2, 0.1], [3.0, -1.0, 0.0], blob[5], blob[5]]])


def _dropped(xyz, nb):
    return sorted(set(range(len(xyz))) - set(statistical_inliers(xyz, nb, 2.0)))


def test_statistical_inliers_drop_what_open3d_drops():
    # open3d 0.19's remove_statistical_outlier on the same cloud: with half
    # the points as neighbours (OpenBox) only the far outlier goes; with two,
    # also the three copies, whose only neighbour is a duplicate (score 0).
    xyz = _cloud()
    assert _dropped(xyz, len(xyz) // 2) == [49]
    assert _dropped(xyz, 2) == [5, 49, 50, 51]


def test_one_neighbour_is_the_point_itself_so_nothing_is_kept():
    assert statistical_inliers(_cloud()[:3], 1, 2.0).size == 0


def _blob(centre, n, seed):
    return np.random.default_rng(seed).normal(centre, [0.12, 0.12, 0.4], (n, 3))


def test_cleanup_keeps_the_largest_cluster():
    person = _blob([10.0, 0.0, 0.9], 40, 1)
    behind = _blob([12.0, 0.0, 0.9], 15, 2)
    keep = cleanup(np.vstack([person, behind]), DeformableConfig())
    assert keep.size > 30 and keep.max() < 40


def test_too_few_points_are_not_clustered():
    two = np.vstack([_blob([0, 0, 0], 4, 3), _blob([3, 0, 0], 4, 4)])
    keep = cleanup(two, DeformableConfig())
    assert (keep < 4).any() and (keep >= 4).any()


def test_only_noise_leaves_nothing():
    line = np.column_stack([np.arange(12) * 5.0, np.zeros(12), np.zeros(12)])
    assert cleanup(line, DeformableConfig()).size == 0


def test_the_configs_carry_openboxs_release_values():
    default = DeformableConfig()
    assert (default.hdbscan.min_cluster_size, default.hdbscan.min_samples) == (3, 1)
    assert default.hdbscan.cluster_selection_epsilon == 0.5
    assert (default.min_points_for_clustering, default.outlier_neighbour_fraction) == (
        10,
        2,
    )
    assert default.outlier_std_ratio == 2.0
    assert default.extend_to_class_mean is True
    assert LiftedConfig().deformable == default
    for name in ("proposal_generation.yaml", "proposal_generation.wato.yaml"):
        assert load_config(str(CONFIG_DIR / name)).lifted.deformable == default


class _Flat:
    """A ground grid at one height."""

    def __init__(self, z, measured=True):
        self.z = z
        self.measured = measured

    def height_at(self, xy):
        return np.full(len(xy), self.z)

    def measured_under(self, footprint):
        return self.measured


PED = CLASS_MEAN_SIZE_M["pedestrian"]
# The visible part of a person: 0.4 x 0.2 m, from 0.4 to 1.5 m up.
SEEN = Box3D(cx=5.0, cy=2.0, cz=0.95, w=0.2, l=0.4, h=1.1, heading=0.3)


def test_a_deformable_box_is_the_class_mean_on_the_ground():
    b = extend_to_class_mean(SEEN, PED, _Flat(-0.1))
    assert (b.l, b.w, b.h) == PED
    assert (b.cx, b.cy, b.heading) == (SEEN.cx, SEEN.cy, SEEN.heading)
    assert np.isclose(b.cz - b.h / 2, -0.1)


def test_a_side_longer_than_the_mean_keeps_its_length():
    long = Box3D(cx=0, cy=0, cz=1, w=0.3, l=1.0, h=2.0, heading=0)
    b = extend_to_class_mean(long, PED, _Flat(0.0))
    assert (b.l, b.w, b.h) == (1.0, PED[1], 2.0)


@pytest.mark.parametrize("ground", [_Flat(0.0), None])
def test_a_riders_head_stays_in_the_box(ground):
    """A cyclist seen from the pedals (0.3 m) to the helmet (1.75 m): the
    bicycle's mean height, 1.28 m, would cut 0.47 m off."""
    seen = Box3D(cx=0, cy=0, cz=1.025, w=0.5, l=1.6, h=1.45, heading=0)
    b = extend_to_class_mean(seen, CLASS_MEAN_SIZE_M["bicycle"], ground)
    assert np.isclose(b.cz + b.h / 2, 1.75)
    assert np.isclose(b.cz - b.h / 2, 0.3 if ground is None else 0.0)


@pytest.mark.parametrize(
    "ground, bottom",
    [
        (0.05, 0.05),  # beside the person: right, and used
        (-3.0, 1.5 - PED[2]),  # at the foot of the bank they are on
        (1.2, 0.4),  # on top of a bank beside them: no higher than they were seen
    ],
)
def test_ground_copied_from_elsewhere_stretches_no_box(ground, bottom):
    """SEEN spans 0.4 to 1.5 m. The box stays a person high and around it."""
    b = extend_to_class_mean(SEEN, PED, _Flat(ground, measured=False))
    assert np.isclose(b.cz - b.h / 2, bottom)
    assert np.isclose(b.h, PED[2])


def test_without_a_ground_grid_the_bottom_stays_and_the_height_grows():
    b = extend_to_class_mean(SEEN, PED, None)
    assert np.isclose(b.cz - b.h / 2, SEEN.cz - SEEN.h / 2)
    assert (b.l, b.w, b.h) == PED


def test_only_deformable_classes_are_extended():
    cfg = DeformableConfig()
    assert class_box(SEEN, "pedestrian", None, cfg, CLASS_MEAN_SIZE_M).l == PED[0]
    assert class_box(SEEN, "car", None, cfg, CLASS_MEAN_SIZE_M) == SEEN
    assert class_box(SEEN, None, None, cfg, CLASS_MEAN_SIZE_M) == SEEN
    off = DeformableConfig(extend_to_class_mean=False)
    assert class_box(SEEN, "pedestrian", None, off, CLASS_MEAN_SIZE_M) == SEEN
