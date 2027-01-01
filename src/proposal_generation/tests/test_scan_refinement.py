"""Point-set behavior of SAL matching and standard DBSCAN density expansion."""

import numpy as np
import pytest

from wato_proposal_generation.config import ScanRefinementConfig
from wato_proposal_generation.scan_refinement import refine as refine_seeds


def refine(xyz, instance_id, cfg):
    """Existing exclusive seed fixtures are a subset of independent claims."""
    return refine_seeds(
        xyz,
        {
            str(iid): np.flatnonzero(instance_id == iid)
            for iid in np.unique(instance_id[instance_id != ""])
        },
        cfg,
    )


def _line(x):
    return np.column_stack([x, np.zeros(len(x)), np.ones(len(x))])


@pytest.mark.parametrize("n_seed, replaced", [(3, False), (5, False), (6, True)])
def test_strict_iou_gate_keeps_original_support_at_or_below_half(n_seed, replaced):
    xyz = _line(np.arange(10) * 0.01)
    ids = np.array(["i"] * n_seed + [""] * (10 - n_seed))
    result = refine(xyz, ids, ScanRefinementConfig())["i"]
    assert result.iou == pytest.approx(n_seed / 10)
    assert result.status == ("replaced" if replaced else "iou_not_above_threshold")
    assert result.point_indices.tolist() == list(range(10 if replaced else n_seed))


def test_best_iou_can_choose_a_finer_scale_over_a_larger_merged_cluster():
    xyz = _line(np.r_[np.arange(8) * 0.01, 0.8 + np.arange(8) * 0.01])
    ids = np.array(["i"] * 6 + [""] * 10)
    result = refine(xyz, ids, ScanRefinementConfig(radii_m=(1.0, 0.15)))["i"]
    assert result.radius_m == 0.15 and result.iou == pytest.approx(6 / 8)
    assert result.point_indices.tolist() == list(range(8))


def test_sparse_noncore_chain_does_not_connect_two_dense_objects():
    xyz = _line(
        np.r_[np.arange(6) * 0.01, 4 + np.arange(6) * 0.01, [1.0, 1.75, 2.5, 3.25]]
    )
    ids = np.array(["left"] * 6 + ["right"] * 6 + [""] * 4)
    masks = refine(xyz, ids, ScanRefinementConfig(radii_m=(1.0,), min_samples=5))
    assert masks["left"].point_indices.tolist() == list(range(6)) + [12, 13]
    assert masks["right"].point_indices.tolist() == list(range(6, 12)) + [14, 15]
    assert not np.intersect1d(
        masks["left"].point_indices, masks["right"].point_indices
    ).size


def test_density_connected_chain_can_still_merge_objects():
    xyz = _line(np.arange(12) * 0.5)
    ids = np.array(["i"] * 8 + [""] * 4)
    result = refine(xyz, ids, ScanRefinementConfig(radii_m=(0.6,), min_samples=2))["i"]
    assert result.point_indices.tolist() == list(range(12))


def test_border_tie_goes_to_first_core_component_in_input_order():
    xyz = _line(np.r_[np.arange(8) * 0.01 - 0.06, np.arange(8) * 0.01 + 1.99, 1.0])
    ids = np.array(["left"] * 8 + ["right"] * 8 + [""])
    cfg = ScanRefinementConfig(radii_m=(1.0,), min_samples=8)
    masks = refine(xyz, ids, cfg)
    assert 16 in masks["left"].point_indices
    assert 16 not in masks["right"].point_indices
    order = np.r_[np.arange(8, 16), np.arange(8), 16]
    masks = refine(xyz[order], ids[order], cfg)
    assert 16 in masks["right"].point_indices
    assert 16 not in masks["left"].point_indices


def test_independent_matching_does_not_veto_cross_scale_overlaps():
    # At the fine scale only four B plus one A form a cluster. A's other
    # seeds are noise. The coarse cluster contains all six A and four B seeds.
    xyz = _line(np.r_[np.arange(4) * 0.01, 0.04, [0.5, 0.8, 1.1, 1.4, 1.7]])
    ids = np.array(["B"] * 4 + ["A"] * 6)
    masks = refine(xyz, ids, ScanRefinementConfig(radii_m=(2.0, 0.1)))
    assert masks["A"].point_indices.tolist() == list(range(10))
    assert masks["B"].point_indices.tolist() == list(range(5))
    assert masks["A"].iou == pytest.approx(0.6)
    assert masks["B"].iou == pytest.approx(0.8)


def test_coincident_returns_are_distinct_indices_and_count_self():
    masks = refine(
        np.zeros((5, 3)),
        np.array(["i"] * 3 + [""] * 2),
        ScanRefinementConfig(min_samples=5),
    )
    assert masks["i"].point_indices.tolist() == list(range(5))
    assert masks["i"].iou == pytest.approx(0.6)


def test_noise_and_disabled_refinement_keep_every_original_point():
    xyz = _line([0.0, 5.0, 10.0])
    ids = np.array(["i"] * 3)
    for cfg, status in (
        (ScanRefinementConfig(), "no_overlap"),
        (ScanRefinementConfig(enabled=False), "disabled"),
    ):
        mask = refine(xyz, ids, cfg)["i"]
        assert mask.point_indices.tolist() == [0, 1, 2]
        assert mask.status == status and mask.radius_m is None
    assert refine(np.empty((0, 3)), np.array([], dtype=str), cfg) == {}
    assert refine(xyz, np.array([""] * 3), cfg) == {}


def test_failed_match_keeps_all_original_components_and_noise():
    xyz = _line(np.r_[np.arange(6) * 0.01, 5 + np.arange(6) * 0.01, 20.0])
    mask = refine(xyz, np.array(["i"] * 13), ScanRefinementConfig())["i"]
    assert mask.iou == pytest.approx(6 / 13)
    assert mask.point_indices.tolist() == list(range(13))


def test_equal_iou_retains_published_scale_order():
    xyz = _line(np.arange(6) * 0.01)
    mask = refine(xyz, np.array(["i"] * 6), ScanRefinementConfig())["i"]
    assert mask.radius_m == 1.2488


def test_competing_original_seeds_can_both_refine_against_the_same_bank():
    xyz = _line(np.arange(10) * 0.01)
    masks = refine_seeds(
        xyz,
        {"left": np.arange(6), "right": np.arange(4, 10)},
        ScanRefinementConfig(),
    )
    for mask in masks.values():
        assert mask.status == "replaced"
        assert mask.iou == pytest.approx(0.6)
        assert mask.point_indices.tolist() == list(range(10))


def test_a_prebuilt_bank_refines_exactly_as_building_one():
    from wato_proposal_generation.scan_refinement import build_bank

    rng = np.random.default_rng(0)
    xyz = np.vstack([rng.normal(0, 0.3, (40, 3)), rng.normal(3, 0.3, (40, 3))])
    seeds = {"a": np.arange(30), "b": np.arange(45, 80)}
    cfg = ScanRefinementConfig()
    built = refine_seeds(xyz, seeds, cfg)
    shared = refine_seeds(
        xyz, seeds, cfg, bank=build_bank(xyz, cfg.radii_m, cfg.min_samples)
    )
    for iid in seeds:
        assert built[iid].point_indices.tolist() == shared[iid].point_indices.tolist()
        assert (built[iid].iou, built[iid].radius_m, built[iid].status) == (
            shared[iid].iou,
            shared[iid].radius_m,
            shared[iid].status,
        )


def test_a_disabled_config_ignores_a_supplied_bank():
    from wato_proposal_generation.scan_refinement import build_bank

    xyz = _line(np.arange(10) * 0.01)
    bank = build_bank(xyz, (0.5,), 5)
    result = refine_seeds(
        xyz, {"i": np.arange(6)}, ScanRefinementConfig(enabled=False), bank=bank
    )["i"]
    assert result.status == "disabled" and result.point_indices.tolist() == list(
        range(6)
    )


def _ordered_dbscan(xyz, radius, min_samples):
    """Textbook DBSCAN: expand clusters from cores in input order; a border
    joins the first cluster that reaches it."""
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    neighbors = tree.query_ball_point(xyz, radius)
    core = np.array([len(n) >= min_samples for n in neighbors])
    labels = np.full(len(xyz), -1, np.int64)
    cluster = 0
    for start in range(len(xyz)):
        if not core[start] or labels[start] >= 0:
            continue
        labels[start] = cluster
        stack = [start]
        while stack:
            for q in neighbors[stack.pop()]:
                if labels[q] < 0:
                    labels[q] = cluster
                    if core[q]:
                        stack.append(q)
        cluster += 1
    return labels


@pytest.mark.parametrize("seed", range(5))
def test_dbscan_matches_ordered_expansion(seed):
    """Every radius gives ordered DBSCAN's labels,
    numbering and border ties included, in the given radius order."""
    from wato_proposal_generation.scan_refinement import build_bank

    rng = np.random.default_rng(seed)
    blobs = [rng.normal(c, 0.3, (60, 3)) for c in rng.uniform(-4, 4, (6, 3))]
    xyz = np.concatenate(blobs + [rng.uniform(-6, 6, (80, 3))])
    # World-frame magnitudes: grid cells are taken from the bounding box.
    xyz = xyz[rng.permutation(len(xyz))] + np.array([-312.4, 1187.9, 4.1])
    radii = (0.4, 1.2, 0.25, 0.7)
    bank = build_bank(xyz, radii, 5)
    assert [s.radius_m for s in bank] == list(radii)
    for scale in bank:
        expected = _ordered_dbscan(xyz, scale.radius_m, 5)
        np.testing.assert_array_equal(scale.labels, expected)
        np.testing.assert_array_equal(scale.sizes, np.bincount(expected[expected >= 0]))


@pytest.mark.parametrize("seed", range(3))
def test_dbscan_counts_neighbours_at_exactly_the_radius(seed):
    """Points on an exact lattice of the radius: neighbours at distance r
    count (a closed ball, cKDTree's test), across grid-cell boundaries."""
    from wato_proposal_generation.scan_refinement import build_bank

    rng = np.random.default_rng(seed)
    r = 0.5
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1)
    xyz = grid.reshape(-1, 3) * r + rng.uniform(-50, 50, 3).round(1)
    xyz = xyz[rng.permutation(len(xyz))]
    for scale in build_bank(xyz, (r, r * 0.999), 5):
        expected = _ordered_dbscan(xyz, scale.radius_m, 5)
        np.testing.assert_array_equal(scale.labels, expected)


@pytest.mark.parametrize("min_samples", [1, 2, 5, 40])
@pytest.mark.parametrize("step", [0.1, 0.05])
def test_dbscan_on_a_pooled_cloud(step, min_samples):
    """A street's worth of a voxel-sampled cloud: walls, a car-sized box, thin
    poles and stray returns, one per voxel and some on the voxel's corner. Most
    cells are then full, and many pairs lie at a radius exactly."""
    from wato_proposal_generation.scan_refinement import build_bank

    rng = np.random.default_rng(int(step * 100) + min_samples)
    wall = rng.uniform([0, 0, 0], [6, 0.2, 2], (1500, 3))
    car = rng.uniform([1, 1.1, 0], [4, 2.4, 1.2], (1200, 3))
    poles = rng.uniform(0, 0.15, (200, 3)) * [1, 1, 15] + np.repeat(
        rng.uniform([0, 2, 0], [6, 5, 0], (8, 3)), 25, axis=0
    )
    stray = rng.uniform([-3, -3, 0], [9, 8, 4], (300, 3))
    xyz = np.concatenate([wall, car, poles, stray])
    on_corner = rng.random(len(xyz)) < 0.6
    xyz[on_corner] = np.round(xyz[on_corner] / step) * step
    xyz = np.unique(xyz, axis=0)
    xyz = xyz[rng.permutation(len(xyz))] + np.array([512.0, -2048.0, 16.0])
    radii = (1.25, 0.8, 0.5, 0.3, 0.1)
    for scale in build_bank(xyz, radii, min_samples):
        expected = _ordered_dbscan(xyz, scale.radius_m, min_samples)
        np.testing.assert_array_equal(scale.labels, expected)


def test_dbscan_radius_is_closed_to_the_last_bit():
    """Two points exactly the radius apart are neighbours; at the next
    representable distance they aren't."""
    from wato_proposal_generation.scan_refinement import build_bank

    r = 0.75
    for gap in (r, np.nextafter(r, 0), np.nextafter(r, 1)):
        xyz = np.array([[0.0, 0, 0], [gap, 0, 0], [0, 0, 9.0]])
        for axes in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
            (scale,) = build_bank(xyz[:, axes], (r,), 2)
            assert scale.labels.tolist() == ([0, 0, -1] if gap <= r else [-1] * 3)


@pytest.mark.parametrize("radii", [(), (0.5, 0.0)])
def test_dbscan_needs_positive_radii(radii):
    from wato_proposal_generation._dbscan_kernel import multiscale_dbscan

    with pytest.raises(ValueError, match="positive"):
        multiscale_dbscan(np.zeros((6, 3)), radii, 5)


def test_dbscan_rejects_non_finite_points():
    from wato_proposal_generation.scan_refinement import build_bank

    xyz = np.zeros((6, 3))
    xyz[2, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_bank(xyz, (0.5,), 5)


def test_bank_threads_follow_the_chunks_running(monkeypatch):
    """With --workers, each bank splits the cores among the chunks running
    then, so a chunk left running alone gets them all."""
    import multiprocessing
    import os

    import numba

    from wato_proposal_generation import _dbscan_kernel

    def threads_for(n_running):
        cores = (os.cpu_count() or 1) // n_running
        return max(1, min(cores, numba.config.NUMBA_NUM_THREADS))

    xyz = np.random.default_rng(0).uniform(0, 2, (50, 3))
    running = multiprocessing.Value("i", 0)
    monkeypatch.setattr(_dbscan_kernel, "_running", None)
    _dbscan_kernel.share_cores(running)
    try:
        with _dbscan_kernel.running_chunk():
            with _dbscan_kernel.running_chunk():  # another worker's chunk
                assert running.value == 2
                two = _dbscan_kernel.multiscale_dbscan(xyz, (0.3, 0.6), 3)
                assert numba.get_num_threads() == threads_for(2)
            one = _dbscan_kernel.multiscale_dbscan(xyz, (0.3, 0.6), 3)
            assert numba.get_num_threads() == threads_for(1)
        assert running.value == 0
        np.testing.assert_array_equal(one, two)
    finally:
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)


# restrict: a bank built on the frame's rows followed by other scans' points,
# judged on the frame's rows (CPD multi-frame clustering).


def test_restrict_keeps_the_frame_rows_and_counts_sizes_over_them():
    from wato_proposal_generation.scan_refinement import Scale, best_match, restrict

    # Frame rows 0-2, neighbour rows 3-6. Cluster 0 spans frame rows 0, 1 and
    # neighbour rows 3, 4; cluster 1 only neighbour rows; row 2 is noise.
    labels = np.array([0, 0, -1, 0, 0, 1, 1])
    (s,) = restrict([Scale(0.5, labels, np.bincount(labels[labels >= 0]))], 3)
    assert s.radius_m == 0.5
    assert s.labels.tolist() == [0, 0, -1]
    assert s.sizes.tolist() == [2, 0]  # ids kept; cluster 1 has no frame row
    assert best_match(np.array([0, 1]), s) == (1.0, 0)
    assert best_match(np.array([0]), s) == (0.5, 0)
    assert labels.tolist() == [0, 0, -1, 0, 0, 1, 1]  # input untouched


def test_restrict_of_a_bank_on_the_frame_alone_is_that_bank():
    from wato_proposal_generation.scan_refinement import build_bank, restrict

    rng = np.random.default_rng(3)
    xyz = np.concatenate(
        [rng.normal(c, 0.2, size=(40, 3)) for c in ((0, 0, 1), (5, 0, 1))]
    )
    bank = build_bank(xyz, (1.2488, 0.4353), 5)
    for a, b in zip(bank, restrict(bank, len(xyz))):
        assert np.array_equal(a.labels, b.labels)
        assert np.array_equal(a.sizes, b.sizes)


def test_restrict_rejects_a_bank_shorter_than_the_frame():
    from wato_proposal_generation.scan_refinement import Scale, restrict

    with pytest.raises(ValueError):
        restrict([Scale(0.5, np.zeros(2, np.int64), np.array([2]))], 3)
