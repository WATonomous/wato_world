"""Rejected 3D hypotheses cannot suppress another object's retained support."""

import numpy as np

from wato_common.artifacts.lidar_sweeps import Frame
from wato_common.geometry.objects import ClassSizeGate
from wato_common.artifacts.lifted_labels import LiftedInstance
from wato_proposal_generation import lifted
from wato_proposal_generation.config import (
    DeformableConfig,
    LiftedConfig,
    ScanRefinementConfig,
)
from wato_proposal_generation.frame_points import FramePoints, LiftedSeed
from wato_proposal_generation.scan_refinement import RefinedMask


def _proposals(xyz, supports, classes, size_gate=None, **config):
    n = len(xyz)
    seeds = {
        iid: LiftedSeed(np.asarray(indices, np.int64), np.ones(len(indices)))
        for iid, indices in supports.items()
    }
    fp = FramePoints(
        sweep_id=np.zeros(n, np.int64),
        point_index=np.arange(n),
        xyz=np.asarray(xyz),
        instance_id=np.full(n, ""),
        cls=np.full(n, ""),
        confidence=np.zeros(n),
        cluster_id=np.full(n, -1),
        lifted_seeds=seeds,
    )
    instances = {
        iid: LiftedInstance(iid, classes[iid], (iid,), ("CAM",), len(indices), 1)
        for iid, indices in supports.items()
    }
    # Supply geometry directly to isolate gating from the clustering algorithm.
    refinements = {
        iid: RefinedMask(s.point_indices, s.point_indices, None, None, 1.0, "disabled")
        for iid, s in seeds.items()
    }
    rows = lifted.proposals(
        Frame(0, 0, (0,), 0),
        fp,
        None,
        instances,
        LiftedConfig(
            support_method="scan_clusters",
            refinement=ScanRefinementConfig(enabled=False),
            **config,
        ),
        refinements,
        size_gate=size_gate,
    )
    return {min(row.proposal.supporting_masklet_ids): row for row in rows}


def test_nested_rejection_does_not_first_discard_another_objects_fragment():
    rng = np.random.default_rng(14)
    inner = rng.uniform([-1, -1, 0.3], [1, 1, 1.5], size=(25, 3))
    angles = np.linspace(0, 2 * np.pi, 30, endpoint=False)
    outer = np.column_stack([10 * np.cos(angles), 10 * np.sin(angles), np.ones(30)])
    # B claims all of A. B is rejected inside C's large box, whose actual
    # returns are far from A. B must never get to suppress A as a fragment.
    boxes = _proposals(
        np.concatenate([inner, outer]),
        {"A": np.arange(5), "B": np.arange(25), "C": np.arange(25, 55)},
        {"A": "pedestrian", "B": "car", "C": "car"},
    )
    assert set(boxes) == {"A", "C"}
    assert np.flatnonzero(boxes["A"].members).tolist() == list(range(5))
    assert boxes["A"].proposal.lift_seed_point_count == 5
    assert not np.any(boxes["A"].members & boxes["C"].members)


def test_fragment_rejection_does_not_first_discard_another_objects_nested_box():
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    edge = np.column_stack([np.cos(angles), np.sin(angles), np.ones(6)])
    small = np.array(
        [
            [-0.05, -0.05, 1],
            [-0.05, 0.05, 1],
            [0.05, -0.05, 1],
            [0.05, 0.05, 1],
            [0, 0, 1],
        ]
    )
    big = np.repeat(edge, 5, axis=0)
    # B's six points coincide with C's 30 returns but have distinct row keys.
    # B is C's fragment. A lies inside B's box and far from either edge set.
    boxes = _proposals(
        np.concatenate([small, edge, big]),
        {"A": np.arange(5), "B": np.arange(5, 11), "C": np.arange(11, 41)},
        {"A": "truck", "B": "truck", "C": "car"},
    )
    assert set(boxes) == {"A", "C"}
    assert np.flatnonzero(boxes["A"].members).tolist() == list(range(5))


def test_nested_gate_uses_refitted_exclusive_support():
    xyz = np.column_stack([np.arange(9), np.zeros(9), np.ones(9)])
    # The original B box overlaps A by enough to trigger the nested gate.
    # Once A's two contested points are excluded, B's final box is disjoint.
    boxes = _proposals(
        xyz,
        {"A": np.arange(6), "B": np.arange(4, 9)},
        {"A": "car", "B": "car"},
        min_points=3,
        fragment_min_fraction=2,
    )
    assert set(boxes) == {"A", "B"}
    assert np.flatnonzero(boxes["B"].members).tolist() == [6, 7, 8]
    assert boxes["B"].proposal.cx == 7
    assert boxes["B"].proposal.l == 2
    assert boxes["B"].proposal.lift_seed_point_count == 3


def test_a_support_bled_onto_a_wall_is_too_big_and_suppresses_nothing():
    rng = np.random.default_rng(7)
    car = rng.uniform([-2.2, -0.9, 0.3], [2.2, 0.9, 1.6], size=(60, 3))
    wall = np.column_stack(
        [np.linspace(-15, 15, 120), np.full(120, 3.0), rng.uniform(0, 4, 120)]
    )
    xyz = np.vstack([car, wall])
    supports = {"car": np.arange(60), "bled": np.arange(180)}
    classes = {"car": "car", "bled": "car"}
    # Largest first: the bled support wins and the car inside it is a
    # duplicate (IoM 1 > 0.5).
    assert set(_proposals(xyz, supports, classes)) == {"bled"}
    gated = _proposals(xyz, supports, classes, size_gate=ClassSizeGate())
    assert set(gated) == {"car"}
    assert gated["car"].proposal.l < 5.0


def _blob(centre, n, seed):
    return np.random.default_rng(seed).normal(centre, [0.12, 0.12, 0.4], (n, 3))


def _bled_pedestrian():
    """A pedestrian's 40 returns and 15 bled onto a wall 1.5 m behind."""
    return np.vstack([_blob([10.0, 0.0, 0.9], 40, 5), _blob([11.5, 0.0, 0.9], 15, 6)])


def test_a_pedestrian_is_boxed_on_its_cleaned_support_before_the_gate():
    xyz = _bled_pedestrian()
    supports = {"ped": np.arange(55)}
    off = _proposals(
        xyz,
        supports,
        {"ped": "pedestrian"},
        size_gate=ClassSizeGate(),
        deformable=DeformableConfig(classes=[]),
    )
    assert off == {}  # the box spans the wall: too long for a pedestrian
    on = _proposals(xyz, supports, {"ped": "pedestrian"}, size_gate=ClassSizeGate())
    p = on["ped"].proposal
    assert max(p.l, p.w) < 1.0 and p.lidar_point_count <= 40
    # Gated on the cleaned fit, then at least the class mean (OpenBox).
    mean = ClassSizeGate().class_size_m["pedestrian"]
    assert p.l >= mean[0] and p.w >= mean[1] and p.h >= mean[2]


def test_a_car_support_is_not_cleaned():
    xyz = _bled_pedestrian()
    p = _proposals(xyz, {"car": np.arange(55)}, {"car": "car"})["car"].proposal
    assert p.lidar_point_count == 55
