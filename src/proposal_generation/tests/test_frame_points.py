"""Full non-ground scan availability, preserving original sweep point keys."""

from dataclasses import replace

import numpy as np
import pytest

from wato_common.artifacts import (
    ArtifactFormatError,
    lidar_sweeps,
    lifted_candidates,
    lifted_labels,
)
from wato_proposal_generation.frame_points import load

from ._staging import BAG, CHUNK, stage_chunk


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def test_full_unlabelled_sweep_is_available_and_ground_does_not_renumber_keys():
    stage_chunk()
    # Second scanner has no camera labels or gated motion source, but must
    # still supply candidates to seeds on the first scanner in this frame.
    lifted_labels.write_sweep(BAG, CHUNK, 1, lifted_labels.SweepLabels.empty())
    lifted_candidates.write_sweep(
        BAG, CHUNK, 1, lifted_candidates.SweepCandidates.empty()
    )
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    world = sweeps.world(1)
    ground = np.zeros(world.n_points, bool)
    ground[120:130] = True
    lidar_sweeps.write_world(BAG, CHUNK, 1, replace(world, ground_mask=ground))
    frame = sweeps.frames("lidar_cc")[0]
    fp = load(BAG, CHUNK, frame, sweeps, np.array([], np.int64))
    second = fp.sweep_id == 1
    assert fp.point_index[second].tolist() == np.flatnonzero(~ground).tolist()
    assert np.all(fp.instance_id[second] == "")
    assert np.all(fp.cluster_id[second] == -1)
    assert np.all(fp.confidence[second] == 0)
    assert len(set(zip(fp.sweep_id, fp.point_index))) == fp.n
    # D failed the motion gate and has no lifted label on either sweep.
    assert np.any((fp.point_index >= 130) & (fp.point_index < 160))


def test_missing_ground_mask_stops_instead_of_clustering_the_road():
    stage_chunk()
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    lidar_sweeps.write_world(BAG, CHUNK, 0, replace(sweeps.world(0), ground_mask=None))
    with pytest.raises(ArtifactFormatError, match="ground_mask.*Patchwork"):
        load(BAG, CHUNK, sweeps.frames("lidar_cc")[0], sweeps, np.array([]))


def test_competing_seeds_keep_one_frame_row_per_return_across_scanners():
    stage_chunk()
    for sid in (0, 1):
        lifted_candidates.write_sweep(
            BAG,
            CHUNK,
            sid,
            lifted_candidates.SweepCandidates(
                np.array([2, 2, 5], np.int32),
                np.array(["mA", "loser", "loser"]),
                np.array([0.9, 0.3, 0.4], np.float32),
                np.array([2, 2, 5], np.int32),
                np.array(["mA", "loser", "loser"]),
            ),
        )
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    fp = load(BAG, CHUNK, sweeps.frames("lidar_cc")[0], sweeps, np.array([]))
    seeds = fp.seeds()
    shared = np.intersect1d(seeds["mA"].point_indices, seeds["loser"].point_indices)
    assert list(zip(fp.sweep_id[shared], fp.point_index[shared])) == [(0, 2), (1, 2)]
    assert seeds["loser"].confidences.tolist() == pytest.approx([0.3, 0.4] * 2)
    assert len(set(zip(fp.sweep_id, fp.point_index))) == fp.n


def test_owned_labels_cannot_silently_substitute_for_missing_candidates():
    import os

    from wato_common.artifact_store import lifted_candidates_path, local_path

    stage_chunk()
    os.remove(local_path(lifted_candidates_path(BAG, CHUNK, 0)))
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    with pytest.raises(ArtifactFormatError, match="re-run semantic_lifting"):
        load(BAG, CHUNK, sweeps.frames("lidar_cc")[0], sweeps, np.array([]))


def test_frustum_rows_map_across_scanners_like_seeds():
    """Each scanner's frustum indexes its own world sweep; in the frame they
    become rows of that sweep's block, and only seeded instances keep one."""
    stage_chunk()
    for sid in (0, 1):
        lifted_candidates.write_sweep(
            BAG,
            CHUNK,
            sid,
            lifted_candidates.SweepCandidates(
                np.array([2], np.int32),
                np.array(["mA"]),
                np.array([0.9], np.float32),
                np.array([2, 3, 7, 4], np.int32),
                np.array(["mA", "mA", "mA", "unseeded"]),
            ),
        )
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    fp = load(BAG, CHUNK, sweeps.frames("lidar_cc")[0], sweeps, np.array([]))
    frustum = fp.frustums()
    assert set(frustum) == {"mA"}
    keys = sorted(zip(fp.sweep_id[frustum["mA"]], fp.point_index[frustum["mA"]]))
    assert keys == [(s, i) for s in (0, 1) for i in (2, 3, 7)]


def test_ground_inside_a_frustum_is_a_format_error():
    stage_chunk()
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    c = lifted_candidates.read_sweep(BAG, CHUNK, 0)
    lifted_candidates.write_sweep(
        BAG,
        CHUNK,
        0,
        replace(
            c,
            frustum_point_indices=np.r_[c.frustum_point_indices, 130].astype(np.int32),
            frustum_instance_ids=np.r_[c.frustum_instance_ids, ["mA"]],
        ),
    )
    world = sweeps.world(0)
    ground = np.zeros(world.n_points, bool)
    ground[130] = True  # a return of blob D, claimed by no mask
    lidar_sweeps.write_world(BAG, CHUNK, 0, replace(world, ground_mask=ground))
    with pytest.raises(ArtifactFormatError, match="ground"):
        load(BAG, CHUNK, sweeps.frames("lidar_cc")[0], sweeps, np.array([]))


# StaticNeighbours: the static returns of the frames around a frame, for the
# verification bank's multi-frame clustering.


def test_the_window_is_the_neighbouring_frames_clipped_to_the_chunk():
    from wato_proposal_generation.frame_points import StaticNeighbours

    n = StaticNeighbours(None, [None] * 10, 3)
    assert n.window(0) == [1, 2, 3]
    assert n.window(5) == [2, 3, 4, 6, 7, 8]
    assert n.window(9) == [6, 7, 8]
    assert StaticNeighbours(None, [None] * 10, 0).window(4) == []
    with pytest.raises(ValueError):
        StaticNeighbours(None, [], -1)


def _mark(sid, ground_rows=(), dynamic_rows=()):
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    world = sweeps.world(sid)
    ground = np.zeros(world.n_points, bool)
    ground[list(ground_rows)] = True
    lidar_sweeps.write_world(BAG, CHUNK, sid, replace(world, ground_mask=ground))
    dynamic = np.zeros(world.n_points, bool)
    dynamic[list(dynamic_rows)] = True
    lidar_sweeps.write_dynamic_mask(BAG, CHUNK, sid, dynamic)
    return world.xyz[~ground & ~dynamic]


def test_neighbours_are_the_other_frames_static_non_ground_returns():
    from wato_proposal_generation.frame_points import StaticNeighbours

    stage_chunk()  # two frames: sweeps (0, 1) and (2, 3)
    static = {
        0: _mark(0, ground_rows=range(0, 5)),
        1: _mark(1, dynamic_rows=range(10, 30)),
        2: _mark(2, ground_rows=range(3), dynamic_rows=range(50, 60)),
        3: _mark(3),
    }
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    frames = sweeps.frames("lidar_cc")
    assert [f.sweep_ids for f in frames] == [(0, 1), (2, 3)]
    n = StaticNeighbours(sweeps, frames, 1)
    # Visited in order (cached) and fresh, the same points in sweep order.
    first, second = n.around(0), n.around(1)
    assert np.array_equal(first, np.concatenate([static[2], static[3]]))
    assert np.array_equal(second, np.concatenate([static[0], static[1]]))
    assert np.array_equal(StaticNeighbours(sweeps, frames, 1).around(1), second)
    assert StaticNeighbours(sweeps, frames, 0).around(0).shape == (0, 3)


def test_neighbours_need_the_ground_mask():
    from wato_proposal_generation.frame_points import StaticNeighbours

    stage_chunk()
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    lidar_sweeps.write_world(BAG, CHUNK, 2, replace(sweeps.world(2), ground_mask=None))
    with pytest.raises(ArtifactFormatError):
        StaticNeighbours(sweeps, sweeps.frames("lidar_cc"), 1).around(0)


def test_voxel_sample_keeps_the_last_point_of_each_voxel_in_input_order():
    from wato_proposal_generation.frame_points import voxel_sample

    xyz = np.array(
        [
            [0.01, 0.01, 0.01],  # voxel A
            [5.00, 0.00, 0.00],  # voxel B
            [0.05, 0.09, 0.02],  # voxel A again: the last of A
            [-0.01, 0.0, 0.0],  # a negative coordinate: its own voxel
            [5.05, 0.05, 0.05],  # voxel B again: the last of B
        ]
    )
    assert np.array_equal(voxel_sample(xyz, 0.1), xyz[[2, 3, 4]])
    # Points already a voxel apart are all kept.
    spread = np.arange(30, dtype=float).reshape(10, 3) * 0.2
    assert np.array_equal(voxel_sample(spread, 0.1), spread)
    assert voxel_sample(np.zeros((0, 3)), 0.1).shape == (0, 3)


def test_neighbours_are_voxel_sampled_when_asked():
    from wato_proposal_generation.frame_points import StaticNeighbours, voxel_sample

    stage_chunk()
    sweeps = lidar_sweeps.ProcessedSweeps.load(BAG, CHUNK)
    frames = sweeps.frames("lidar_cc")
    whole = StaticNeighbours(sweeps, frames, 1).around(0)
    sampled = StaticNeighbours(sweeps, frames, 1, voxel_m=0.5).around(0)
    assert np.array_equal(sampled, voxel_sample(whole, 0.5))
    assert len(sampled) < len(whole)
    with pytest.raises(ValueError):
        StaticNeighbours(sweeps, frames, 1, voxel_m=-0.1)
