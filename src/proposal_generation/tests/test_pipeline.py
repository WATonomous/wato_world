"""End to end over one staged chunk (tests/_staging.py)."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace

import numpy as np
import pytest

from wato_common import manifest as common_manifest
from wato_common.made_from import OutdatedOutputsError
from wato_common.artifact_store import (
    chunk_root,
    local_path,
    motion_clusters_path,
    proposals_path,
    proposal_refinement_path,
)
from wato_common.artifacts import lifted_candidates, lifted_labels, proposals
from wato_common.artifacts.lidar_sweeps import CanonicalLidarError
from wato_common.io.parquet_io import read_rows
from wato_proposal_generation.config import (
    ComponentConfig,
    FramesConfig,
    LiftedConfig,
    VerificationConfig,
)
from wato_proposal_generation.pipeline import process_chunk, run

from ._staging import BAG, CHUNK, N_FRAMES, sweep_id, stage_chunk, stage_masks

# The LiDAR half of verification alone: the staged chunk has no images.
NO_MASKS = {"min_mask_iou": None}


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _cfg(canonical: str | None = "lidar_cc") -> ComponentConfig:
    return ComponentConfig(
        frames=FramesConfig(canonical_lidar=canonical),
        lifted=LiftedConfig(support_method="scan_clusters", verification=NO_MASKS),
    )


def _by_id() -> dict[str, proposals.Proposal]:
    return {p.proposal_id: p for p in proposals.read(BAG, CHUNK)}


def test_every_object_gets_its_source_and_fused_rows():
    stage_chunk()
    counts = process_chunk(_cfg(), BAG, CHUNK)
    # Per frame: A and C (D fails the motion gate) / A and B / A+B+C fused.
    assert counts == {
        "lidar_mos": 2 * N_FRAMES,
        "lifted": 2 * N_FRAMES,
        "fused": 3 * N_FRAMES,
        "fused_matched": N_FRAMES,
    }
    rows = _by_id()
    for f in range(N_FRAMES):
        ref = sweep_id(f, "lidar_cc")
        frame_rows = [p for p in rows.values() if p.sweep_id == ref]
        assert {p.sweep_ids for p in frame_rows} == {(ref, ref + 1)}
        assert {p.frame_id for p in frame_rows} == {f}

        mos_a, mos_c = rows[f"mos-{3 * f}"], rows[f"mos-{3 * f + 1}"]
        assert mos_a.cls == "car" and mos_a.supporting_masklet_ids == ("mA",)
        assert mos_c.cls is None and mos_c.supporting_cam_ids == ()
        assert mos_a.motion_score == 2.0 and mos_a.lift_confidence is None
        # Step F's box started 0.3 m up; it now reaches the ground.
        assert mos_a.cz - mos_a.h / 2 == pytest.approx(0.0)

        lifted_a = rows[f"lifted-mA-{ref:06d}"]
        # The bleed point at (30, 30) is not part of car A's box.
        assert lifted_a.cx == pytest.approx(10.0, abs=0.5)
        assert lifted_a.lidar_point_count == 80
        assert lifted_a.lift_confidence == pytest.approx(0.9)

        fused = [p for p in frame_rows if p.provenance == "fused"]
        pair = [p for p in fused if len(p.member_proposal_ids) == 2]
        assert len(pair) == 1
        assert set(pair[0].member_proposal_ids) == {
            mos_a.proposal_id,
            lifted_a.proposal_id,
        }
        assert pair[0].cls == "car"
        alone = {p.member_proposal_ids[0]: p for p in fused if p not in pair}
        assert set(alone) == {mos_c.proposal_id, f"lifted-mB-{ref:06d}"}
        assert alone[mos_c.proposal_id].cls is None
        assert alone[mos_c.proposal_id].motion_score is None


def test_recovered_static_support_survives_io_boxing_and_unmatched_fusion():
    stage_chunk()
    for sid in range(2 * N_FRAMES):
        labels = lifted_labels.read_sweep(BAG, CHUNK, sid)
        # Remove ten of each scanner's forty B labels. The returns remain in
        # the full scan, without motion support. DBSCAN may leave peripheral
        # returns as noise; matching must still recover the missing surface.
        drop = np.flatnonzero(labels.instance_ids == "mB")[-10:]
        keep = ~np.isin(np.arange(labels.point_indices.size), drop)
        lifted_labels.write_sweep(
            BAG,
            CHUNK,
            sid,
            replace(
                labels,
                **{
                    name: getattr(labels, name)[keep]
                    for name in (
                        "point_indices",
                        "instance_ids",
                        "classes",
                        "confidences",
                        "n_supporting_cameras",
                        "n_disagreeing_cameras",
                    )
                },
            ),
        )
        candidates = lifted_candidates.read_sweep(BAG, CHUNK, sid)
        drop = np.flatnonzero(candidates.instance_ids == "mB")[-10:]
        keep = ~np.isin(np.arange(candidates.point_indices.size), drop)
        lifted_candidates.write_sweep(
            BAG,
            CHUNK,
            sid,
            replace(
                candidates,
                point_indices=candidates.point_indices[keep],
                instance_ids=candidates.instance_ids[keep],
                confidences=candidates.confidences[keep],
            ),
        )
    process_chunk(_cfg(), BAG, CHUNK)
    rows = _by_id()
    audit = read_rows(proposal_refinement_path(BAG, CHUNK))
    assert len(audit) == 2 * N_FRAMES
    for record in [r for r in audit if r["instance_id"] == "mB"]:
        sid = record["sweep_id"]
        source = rows[f"lifted-mB-{sid:06d}"]
        assert 78 <= source.lidar_point_count <= 80
        assert source.lift_seed_point_count == 60
        fused = next(
            p for p in rows.values() if p.member_proposal_ids == (source.proposal_id,)
        )
        assert fused.lidar_point_count == source.lidar_point_count
        assert fused.lift_seed_point_count is None
        assert record["status"] == "replaced" and record["emitted"]
        assert record["n_seed_points"] == 60
        assert record["n_refined_points"] == source.lidar_point_count
        assert record["n_added_points"] >= 18 and record["n_removed_points"] == 0
        assert record["best_iou"] == pytest.approx(60 / source.lidar_point_count)


def test_run_skips_done_chunks_and_writes_a_manifest(caplog):
    caplog.set_level(logging.INFO)
    stage_chunk()
    run(_cfg(), bag_id=BAG)
    manifest = os.path.join(
        local_path(chunk_root(BAG, CHUNK)),
        common_manifest.component_manifest_name("proposal_generation"),
    )
    with open(manifest, encoding="utf-8") as fh:
        assert "motion_clusters" in json.load(fh)["inputs"]
    mtime = os.path.getmtime(local_path(proposals_path(BAG, CHUNK)))
    run(_cfg(), bag_id=BAG)
    assert "already complete" in caplog.text
    assert os.path.getmtime(local_path(proposals_path(BAG, CHUNK))) == mtime
    run(_cfg(), bag_id=BAG, force=True)


def test_parallel_run_matches_sequential_and_names_failed_chunks():
    """Chunks run across workers write what one process writes; a chunk that
    fails doesn't stop the rest, and the run then raises naming it."""
    from wato_common.artifact_store import chunks_index_path
    from wato_common.io.parquet_io import write_table
    from wato_common.schemas import CHUNK_SCHEMA

    stage_chunk()
    run(_cfg(), bag_id=BAG)
    sequential = sorted(read_rows(proposals_path(BAG, CHUNK)), key=str)
    rows = read_rows(chunks_index_path(BAG))
    write_table(
        rows + [dict(rows[0], chunk_id="9999")], CHUNK_SCHEMA, chunks_index_path(BAG)
    )
    with pytest.raises(RuntimeError, match="9999"):
        run(_cfg(), bag_id=BAG, force=True, workers=2)
    assert sorted(read_rows(proposals_path(BAG, CHUNK)), key=str) == sequential


def test_a_canonical_lidar_lidar_preprocessing_did_not_use_fails():
    """Every frame has one lidar_ne sweep too, but Step F stamped its clusters
    with lidar_cc's time."""
    stage_chunk()
    with pytest.raises(CanonicalLidarError, match="Step F cluster"):
        process_chunk(_cfg("lidar_ne"), BAG, CHUNK)
    with pytest.raises(CanonicalLidarError, match="lidar_nw"):
        process_chunk(_cfg("lidar_nw"), BAG, CHUNK)


def test_without_a_canonical_lidar_step_f_frames_disagree():
    """Frames regrouped per sweep no longer match Step F's per-tick clusters."""
    stage_chunk()
    with pytest.raises(CanonicalLidarError, match="Step F cluster"):
        process_chunk(_cfg(None), BAG, CHUNK)


def test_missing_upstream_names_the_step_to_run():
    stage_chunk()
    os.remove(local_path(motion_clusters_path(BAG, CHUNK)))
    with pytest.raises(FileNotFoundError, match="motion_clusters.parquet"):
        process_chunk(_cfg(), BAG, CHUNK)


def test_false_provisional_owner_cannot_erase_true_objects_candidate_support():
    stage_chunk()
    ghost = lifted_labels.LiftedInstance(
        "ghost", "truck", ("ghost",), ("CAM_FRONT",), 24, 4
    )
    lifted_labels.write_instances(
        BAG, CHUNK, lifted_labels.read_instances(BAG, CHUNK) + [ghost]
    )
    for sid in range(2 * N_FRAMES):
        labels = lifted_labels.read_sweep(BAG, CHUNK, sid)
        # Every real A return lost its provisional 2D ownership. The retained
        # independent mA hypothesis still claims all of them, plus one bleed.
        ids = labels.instance_ids.copy()
        classes = labels.classes.copy()
        ids[ids == "mA"] = "ghost"
        classes[ids == "ghost"] = "truck"
        lifted_labels.write_sweep(
            BAG, CHUNK, sid, replace(labels, instance_ids=ids, classes=classes)
        )
        candidates = lifted_candidates.read_sweep(BAG, CHUNK, sid)
        lifted_candidates.write_sweep(
            BAG,
            CHUNK,
            sid,
            lifted_candidates.SweepCandidates(
                np.r_[candidates.point_indices, np.arange(6)].astype(np.int32),
                np.r_[candidates.instance_ids, ["ghost"] * 6],
                np.r_[candidates.confidences, np.full(6, 1.0)].astype(np.float32),
                np.r_[candidates.frustum_point_indices, np.arange(6)].astype(np.int32),
                np.r_[candidates.frustum_instance_ids, ["ghost"] * 6],
            ),
        )
    cfg = _cfg()
    # No scan expansion can hide lost claims: the default radius path only
    # removes seed outliers, so all 80 A returns must come from candidates.
    cfg.lifted.support_method = "largest_group"
    process_chunk(cfg, BAG, CHUNK)
    rows = _by_id()
    for f in range(N_FRAMES):
        sid = sweep_id(f, "lidar_cc")
        real = rows[f"lifted-mA-{sid:06d}"]
        assert real.lidar_point_count == real.lift_seed_point_count == 80
        assert real.cls == "car"
        assert f"lifted-ghost-{sid:06d}" not in rows
        assert rows[f"mos-{3 * f}"].cls == "car"
        assert rows[f"mos-{3 * f}"].supporting_masklet_ids == ("mA",)
    audit = read_rows(proposal_refinement_path(BAG, CHUNK))
    assert all(not r["emitted"] for r in audit if r["instance_id"] == "ghost")


def _verifying(method: str = "largest_group") -> ComponentConfig:
    cfg = _cfg()
    cfg.lifted.support_method = method
    return cfg


@pytest.mark.parametrize("method", ["largest_group", "scan_clusters"])
def test_verified_lifted_rows_carry_the_verdict_and_fused_rows_do_not(method):
    """Cars A and B: every return is claimed and inside the frustum, so each
    is one distinct segment (IoU near 1, containment 1) whatever boxes it."""
    stage_chunk()
    process_chunk(_verifying(method), BAG, CHUNK)
    rows = proposals.read(BAG, CHUNK)
    lifted = [p for p in rows if p.provenance == "lifted"]
    assert lifted and all(p.lidar_verified is True for p in lifted)
    assert all(p.lidar_verified is None for p in rows if p.provenance != "lifted")
    audit = read_rows(proposal_refinement_path(BAG, CHUNK))
    assert {r["verify_status"] for r in audit} == {"verified"}
    assert all(r["verify_containment"] == 1.0 for r in audit)


def test_a_segment_reaching_beyond_the_frustum_is_not_verified():
    """Restrict car B's claims and frustum to 70% of its returns: the B
    segment still matches the seed (IoU 0.7 > 0.5) but 30% of it lies outside
    the frustum, so it belongs to something larger than the mask (FGR)."""
    stage_chunk()
    for f in range(N_FRAMES):
        for sid in (sweep_id(f, "lidar_cc"), sweep_id(f, "lidar_ne")):
            c = lifted_candidates.read_sweep(BAG, CHUNK, sid)
            b = np.flatnonzero(c.instance_ids == "mB")
            drop = b[: int(round(0.3 * b.size))]
            keep = np.setdiff1d(np.arange(c.point_indices.size), drop)
            lifted_candidates.write_sweep(
                BAG,
                CHUNK,
                sid,
                lifted_candidates.SweepCandidates(
                    c.point_indices[keep],
                    c.instance_ids[keep],
                    c.confidences[keep],
                    c.point_indices[keep],
                    c.instance_ids[keep],
                ),
            )
    process_chunk(_verifying(), BAG, CHUNK)
    audit = {
        r["instance_id"]: r for r in read_rows(proposal_refinement_path(BAG, CHUNK))
    }
    assert audit["mA"]["lidar_verified"] is True
    assert audit["mB"]["verify_status"] == "containment_below_threshold"
    assert audit["mB"]["verify_containment"] == pytest.approx(0.7, abs=0.05)
    rows = proposals.read(BAG, CHUNK)
    assert all(
        p.lidar_verified is False
        for p in rows
        if p.provenance == "lifted" and p.proposal_id.startswith("lifted-mB")
    )


def test_without_verification_the_verdict_is_null():
    stage_chunk()
    cfg = _cfg()
    cfg.lifted.verification.enabled = False
    process_chunk(cfg, BAG, CHUNK)
    rows = proposals.read(BAG, CHUNK)
    assert all(p.lidar_verified is None for p in rows)
    audit = read_rows(proposal_refinement_path(BAG, CHUNK))
    assert all(
        r["lidar_verified"] is None and r["verify_status"] is None for r in audit
    )


def _claim_fraction(instance: str, fraction: float, frustum_all: bool) -> None:
    """Keep only `fraction` of an instance's claims in every sweep; its
    frustum keeps all its returns (frustum_all) or only the kept claims."""
    for f in range(N_FRAMES):
        for sid in (sweep_id(f, "lidar_cc"), sweep_id(f, "lidar_ne")):
            c = lifted_candidates.read_sweep(BAG, CHUNK, sid)
            mine = np.flatnonzero(c.instance_ids == instance)
            drop = mine[: int(round((1 - fraction) * mine.size))]
            keep = np.setdiff1d(np.arange(c.point_indices.size), drop)
            frustum = np.ones(c.frustum_point_indices.size, bool)
            if not frustum_all:
                # Only this instance's frustum shrinks, to its kept claims.
                frustum &= ~(
                    (c.frustum_instance_ids == instance)
                    & np.isin(c.frustum_point_indices, c.point_indices[drop])
                )
            lifted_candidates.write_sweep(
                BAG,
                CHUNK,
                sid,
                lifted_candidates.SweepCandidates(
                    c.point_indices[keep],
                    c.instance_ids[keep],
                    c.confidences[keep],
                    c.frustum_point_indices[frustum],
                    c.frustum_instance_ids[frustum],
                ),
            )


def test_verified_clusters_box_the_verifying_segment_and_leave_the_rest():
    """mA claims 70% of car A, all of it inside its frustum: verified, so its
    box takes the whole A segment (80 returns per frame). mB claims 70% of B
    with a frustum of only those: unverified, so largest_group keeps its 70%."""
    stage_chunk()
    _claim_fraction("mA", 0.7, frustum_all=True)
    _claim_fraction("mB", 0.7, frustum_all=False)
    process_chunk(_verifying("verified_clusters"), BAG, CHUNK)
    rows = _by_id()
    audit = {
        (r["sweep_id"], r["instance_id"]): r
        for r in read_rows(proposal_refinement_path(BAG, CHUNK))
    }
    for f in range(N_FRAMES):
        ref = sweep_id(f, "lidar_cc")
        a, b = rows[f"lifted-mA-{ref:06d}"], rows[f"lifted-mB-{ref:06d}"]
        assert a.lidar_verified and a.lidar_point_count == 80
        assert a.lift_seed_point_count == 56  # 70% of 80 claimed returns
        assert audit[(ref, "mA")]["status"] == "verified_cluster"
        assert not b.lidar_verified and b.lidar_point_count == 56
        assert audit[(ref, "mB")]["status"] == "largest_group"


def test_verified_clusters_need_verification():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="verification"):
        LiftedConfig(
            support_method="verified_clusters",
            verification={"enabled": False},
        )


def _aggregating(n: int, voxel_m: float = 0.0) -> ComponentConfig:
    """Every neighbour return pooled unless voxel_m (CPD's sampling) is set."""
    cfg = _verifying()
    cfg.lifted.verification.aggregate_frames = n
    cfg.lifted.verification.aggregate_voxel_m = voxel_m
    return cfg


def _geometry(rows):
    return {
        p.proposal_id: (p.cx, p.cy, p.cz, p.w, p.l, p.h, p.heading, p.cls) for p in rows
    }


def test_multi_frame_verification_pools_the_neighbours_and_keeps_the_boxes():
    """aggregate_frames 1 on the two-frame chunk: each frame's bank clusters
    its own rows with the other frame's static returns (all of them here: no
    ground, no dynamic mask). The static cars still verify on their own rows,
    and no box changes: verification never touches geometry."""
    stage_chunk()
    process_chunk(_aggregating(0), BAG, CHUNK)
    single_rows = proposals.read(BAG, CHUNK)
    single = {
        (r["sweep_id"], r["instance_id"]): r
        for r in read_rows(proposal_refinement_path(BAG, CHUNK))
    }
    process_chunk(_aggregating(1), BAG, CHUNK)
    pooled_rows = proposals.read(BAG, CHUNK)
    pooled = {
        (r["sweep_id"], r["instance_id"]): r
        for r in read_rows(proposal_refinement_path(BAG, CHUNK))
    }
    assert _geometry(pooled_rows) == _geometry(single_rows)
    assert pooled.keys() == single.keys()
    n_sweep = {s: lidar_points(s) for f in range(N_FRAMES) for s in _sweeps(f)}
    for (sid, iid), r in pooled.items():
        f = 0 if sid == sweep_id(0, "lidar_cc") else 1
        own = sum(n_sweep[s] for s in _sweeps(f))
        others = sum(n_sweep[s] for s in _sweeps(1 - f))
        assert single[(sid, iid)]["n_bank_points"] == own
        assert r["n_bank_points"] == own + others
        assert r["lidar_verified"] is True and r["verify_containment"] == 1.0
        # Sizes are counted on the frame's rows: never beyond the frame.
        assert r["n_verify_cluster_points"] <= own


def _sweeps(f):
    return (sweep_id(f, "lidar_cc"), sweep_id(f, "lidar_ne"))


def lidar_points(sid):
    from wato_common.artifacts.lidar_sweeps import ProcessedSweeps

    return ProcessedSweeps.load(BAG, CHUNK).world(sid).n_points


def test_multi_frame_verification_drops_the_other_frames_movers():
    """Mark every return of frame 1 dynamic: frame 0's bank pools nothing
    from it, frame 1's pools all of frame 0 (whose mask is empty)."""
    from wato_common.artifacts import lidar_sweeps

    stage_chunk()
    for s in _sweeps(1):
        lidar_sweeps.write_dynamic_mask(BAG, CHUNK, s, np.ones(lidar_points(s), bool))
    process_chunk(_aggregating(1), BAG, CHUNK)
    audit = read_rows(proposal_refinement_path(BAG, CHUNK))
    n0 = sum(lidar_points(s) for s in _sweeps(0))
    n1 = sum(lidar_points(s) for s in _sweeps(1))
    for r in audit:
        if r["sweep_id"] == sweep_id(0, "lidar_cc"):
            assert r["n_bank_points"] == n0
        else:
            assert r["n_bank_points"] == n1 + n0


def test_multi_frame_verification_voxel_samples_only_the_neighbours():
    """CPD's voxel sampling thins the pooled neighbours, never the frame's own
    rows (each is judged), and leaves every box as it is."""
    from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
    from wato_proposal_generation.frame_points import StaticNeighbours

    stage_chunk()
    process_chunk(_aggregating(1), BAG, CHUNK)
    whole_rows = proposals.read(BAG, CHUNK)
    process_chunk(_aggregating(1, voxel_m=0.1), BAG, CHUNK)
    sampled_rows = proposals.read(BAG, CHUNK)
    assert _geometry(sampled_rows) == _geometry(whole_rows)
    sweeps = ProcessedSweeps.load(BAG, CHUNK)
    frames = sweeps.frames("lidar_cc")
    for r in read_rows(proposal_refinement_path(BAG, CHUNK)):
        f = 0 if r["sweep_id"] == sweep_id(0, "lidar_cc") else 1
        own = sum(lidar_points(s) for s in _sweeps(f))
        others = StaticNeighbours(sweeps, frames, 1, voxel_m=0.1).around(f)
        assert r["n_bank_points"] == own + len(others)
        assert len(others) < sum(lidar_points(s) for s in _sweeps(1 - f))


@pytest.mark.parametrize("method", ["scan_clusters", "largest_group"])
def test_sal_refines_on_the_one_scan_while_verification_pools(monkeypatch, method):
    """SAL clusters the scan alone (SAL App. A.1) even when verification
    pools CPD's neighbours, so it gets a bank of its own; the other methods
    are handed the verification bank (verified_clusters names its clusters),
    the pooled one."""
    from wato_proposal_generation import lifted
    from wato_proposal_generation import pipeline as pipeline_mod

    pooled, handed = [], []
    real_pool, real_refine = pipeline_mod.build_pooled_bank, lifted.refine_support

    def pool_spy(*args, **kwargs):
        bank = real_pool(*args, **kwargs)
        pooled.append(id(bank))
        return bank

    def refine_spy(fp, instances, cfg, bank=None, verdicts=None):
        handed.append(id(bank))
        return real_refine(fp, instances, cfg, bank=bank, verdicts=verdicts)

    monkeypatch.setattr(pipeline_mod, "build_pooled_bank", pool_spy)
    monkeypatch.setattr(lifted, "refine_support", refine_spy)
    stage_chunk()
    cfg = _aggregating(1)
    cfg.lifted.support_method = method
    process_chunk(cfg, BAG, CHUNK)
    assert len(pooled) == len(handed) == N_FRAMES
    # Frame by frame: both banks of a frame are alive at once (ids are
    # reused across frames).
    if method == "scan_clusters":
        assert all(h != p for h, p in zip(handed, pooled))
    else:
        assert handed == pooled
    for r in read_rows(proposal_refinement_path(BAG, CHUNK)):
        f = 0 if r["sweep_id"] == sweep_id(0, "lidar_cc") else 1
        own = sum(lidar_points(s) for s in _sweeps(f))
        assert r["n_bank_points"] > own  # the verification bank's size


def test_proposals_made_with_other_settings_are_not_reused():
    stage_chunk()
    run(_cfg(), bag_id=BAG)
    other = _cfg()
    other.fusion.min_shared_points += 1
    with pytest.raises(OutdatedOutputsError, match="fusion.min_shared_points"):
        run(other, bag_id=BAG)
    run(other, bag_id=BAG, force=True)


@pytest.mark.parametrize(
    "rows, agrees",
    [
        (slice(20, 24), True),  # the car the returns are on
        (slice(14, 22), False),  # one behind it
    ],
)
def test_a_verified_row_says_whether_its_box_is_the_masks(rows, agrees):
    stage_chunk(with_camera=True)
    stage_masks(rows)
    cfg = _verifying("largest_group")
    cfg.lifted.verification = VerificationConfig()
    process_chunk(cfg, BAG, CHUNK)
    rows_of = {"mA": [], "mB": []}
    for p in proposals.read(BAG, CHUNK):
        if p.provenance == "lifted":
            assert p.lidar_verified
            rows_of[p.supporting_masklet_ids[0]].append(p.mask_agrees)
    assert set(rows_of["mA"]) == {agrees}
    assert set(rows_of["mB"]) == {None}  # no image shows it
    audit = [
        r
        for r in read_rows(proposal_refinement_path(BAG, CHUNK))
        if r["instance_id"] == "mA"
    ]
    assert {(r["verify_status"], r["mask_agrees"]) for r in audit} == {
        ("verified", agrees)
    }
    assert all((r["verify_mask_iou"] > 0.5) == agrees for r in audit)


def test_masks_missing_for_verification_name_the_step_to_run():
    stage_chunk(with_camera=True)
    cfg = _verifying()
    cfg.lifted.verification = VerificationConfig()
    with pytest.raises(FileNotFoundError, match="run perception_2d"):
        process_chunk(cfg, BAG, CHUNK)


def test_a_record_that_cannot_be_saved_fails_the_run():
    """The outputs are written; without the record nothing says what made them."""
    stage_chunk()
    blocked = local_path(
        f"{chunk_root(BAG, CHUNK)}/manifest_proposal_generation.json.tmp"
    )
    os.makedirs(blocked)
    with pytest.raises(
        RuntimeError, match="manifest_proposal_generation.json.*IsADirectoryError"
    ):
        run(_cfg(), bag_id=BAG)
    os.rmdir(blocked)
    with pytest.raises(OutdatedOutputsError, match="left no manifest"):
        run(_cfg(), bag_id=BAG)
