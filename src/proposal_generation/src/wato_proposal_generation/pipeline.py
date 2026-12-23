"""proposal_generation pipeline orchestrator.

Per chunk, frame by frame (lidar_preprocessing's frame_sync frames, regrouped
with ProcessedSweeps.frames on the configured canonical LiDAR):
  1. Load all non-ground frame points with their provisional semantic/motion
     labels, independent lifted candidates and each instance's 2D box
     frustum. Refine each candidate before resolving 3D ownership;
     scan_clusters matches against the multiscale DBSCAN bank, largest_group
     retains legacy cleanup. With lifted.verification, every seeded instance
     is checked against the same bank: does a distinct LiDAR segment inside
     its frustum back it (verification.py)? With
     lifted.verification.aggregate_frames, verification's bank also clusters
     the neighbouring frames' static returns, voxel-sampled as CPD's
     (frame_points.StaticNeighbours), and is judged on the frame's rows
     (scan_refinement.build_pooled_bank); scan_clusters then refines on a
     one-scan bank of its own.
  2. lifted: a pedestrian's or bicycle's support cut to OpenBox's largest
     HDBSCAN cluster and statistical inliers (deformable.py); coverage
     suppression, proposed exclusive 3D support, and box gates (size_gate
     first) against accepted owners; a gated pedestrian's or bicycle's box
     extended to its class mean on the ground (here, in 3 and in 5:
     deformable.class_box); commit ownership only after
     acceptance (lifted.py). Each box carries its instance's verdict
     (lidar_verified) and whether its mask shows the thing the box is on
     (mask_agrees, sight.py: read from the masks and the detector's boxes).
  3. lidar_mos: one box per gated Step F cluster, classed only by camera seed
     points retained by the surviving 3D owners (lidar_mos.py); a classed box
     too big for its class is dropped (size_gate).
  4. fusion_detector (when enabled): one row per kept detection_3d box, with
     the points inside it (detector.py).
  5. fused: one box per object, merging a lidar_mos and a lifted box that
     share points unless their union is too big for the class (size_gate),
     then the detector box that shares the object's points (fusion.py).
Then every row goes to proposals.parquet (wato_common.artifacts.proposals).

A missing or malformed upstream artifact stops the run rather than leaving a
partial proposals file behind.
"""

from __future__ import annotations

import functools
import logging
import multiprocessing
import os
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np

from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    calibration_path,
    chunk_root,
    detections_3d_path,
    frame_index_path,
    ground_path,
    lidar_proc_dir,
    lidar_proc_index_path,
    lifted_instances_path,
    lifted_stats_path,
    local_path,
    motion_clusters_path,
    poses_path,
    proposals_path,
    proposal_refinement_path,
    semantic_lifting_dir,
)
from wato_common.artifacts import ground as ground_artifact
from wato_common.artifacts import (
    detections_3d,
    lifted_labels,
    masklets,
    motion_proposals,
    proposals,
)
from wato_common.artifacts.ground import GroundGrid
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
from wato_common.artifacts.proposals import Proposal
from wato_proposal_generation import (
    _dbscan_kernel,
    detector,
    fusion,
    lidar_mos,
    lifted,
    sight,
)
from wato_proposal_generation import frame_points as frame_points_mod
from wato_proposal_generation.config import ComponentConfig
from wato_proposal_generation.io import load_chunks, write_refinement_audit
from wato_proposal_generation.scan_refinement import build_bank, build_pooled_bank
from wato_proposal_generation.verification import verify

log = logging.getLogger(__name__)

_COMPONENT = "proposal_generation"


def _reads_masks(cfg: ComponentConfig) -> bool:
    v = cfg.lifted.verification
    return v.enabled and v.min_mask_iou is not None


def _check_inputs(bag_id: str, chunk_id: str, cfg: ComponentConfig) -> None:
    """Name the upstream step to run when a chunk's inputs are missing."""
    required = {
        "lidar_proc_index.parquet (run lidar_preprocessing)": lidar_proc_index_path(
            bag_id, chunk_id
        ),
        "ground.npz (run lidar_preprocessing)": ground_path(bag_id, chunk_id),
        "motion_clusters.parquet (run lidar_preprocessing's proposals step)": (
            motion_clusters_path(bag_id, chunk_id)
        ),
    }
    missing = [n for n, uri in required.items() if not os.path.exists(local_path(uri))]
    if not lifted_labels.exists(bag_id, chunk_id):
        missing.append("lifted labels (run semantic_lifting)")
    if _reads_masks(cfg) and not masklets.exists(bag_id, chunk_id):
        missing.append("tracklets_2d.parquet (run perception_2d)")
    if cfg.fusion_detector.enabled and not detections_3d.exists(bag_id, chunk_id):
        missing.append("detections_3d.parquet (run detection_3d)")
    if missing:
        raise FileNotFoundError(
            f"chunk {chunk_id!r} of bag {bag_id!r} is missing {', '.join(missing)}"
        )


def _ground(bag_id: str, chunk_id: str) -> Optional[GroundGrid]:
    try:
        return ground_artifact.read(bag_id, chunk_id)
    except ground_artifact.GroundUnavailableError as exc:
        log.warning(
            "chunk %s: no ground grid (status=%r) — boxes keep their own bottoms",
            chunk_id,
            exc.status,
        )
        return None


def process_chunk(cfg: ComponentConfig, bag_id: str, chunk_id: str) -> dict[str, int]:
    """Write the chunk's proposals.parquet; returns rows per provenance."""
    _check_inputs(bag_id, chunk_id, cfg)
    sweeps = ProcessedSweeps.load(bag_id, chunk_id)
    frames = sweeps.frames(cfg.frames.canonical_lidar)
    ground = _ground(bag_id, chunk_id)
    clusters = motion_proposals.read_clusters(bag_id, chunk_id)
    shapes = lidar_mos.track_shapes(clusters)
    gated = lidar_mos.gate(clusters, shapes, cfg.lidar_mos)
    clusters_at = lidar_mos.by_frame(gated, frames)
    gated_ids = np.array(sorted(c.cluster_id for c in gated), dtype=np.int64)
    instances = {
        i.instance_id: i for i in lifted_labels.read_instances(bag_id, chunk_id)
    }
    detections_at: dict[int, list] = {}
    if cfg.fusion_detector.enabled:
        _, dets = detections_3d.read(bag_id, chunk_id)
        for d in dets:
            detections_at.setdefault(d.sweep_id, []).append(d)

    rows: list[Proposal] = []
    audit: list[dict] = []
    lifted_cfg = cfg.lifted
    verifying = lifted_cfg.verification.enabled
    n_verified = n_checked = 0
    min_mask_iou = lifted_cfg.verification.min_mask_iou
    eyes = sight.Eyes(bag_id, chunk_id) if _reads_masks(cfg) else None
    aggregate = verifying and lifted_cfg.verification.aggregate_frames > 0
    neighbours = (
        frame_points_mod.StaticNeighbours(
            sweeps,
            frames,
            lifted_cfg.verification.aggregate_frames,
            lifted_cfg.verification.aggregate_voxel_m,
        )
        if aggregate
        else None
    )
    sal = lifted_cfg.support_method == "scan_clusters" and lifted_cfg.refinement.enabled
    for index, frame in enumerate(frames):
        fp = frame_points_mod.load(bag_id, chunk_id, frame, sweeps, gated_ids)
        seeds = fp.seeds()
        # DBSCAN banks: SAL's refinement clusters the one scan (SAL App. A.1);
        # verification clusters it too, or with CPD's pooled neighbours
        # (aggregate_frames), and then needs a bank of its own.
        scan_bank = verify_bank = None
        n_bank_points = None
        if seeds and (sal or (verifying and not aggregate)):
            scan_bank = build_bank(
                fp.xyz, lifted_cfg.refinement.radii_m, lifted_cfg.refinement.min_samples
            )
            n_bank_points = fp.n
        if seeds and aggregate:
            # CPD's multi-frame clustering: the frame's rows first, then the
            # neighbours' static returns; judged on the frame's rows.
            others = neighbours.around(index)
            verify_bank = build_pooled_bank(
                fp.xyz,
                others,
                lifted_cfg.refinement.radii_m,
                lifted_cfg.refinement.min_samples,
            )
            n_bank_points = fp.n + len(others)
        elif verifying:
            verify_bank = scan_bank
        verdicts = None
        if verifying:
            verdicts = verify(
                {iid: s.point_indices for iid, s in seeds.items()},
                fp.frustums(),
                verify_bank or [],
                fp.n,
                lifted_cfg.verification,
            )
            n_checked += len(verdicts)
            n_verified += sum(v.verified for v in verdicts.values())
        # verified_clusters takes the cluster a verdict names, on the bank
        # that verdict was judged on.
        refined = lifted.refine_support(
            fp,
            instances,
            lifted_cfg,
            bank=scan_bank if sal else verify_bank,
            verdicts=verdicts,
        )
        lifts = lifted.proposals(
            frame,
            fp,
            ground,
            instances,
            lifted_cfg,
            refined,
            verdicts,
            size_gate=cfg.size_gate,
            box_fit=cfg.box_fit,
        )
        dets = detector.proposals(
            frame,
            detections_at.get(frame.reference_sweep_id, []),
            fp,
            cfg.fusion_detector,
        )
        sights = {}
        if eyes is not None:
            sights = eyes.look(frame, lifts, dets, cfg.fusion, min_mask_iou)
            lifts = sight.apply(lifts, sights, min_mask_iou)
        semantic = lifted.semantic_view(fp, lifts)
        mos = lidar_mos.proposals(
            frame,
            clusters_at.get(frame.reference_sweep_id, []),
            semantic,
            ground,
            instances,
            shapes,
            cfg.lidar_mos,
            size_gate=cfg.size_gate,
            deformable=cfg.lifted.deformable,
        )
        by_id = {b.proposal.proposal_id: b.proposal for b in lifts}
        for iid, result in refined.items():
            p = by_id.get(f"lifted-{iid}-{frame.reference_sweep_id:06d}")
            shared = np.intersect1d(result.seed_indices, result.point_indices).size
            v = verdicts.get(iid) if verdicts is not None else None
            seen = sights.get(p.proposal_id) if p is not None else None
            audit.append(
                dict(
                    sweep_id=frame.reference_sweep_id,
                    instance_id=iid,
                    support_method=cfg.lifted.support_method,
                    status=result.status,
                    best_radius_m=result.radius_m,
                    best_cluster_id=result.cluster_id,
                    best_iou=result.iou,
                    n_seed_points=int(result.seed_indices.size),
                    n_refined_points=int(result.point_indices.size),
                    n_added_points=int(result.point_indices.size - shared),
                    n_removed_points=int(result.seed_indices.size - shared),
                    emitted=p is not None,
                    n_box_points=p.lidar_point_count if p is not None else None,
                    n_seed_points_in_box=(
                        p.lift_seed_point_count if p is not None else None
                    ),
                    lidar_verified=v.verified if v else None,
                    verify_status=v.status if v else None,
                    verify_radius_m=v.radius_m if v else None,
                    verify_cluster_id=v.cluster_id if v else None,
                    verify_iou=v.iou if v else None,
                    verify_containment=v.containment if v else None,
                    n_verify_cluster_points=v.cluster_points if v else None,
                    n_frustum_points=v.frustum_points if v else None,
                    mask_agrees=p.mask_agrees if p is not None else None,
                    verify_mask_iou=seen.iou if seen else None,
                    verify_detector=seen.detector if seen else None,
                    n_bank_points=n_bank_points,
                )
            )
        rows += [b.proposal for b in mos] + [b.proposal for b in lifts]
        rows += [b.proposal for b in dets]
        rows += fusion.fuse(
            frame,
            mos,
            lifts,
            fp,
            ground,
            cfg.fusion,
            detector=dets,
            add_unmatched_detector=cfg.fusion_detector.add_unmatched,
            unmatched_detector_min_score=cfg.fusion_detector.unmatched_min_score,
            unmatched_detector_min_points=cfg.fusion_detector.unmatched_min_points,
            size_gate=cfg.size_gate,
            deformable=cfg.lifted.deformable,
            box_fit=cfg.box_fit,
        )
    # proposals.parquet remains the completion marker: diagnostics must exist
    # before it is written, including for instances later dropped by box gates.
    write_refinement_audit(bag_id, chunk_id, audit)
    proposals.write(bag_id, chunk_id, rows)
    counts = fusion.counts(rows)
    log.info("chunk %s: %d frames, proposals %s", chunk_id, len(frames), counts)
    if verifying:
        log.info(
            "chunk %s: LiDAR verification: %d of %d (frame, instance) hypotheses "
            "verified",
            chunk_id,
            n_verified,
            n_checked,
        )
    return counts


def _recipe(cfg: ComponentConfig, bag_id: str, chunk_id: str) -> made_from.Recipe:
    inputs = {
        "lidar_preprocessing": made_from.run_of(
            "lidar_preprocessing", bag_id, chunk_id
        ),
        "lidar_preprocessing proposals": made_from.run_of(
            "lidar_preprocessing", bag_id, chunk_id, "proposals"
        ),
        "semantic_lifting": made_from.run_of("semantic_lifting", bag_id, chunk_id),
    }
    if cfg.fusion_detector.enabled:
        inputs["detection_3d"] = made_from.run_of("detection_3d", bag_id, chunk_id)
    if _reads_masks(cfg):
        inputs["perception_2d masks"] = made_from.run_of(
            "perception_2d", bag_id, chunk_id, "masks"
        )
        inputs["calibration"] = made_from.calibration_id(bag_id, ["cameras"])
        inputs["frame_index"] = made_from.file_id(frame_index_path(bag_id, chunk_id))
        inputs["poses"] = made_from.file_id(poses_path(bag_id, chunk_id))
    return made_from.Recipe.of(cfg, inputs)


def _write_chunk_manifest(
    bag_id: str,
    chunk_id: str,
    config_path: Optional[str],
    cfg: ComponentConfig,
    made: made_from.Recipe,
) -> None:
    """Record the config and inputs behind this chunk's proposals.
    Best-effort: never fails a chunk that succeeded.

    The per-sweep files are too many to hash one by one; their producers'
    manifests (which hash those producers' own inputs and config) and indexes
    stand in for them."""
    root = chunk_root(bag_id, chunk_id)
    components = ["lidar_preprocessing", "semantic_lifting"]
    with_detector = cfg.fusion_detector.enabled
    if with_detector:
        components.append("detection_3d")
    image_inputs = {}
    if _reads_masks(cfg):
        components.append("perception_2d")
        image_inputs = {
            "calibration": calibration_path(bag_id),
            "frame_index": frame_index_path(bag_id, chunk_id),
            "poses": poses_path(bag_id, chunk_id),
        }
    upstream = {
        f"manifest_{c}": f"{root}/{common_manifest.component_manifest_name(c)}"
        for c in components
    }
    detector_inputs = (
        {"detections_3d": detections_3d_path(bag_id, chunk_id)} if with_detector else {}
    )
    try:
        common_manifest.write(
            component="proposal_generation",
            bag_id=bag_id,
            chunk_id=chunk_id,
            inputs={
                "lidar_proc_index": lidar_proc_index_path(bag_id, chunk_id),
                "ground": ground_path(bag_id, chunk_id),
                "motion_clusters": motion_clusters_path(bag_id, chunk_id),
                "lifted_instances": lifted_instances_path(bag_id, chunk_id),
                "lifted_stats": lifted_stats_path(bag_id, chunk_id),
                **detector_inputs,
                **image_inputs,
                **upstream,
            },
            outputs={
                "proposals": proposals_path(bag_id, chunk_id),
                "refinement_audit": proposal_refinement_path(bag_id, chunk_id),
            },
            config_path=config_path,
            extra={
                **made_from.record(
                    _COMPONENT, bag_id, chunk_id, {made_from.OUTPUTS: made}
                ),
                "unhashed_inputs": {
                    "world_sweeps_and_motion_proposals": lidar_proc_dir(
                        bag_id, chunk_id
                    ),
                    "lifted_labels": f"{semantic_lifting_dir(bag_id, chunk_id)}/lifted_labels",
                    "lifted_candidates": (
                        f"{semantic_lifting_dir(bag_id, chunk_id)}/lifted_candidates"
                    ),
                },
            },
            filename=common_manifest.component_manifest_name("proposal_generation"),
        )
    except Exception:  # noqa: BLE001
        log.warning("failed to write manifest for chunk %s", chunk_id, exc_info=True)


def run(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    chunk_id: Optional[str] = None,
    force: bool = False,
    workers: int = 1,
    config_path: Optional[str] = None,
    accept_existing: bool = False,
) -> None:
    """Process one bag (or one chunk) end-to-end.

    Skips chunks whose proposals.parquet exists unless force=True, and raises
    before any work when one was made with other settings or inputs.

    Args:
        workers: concurrent worker processes (>=1); chunks are independent.
        config_path: the config behind ``cfg``, hashed into each manifest.
        accept_existing: compute nothing; record finished chunks that predate
            the record of what made them as made with ``cfg``.

    Raises:
        RuntimeError: naming every chunk that failed, after the others ran.
    """
    chunks = load_chunks(bag_id)
    if not chunks:
        raise FileNotFoundError(
            f"No chunks found for bag {bag_id!r} — run ingest first."
        )
    if chunk_id:
        chunks = [c for c in chunks if c["chunk_id"] == chunk_id]
        if not chunks:
            raise ValueError(f"chunk_id {chunk_id!r} not found for bag {bag_id!r}")

    n_skip = 0
    pending: list[str] = []
    for chunk in chunks:
        cid = chunk["chunk_id"]
        if not force and proposals.exists(bag_id, cid):
            log.info("chunk %s already complete — skipping (use --force)", cid)
            n_skip += 1
            continue
        pending.append(cid)
    made_from.settle(
        _COMPONENT,
        bag_id,
        [c["chunk_id"] for c in chunks if c["chunk_id"] not in pending],
        lambda cid: {made_from.OUTPUTS: _recipe(cfg, bag_id, cid)},
        accept_existing=accept_existing,
        config_path=config_path,
    )
    if accept_existing:
        return

    n_procs = max(1, min(workers, len(pending)))
    worker = functools.partial(
        _chunk_worker, cfg=cfg, bag_id=bag_id, config_path=config_path
    )
    if n_procs == 1:
        _dbscan_kernel.set_threads(os.cpu_count() or 1)
        results = [worker(cid) for cid in pending]
    else:
        log.info("running %d chunks across %d workers", len(pending), n_procs)
        # Spawned, not forked: pyarrow's threads are already running here, and
        # after a bank in this process so is numba's OpenMP pool, which kills
        # a forked child.
        ctx = multiprocessing.get_context("spawn")
        # The bank's kernels are threaded: each frame's bank splits the cores
        # among the chunks running then, so the last chunks don't run on the
        # share they started with while the rest of the machine idles.
        running = ctx.Value("i", 0)
        with ProcessPoolExecutor(
            max_workers=n_procs,
            mp_context=ctx,
            initializer=_dbscan_kernel.share_cores,
            initargs=(running,),
        ) as pool:
            results = list(pool.map(worker, pending))
    failures = [(cid, err) for cid, ok, err in results if not ok]
    log.info(
        "proposal_generation complete for bag %s: %d processed, %d skipped, "
        "%d failed",
        bag_id,
        len(results) - len(failures),
        n_skip,
        len(failures),
    )
    if failures:
        for cid, err in failures:
            log.error("--- chunk %s ---\n%s", cid, err)
        raise RuntimeError(
            f"proposal_generation failed on chunk(s) {[c for c, _ in failures]}"
        )


def _chunk_worker(
    chunk_id: str,
    cfg: ComponentConfig,
    bag_id: str,
    config_path: Optional[str],
) -> tuple[str, bool, str]:
    """One chunk, then its manifest. Module-scope so ProcessPoolExecutor can
    pickle it; returns (chunk_id, ok, error with traceback) so one chunk's
    failure doesn't stop the rest."""
    try:
        with _dbscan_kernel.running_chunk():
            made = _recipe(cfg, bag_id, chunk_id)
            made_from.begin(_COMPONENT, bag_id, chunk_id)
            process_chunk(cfg, bag_id, chunk_id)
        _write_chunk_manifest(bag_id, chunk_id, config_path, cfg, made)
        return (chunk_id, True, "")
    except Exception as exc:  # noqa: BLE001 — reported and raised by run()
        log.exception("chunk %s failed", chunk_id)
        return (
            chunk_id,
            False,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )
