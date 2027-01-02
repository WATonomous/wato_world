"""Semantic lifting pipeline orchestrator.

Per chunk, first find the masks that repeat another mask of their camera's
image (duplicates.py); lifting leaves them out. Then, sweeps in time order:
  Pass 1 — for each sweep, for each camera frame ingest paired with it
  (frame_index):
    a. Skip the frame when its time has no trusted pose, it has no masklets,
       or no depth artifact (perception_2d writes none when its depth fit
       failed).
    b. Project the sweep's world-frame points with the camera's pose at the
       frame's own time (points are world-registered upstream, so no
       sweep-pose / ego-motion term).
    c. Retain every independent mask each non-ground point lands in;
       Patchwork++ ground (the world sweep's ground_mask) takes no label.
    d. Keep the in-mask points that pass the visibility test (UniLiPs Eq. 1)
       against the depth map up close and the sweep's own LiDAR returns.
    e. Each visible point retains all claiming masklets, weighted by det_score.
    f. Each mask's 2D box frustum: every non-ground point in its bounding
       rectangle, visible or not, for proposal_generation's LiDAR verification.
  Then merge one object's masklets into one instance, across cameras from the
  points they both claim and within one from masks that match, and vote its
  class (instances.py).
  Pass 2 — preserve competing point-instance claims and each supported
  instance's frustum in lifted_candidates,
  and write a provisional unique-label view in lifted_labels (voting.py).
  Geometric refinement and final ownership belong to proposal_generation.
  Then write lifted_instances.parquet and
  lifted_stats.parquet (wato_common.artifacts.lifted_labels).

A failure in one chunk propagates: an upstream artifact that is missing or
malformed stops the run rather than leaving partial labels behind. Masks
without depth maps are one: every frame would be skipped and the chunk written
with no instances (``_require_depth``).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    calibration_path,
    chunk_root,
    depth_2d_dir,
    frame_index_path,
    lidar_proc_dir,
    lidar_proc_index_path,
    lifted_instances_path,
    lifted_stats_path,
    local_path,
    masks_2d_dir,
    poses_path,
    semantic_lifting_dir,
    tracklets_2d_path,
)
from wato_common.artifacts import (
    ArtifactFormatError,
    depth,
    lifted_candidates,
    lifted_labels,
)
from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.frame_index import CameraFrame, FrameIndex
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps, WorldSweep
from wato_common.artifacts.masklets import MaskletIndex, MaskletRecord
from wato_common.schemas import ProcessedSweepMeta
from wato_semantic_lifting.config import ComponentConfig
from wato_semantic_lifting.duplicates import find_duplicates
from wato_semantic_lifting.frames import FrameCache, ImageMasks
from wato_semantic_lifting.instances import (
    CoClaims,
    instance_class,
    merge_masklets,
)
from wato_semantic_lifting.io import load_chunks
from wato_semantic_lifting.projection import (
    compute_cam_T_world,
    pixel_indices,
    project_and_clip,
)
from wato_semantic_lifting.stats import build_stats_row
from wato_semantic_lifting.visibility import beam_step_px, lidar_occluder, visible
from wato_semantic_lifting.voting import (
    Candidates,
    Frustum,
    Resolved,
    Votes,
    camera_winners,
    candidates,
    frustum_pairs,
    resolve,
)

log = logging.getLogger(__name__)

_COMPONENT = "semantic_lifting"

# A frame is paired with the sweeps nearest to it in time (~5 on WATO), so
# with sweeps processed in time order a few cached frames per camera suffice.
_FRAMES_CACHED_PER_CAMERA = 4
# The depth artifact has no per-pixel confidence, so a vote's weight is the
# masklet's det_score alone; the floor lets a zero-scored mask break ties.
_MIN_VOTE_SCORE = 1e-3


@dataclass(frozen=True)
class _SweepVotes:
    sweep_id: int
    n_points: int
    votes: Votes
    n_in_any_mask: int
    n_cameras_used: int
    frustum: Frustum


class _ChunkLifter:
    """Pass 1 for one chunk: every sweep's per-camera votes."""

    def __init__(
        self,
        cfg: ComponentConfig,
        bag_id: str,
        chunk_id: str,
        calibration: Calibration,
        records: list[MaskletRecord],
        masks: Mapping[tuple[str, int], ImageMasks],
    ):
        self.cfg = cfg
        self.calibration = calibration
        self.cam_index = {c: i for i, c in enumerate(sorted(calibration.cameras))}
        self.vote_score = np.array(
            [max(r.det_score, _MIN_VOTE_SCORE) for r in records], np.float64
        )
        self.frames = FrameCache(
            bag_id,
            chunk_id,
            masks,
            neighborhood=cfg.visibility.neighborhood,
            max_frames=_FRAMES_CACHED_PER_CAMERA * max(1, len(self.cam_index)),
        )

    def sweep(
        self, sweep: ProcessedSweepMeta, world: WorldSweep, refs: list[CameraFrame]
    ) -> _SweepVotes:
        if world.ground_mask is None:
            raise ArtifactFormatError(
                local_path(sweep.world_path),
                "no ground_mask: lifting needs it (ground neither occludes nor "
                "takes a label); lidar_preprocessing writes it with Patchwork++",
            )
        try:
            step_deg = world.azimuth_res_deg()
        except ValueError as exc:
            raise ArtifactFormatError(
                local_path(sweep.world_path),
                f"{exc}; lifting needs it for the width of its occlusion window",
            ) from exc
        xyz = world.xyz
        # Ground can't occlude: it sits in front of an object's lower edge in the
        # image without hiding it. Nor can it take a label: a mask reaching past
        # that edge, or one covering the road, would paint the road its class.
        not_ground = ~world.ground_mask
        vis_cfg = self.cfg.visibility
        n = int(xyz.shape[0])
        in_mask = np.zeros(n, dtype=bool)
        parts: list[Votes] = []
        rects: list[Frustum] = []
        n_cameras = 0
        for ref in refs:
            if n == 0:
                break
            if ref.world_T_ego is None:
                continue  # untrusted pose at the frame's time
            frame = self.frames.get(ref)
            if frame is None:
                continue
            cam = self.calibration.camera(ref.cam_id)
            W, H = frame.size
            model = cam.model_for_image((W, H))
            uv, d_cam, valid = project_and_clip(
                xyz,
                model,
                compute_cam_T_world(ref.world_T_ego, cam.ego_T_cam),
                (W, H),
            )
            n_cameras += 1
            idx = np.flatnonzero(valid)
            ui, vi = pixel_indices(uv[idx], W, H)
            # Each mask's 2D box frustum: every non-ground return in its
            # rectangle, visible or not (the occluder in front, the background
            # behind), on the same pixels as the claims, so a claim is always
            # in its frustum. Recorded even when no mask pixel holds a return.
            in_frame = not_ground[idx]
            for mask in frame.masks:
                rect = idx[mask.in_rect(ui, vi) & in_frame]
                if rect.size:
                    rects.append(
                        Frustum(rect, np.full(rect.size, mask.label, np.int64))
                    )
            hit = np.zeros(len(idx), bool)
            for mask in frame.masks:
                hit |= mask.sample(ui, vi)
            hit &= in_frame
            if not hit.any():
                continue
            # Every projected return can occlude, not only the in-mask ones.
            lidar_occ = lidar_occluder(
                ui,
                vi,
                d_cam[idx],
                not_ground[idx],
                (W, H),
                beam_step_px(step_deg, model.K[0, 0]),
                vis_cfg.lidar_neighborhood_cells,
            )[hit]
            idx, ui, vi = idx[hit], ui[hit], vi[hit]
            in_mask[idx] = True
            vis = visible(d_cam[idx], frame.occluder_m[vi, ui], lidar_occ, vis_cfg)
            idx, ui, vi = idx[vis], ui[vis], vi[vis]
            # Visibility is physical evidence shared by every hypothesis. It
            # is evaluated once per point/camera, then all mask claims survive.
            # Sample masks individually rather than allocate an L×N matrix.
            for mask in frame.masks:
                label = mask.label
                claimed = idx[mask.sample(ui, vi)]
                parts.append(
                    Votes(
                        point_idx=claimed,
                        cam_idx=np.full(len(claimed), self.cam_index[ref.cam_id]),
                        label_idx=np.full(len(claimed), label, np.int64),
                        score=np.full(len(claimed), self.vote_score[label]),
                    )
                )
        return _SweepVotes(
            sweep.sweep_id,
            n,
            Votes.concat(parts),
            int(in_mask.sum()),
            n_cameras,
            Frustum.concat(rects),
        )


def _write_sweep_labels(
    bag_id: str,
    chunk_id: str,
    sweep_id: int,
    resolved: Resolved,
    instance_ids: np.ndarray,
    classes: np.ndarray,
) -> None:
    if resolved.point_idx.size == 0:
        labels = lifted_labels.SweepLabels.empty()
    else:
        labels = lifted_labels.SweepLabels(
            point_indices=resolved.point_idx.astype(np.int32),
            instance_ids=instance_ids[resolved.instance],
            classes=classes[resolved.cls],
            confidences=resolved.confidence.astype(np.float32),
            n_supporting_cameras=resolved.n_supporting_cameras.astype(np.int32),
            n_disagreeing_cameras=resolved.n_disagreeing_cameras.astype(np.int32),
        )
    lifted_labels.write_sweep(bag_id, chunk_id, sweep_id, labels)


def _instances_table(
    records: list[MaskletRecord],
    label_instance: np.ndarray,
    voted: list[str],
    per_sweep: list[Candidates],
) -> list[lifted_labels.LiftedInstance]:
    """Every candidate-supported instance, including provisional-label losers.

    Point/sweep counts describe distinct candidate support, before ownership.
    """
    n_points: Counter[int] = Counter()
    n_sweeps: Counter[int] = Counter()
    for resolved in per_sweep:
        inst, counts = np.unique(resolved.instance, return_counts=True)
        n_points.update(dict(zip(inst.tolist(), counts.tolist())))
        n_sweeps.update(inst.tolist())
    members: dict[int, list[int]] = {}
    for label, inst in enumerate(label_instance.tolist()):
        members.setdefault(inst, []).append(label)
    return [
        lifted_labels.LiftedInstance(
            instance_id=records[inst].masklet_id,
            cls=voted[inst],
            masklet_ids=tuple(records[m].masklet_id for m in members[inst]),
            cam_ids=tuple(records[m].cam_id for m in members[inst]),
            n_points_labeled=n_points[inst],
            n_sweeps=n_sweeps[inst],
        )
        for inst in sorted(n_points, key=lambda i: records[i].masklet_id)
    ]


def _require_depth(bag_id: str, chunk_id: str, records: list[MaskletRecord]) -> None:
    """Raise when perception_2d's depth maps are gone or incomplete. A single
    frame may have none (its fit failed); a chunk, or a camera with fewer maps
    than the depth pass wrote, has lost them."""
    masked = {(r.cam_id, seq) for r in records for seq in r.frames_present}
    if not masked:
        return
    wrote = depth.maps_written(bag_id, chunk_id)
    if wrote is None:
        lost = not any(depth.exists(bag_id, chunk_id, c, s) for c, s in sorted(masked))
        what = f"none of the {len(masked)} images with masks has a depth map"
    else:
        found = {cam: depth.count(bag_id, chunk_id, cam) for cam in wrote}
        short = {c: f"{found[c]} of {n}" for c, n in wrote.items() if found[c] < n}
        lost = bool(short) or not any(wrote.values())
        what = f"depth maps are missing ({short or 'the depth pass wrote none'})"
    if lost:
        raise FileNotFoundError(
            f"bag {bag_id} chunk {chunk_id}: {what}, so the masks can't be "
            "lifted. Rewrite the depth (the masks are kept): ./watod run "
            f"perception_2d depth --bag {bag_id} --chunk {chunk_id} --config <config>"
        )


def _process_chunk(
    cfg: ComponentConfig, bag_id: str, chunk_id: str, calibration: Calibration
) -> None:
    """Run semantic lifting for all sweeps in one chunk."""
    sweeps = ProcessedSweeps.load(bag_id, chunk_id)
    if not sweeps.rows:
        log.warning("semantic_lifting: chunk %s has no valid sweeps", chunk_id)
        lifted_labels.write_instances(bag_id, chunk_id, [])
        lifted_labels.write_stats(bag_id, chunk_id, [])
        return

    frame_index = FrameIndex.load(bag_id, chunk_id)
    masklets = MaskletIndex.load(bag_id, chunk_id)
    _require_depth(bag_id, chunk_id, masklets.records)
    duplicates = find_duplicates(masklets)
    lifter = _ChunkLifter(
        cfg, bag_id, chunk_id, calibration, masklets.records, duplicates.masks
    )

    # Pass 1: every sweep's votes, and which masklets claim the same points.
    co_claims = CoClaims()
    collected = []
    for s in sorted(sweeps.rows, key=lambda r: (r.reference_timestamp_ns, r.sweep_id)):
        world = sweeps.world(s.sweep_id)
        sv = lifter.sweep(s, world, frame_index.for_sweep(s.sweep_id))
        co_claims.add(s.sweep_id, sv.votes, world.xyz)
        collected.append(sv)

    records = masklets.records
    label_instance = merge_masklets(
        records,
        co_claims,
        duplicates.pairs,
        min_shared_points=cfg.instances.min_shared_points,
        min_shared_fraction=cfg.instances.min_shared_fraction,
        max_separation_m=cfg.instances.max_separation_m,
    )
    # A masklet votes for its instance's class: its own is one opinion on it.
    voted = instance_class(records, label_instance)
    classes = np.array(sorted(set(voted)), dtype=np.str_)
    cls_index = {c: i for i, c in enumerate(classes.tolist())}
    label_cls = np.array([cls_index[c] for c in voted], np.int64)
    instance_ids = np.array([r.masklet_id for r in records], dtype=np.str_)

    # Pass 2: resolve and write. Candidates first, for every sweep: the
    # frustum keeps only instances with candidates somewhere in the chunk,
    # the ones lifted_instances.parquet lists.
    collected.sort(key=lambda sv: sv.sweep_id)
    per_sweep_candidates: list[Candidates] = [
        candidates(sv.votes, label_cls, label_instance) for sv in collected
    ]
    supported = np.unique(
        np.concatenate(
            [c.instance for c in per_sweep_candidates] + [np.zeros(0, np.int64)]
        )
    )
    stats_rows = []
    per_sweep: list[Resolved] = []
    n_frustum = 0
    for sv, claims in zip(collected, per_sweep_candidates):
        f_points, f_instances = frustum_pairs(sv.frustum, label_instance, supported)
        n_frustum += f_points.size
        lifted_candidates.write_sweep(
            bag_id,
            chunk_id,
            sv.sweep_id,
            lifted_candidates.SweepCandidates(
                claims.point_idx.astype(np.int32),
                instance_ids[claims.instance],
                claims.confidence.astype(np.float32),
                f_points.astype(np.int32),
                instance_ids[f_instances],
            ),
        )
        resolved = resolve(camera_winners(sv.votes), label_cls, label_instance)
        _write_sweep_labels(
            bag_id, chunk_id, sv.sweep_id, resolved, instance_ids, classes
        )
        per_sweep.append(resolved)
        stats_rows.append(
            build_stats_row(
                bag_id,
                chunk_id,
                sv.sweep_id,
                n_points_total=sv.n_points,
                resolved=resolved,
                n_points_in_any_mask=sv.n_in_any_mask,
                n_cameras_used=sv.n_cameras_used,
            )
        )
    instances = _instances_table(records, label_instance, voted, per_sweep_candidates)
    lifted_labels.write_instances(bag_id, chunk_id, instances)
    lifted_labels.write_stats(bag_id, chunk_id, stats_rows)
    log.info(
        "semantic_lifting: chunk %s done — %d sweeps, %d labeled points, "
        "%d instances (%d spanning cameras), %d candidate and %d frustum pairs, "
        "%d frames with masklets but no depth, %d of %d masks left out as a "
        "second one on their object",
        chunk_id,
        len(stats_rows),
        sum(r.point_idx.size for r in per_sweep),
        len(instances),
        sum(len(i.masklet_ids) > 1 for i in instances),
        sum(c.point_idx.size for c in per_sweep_candidates),
        n_frustum,
        lifter.frames.n_no_depth,
        sum(map(len, duplicates.dropped.values())),
        sum(len(r.frames_present) for r in records),
    )


def _recipe(cfg: ComponentConfig, bag_id: str, chunk_id: str) -> made_from.Recipe:
    return made_from.Recipe.of(
        cfg,
        {
            "calibration": made_from.calibration_id(bag_id, ["cameras"]),
            "frame_index": made_from.file_id(frame_index_path(bag_id, chunk_id)),
            "poses": made_from.file_id(poses_path(bag_id, chunk_id)),
            "lidar_preprocessing": made_from.run_of(
                "lidar_preprocessing", bag_id, chunk_id
            ),
            "perception_2d masks": made_from.run_of(
                "perception_2d", bag_id, chunk_id, "masks"
            ),
            "perception_2d depth": made_from.run_of(
                "perception_2d", bag_id, chunk_id, "depth"
            ),
        },
    )


def _write_chunk_manifest(
    bag_id: str, chunk_id: str, config_path: Optional[str], made: made_from.Recipe
) -> None:
    """Record the config and inputs behind this chunk's lifted labels.

    The world NPZs and mask PNGs are too many to hash one by one; their
    producers' manifests (which hash those producers' own inputs and config)
    and indexes stand in for them."""
    root = chunk_root(bag_id, chunk_id)
    upstream = {
        f"manifest_{c}": f"{root}/{common_manifest.component_manifest_name(c)}"
        for c in ("lidar_preprocessing", "perception_2d")
    }
    common_manifest.write(
        component="semantic_lifting",
        bag_id=bag_id,
        chunk_id=chunk_id,
        inputs={
            "calibration": calibration_path(bag_id),
            "frame_index": frame_index_path(bag_id, chunk_id),
            "poses": poses_path(bag_id, chunk_id),
            "lidar_proc_index": lidar_proc_index_path(bag_id, chunk_id),
            "tracklets_2d": tracklets_2d_path(bag_id, chunk_id),
            **upstream,
        },
        outputs={
            "lifted_labels": f"{semantic_lifting_dir(bag_id, chunk_id)}/lifted_labels",
            "lifted_candidates": f"{semantic_lifting_dir(bag_id, chunk_id)}/lifted_candidates",
            "lifted_instances": lifted_instances_path(bag_id, chunk_id),
            "lifted_stats": lifted_stats_path(bag_id, chunk_id),
        },
        config_path=config_path,
        extra={
            **made_from.record(_COMPONENT, bag_id, chunk_id, {made_from.OUTPUTS: made}),
            "unhashed_inputs": {
                "world_sweeps": lidar_proc_dir(bag_id, chunk_id),
                "masks_2d": masks_2d_dir(bag_id, chunk_id),
                "depth_2d": depth_2d_dir(bag_id, chunk_id),
            },
        },
        filename=common_manifest.component_manifest_name("semantic_lifting"),
    )


def run(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    chunk_id: Optional[str] = None,
    force: bool = False,
    config_path: Optional[str] = None,
    accept_existing: bool = False,
) -> None:
    """Process one bag (or one chunk) end-to-end.

    Skips chunks whose lifted_stats.parquet exists unless force=True, and
    raises before any work when one was made with other settings or inputs.

    Args:
        config_path: the config behind ``cfg``, hashed into each manifest.
        accept_existing: lift nothing; record finished chunks that predate
            the record of what made them as made with ``cfg``.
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

    done = {
        c["chunk_id"]
        for c in chunks
        if not force and lifted_labels.exists(bag_id, c["chunk_id"])
    }
    made_from.settle(
        _COMPONENT,
        bag_id,
        sorted(done),
        lambda cid: {made_from.OUTPUTS: _recipe(cfg, bag_id, cid)},
        accept_existing=accept_existing,
        config_path=config_path,
    )
    if accept_existing:
        return

    calibration = Calibration.load(bag_id)

    n_ok = n_skip = 0
    for chunk in chunks:
        cid = chunk["chunk_id"]
        if cid in done:
            log.info("chunk %s already complete — skipping (use --force)", cid)
            n_skip += 1
            continue
        made = _recipe(cfg, bag_id, cid)
        made_from.begin(_COMPONENT, bag_id, cid)
        _process_chunk(cfg, bag_id, cid, calibration)
        _write_chunk_manifest(bag_id, cid, config_path, made)
        n_ok += 1

    log.info(
        "semantic_lifting complete for bag %s: %d processed, %d skipped",
        bag_id,
        n_ok,
        n_skip,
    )
