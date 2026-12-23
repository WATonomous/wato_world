"""Ingest component pipeline.

The pipeline owns orchestration. Leaf modules under `inputs`, `decoders`, and
`artifacts` own one kind of IO or artifact transformation each.
"""

from __future__ import annotations

import logging
import os
import json
from dataclasses import asdict, dataclass

from tqdm import tqdm

from wato_common.artifact_store import chunks_index_path, local_path, manifest_path
from wato_common.artifacts import gt_boxes
from wato_common.artifacts.calibration import Calibration
from wato_common.io.parquet_io import read_rows
from wato_ingest.annotate import store as label_store
from wato_ingest.artifacts import frame_index, manifest, quality
from wato_ingest.config import IngestConfig
from wato_ingest.decoders import cameras, lidar, poses
from wato_ingest.inputs import bags, calibration, chunks, topics

log = logging.getLogger(__name__)


@dataclass
class ChunkRunResult:
    bag_id: str
    chunk_id: str
    quality_tags: list[str]
    valid_camera_count: int
    dropped_camera_count: int


def chunk_ingested(bag_id: str, chunk_id: str) -> bool:
    """The chunk's manifest.json exists: the last file its ingest writes."""
    return os.path.exists(local_path(manifest_path(bag_id, chunk_id)))


def bag_ingested(bag_id: str, only_chunk: str | None = None) -> bool:
    """Every chunk in the bag's chunk index (or only_chunk) is ingested."""
    if not os.path.exists(local_path(chunks_index_path(bag_id))):
        return False
    ids = [r["chunk_id"] for r in read_rows(chunks_index_path(bag_id))]
    if only_chunk is not None:
        ids = [c for c in ids if c == only_chunk]
    return bool(ids) and all(chunk_ingested(bag_id, c) for c in ids)


def _check_existing_sensors(
    bag_id: str, cfg: IngestConfig, only_chunk: str | None
) -> None:
    """A sensor or pose topic change must not silently reuse completed chunks:
    chunks posed by different topics are in different world frames."""
    index = local_path(chunks_index_path(bag_id))
    if not os.path.exists(index):
        return
    expected = {
        "found_camera_images": {c.image for c in cfg.topics.cameras.values()},
        "found_lidars": set(cfg.topics.lidars.values()),
        "found_pose": {cfg.topics.pose},
    }
    for row in read_rows(chunks_index_path(bag_id)):
        cid = row["chunk_id"]
        if only_chunk is not None and cid != only_chunk:
            continue
        path = local_path(manifest_path(bag_id, cid))
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            recorded = json.load(fh).get("topic_check", {})
        if any(
            set(recorded.get(key, [])) != sensors for key, sensors in expected.items()
        ):
            raise ValueError(
                f"bag {bag_id} chunk {cid}: existing sensor selection differs "
                "from the requested cameras/LiDARs/pose. Use a new --bag-id, or "
                "rerun the pipeline with --force ingest to regenerate downstream artifacts."
            )


def _check_labels_frame(bag_id: str, cfg: IngestConfig) -> None:
    """Labels are world coordinates, so re-ingesting under another pose topic
    would leave them in a frame that no longer exists, with nothing to show it."""
    if not (gt_boxes.exists(bag_id) or label_store.all_store_paths(bag_id)):
        return
    index = local_path(chunks_index_path(bag_id))
    if not os.path.exists(index):
        return
    for row in read_rows(chunks_index_path(bag_id)):
        path = local_path(manifest_path(bag_id, row["chunk_id"]))
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            found = json.load(fh).get("topic_check", {}).get("found_pose", [])
        if found and found != [cfg.topics.pose]:
            raise ValueError(
                f"bag {bag_id} has labels drawn on poses from {found[0]}, and "
                f"topics.pose is {cfg.topics.pose}: re-ingesting would misplace "
                "them. Ingest into a new --bag-id, then convert the labels with "
                "src/ingest/scripts/convert_labels.py."
            )


def run_bag(
    *,
    bag_path: str,
    cfg: IngestConfig,
    config_path: str,
    bag_id: str | None = None,
    calibration_source: str | None = None,
    only_chunk: str | None = None,
    force: bool = False,
) -> list[ChunkRunResult]:
    """Run ingest end-to-end for a single bag.

    Steps:
      1. Register the bag and write `bag_meta.json`.
      2. Validate that the configured camera, LiDAR, pose (and, when
         calibrating from the bag, CameraInfo + TF) topics exist with message
         types ingest can decode.
      3. Freeze calibration — from the bag, or from `calibration_source` —
         and require every configured sensor to be calibrated.
      4. Compute virtual chunks and write `chunks/index.parquet`.
      5. For each selected chunk, extract poses (raising PoseRequirementError
         on a sparse stream or a child-frame mismatch — see the README's
         "Poses"), decode cameras + LiDAR, build the frame index,
         compute quality metrics, and write the manifest.

    Without `force`, a bag whose every chunk is ingested is skipped before
    anything is written (so a re-run can't replace an authored calibration
    with the bag's), and otherwise a chunk with a manifest is not decoded
    again. Returns the chunks ingested by this call.
    """
    _check_labels_frame(bags.derive_bag_id(bag_path, bag_id), cfg)
    if not force:
        _check_existing_sensors(bags.derive_bag_id(bag_path, bag_id), cfg, only_chunk)
    if not force and bag_ingested(bags.derive_bag_id(bag_path, bag_id), only_chunk):
        log.info(
            "bag %s already ingested — skipping (use --force)",
            bags.derive_bag_id(bag_path, bag_id),
        )
        return []
    meta = bags.register(bag_path, bag_id=bag_id, storage_id=cfg.storage_id)
    bag_id = meta.bag_id
    log.info(
        "registered bag_id=%s storage=%s duration=%.1fs",
        bag_id,
        meta.storage_type,
        meta.duration_s,
    )

    topic_check = topics.validate(
        {t: meta.topic_types.get(t, "") for t in meta.topics},
        cfg,
        calibration_from_bag=calibration_source is None,
    )
    if not topic_check.ok:
        raise RuntimeError(
            f"bag {bag_id} doesn't match the ingest config: {topic_check.describe()}. "
            "`python -m wato_ingest inspect-bag --bag <bag>` lists its topics and types."
        )

    # From the bag's CameraInfo + TF, unless an authored JSON overrides it.
    if calibration_source is not None:
        calib_uri = calibration.freeze_from_file(bag_id, calibration_source)
        log.info("calibration: froze from authored file -> %s", calib_uri)
    else:
        calib_uri = calibration.freeze_from_bag(bag_path, bag_id, cfg)
        log.info("calibration: auto-extracted from bag -> %s", calib_uri)
    calibration.require_complete(Calibration.load(bag_id), cfg)

    chunk_rows = chunks.compute_chunks(bag_path, bag_id, cfg)
    chunks.write_chunk_index(bag_id, chunk_rows)
    log.info("computed %d chunks", len(chunk_rows))

    if only_chunk:
        chunk_rows = [c for c in chunk_rows if c.chunk_id == only_chunk]
        if not chunk_rows:
            raise ValueError(f"chunk_id {only_chunk} not found")

    results: list[ChunkRunResult] = []
    steps_per_chunk = 5
    bar = tqdm(
        total=len(chunk_rows) * steps_per_chunk,
        desc="ingest",
        unit="step",
        leave=True,
    )
    for c in chunk_rows:
        if not force and chunk_ingested(bag_id, c.chunk_id):
            log.info("chunk %s already ingested — skipping (use --force)", c.chunk_id)
            bar.update(steps_per_chunk)
            continue
        # Poses first: a pose stream that fails the density / frame
        # requirements aborts the bag before the expensive image + LiDAR decode.
        bar.set_description(f"ingest {c.chunk_id} poses")
        pose_result = poses.extract(
            bag_path,
            bag_id,
            c.chunk_id,
            t_start_ns=c.t_overlap_start_ns,
            t_end_ns=c.t_overlap_end_ns,
            cfg=cfg,
        )
        bar.update()
        bar.set_description(f"ingest {c.chunk_id} cameras")
        cameras.decode_chunk(
            bag_path,
            bag_id,
            c.chunk_id,
            t_start_ns=c.t_overlap_start_ns,
            t_end_ns=c.t_overlap_end_ns,
            cfg=cfg,
        )
        bar.update()
        bar.set_description(f"ingest {c.chunk_id} lidar")
        lidar.decode_chunk(
            bag_path,
            bag_id,
            c.chunk_id,
            t_start_ns=c.t_overlap_start_ns,
            t_end_ns=c.t_overlap_end_ns,
            cfg=cfg,
        )
        bar.update()
        bar.set_description(f"ingest {c.chunk_id} frame_index")
        frame_index_result = frame_index.build(
            bag_id,
            c.chunk_id,
            max_cam_offset_ms=cfg.max_cam_offset_ms,
        )
        bar.update()
        bar.set_description(f"ingest {c.chunk_id} quality")
        report = quality.compute(bag_id, c.chunk_id, cfg)

        manifest.write(
            bag_id=bag_id,
            chunk_id=c.chunk_id,
            bag_path=bag_path,
            config_path=config_path,
            extra={
                "topic_check": {
                    "found_camera_images": topic_check.found_camera_image_topics,
                    "found_camera_infos": topic_check.found_camera_info_topics,
                    "found_lidars": topic_check.found_lidar_topics,
                    "found_pose": topic_check.found_pose_topics,
                    "found_tf_static": topic_check.found_tf_static_topics,
                },
                "pose_check": {
                    "compared_with": topic_check.found_pose_corrected,
                    # None: not compared, so steps in the pose go unseen.
                    "corrections": None
                    if pose_result.corrections is None
                    else [asdict(s) for s in pose_result.corrections],
                },
                "frame_index_summary": {
                    "rows": frame_index_result.rows_written,
                    "valid_camera_rows": frame_index_result.valid_camera_count,
                    "dropped_camera_rows": frame_index_result.dropped_camera_count,
                },
            },
        )

        results.append(
            ChunkRunResult(
                bag_id=bag_id,
                chunk_id=c.chunk_id,
                quality_tags=report.tags,
                valid_camera_count=frame_index_result.valid_camera_count,
                dropped_camera_count=frame_index_result.dropped_camera_count,
            )
        )
        bar.update()  # quality + manifest done — chunk complete

    bar.close()
    return results


def run(cfg: IngestConfig, *, bag_id: str, chunk_id: str | None = None) -> None:
    """Compatibility shim for older imports.

    Ingest needs a filesystem path for the input bag, so callers should use
    `run_bag(...)` or `python -m wato_ingest run --bag <path>` instead.
    """
    raise NotImplementedError(
        "Ingest needs the bag's filesystem path; call run_bag(...) "
        "or use `python -m wato_ingest run --bag <path>` instead."
    )


__all__ = ["ChunkRunResult", "bag_ingested", "chunk_ingested", "run", "run_bag"]
