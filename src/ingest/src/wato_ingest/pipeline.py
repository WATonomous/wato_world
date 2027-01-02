"""Ingest component pipeline.

The pipeline owns orchestration. Leaf modules under `inputs`, `decoders`, and
`artifacts` own one kind of IO or artifact transformation each.
"""

from __future__ import annotations

import logging
import os
import json
from dataclasses import asdict, dataclass, replace

from tqdm import tqdm

from wato_common import made_from
from wato_common.artifact_store import chunks_index_path, local_path, manifest_path
from wato_common.artifacts import gt_boxes
from wato_common.artifacts.calibration import Calibration
from wato_common.io.parquet_io import read_rows
from wato_common.provenance import file_sha256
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
        "found_pose_lean": {cfg.topics.pose_lean} - {None},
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
                "from the requested cameras/LiDARs/pose topics. Use a new --bag-id, or "
                "rerun the pipeline with --force ingest to regenerate downstream artifacts."
            )


def _bag_size(bag_path: str) -> str | None:
    """The recording as compared: a copy keeps its size but not its mtime, and
    hashing tens of gigabytes would cost more than the check is worth. None
    when it isn't there: a finished chunk is skipped without its recording."""
    if os.path.isdir(bag_path):
        files = [os.path.join(d, f) for d, _, fs in os.walk(bag_path) for f in fs]
    elif os.path.exists(bag_path):
        files = [bag_path]
    else:
        return None
    return f"{sum(os.path.getsize(f) for f in files)} bytes"


def _recipe(
    cfg: IngestConfig, bag_path: str, calibration_source: str | None
) -> made_from.Recipe:
    """An input that isn't given (no recording, no --calibration) isn't
    compared: a re-run without --calibration keeps the authored one."""
    inputs = {
        "recording": _bag_size(bag_path),
        "calibration": calibration_source and file_sha256(calibration_source),
    }
    return made_from.Recipe.of(
        cfg,
        {k: v for k, v in inputs.items() if v is not None},
        # Only tags for a person in quality.json; no stage reads them.
        ignore=("quality_thresholds",),
    )


def _settle_ingested(
    bag_id: str,
    recipe: made_from.Recipe,
    only_chunk: str | None,
    accept_existing: bool,
    config_path: str,
) -> None:
    """Check the chunks this run won't decode again."""
    index = local_path(chunks_index_path(bag_id))
    rows = read_rows(chunks_index_path(bag_id)) if os.path.exists(index) else []
    made_from.settle(
        "ingest",
        bag_id,
        [
            r["chunk_id"]
            for r in rows
            if only_chunk in (None, r["chunk_id"])
            and chunk_ingested(bag_id, r["chunk_id"])
        ],
        lambda _: {made_from.OUTPUTS: recipe},
        accept_existing=accept_existing,
        config_path=config_path,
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
            recorded = json.load(fh).get("topic_check", {})
        found = recorded.get("found_pose", [])
        if found and found != [cfg.topics.pose]:
            raise ValueError(
                f"bag {bag_id} has labels drawn on poses from {found[0]}, and "
                f"topics.pose is {cfg.topics.pose}: re-ingesting would misplace "
                "them. Ingest into a new --bag-id, then convert the labels with "
                "src/ingest/scripts/convert_labels.py."
            )
        lean = [cfg.topics.pose_lean] if cfg.topics.pose_lean else []
        if found and recorded.get("found_pose_lean", []) != lean:
            raise ValueError(
                f"bag {bag_id} has labels, and topics.pose_lean is "
                f"{cfg.topics.pose_lean} where its poses were made with "
                f"{(recorded.get('found_pose_lean') or [None])[0]}: re-ingesting "
                "would tilt the world under them. Ingest into a new --bag-id, "
                "then import again labels that came from another dataset, and "
                "convert drawn ones with src/ingest/scripts/convert_labels.py."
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
    accept_existing: bool = False,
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
    again. Either way a finished chunk made with other settings, another
    recording or another authored calibration raises (wato_common.made_from).
    accept_existing: ingest nothing; record finished chunks that predate the
    record of what made them as made with ``cfg``. Returns the chunks ingested
    by this call.
    """
    _check_labels_frame(bags.derive_bag_id(bag_path, bag_id), cfg)
    if not force:
        _check_existing_sensors(bags.derive_bag_id(bag_path, bag_id), cfg, only_chunk)
        _settle_ingested(
            bags.derive_bag_id(bag_path, bag_id),
            _recipe(cfg, bag_path, calibration_source),
            only_chunk,
            accept_existing,
            config_path,
        )
    if accept_existing:
        return []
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

    made = _recipe(cfg, bag_path, calibration_source)
    if calibration_source is None:
        made = replace(made, inputs={**made.inputs, "calibration": "the recording's"})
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
        made_from.begin("ingest", bag_id, c.chunk_id)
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
                **made_from.record(
                    "ingest", bag_id, c.chunk_id, {made_from.OUTPUTS: made}
                ),
                "topic_check": {
                    "found_camera_images": topic_check.found_camera_image_topics,
                    "found_camera_infos": topic_check.found_camera_info_topics,
                    "found_lidars": topic_check.found_lidar_topics,
                    "found_pose": topic_check.found_pose_topics,
                    "found_pose_lean": topic_check.found_pose_lean_topics,
                    "found_tf_static": topic_check.found_tf_static_topics,
                },
                "pose_check": {
                    "compared_with": topic_check.found_pose_corrected,
                    # None: not compared, so steps in the pose go unseen.
                    "corrections": None
                    if pose_result.corrections is None
                    else [asdict(s) for s in pose_result.corrections],
                    # None: the poses are the topic's own, lean included.
                    "lean": pose_result.lean and asdict(pose_result.lean),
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
