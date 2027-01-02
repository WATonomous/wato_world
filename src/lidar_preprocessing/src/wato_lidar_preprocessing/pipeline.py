"""lidar_preprocessing pipeline orchestrator.

Runs Steps A → B → C for each chunk:

  A.  deskew    — motion compensation + world-frame projection (+ Patchwork++)
  B.  classify  — Amanatides-Woo log-odds static/dynamic split
  C.  ground    — per-sweep ground aggregation + height grid

Step D (reduce) follows run(); in two_pass mode run() also does reduce + a
classify-only pass 2. Steps E (IWU) and F (motion proposals) run via
run_proposals().

A chunk whose summary (written last) exists is skipped unless force=True, and
only if it was made with this run's settings and inputs (wato_common.made_from):
anything else raises. One chunk failing doesn't stop the others; the run then
raises naming it, so nothing downstream starts from a partial bag.
"""

from __future__ import annotations

import functools
import logging
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    chunks_index_path,
    dynamic_map_path,
    global_iwu_path,
    ground_path,
    lidar_proc_index_path,
    lidar_proc_summary_path,
    lidar_sweeps_path,
    local_path,
    motion_clusters_path,
    static_map_path,
)
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.pose_lookup import car_path
from wato_common.schemas import CHUNK_SUMMARY_SCHEMA, ChunkSummaryRow
from wato_lidar_preprocessing import (
    classify,
    deskew,
    ground,
    iwu as iwu_step,
    motion_proposals,
)
from wato_lidar_preprocessing.classify.log_odds import (
    set_threads as set_classify_threads,
)
from wato_lidar_preprocessing.config import ComponentConfig
from wato_lidar_preprocessing.laser_path import check_path
from wato_lidar_preprocessing.reduce import reduce_static_map

log = logging.getLogger(__name__)

_COMPONENT = "lidar_preprocessing"
#: The manifest's two parts: Steps A-C, and Step F with the bag-level steps
#: (D, E) it reads.
_PROPOSALS = "proposals"
_BAG_STEPS = ("global_map_voxel_size_m", "iwu", "motion_proposals")
#: Settings that can't change what a later stage reads.
_UNRELATED = (
    "cache_world_xyz_in_memory",
    "patchwork.verbose",
    "save_voxel_occupancy",
    "save_voxel_diagnostics",
    "save_per_frame_voxel_occupancy",
)


def _recipe(
    cfg: ComponentConfig, bag_id: str, chunk_id: str, two_pass: bool = False
) -> made_from.Recipe:
    """Steps A-C. Two-pass classifies against the bag's map, so there the map's
    voxel size counts too."""
    return made_from.Recipe.of(
        cfg,
        {
            "lidar_sweeps": made_from.file_id(lidar_sweeps_path(bag_id, chunk_id)),
            "poses": made_from.file_id(car_path(bag_id, chunk_id)),
            "calibration": made_from.calibration_id(bag_id, ["lidars"]),
        },
        ignore=(*_UNRELATED, *(_BAG_STEPS[1:] if two_pass else _BAG_STEPS)),
        extra={"two_pass": two_pass},
    )


def _proposals_recipe(cfg: ComponentConfig, bag_id: str) -> made_from.Recipe:
    """Steps D-F. No inputs: these steps redo themselves when older than what
    they read (``proposals_up_to_date``)."""
    run = "./watod run lidar_preprocessing"
    config = f"--bag {bag_id} --config <config>"
    return made_from.Recipe.of(
        cfg,
        {},
        only=_BAG_STEPS,
        remake=(
            f"{run} reduce {config} && {run} iwu {config} && "
            f"{run} proposals {config} --force, then the pipeline with "
            "--from proposal_generation --force proposal_generation"
        ),
    )


def _raise_failures(step: str, failures: list[tuple[str, str]]) -> None:
    """Every chunk that failed, after the others ran."""
    if not failures:
        return
    for cid, err in failures:
        log.error("--- %s, chunk %s ---\n%s", step, cid, err)
    raise RuntimeError(
        f"{step} failed on chunk(s) {sorted(c for c, _ in failures)}: "
        + "; ".join(f"{c}: {err.splitlines()[0]}" for c, err in failures)
    )


def _write_chunk_summary(
    bag_id: str,
    chunk_id: str,
    seg_result: classify.ClassifyResult,
    ground_result: ground.GroundResult,
) -> None:
    """One summary row from lidar_proc_index plus the step results."""
    sweep_rows = read_rows(lidar_proc_index_path(bag_id, chunk_id))
    n_total = len(sweep_rows)
    n_invalid = sum(1 for r in sweep_rows if r.get("valid") is False)
    n_valid = n_total - n_invalid
    n_points_total = sum(int(r.get("n_points_total") or 0) for r in sweep_rows)
    n_points_static = sum(int(r.get("n_points_static") or 0) for r in sweep_rows)
    n_points_dynamic = sum(int(r.get("n_points_dynamic") or 0) for r in sweep_rows)
    n_points_ground = sum(int(r.get("n_points_ground") or 0) for r in sweep_rows)

    summary = ChunkSummaryRow(
        bag_id=bag_id,
        chunk_id=chunk_id,
        n_sweeps_total=n_total,
        n_sweeps_valid=n_valid,
        n_sweeps_invalid=n_invalid,
        n_points_total=n_points_total,
        n_points_static=n_points_static,
        n_points_dynamic=n_points_dynamic,
        n_points_ground=n_points_ground,
        n_dropped_dynamic_ground=ground_result.n_dropped_dynamic,
        cache_auto_disabled=seg_result.cache_auto_disabled,
        estimated_cache_bytes=seg_result.estimated_cache_bytes,
        ground_status=ground_result.status,
        n_filter_cluster_dropped=seg_result.n_cluster_dropped,
        n_filter_persistence_dropped=seg_result.n_persistence_dropped,
    )
    write_table(
        [summary.model_dump()],
        CHUNK_SUMMARY_SCHEMA,
        lidar_proc_summary_path(bag_id, chunk_id),
    )


def _chunk_complete(bag_id: str, chunk_id: str) -> bool:
    """Chunk finished: the summary is written last, so it marks completion."""
    if not os.path.exists(local_path(ground_path(bag_id, chunk_id))):
        return False
    return os.path.exists(local_path(lidar_proc_summary_path(bag_id, chunk_id)))


def _validate_chunk_inputs(bag_id: str, chunk_id: str) -> None:
    """Confirm ingest produced the per-chunk artifacts. Raises with a clear
    message rather than letting deskew fail deep inside."""
    required = {
        "lidar_sweeps.parquet": lidar_sweeps_path(bag_id, chunk_id),
        "poses.parquet": car_path(bag_id, chunk_id),
    }
    missing = [
        name for name, uri in required.items() if not os.path.exists(local_path(uri))
    ]
    if missing:
        raise FileNotFoundError(
            f"chunk {chunk_id!r} of bag {bag_id!r} is missing ingest artifacts "
            f"({', '.join(missing)}); re-run `watod run ingest <bag>`."
        )


def _write_chunk_manifest(
    bag_id: str,
    chunk_id: str,
    config_path: str | None,
    made: made_from.Recipe,
    *,
    with_proposals: bool = False,
) -> None:
    """Record what this chunk was produced from, and by what.

    Step F rewrites it
    with with_proposals=True to add motion_clusters.parquet and the
    global_iwu.npz it read; Steps A-C's own record stays, so their readers
    aren't told anything changed. made: the recipe of the part just made.
    """
    inputs = {
        "lidar_sweeps": lidar_sweeps_path(bag_id, chunk_id),
        "poses": car_path(bag_id, chunk_id),
    }
    outputs = {
        "static_map": static_map_path(bag_id, chunk_id),
        "dynamic_map": dynamic_map_path(bag_id, chunk_id),
        "ground": ground_path(bag_id, chunk_id),
        "lidar_proc_index": lidar_proc_index_path(bag_id, chunk_id),
        "lidar_proc_summary": lidar_proc_summary_path(bag_id, chunk_id),
    }
    if with_proposals:
        if os.path.exists(local_path(global_iwu_path(bag_id))):
            inputs["global_iwu"] = global_iwu_path(bag_id)
        outputs["motion_clusters"] = motion_clusters_path(bag_id, chunk_id)
    common_manifest.write(
        component="lidar_preprocessing",
        bag_id=bag_id,
        chunk_id=chunk_id,
        inputs=inputs,
        outputs=outputs,
        config_path=config_path,
        extra=made_from.record(
            _COMPONENT,
            bag_id,
            chunk_id,
            {_PROPOSALS if with_proposals else made_from.OUTPUTS: made},
            keep=[made_from.OUTPUTS] if with_proposals else [],
        ),
        filename=common_manifest.component_manifest_name("lidar_preprocessing"),
    )


def _classify_threads(n_procs: int) -> int:
    """Ray-traversal threads per process: the CPUs shared among the chunks
    classified at once."""
    return max(1, (os.cpu_count() or 1) // max(1, n_procs))


def _process_one_chunk(
    cfg: ComponentConfig,
    bag_id: str,
    chunk_id: str,
    config_path: str | None = None,
) -> tuple[str, bool, str]:
    """Run A → B → C for a single chunk.

    Returns (chunk_id, ok, error_msg); error_msg carries the full traceback
    across the ProcessPoolExecutor boundary. Writes the chunk manifest on
    success.
    """
    try:
        _validate_chunk_inputs(bag_id, chunk_id)
        made = _recipe(cfg, bag_id, chunk_id)
        made_from.begin(_COMPONENT, bag_id, chunk_id, [made_from.OUTPUTS, _PROPOSALS])

        log.info("=== chunk %s: step A — deskew ===", chunk_id)
        deskew.process_chunk(cfg, bag_id, chunk_id)

        log.info("=== chunk %s: step B — classify (Amanatides-Woo) ===", chunk_id)
        seg_result = classify.process_chunk(cfg, bag_id, chunk_id)
        log.info("=== chunk %s: step C — ground ===", chunk_id)
        ground_result = ground.process_chunk(cfg, bag_id, chunk_id)

        _write_chunk_summary(bag_id, chunk_id, seg_result, ground_result)
        _write_chunk_manifest(bag_id, chunk_id, config_path, made)
        return (chunk_id, True, "")
    except Exception as exc:  # noqa: BLE001 — one chunk failing must not stop the rest
        log.exception("chunk %s failed", chunk_id)
        tb = traceback.format_exc()
        return (chunk_id, False, f"{type(exc).__name__}: {exc}\n{tb}")


def _pass2_chunk_worker(
    chunk_id: str,
    cfg: ComponentConfig,
    bag_id: str,
    global_map_path: str,
) -> classify.ClassifyResult:
    """ProcessPoolExecutor worker. Must stay module-scope (closures aren't
    picklable). Each worker rebuilds the KDTree from disk rather than pickling
    a large cKDTree across the pool pipe.
    """
    # Match radius = the map's own voxel size: reduce snaps map points to
    # voxel centres, so "within one map voxel" is what a match means.
    prior = classify.GlobalMapPrior.from_npz(
        global_map_path,
        match_radius_m=cfg.global_map_voxel_size_m,
    )
    return classify.process_chunk(cfg, bag_id, chunk_id, global_map_prior=prior)


def _run_classify_pass2(
    cfg: ComponentConfig,
    bag_id: str,
    chunk_id: str | None,
    workers: int,
    global_map_path: str,
    config_path: str | None = None,
) -> None:
    """Re-run classify on every chunk with the global map as a prior. Raises
    naming the chunks it failed on, after the others.

    Skips deskew/ground — their outputs are unchanged. Rewrites static_map.npz
    / dynamic_map.npz / lidar_proc_index per chunk.
    """
    chunk_rows = read_rows(chunks_index_path(bag_id))
    if chunk_id:
        log.warning(
            "two-pass mode with --chunk %s: global map was built from a single chunk only. "
            "Run without --chunk to use the full bag map as prior.",
            chunk_id,
        )
        chunk_rows = [r for r in chunk_rows if r["chunk_id"] == chunk_id]

    n_total = len(chunk_rows)
    done: list[str] = []
    failures: list[tuple[str, str]] = []
    for row in chunk_rows:
        # Pass 1's outputs, until pass 2 has replaced them.
        made_from.begin(_COMPONENT, bag_id, row["chunk_id"])

    if workers <= 1:
        set_classify_threads(_classify_threads(1))
        # Build the KDTree once and reuse across chunks in this process.
        prior = classify.GlobalMapPrior.from_npz(
            global_map_path,
            match_radius_m=cfg.global_map_voxel_size_m,
        )
        for row in chunk_rows:
            cid = row["chunk_id"]
            try:
                classify.process_chunk(cfg, bag_id, cid, global_map_prior=prior)
                done.append(cid)
            except Exception as exc:  # noqa: BLE001 — one chunk failing must not stop the rest
                log.exception("pass 2 chunk %s failed", cid)
                failures.append(
                    (cid, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                )
    else:
        # Each worker rebuilds its own KDTree; pickling cKDTree across the
        # pool pipe per chunk is slower than rebuilding from disk.
        worker = functools.partial(
            _pass2_chunk_worker,
            cfg=cfg,
            bag_id=bag_id,
            global_map_path=global_map_path,
        )
        log.info("pass 2: running %d chunks across %d workers", n_total, workers)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=set_classify_threads,
            initargs=(_classify_threads(min(workers, n_total)),),
        ) as pool:
            futs = {
                pool.submit(worker, r["chunk_id"]): r["chunk_id"] for r in chunk_rows
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                try:
                    fut.result()
                    done.append(cid)
                except Exception as exc:  # noqa: BLE001
                    log.exception("pass 2 chunk %s failed", cid)
                    failures.append((cid, f"{type(exc).__name__}: {exc}"))

    log.info(
        "two-pass mode: pass 2 complete for bag %s: %d/%d chunks succeeded",
        bag_id,
        len(done),
        n_total,
    )
    for cid in done:
        try:
            _write_chunk_manifest(
                bag_id, cid, config_path, _recipe(cfg, bag_id, cid, two_pass=True)
            )
        except Exception as exc:  # noqa: BLE001 — the others still get theirs
            log.exception("pass 2 chunk %s: its record failed", cid)
            failures.append((cid, f"{type(exc).__name__}: {exc}"))
    _raise_failures("lidar_preprocessing's second pass", failures)


def run(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    chunk_id: str | None = None,
    force: bool = False,
    workers: int = 1,
    two_pass: bool = False,
    config_path: str | None = None,
    accept_existing: bool = False,
) -> None:
    """Process all chunks (or one) for a bag. Raises RuntimeError naming every
    chunk that failed, after the others ran.

    Args:
        cfg: parsed ComponentConfig.
        bag_id: bag identifier (must have been ingested).
        chunk_id: optional single-chunk filter.
        force: re-process chunks already complete.
        workers: concurrent worker processes (>=1).
        two_pass: after pass 1, reduce to global_static_map.npz and re-run
            classify with it as a one-time log-odds prior (not IWU). Roughly
            doubles classify time; helps sparsely observed far structure.
        config_path: the config file behind ``cfg``, hashed into each
            chunk's manifest.
        accept_existing: process nothing; record finished chunks that predate
            the record of what made them as made with ``cfg`` (Step F too).
    """
    chunks_idx = chunks_index_path(bag_id)
    if not os.path.exists(local_path(chunks_idx)):
        raise FileNotFoundError(
            f"chunks index not found for bag {bag_id!r} at {chunks_idx} — "
            "run `watod run ingest <bag>` first."
        )

    chunk_rows = read_rows(chunks_idx)
    if chunk_id:
        chunk_rows = [r for r in chunk_rows if r["chunk_id"] == chunk_id]
        if not chunk_rows:
            raise ValueError(f"chunk_id {chunk_id!r} not found for bag {bag_id!r}")

    check_path(cfg, bag_id)
    pending: list[str] = []
    skipped: list[str] = []
    for row in chunk_rows:
        cid = row["chunk_id"]
        if not force and _chunk_complete(bag_id, cid):
            if accept_existing:
                _accept_chunk(cfg, bag_id, cid, two_pass, config_path)
            else:
                made_from.check(
                    _COMPONENT,
                    bag_id,
                    cid,
                    {made_from.OUTPUTS: _recipe(cfg, bag_id, cid, two_pass)},
                )
            skipped.append(cid)
            continue
        pending.append(cid)

    if accept_existing:
        log.info(
            "lidar_preprocessing: %d finished chunk(s) recorded, %d not made yet",
            len(skipped),
            len(pending),
        )
        return

    if skipped:
        log.info(
            "skipping %d already-processed chunks (use force=True to re-run): %s",
            len(skipped),
            skipped[:5] + (["..."] if len(skipped) > 5 else []),
        )

    if not pending:
        log.info(
            "lidar_preprocessing: all %d chunks already processed for bag %s",
            len(chunk_rows),
            bag_id,
        )
        return

    n_total = len(pending)
    n_ok = 0
    failures: list[tuple[str, str]] = []

    if workers <= 1:
        set_classify_threads(_classify_threads(1))
        for cid in pending:
            _, ok, err = _process_one_chunk(cfg, bag_id, cid, config_path)
            if ok:
                n_ok += 1
            else:
                failures.append((cid, err))
    else:
        threads = _classify_threads(min(workers, n_total))
        log.info(
            "running %d chunks across %d workers, %d classify threads each",
            n_total,
            workers,
            threads,
        )
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=set_classify_threads,
            initargs=(threads,),
        ) as pool:
            futures = {
                pool.submit(_process_one_chunk, cfg, bag_id, cid, config_path): cid
                for cid in pending
            }
            for fut in as_completed(futures):
                cid, ok, err = fut.result()
                if ok:
                    n_ok += 1
                else:
                    failures.append((cid, err))

    log.info(
        "lidar_preprocessing complete for bag %s: %d/%d chunks succeeded",
        bag_id,
        n_ok,
        n_total,
    )
    _raise_failures("lidar_preprocessing", failures)

    if two_pass:
        log.info(
            "two-pass mode: building bag-level global_static_map.npz from pass-1 results"
        )
        global_map_uri = reduce_static_map(bag_id, cfg)
        global_map_path_str = local_path(global_map_uri)
        log.info(
            "two-pass mode: starting pass 2 (classify only, global map prior at %s)",
            global_map_path_str,
        )
        _run_classify_pass2(
            cfg, bag_id, chunk_id, workers, global_map_path_str, config_path
        )


def _accept_chunk(
    cfg: ComponentConfig,
    bag_id: str,
    chunk_id: str,
    two_pass: bool,
    config_path: str | None,
) -> None:
    recipes = {made_from.OUTPUTS: _recipe(cfg, bag_id, chunk_id, two_pass)}
    if os.path.exists(local_path(motion_clusters_path(bag_id, chunk_id))):
        recipes[_PROPOSALS] = _proposals_recipe(cfg, bag_id)
    for note in made_from.accept(
        _COMPONENT, bag_id, chunk_id, recipes, config_path=config_path
    ):
        log.warning(note)


def _proposals_chunk_worker(
    chunk_id: str, cfg: ComponentConfig, bag_id: str, config_path: str | None
) -> tuple[str, bool, str]:
    """Step F for one chunk. Module-scope so ProcessPoolExecutor can pickle it."""
    try:
        made_from.begin(_COMPONENT, bag_id, chunk_id, [_PROPOSALS])
        motion_proposals.process_chunk(cfg, bag_id, chunk_id)
        _write_chunk_manifest(
            bag_id,
            chunk_id,
            config_path,
            _proposals_recipe(cfg, bag_id),
            with_proposals=True,
        )
        return (chunk_id, True, "")
    except Exception as exc:  # noqa: BLE001 — one chunk failing must not stop the rest
        log.exception("proposals chunk %s failed", chunk_id)
        return (
            chunk_id,
            False,
            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        )


def run_proposals(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    chunk_id: str | None = None,
    force: bool = False,
    workers: int = 1,
    config_path: str | None = None,
    with_iwu: bool = True,
) -> None:
    """Steps E + F: bag-level IWU, then per-chunk motion proposals.

    Needs Steps A–D done (global_static_map.npz for IWU; each chunk's
    lidar_proc_index / static_map / dynamic masks for F).

    Args:
        chunk_id: restrict F to one chunk. IWU is bag-level, so it is skipped
            and F uses whatever global_iwu.npz already exists (IWU_EVICTED is
            never set when none does).
        force: re-run E even when global_iwu.npz is newer than every input
            it read, and F on chunks whose motion_clusters.parquet is.
        with_iwu: False skips Step E (the `proposals` subcommand; `iwu` is its
            own subcommand for multi-machine runs).

    Raises naming every chunk that failed or never got Steps A-C, after the
    others ran, and before anything runs when a finished chunk was made with
    other settings.
    """
    chunk_rows = read_rows(chunks_index_path(bag_id))
    if chunk_id:
        chunk_rows = [r for r in chunk_rows if r["chunk_id"] == chunk_id]
    if cfg.motion_proposals.enabled and not force:
        recipe = _proposals_recipe(cfg, bag_id)
        for r in chunk_rows:
            if motion_proposals.proposals_up_to_date(bag_id, r["chunk_id"]):
                made_from.check(_COMPONENT, bag_id, r["chunk_id"], {_PROPOSALS: recipe})
    if with_iwu and chunk_id is None and cfg.iwu.enabled:
        if not force and iwu_step.iwu_up_to_date(bag_id):
            log.info("bag %s: global_iwu.npz up to date — skipping step E", bag_id)
        else:
            log.info("=== bag %s: step E — iwu ===", bag_id)
            iwu_step.run_iwu(cfg, bag_id)

    if not cfg.motion_proposals.enabled:
        log.info("motion_proposals.enabled=false — skipping step F")
        return

    pending: list[str] = []
    failures: list[tuple[str, str]] = []
    for r in chunk_rows:
        cid = r["chunk_id"]
        if not os.path.exists(local_path(lidar_proc_summary_path(bag_id, cid))):
            failures.append((cid, "not processed by steps A–C"))
            continue
        if not force and motion_proposals.proposals_up_to_date(bag_id, cid):
            continue
        pending.append(cid)
    log.info(
        "=== bag %s: step F — motion proposals on %d chunk(s) (%d up to date) ===",
        bag_id,
        len(pending),
        len(chunk_rows) - len(pending) - len(failures),
    )

    worker = functools.partial(
        _proposals_chunk_worker, cfg=cfg, bag_id=bag_id, config_path=config_path
    )
    if workers <= 1:
        for cid in pending:
            _, ok, err = worker(cid)
            if not ok:
                failures.append((cid, err))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for cid, ok, err in pool.map(worker, pending):
                if not ok:
                    failures.append((cid, err))
    _raise_failures("motion proposals (Step F)", failures)


__all__ = ["run", "run_proposals", "_chunk_complete", "_process_one_chunk"]
