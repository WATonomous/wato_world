"""tracking pipeline orchestrator.

1. Per chunk: its fused proposals as per-frame detections (detections.py),
   tracks over them and the detector's boxes none of them holds (tracker.py),
   the tracks that never exist at once fused where they are one object
   (relink.py), the frames they missed filled with the detector's low-scored
   boxes (gaps.py), named "<chunk_id>-<n>".
2. Each chunk's tracks linked to the next chunk's across the span they share
   (stitch.py). A chain of linked tracks is one track of the bag, named after
   its first.
3. Per track, over one observation per instant (the owning chunk's where both
   saw it): class, parked / moving / unknown, kept or dropped (summary.py):
   short and weak, or, with `confirmation`, too few confirming instants
   (MS3D++'s retroactive labelling), or a vehicle the detector never saw though
   it could have (false_vehicles.py). A track with no owned frame is dropped
   too: the chunks that label its instants didn't see it.
4. Kept tracks of a person and the two-wheeler they ride joined into one
   (riders.py).
5. Every kept track's frames from every chunk, `owned` set on those in their
   chunk's own half of each shared span (wato_common.chunk_spans).
Then track_confirmation.parquet (every judged track's evidence and verdict,
diagnostics) and tracks.parquet + track_summaries.parquet
(wato_common.artifacts.tracks), bag-level.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections import Counter
from typing import Optional

from wato_common import chunk_spans
from wato_common import made_from
from wato_common import manifest as common_manifest
from wato_common.artifact_store import (
    chunk_root,
    chunks_index_path,
    local_path,
    proposals_path,
    track_confirmation_path,
    track_summaries_path,
    tracks_path,
)
from wato_common.artifacts import ArtifactFormatError, proposals, tracks
from wato_common.artifacts.tracks import TrackFrame, TrackSummary
from wato_tracking import (
    detections,
    false_vehicles,
    gaps,
    io,
    relink,
    riders,
    stitch,
    summary,
    tracker,
)
from wato_tracking.config import ComponentConfig
from wato_tracking.tracker import Observation

log = logging.getLogger(__name__)

_COMPONENT = "tracking"
# Whose outputs false_vehicles reads beside the proposals.
_JUDGED_ON = ("lidar_preprocessing", "detection_3d")


def track_chunk(
    cfg: ComponentConfig, bag_id: str, chunk_id: str
) -> list[list[Observation]]:
    """The chunk's tracks, each its observations in time order."""
    rows = io.load_proposals(bag_id, chunk_id)
    if cfg.confirmation.enabled:
        _require_verdicts(bag_id, chunk_id, rows)
    min_score = cfg.association.min_left_over_score
    frames = tracker.with_left_over(
        detections.frames(rows, cfg.strong, cfg.duplicates),
        rows,
        gaps.unused(rows),
        min_score,
        cfg.strong.min_detector_score,
    )
    out = tracker.run(frames, cfg.association, cfg.noise)
    if cfg.relink.enabled:
        out = relink.relink(out, frames, cfg.relink, cfg.noise)
    if cfg.gaps.enabled:
        out = gaps.fill(out, rows, cfg.gaps, cfg.duplicates, min_score)
    log.info("chunk %s: %d frames, %d tracks", chunk_id, len(frames), len(out))
    return out


def _require_verdicts(bag_id: str, chunk_id: str, rows: list) -> None:
    """Confirmation counts verified lifts: a lifted row without a verdict
    would silently count as unverified."""
    missing = sum(
        p.provenance == detections.LIFTED and p.lidar_verified is None for p in rows
    )
    if missing:
        raise ArtifactFormatError(
            local_path(proposals_path(bag_id, chunk_id)),
            f"{missing} lifted rows carry no lidar_verified, which "
            "confirmation counts: enable proposal_generation's "
            "lifted.verification and re-run it with --force, or turn "
            "tracking's confirmation off",
        )


def _frame(
    track_id: str, chunk_id: str, o: Observation, window: tuple[float, float]
) -> TrackFrame:
    """The observation as a row; cls is set once the track's class is known."""
    p = o.det.proposal
    return TrackFrame(
        track_id=track_id,
        chunk_id=chunk_id,
        sweep_id=p.sweep_id,
        reference_timestamp_ns=p.reference_timestamp_ns,
        proposal_id=p.proposal_id,
        cx=p.cx,
        cy=p.cy,
        cz=p.cz,
        w=p.w,
        l=p.l,
        h=p.h,
        heading=p.heading,
        cls=None,
        score=p.score,
        owned=window[0] <= p.reference_timestamp_ns < window[1],
        confident=o.det.confident,
        supporting_cam_ids=p.supporting_cam_ids,
        supporting_masklet_ids=p.supporting_masklet_ids,
        detector=p.detector,
    )


def link_and_summarize(
    cfg: ComponentConfig,
    bag_id: str,
    index: list[dict],
    per_chunk: dict[str, list[list[Observation]]],
) -> tuple[list[TrackFrame], list[TrackSummary], list[dict]]:
    """Every chunk's tracks (per_chunk, by chunk_id) as the bag's tracks, and
    what each was judged on."""
    order = [r["chunk_id"] for r in sorted(index, key=lambda r: r["t_start_ns"])]
    windows = chunk_spans.owned_windows(index)
    obs_of: dict[str, tuple[str, list[Observation]]] = {}
    chunk_tracks: list[list[stitch.ChunkTrack]] = []
    for cid in order:
        ts = []
        for n, obs in enumerate(per_chunk[cid]):
            tid = f"{cid}-{n}"
            obs_of[tid] = (cid, obs)
            centres = {
                o.frame.t_ns: (o.det.proposal.cx, o.det.proposal.cy) for o in obs
            }
            ts.append(stitch.ChunkTrack(tid, cid, centres))
        chunk_tracks.append(ts)
    joined = stitch.chains(chunk_tracks, chunk_spans.shared_spans(index), cfg.stitch)

    frames: list[TrackFrame] = []
    summaries: list[TrackSummary] = []
    judged: list[dict] = []
    whole: dict[str, tuple] = {}
    n_unowned = n_linked = 0
    for chain in joined:
        tid = chain[0].track_id
        rows, obs_at = [], {}
        for member in chain:
            cid, obs = obs_of[member.track_id]
            for o in obs:
                rows.append(_frame(tid, cid, o, windows[cid]))
                obs_at[(cid, o.det.proposal.sweep_id)] = o
        if not any(f.owned for f in rows):
            n_unowned += 1
            continue
        line = [obs_at[(f.chunk_id, f.sweep_id)] for f in tracks.per_instant(rows)]
        s = summary.summarize(tid, line, cfg.motion)
        whole[tid] = (s, chain, line, rows)
    decisions = {
        tid: io.SHORT_WEAK
        if not summary.keep(s, cfg.filter)
        else io.UNCONFIRMED
        if cfg.confirmation.enabled
        and not summary.confirmed(s, line, cfg.motion, cfg.confirmation)
        else io.KEPT
        for tid, (s, _, line, _) in whole.items()
    }
    unseen: dict[str, int] = {}
    if cfg.false_vehicles.enabled:
        unseen = false_vehicles.unseen(
            cfg.false_vehicles,
            bag_id,
            {
                tid: dict(obs_of[m.track_id] for m in chain)
                for tid, (s, chain, _, _) in whole.items()
                if decisions[tid] == io.KEPT
                and s.cls in cfg.confirmation.vehicle_classes
            },
            cfg.confirmation.min_confident_vehicle,
        )
        decisions |= dict.fromkeys(unseen, io.UNSEEN_VEHICLE)
    for tid, (s, chain, line, rows) in whole.items():
        decision = decisions[tid]
        judged.append(_judgement(s, chain, line, decision, cfg, unseen.get(tid)))
        if decision != io.KEPT:
            continue
        n_linked += len(chain) > 1
        summaries.append(s)
        frames += [dataclasses.replace(f, cls=s.cls) for f in rows]
    if cfg.riders.enabled:
        kept = {s.track_id: s for s in summaries}
        frames, summaries = _join_riders(
            cfg, frames, kept, {t: whole[t][1:3] for t in kept}, obs_of, windows
        )
    n = Counter(decisions.values())
    states = {
        st: sum(s.motion_state == st for s in summaries) for st in tracks.MOTION_STATES
    }
    log.info(
        "%d tracks kept (%s), %d of them linked across chunks; dropped: %d short "
        "weak, %d unconfirmed, %d vehicles the detector never saw, %d with no "
        "owned frame",
        len(summaries),
        ", ".join(f"{k} {st}" for st, k in states.items()),
        n_linked,
        n[io.SHORT_WEAK],
        n[io.UNCONFIRMED],
        n[io.UNSEEN_VEHICLE],
        n_unowned,
    )
    return frames, summaries, judged


def _join_riders(
    cfg: ComponentConfig,
    frames: list[TrackFrame],
    kept: dict[str, TrackSummary],
    whole: dict[str, tuple[list[stitch.ChunkTrack], list[Observation]]],
    obs_of: dict[str, tuple[str, list[Observation]]],
    windows: dict[str, tuple[float, float]],
) -> tuple[list[TrackFrame], list[TrackSummary]]:
    """The kept tracks with each rider and their two-wheeler as one (riders.py),
    under the id of the one seen first. Every other track is as it was."""
    found = riders.find(
        {t: line for t, (_, line) in whole.items()},
        {t: s.cls for t, s in kept.items()},
        cfg.motion.endpoint_frames,
    )
    if not found:
        return frames, list(kept.values())
    gone = {t for group in found for t in group}
    frames = [f for f in frames if f.track_id not in gone]
    summaries = [s for t, s in kept.items() if t not in gone]
    for group in found:
        tid = min(group, key=lambda t: kept[t].first_timestamp_ns)
        obs_at = riders.join(
            [
                (
                    kept[t].cls,
                    {
                        (cid, o.det.proposal.sweep_id): o
                        for cid, obs in (obs_of[m.track_id] for m in whole[t][0])
                        for o in obs
                    },
                )
                for t in group
            ]
        )
        rows = [_frame(tid, cid, o, windows[cid]) for (cid, _), o in obs_at.items()]
        line = [obs_at[(f.chunk_id, f.sweep_id)] for f in tracks.per_instant(rows)]
        s = summary.summarize(tid, line, cfg.motion)
        summaries.append(s)
        frames += [dataclasses.replace(f, cls=s.cls) for f in rows]
        log.info("rider %s (%s): tracks %s", tid, s.cls, ", ".join(group))
    return frames, summaries


def _judgement(
    s: TrackSummary,
    chain: list[stitch.ChunkTrack],
    line: list[Observation],
    decision: str,
    cfg: ComponentConfig,
    n_unseen: Optional[int],
) -> dict:
    """The track's row of track_confirmation.parquet."""
    dets = [o.det for o in line]
    return dict(
        track_id=s.track_id,
        chunk_ids=json.dumps([m.chunk_id for m in chain]),
        cls=s.cls,
        motion_state=s.motion_state,
        n_frames=s.n_frames,
        net_displacement_m=s.net_displacement_m,
        max_side_m=summary.max_side(line),
        detector_travel_m=summary.detector_travel(line, cfg.motion),
        first_timestamp_ns=s.first_timestamp_ns,
        last_timestamp_ns=s.last_timestamp_ns,
        n_strong=s.n_strong,
        n_confident=s.n_confident,
        n_confirming=sum(d.confirming for d in dets),
        n_lidar_mos=sum(d.has_lidar_mos for d in dets),
        n_lift_verified=sum(d.lift_verified is True for d in dets),
        n_lift_unverified=sum(d.lift_verified is False for d in dets),
        n_mask_disagrees=sum(d.mask_agrees is False for d in dets),
        n_detector_only=sum(d.sure_alone for d in dets),
        n_detector_frames=summary.detector_frames(line, cfg.confirmation),
        n_required=(
            summary.required_confident(s, line, cfg.motion, cfg.confirmation)
            if cfg.confirmation.enabled
            else None
        ),
        n_unseen_in_range=n_unseen,
        decision=decision,
    )


def _recipe(cfg: ComponentConfig, bag_id: str, chunk_id: str) -> made_from.Recipe:
    """What one chunk brings to the bag's tracks."""
    inputs = {
        "chunk index": made_from.file_id(chunks_index_path(bag_id)),
        "proposal_generation": made_from.run_of(
            "proposal_generation", bag_id, chunk_id
        ),
    }
    if cfg.false_vehicles.enabled:
        for component in _JUDGED_ON:
            inputs[component] = made_from.run_of(component, bag_id, chunk_id)
    return made_from.Recipe.of(cfg, inputs)


def _write_chunk_manifest(
    bag_id: str,
    chunk_id: str,
    config_path: Optional[str],
    cfg: ComponentConfig,
    made: made_from.Recipe,
) -> None:
    """Record the config and inputs behind this chunk's tracks."""
    root = chunk_root(bag_id, chunk_id)
    common_manifest.write(
        component="tracking",
        bag_id=bag_id,
        chunk_id=chunk_id,
        inputs={
            "proposals": proposals_path(bag_id, chunk_id),
            "chunks_index": chunks_index_path(bag_id),
            "manifest_proposal_generation": (
                f"{root}/{common_manifest.component_manifest_name('proposal_generation')}"
            ),
            **(
                {
                    f"manifest_{c}": (
                        f"{root}/{common_manifest.component_manifest_name(c)}"
                    )
                    for c in _JUDGED_ON
                }
                if cfg.false_vehicles.enabled
                else {}
            ),
        },
        outputs={
            "tracks": tracks_path(bag_id),
            "track_summaries": track_summaries_path(bag_id),
            "track_confirmation": track_confirmation_path(bag_id),
        },
        config_path=config_path,
        extra=made_from.record(_COMPONENT, bag_id, chunk_id, {made_from.OUTPUTS: made}),
        filename=common_manifest.component_manifest_name("tracking"),
    )


def run(
    cfg: ComponentConfig,
    *,
    bag_id: str,
    force: bool = False,
    config_path: Optional[str] = None,
    accept_existing: bool = False,
) -> None:
    """Track every chunk of the bag and link the tracks across chunks.

    Skips when the bag's tracks exist unless force=True, and raises when they
    were made with other settings or proposals. accept_existing: track nothing;
    record tracks that predate the record of what made them as made with
    ``cfg``.
    """
    index = io.load_chunks(bag_id)
    if not index:
        raise FileNotFoundError(
            f"No chunks found for bag {bag_id!r} — run ingest first."
        )
    chunk_ids = [r["chunk_id"] for r in index]
    finished = tracks.exists(bag_id) and not force
    if finished:
        tracks.read(bag_id)  # tracks written before a column was added raise here
    made_from.settle(
        _COMPONENT,
        bag_id,
        chunk_ids if finished else [],
        lambda cid: {made_from.OUTPUTS: _recipe(cfg, bag_id, cid)},
        accept_existing=accept_existing,
        config_path=config_path,
    )
    if accept_existing:
        return
    if finished:
        log.info("bag %s already tracked — skipping (use --force)", bag_id)
        return
    missing = [c for c in chunk_ids if not proposals.exists(bag_id, c)]
    if missing:
        raise FileNotFoundError(
            f"bag {bag_id!r}: no proposals.parquet for chunks {missing} "
            "(run proposal_generation)"
        )
    made = {cid: _recipe(cfg, bag_id, cid) for cid in chunk_ids}
    per_chunk = {cid: track_chunk(cfg, bag_id, cid) for cid in chunk_ids}
    frames, summaries, judged = link_and_summarize(cfg, bag_id, index, per_chunk)
    for cid in chunk_ids:
        made_from.begin(_COMPONENT, bag_id, cid)
    # tracks.parquet is the completion marker: diagnostics come first.
    io.write_confirmation(bag_id, judged)
    tracks.write(bag_id, frames, summaries)
    for cid in chunk_ids:
        _write_chunk_manifest(bag_id, cid, config_path, cfg, made[cid])
    log.info(
        "tracking complete for bag %s: %d chunks, %d tracks",
        bag_id,
        len(chunk_ids),
        len(summaries),
    )
