"""Artifact I/O helpers for tracking.

Reads proposals through wato_common.artifacts.proposals and writes tracks
through wato_common.artifacts.tracks. Read another component's artifact only
through its wato_common.artifacts module, which owns the format.
"""

from __future__ import annotations

from dataclasses import replace

import pyarrow as pa

from wato_common.artifact_store import (
    chunks_index_path,
    local_path,
    proposals_path,
    track_confirmation_path,
)
from wato_common.artifacts import (
    ArtifactFormatError,
    detections_3d,
    detector_box,
    proposals,
)
from wato_common.artifacts.proposals import FUSED, Proposal
from wato_common.io.parquet_io import read_rows, write_table
from wato_tracking.detections import FUSION_DETECTOR

# Every track that reached its summary, with the evidence its verdict rests
# on: kept, short_weak (the short-and-weak filter), unconfirmed (too few
# confirming instants) or unseen_vehicle (false_vehicles.py). Component-local
# diagnostics, like proposal_generation's proposal_refinement.parquet; no other
# component reads it.
KEPT = "kept"
SHORT_WEAK = "short_weak"
UNCONFIRMED = "unconfirmed"
UNSEEN_VEHICLE = "unseen_vehicle"

CONFIRMATION_SCHEMA = pa.schema(
    [
        pa.field("track_id", pa.string()),
        pa.field("chunk_ids", pa.string()),  # JSON list[str]: chunks it spans
        pa.field("cls", pa.string()),
        pa.field("motion_state", pa.string()),
        pa.field("n_frames", pa.int64()),
        # The motion state's evidence: the net displacement first → last and
        # the largest box side it must exceed (wato_common.tracking.motion).
        pa.field("net_displacement_m", pa.float64()),
        pa.field("max_side_m", pa.float64()),
        # And how far the detector's boxes on it travelled; null under
        # motion.min_frames of them.
        pa.field("detector_travel_m", pa.float64()),
        pa.field("first_timestamp_ns", pa.int64()),
        pa.field("last_timestamp_ns", pa.int64()),
        pa.field("n_strong", pa.int64()),
        pa.field("n_confident", pa.int64()),
        # The confident instants whose mask doesn't show something else: what
        # confirmation counts.
        pa.field("n_confirming", pa.int64()),
        # What made its instants confident (one instant can count in several).
        pa.field("n_lidar_mos", pa.int64()),
        pa.field("n_lift_verified", pa.int64()),
        pa.field("n_lift_unverified", pa.int64()),
        # Verified lifts whose mask shows something else (mask_agrees).
        pa.field("n_mask_disagrees", pa.int64()),
        pa.field("n_detector_only", pa.int64()),
        # Instants with a detector box scored confirmation.min_detector_score.
        pa.field("n_detector_frames", pa.int64()),
        # Confirming instants it needs; null with confirmation off.
        pa.field("n_required", pa.int64()),
        # An unseen vehicle's instants within the detector's range; else null.
        pa.field("n_unseen_in_range", pa.int64()),
        pa.field("decision", pa.string()),
    ]
)


def load_chunks(bag_id: str) -> list[dict]:
    return read_rows(chunks_index_path(bag_id))


def load_proposals(bag_id: str, chunk_id: str) -> list[Proposal]:
    """The chunk's proposals, every fused row with the detector box that
    joined it. A file written before proposals carried the box still names it,
    and detections_3d keeps every box under that name, so it is read there."""
    rows = proposals.read(bag_id, chunk_id)
    if proposals.records_detector(bag_id, chunk_id):
        return rows
    source = {p.proposal_id: p for p in rows if p.provenance == FUSION_DETECTOR}
    if not source:
        return rows
    boxes = {}
    if detections_3d.exists(bag_id, chunk_id):
        for d in detections_3d.read(bag_id, chunk_id)[1]:
            p = source.get(d.detection_id)
            # The same name on another box: detection_3d ran again since.
            if p is not None and (p.cx, p.cy, p.cz) == (d.cx, d.cy, d.cz):
                boxes[d.detection_id] = detector_box.from_detection(d, FUSION_DETECTOR)
    lost = sorted(set(source) - set(boxes))
    if lost:
        raise ArtifactFormatError(
            local_path(proposals_path(bag_id, chunk_id)),
            "written before proposals carried the detector's box, and "
            f"detections_3d no longer holds {len(lost)} of its boxes (first "
            f"{lost[0]!r}): re-run proposal_generation",
        )

    def box_of(p: Proposal):
        named = p.member_proposal_ids if p.provenance == FUSED else (p.proposal_id,)
        return next((boxes[m] for m in named if m in boxes), None)

    return [replace(p, detector=box_of(p)) for p in rows]


def write_confirmation(bag_id: str, rows: list[dict]) -> None:
    write_table(rows, CONFIRMATION_SCHEMA, track_confirmation_path(bag_id))
