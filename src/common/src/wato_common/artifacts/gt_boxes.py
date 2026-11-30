"""Ground-truth 3D boxes, imported to score the pipeline.

Written by the importers (src/ingest/scripts/import_nuscenes_gt.py for
nuScenes keyframe annotations, import_sustechpoints.py, and the annotator's
export, wato_ingest.annotate); read by evaluation scripts and
wato_common.eval. No pipeline component reads it, so nothing the pipeline
labels can depend on it.

On disk, per bag:

  gt_boxes.parquet
      one GtBoxRow per (instance, instant) (schemas.GT_BOX_SCHEMA).
  gt_instants.parquet
      one GtInstantRow per (source, instant) the source labelled completely
      (schemas.GT_INSTANT_SCHEMA), boxes or not: an instant with no boxes is
      a labelled empty scene, where every prediction is a false positive.

Invariants, checked on write and on read: source is one of SOURCES;
motion_state is one of MOTION_STATES or None; visibility is one of
VISIBILITIES or None; an ignore region has cls None and motion_state None;
every extent is positive; an (source, instance_id, timestamp_ns) appears
once; every box's (source, timestamp_ns) is a labelled instant.

visibility, ignore_region and unsure postdate the first imports: a file
without those columns reads them as None (the source recorded none). A file
written before gt_instants.parquet existed has as instants exactly its boxes'
(source, timestamp_ns), which is what its importers labelled.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from typing import Iterable, Optional

from wato_common.artifact_store import gt_boxes_path, gt_instants_path, local_path
from wato_common.artifacts import ArtifactFormatError
from wato_common.io.parquet_io import read_rows, write_table
from wato_common.schemas import (
    GT_BOX_SCHEMA,
    GT_INSTANT_SCHEMA,
    GtBoxRow,
    GtInstantRow,
)

SOURCES = ("nuscenes_markers", "sustechpoints", "annotator")
MOVING = "moving"
PARKED = "parked"
MOTION_STATES = (MOVING, PARKED)
# nuScenes' visibility bins: 1 = 0-40 %, 2 = 40-60 %, 3 = 60-80 %, 4 = 80-100 %.
VISIBILITIES = (1, 2, 3, 4)

# Columns files written before them lack, read as None.
_LEGACY_OPTIONAL = ("visibility", "ignore_region", "unsure")


@dataclass(frozen=True)
class GtBox:
    """A GtBoxRow without its bag id. Field meanings: schemas.GtBoxRow."""

    source: str
    timestamp_ns: int
    instance_id: str
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float
    cls: Optional[str]
    source_class: str
    motion_state: Optional[str]
    visibility: Optional[int] = None
    ignore_region: Optional[bool] = None
    unsure: Optional[bool] = None


@dataclass(frozen=True)
class GtInstant:
    """A GtInstantRow without its bag id: an instant source labelled."""

    source: str
    timestamp_ns: int


def _problem(boxes: list[GtBox], instants: list[GtInstant]) -> Optional[str]:
    """The first broken invariant (module docstring), or None."""
    seen: set[tuple[str, str, int]] = set()
    labelled = {(i.source, i.timestamp_ns) for i in instants}
    for i in instants:
        if i.source not in SOURCES:
            return f"instant {i.timestamp_ns}: source {i.source!r} not in {SOURCES}"
    if len(labelled) != len(instants):
        return "an instant appears twice for one source"
    for b in boxes:
        where = f"box {b.instance_id!r} at {b.timestamp_ns}"
        if b.source not in SOURCES:
            return f"{where}: source {b.source!r} not in {SOURCES}"
        if b.motion_state is not None and b.motion_state not in MOTION_STATES:
            return f"{where}: motion_state {b.motion_state!r} not in {MOTION_STATES}"
        if b.visibility is not None and b.visibility not in VISIBILITIES:
            return f"{where}: visibility {b.visibility!r} not in {VISIBILITIES}"
        if b.ignore_region and (b.cls is not None or b.motion_state is not None):
            return f"{where}: an ignore region has a class or motion state"
        if min(b.w, b.l, b.h) <= 0.0:
            return f"{where}: non-positive extent ({b.w}, {b.l}, {b.h})"
        key = (b.source, b.instance_id, b.timestamp_ns)
        if key in seen:
            return f"{where}: appears twice for source {b.source!r}"
        seen.add(key)
        if (b.source, b.timestamp_ns) not in labelled:
            return f"{where}: not at a labelled instant of {b.source!r}"
    return None


def instants_of(boxes: Iterable[GtBox]) -> list[GtInstant]:
    """The instants the boxes are at, each once, in time order."""
    keys = sorted(
        {(b.source, b.timestamp_ns) for b in boxes}, key=lambda k: (k[1], k[0])
    )
    return [GtInstant(s, t) for s, t in keys]


def write(
    bag_id: str, boxes: list[GtBox], instants: Optional[list[GtInstant]] = None
) -> None:
    """Replace the bag's ground truth. instants: every instant the sources
    labelled completely, including any with no boxes; None = the boxes'
    own instants (an importer whose every labelled instant has a box)."""
    if instants is None:
        instants = instants_of(boxes)
    uri = gt_boxes_path(bag_id)
    problem = _problem(boxes, instants)
    if problem is not None:
        raise ValueError(f"{local_path(uri)}: {problem}")
    rows = [GtBoxRow(bag_id=bag_id, **asdict(b)).model_dump() for b in boxes]
    write_table(rows, GT_BOX_SCHEMA, uri)
    write_table(
        [GtInstantRow(bag_id=bag_id, **asdict(i)).model_dump() for i in instants],
        GT_INSTANT_SCHEMA,
        gt_instants_path(bag_id),
    )


def _read_boxes(bag_id: str) -> list[GtBox]:
    uri = gt_boxes_path(bag_id)
    out = []
    for row in read_rows(uri):
        values = {}
        for f in fields(GtBox):
            if f.name in row:
                values[f.name] = row[f.name]
            elif f.name not in _LEGACY_OPTIONAL:
                raise ArtifactFormatError(local_path(uri), f"missing column {f.name!r}")
        out.append(GtBox(**values))
    return out


def _read_instants(bag_id: str, boxes: list[GtBox]) -> list[GtInstant]:
    uri = gt_instants_path(bag_id)
    if not os.path.exists(local_path(uri)):
        return instants_of(boxes)
    return [GtInstant(r["source"], r["timestamp_ns"]) for r in read_rows(uri)]


def read(bag_id: str) -> list[GtBox]:
    """Every ground-truth box of the bag, in file order."""
    return read_all(bag_id)[0]


def read_all(bag_id: str) -> tuple[list[GtBox], list[GtInstant]]:
    """Every box, in file order, and every labelled instant."""
    boxes = _read_boxes(bag_id)
    instants = _read_instants(bag_id, boxes)
    problem = _problem(boxes, instants)
    if problem is not None:
        raise ArtifactFormatError(local_path(gt_boxes_path(bag_id)), problem)
    return boxes, instants


def exists(bag_id: str) -> bool:
    return os.path.exists(local_path(gt_boxes_path(bag_id)))
