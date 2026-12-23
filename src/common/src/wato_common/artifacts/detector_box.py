"""A learned detector's box, carried beside the box of the object it joined.

proposals.parquet and tracks.parquet both carry it, as the det_* columns of
schemas.DetectorColumns: fusion keeps the motion / lifted geometry of an object
a detector box joined, so without these the detector's own measurement of it
(a whole-object box, a direction, a velocity) stops there. The box is as the
model gave it, in the world frame; nothing here is thresholded or converted.

The det_* columns are all null on a row no detector box joined. A file written
before they existed lacks them: `recorded` tells the two apart.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

import pyarrow.parquet as pq

from wato_common.artifact_store import local_path
from wato_common.artifacts.detections_3d import Detection3D

_PREFIX = "det_"


@dataclass(frozen=True)
class DetectorBox:
    """Field meanings: schemas.DetectorColumns, without the det_ prefix."""

    source: str
    id: str
    cx: float
    cy: float
    cz: float
    w: float
    l: float  # noqa: E741 — domain term: length, matches parquet w/l/h column triplet
    h: float
    heading: float
    vx: float
    vy: float
    cls: str
    score: float


_FIELDS = tuple(f.name for f in fields(DetectorBox))


def from_detection(d: Detection3D, source: str) -> DetectorBox:
    return DetectorBox(
        source=source,
        id=d.detection_id,
        **{k: getattr(d, k) for k in _FIELDS if k not in ("source", "id")},
    )


def to_columns(box: Optional[DetectorBox]) -> dict:
    return {_PREFIX + k: None if box is None else getattr(box, k) for k in _FIELDS}


def from_columns(row: dict) -> Optional[DetectorBox]:
    """The row's box; None when its columns are null or the file predates
    them. ValueError when only some are set."""
    values = {k: row.get(_PREFIX + k) for k in _FIELDS}
    missing = sorted(k for k, v in values.items() if v is None)
    if len(missing) == len(_FIELDS):
        return None
    if missing:
        raise ValueError(f"detector box without {[_PREFIX + k for k in missing]}")
    return DetectorBox(**values)


def recorded(uri: str) -> bool:
    """The file has the det_* columns, so a null means no detector box."""
    return _PREFIX + "id" in pq.read_schema(local_path(uri)).names
