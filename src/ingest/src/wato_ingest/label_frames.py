"""Move a bag's labels into the world frame of another ingest of the same bag.

Labels are world coordinates, so they belong to the path they were drawn on.
Ingesting the bag again under another pose topic, or under the same one and
taking the laser's path (lidar_preprocessing's `laser-path`), gives another
world frame: at each instant t the two differ by

    new_T_old(t) = new_world_T_ego(t) @ inv(old_world_T_ego(t))

which carries a label to the same place relative to the car, and so to the same
returns and pixels. Where the old poses step (the two recorded paths tell: the
laser's moves a little everywhere and steps nowhere), new_T_old steps with them, and
two kinds of box can't be carried across; they are converted, marked unsure
(left out of scoring) and listed as needing redrawing:

  at_step        drawn in a frame at a step: its sweep was deskewed through
                 the step, so its points were smeared by up to the step
  interpolated   filled in between two reviewed boxes on either side of a
                 step: a straight line through a jump that never happened

Only x, y, z and heading change: a box stays upright, in a world whose vertical
may differ by the corrections' small tilt.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

from wato_common.artifact_store import (
    chunks_index_path,
    labelling_dir,
    local_path,
    poses_path,
)
from wato_common.artifacts import gt_boxes
from wato_common.io.parquet_io import read_rows
from wato_common.pose_lookup import PoseLookup
from wato_ingest.annotate import export as label_export
from wato_ingest.annotate import store as label_store
from wato_ingest.pose_steps import PoseStep, pose_steps

AT_STEP = "at_step"
INTERPOLATED = "interpolated"
_NOTE = "redraw: the poses this was drawn on step here"


class LabelFrameError(ValueError):
    """The labels can't be carried from one ingest's poses to the other's."""


@dataclass(frozen=True)
class Redraw:
    """A converted box whose position can't be trusted."""

    source: str
    instance_id: str
    timestamp_ns: int
    reason: str
    step_m: float  # the largest step involved


class FrameChange:
    """new_T_old(t) for one bag, from both ingests' poses."""

    def __init__(
        self,
        pairs: list[tuple[PoseLookup, PoseLookup]],
        recorded: Optional[list[tuple[PoseLookup, PoseLookup]]] = None,
    ) -> None:
        """pairs: (old, new) poses of each chunk. recorded: the same of the
        recorded paths, where those aren't the pairs' own."""
        self._pairs = pairs
        steps = {
            (s.t_before_ns, s.t_after_ns): s
            for old, new in recorded or pairs
            for s in pose_steps(old.samples, new.samples)
        }
        self.steps: list[PoseStep] = [steps[k] for k in sorted(steps)]

    @classmethod
    def load(cls, old_bag_id: str, new_bag_id: str) -> "FrameChange":
        chunks = [
            {r["chunk_id"] for r in read_rows(chunks_index_path(b))}
            for b in (old_bag_id, new_bag_id)
        ]
        both = [
            c
            for c in sorted(chunks[0] & chunks[1])
            if _has_poses(old_bag_id, c) and _has_poses(new_bag_id, c)
        ]
        return cls(
            *(
                [(read(old_bag_id, c), read(new_bag_id, c)) for c in both]
                for read in (PoseLookup.load, PoseLookup.recorded)
            )
        )

    def at(self, t_ns: int) -> np.ndarray:
        for old, new in self._pairs:
            a, b = old.at(t_ns), new.at(t_ns)
            if b.valid and a.valid:
                return b.world_T_ego @ np.linalg.inv(a.world_T_ego)
            if b.valid and a.drop_reason != "outside_pose_span" and len(old):
                # Inside a stretch the old poses can't be interpolated over:
                # the frame of the nearer old sample, which is on one side.
                near = a.pose_timestamp_ns
                there = new.at(near)
                if there.valid:
                    return there.world_T_ego @ np.linalg.inv(old.at(near).world_T_ego)
        raise LabelFrameError(
            f"no chunk has both ingests' poses at {t_ns}: ingest the same bag, "
            "with the same chunking, before converting its labels"
        )

    def step_at(self, t_ns: int) -> Optional[PoseStep]:
        hit = [s for s in self.steps if s.touches(t_ns)]
        return max(hit, key=lambda s: s.translation_m, default=None)

    def step_between(self, t0_ns: int, t1_ns: int) -> Optional[PoseStep]:
        hit = [s for s in self.steps if s.t_after_ns > t0_ns and s.t_before_ns < t1_ns]
        return max(hit, key=lambda s: s.translation_m, default=None)


def _has_poses(bag_id: str, chunk_id: str) -> bool:
    return os.path.exists(local_path(poses_path(bag_id, chunk_id)))


def _move(
    T: np.ndarray, xyz: tuple[float, float, float], heading: float
) -> tuple[float, float, float, float]:
    x, y, z = T[:3, :3] @ np.asarray(xyz, dtype=np.float64) + T[:3, 3]
    fx, fy, _ = T[:3, :3] @ np.array([math.cos(heading), math.sin(heading), 0.0])
    return float(x), float(y), float(z), math.atan2(fy, fx)


def convert_store(
    store: dict, change: FrameChange, new_bag_id: str
) -> tuple[dict, list[Redraw]]:
    """A copy of an annotator store in the new frame. Rejected boxes move too;
    only the boxes an export takes are listed for redrawing."""
    out = copy.deepcopy(store)
    out["bag_id"] = new_bag_id
    chunk_id = store["chunk_id"]
    t_of = {sid: f["t_ns"] for sid, f in store["frames"].items()}
    reviewed: dict[str, list[int]] = {}
    for sid, boxes in store["boxes"].items():
        for oid, b in boxes.items():
            if b["status"] in (label_store.ACCEPTED, label_store.EDITED):
                reviewed.setdefault(oid, []).append(t_of[sid])

    redraw: list[Redraw] = []
    for sid, boxes in out["boxes"].items():
        t = t_of[sid]
        T = change.at(t) if boxes else np.eye(4)
        for oid, b in boxes.items():
            b["x"], b["y"], b["z"], b["yaw"] = _move(
                T, (b["x"], b["y"], b["z"]), b["yaw"]
            )
            if b["status"] not in label_store.EXPORTED:
                continue
            step, reason = change.step_at(t), AT_STEP
            if step is None and b["status"] == label_store.INTERP:
                times = reviewed.get(oid, [])
                before = max((r for r in times if r < t), default=t)
                after = min((r for r in times if r > t), default=t)
                step, reason = change.step_between(before, after), INTERPOLATED
            if step is None:
                continue
            b["unsure"] = True
            b["note"] = f"{b['note']} [{_NOTE}]".strip()
            redraw.append(
                Redraw(
                    label_export.SOURCE,
                    f"{chunk_id}-{oid}",
                    t,
                    reason,
                    step.translation_m,
                )
            )
    label_store.validate(out)
    return out, redraw


def convert_gt_boxes(
    boxes: list[gt_boxes.GtBox], change: FrameChange, redraw: list[Redraw]
) -> tuple[list[gt_boxes.GtBox], list[Redraw]]:
    """The boxes in the new frame, unsure where redraw (the stores' findings)
    names them or their instant is at a step."""
    known = {(r.source, r.instance_id, r.timestamp_ns) for r in redraw}
    out, found = [], []
    for b in boxes:
        x, y, z, heading = _move(
            change.at(b.timestamp_ns), (b.cx, b.cy, b.cz), b.heading
        )
        moved = replace(b, cx=x, cy=y, cz=z, heading=heading)
        key = (b.source, b.instance_id, b.timestamp_ns)
        step = change.step_at(b.timestamp_ns)
        if key in known or step is not None:
            moved = replace(moved, unsure=None if b.ignore_region else True)
            if key not in known:
                found.append(Redraw(*key, AT_STEP, step.translation_m))
        out.append(moved)
    return out, found


def report_path(bag_id: str) -> str:
    return os.path.join(local_path(labelling_dir(bag_id)), "converted_labels.json")


def convert_bag(
    old_bag_id: str, new_bag_id: str, store_files: Optional[list[str]] = None
) -> dict:
    """Write old_bag_id's labels into new_bag_id's artifacts, converted.

    store_files: annotator stores to convert in place of the ones under
    old_bag_id (the team's are backed up outside the artifact tree). Reads
    old_bag_id, never writes it, and raises rather than replace a label file
    new_bag_id already has. Returns the report it writes to report_path().
    """
    if old_bag_id == new_bag_id:
        raise LabelFrameError(
            "converting a bag's labels onto itself would overwrite them; ingest "
            "the bag into a new --bag-id"
        )
    paths = store_files or label_store.all_store_paths(old_bag_id)
    stores = [label_store.load(p) for p in paths]
    has_gt = gt_boxes.exists(old_bag_id)
    if not stores and not has_gt:
        raise LabelFrameError(f"bag {old_bag_id} has no labels to convert")
    for s in stores:
        if s["bag_id"] != old_bag_id:
            raise LabelFrameError(
                f"a label store is of bag {s['bag_id']}, not {old_bag_id}"
            )
    targets = [label_store.store_path(new_bag_id, s["chunk_id"]) for s in stores]
    if gt_boxes.exists(new_bag_id) or any(os.path.exists(p) for p in targets):
        raise LabelFrameError(
            f"bag {new_bag_id} already has labels; converting never replaces them"
        )

    change = FrameChange.load(old_bag_id, new_bag_id)
    converted, redraw = [], []
    for s in stores:
        out, found = convert_store(s, change, new_bag_id)
        converted.append(out)
        redraw += found
    n_gt = 0
    if has_gt:
        old_boxes, instants = gt_boxes.read_all(old_bag_id)
        boxes, found = convert_gt_boxes(old_boxes, change, redraw)
        redraw += found
        n_gt = len(boxes)
    # Everything converted: only now write.
    for path, s in zip(targets, converted):
        label_store.save(path, s)
    if has_gt:
        gt_boxes.write(new_bag_id, boxes, instants)

    redraw.sort(key=lambda r: (r.timestamp_ns, r.source, r.instance_id))
    report = dict(
        old_bag_id=old_bag_id,
        new_bag_id=new_bag_id,
        stores=len(converted),
        gt_boxes=n_gt,
        steps=[asdict(s) for s in change.steps],
        redraw_by_reason=dict(Counter(r.reason for r in redraw)),
        redraw=[asdict(r) for r in redraw],
    )
    os.makedirs(os.path.dirname(report_path(new_bag_id)), exist_ok=True)
    with open(report_path(new_bag_id), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
