"""The annotator's label stores → the bag's gt_boxes (source "annotator").

Every chunk's store is exported together. A frame marked done is a labelled
instant (gt_boxes' gt_instants), with or without boxes; its accepted, edited
and interpolated boxes become ground truth, its rejected boxes don't. An
object is one instance across its chunk ("<chunk_id>-<obj_id>"); its motion
state is the hand-set override, else wato_common.eval.motion's verdict on
its exported boxes. Rows other sources wrote stay as they are.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from wato_common.artifacts import gt_boxes
from wato_common.artifacts.gt_boxes import GtBox, GtInstant
from wato_common.eval.motion import motion_state

from wato_ingest.annotate import store as label_store
from wato_ingest.annotate.classes import BY_NAME, IGNORE_REGION

SOURCE = "annotator"


@dataclass
class ChunkExport:
    chunk_id: str
    boxes: list[GtBox] = field(default_factory=list)
    instants: list[GtInstant] = field(default_factory=list)
    not_done_boxes: int = 0  # reviewed boxes in frames not marked done


def export_store(store: dict) -> ChunkExport:
    chunk_id = store["chunk_id"]
    out = ChunkExport(chunk_id)
    done = {sid: f for sid, f in store["frames"].items() if f["done"]}
    rows: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for sid, boxes in store["boxes"].items():
        for oid, b in boxes.items():
            if b["status"] not in label_store.EXPORTED:
                continue
            if sid not in done:
                out.not_done_boxes += 1
                continue
            rows[oid].append((done[sid]["t_ns"], b))
    out.instants = [
        GtInstant(SOURCE, f["t_ns"])
        for f in sorted(done.values(), key=lambda f: f["t_ns"])
    ]
    for oid, obs in sorted(rows.items(), key=lambda kv: int(kv[0])):
        obj = store["objects"][oid]
        label = BY_NAME[obj["cls_name"]]
        region = label.name == IGNORE_REGION
        if region:
            state = None
        elif obj["motion_override"] is not None:
            state = obj["motion_override"]
        else:
            state = motion_state(
                np.array([t for t, _ in obs], dtype=np.int64),
                np.array([[b["x"], b["y"]] for _, b in obs]),
            )
        l, w, h = obj["size"]  # noqa: E741 — box length
        for t, b in sorted(obs, key=lambda o: o[0]):
            out.boxes.append(
                GtBox(
                    source=SOURCE,
                    timestamp_ns=t,
                    instance_id=f"{chunk_id}-{oid}",
                    cx=b["x"],
                    cy=b["y"],
                    cz=b["z"],
                    w=w,
                    l=l,
                    h=h,
                    heading=math.remainder(b["yaw"], 2.0 * math.pi),
                    cls=None if region else label.cls,
                    source_class=label.name,
                    motion_state=state,
                    visibility=None if region else b["visibility"],
                    ignore_region=region,
                    unsure=False if region else b["unsure"],
                )
            )
    return out


def export_bag(bag_id: str) -> dict:
    """Write every chunk store's labels into the bag's gt_boxes, replacing
    the annotator's earlier export and keeping other sources' rows. Returns
    a summary for the person exporting."""
    paths = label_store.all_store_paths(bag_id)
    chunks = [export_store(label_store.load(p)) for p in paths]
    boxes = [b for c in chunks for b in c.boxes]
    instants = [i for c in chunks for i in c.instants]
    dup = [t for t, n in Counter(i.timestamp_ns for i in instants).items() if n > 1]
    if dup:
        raise label_store.StoreError(
            f"instants labelled in two chunks: {sorted(dup)[:5]} (each instant "
            "belongs to the chunk that owns it)"
        )
    kept_boxes: list[GtBox] = []
    kept_instants: list[GtInstant] = []
    if gt_boxes.exists(bag_id):
        old_boxes, old_instants = gt_boxes.read_all(bag_id)
        kept_boxes = [b for b in old_boxes if b.source != SOURCE]
        kept_instants = [i for i in old_instants if i.source != SOURCE]
    gt_boxes.write(bag_id, kept_boxes + boxes, kept_instants + instants)
    by_class = Counter(
        (b.source_class, b.motion_state)
        for b in {b.instance_id: b for b in boxes}.values()
    )
    return dict(
        bag_id=bag_id,
        chunks=[c.chunk_id for c in chunks],
        instants=len(instants),
        boxes=len(boxes),
        objects=len({b.instance_id for b in boxes}),
        unsure=sum(bool(b.unsure) for b in boxes),
        regions=len({b.instance_id for b in boxes if b.ignore_region}),
        not_done_boxes=sum(c.not_done_boxes for c in chunks),
        other_sources_kept=len(kept_boxes),
        objects_by_class={
            f"{k[0]} {k[1] or ''}".strip(): n
            for k, n in sorted(by_class.items(), key=lambda kv: str(kv[0]))
        },
    )
