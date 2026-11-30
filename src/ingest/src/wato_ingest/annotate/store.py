"""The annotator's label store: one JSON file per (bag, chunk).

  <bag>/labelling/annotator/<chunk_id>/labels.json
  <bag>/labelling/annotator/<chunk_id>/backups/labels-<time>.json
  <bag>/labelling/annotator/<chunk_id>/edits.jsonl   every applied change:
                                                    {rev, t_ns, user, change}

Positions are in the world frame (the frame gt_boxes uses); the server sends
the browser positions relative to the chunk's origin and adds it back to
every patch. Layout (keys are strings: JSON has no integer keys):

  format, version, bag_id, chunk_id, canonical_lidar, created_ns
  drafts        where the drafts came from (None: started blank)
  next_obj_id   the next object id to hand out (the server hands them out
                in blocks, reserve_ids, so browsers never pick the same one)
  rev           the number of changes applied (apply_patch, set_owner)
  frames        {sweep_id: {t_ns, owned, done}} for every frame of the chunk,
                keyed on its reference sweep; only owned frames are labelled
                (each instant is labelled in the chunk that owns it,
                wato_common.chunk_spans)
  objects       {obj_id: {cls_name, size: [l, w, h], motion_override,
                origin, front_unverified, owner}}; one size per object for
                its whole life, as nuScenes labels; owner the email of the
                person who labels it (None: unclaimed)
  boxes         {sweep_id: {obj_id: {x, y, z, yaw, status, visibility,
                unsure, note, by}}}; the box centre, yaw the heading of its
                front (+x) in the world frame; by who last changed it
  dismissed     {sweep_id: [suggestion ids]} possible misses ruled out

A box's status says how a person reviewed it: draft (the pipeline's,
unreviewed), accepted (the pipeline's, confirmed as is), edited (placed or
corrected by hand), interp (interpolated between two reviewed boxes),
rejected (a false detection, kept so it is not offered again). Export takes
accepted, edited and interp boxes from frames marked done; a done frame may
hold no draft.

Several people label one chunk by owning its objects. Every change names
its Actor. An annotator changes only objects that are theirs or unclaimed
(changing an unclaimed one claims it), never a box in a done frame, and
never a frame's done flag. Reviewers and admins change anything and claim
nothing by changing it; only an admin gives an object to someone else
(set_owner). A done frame locks its boxes, not its objects' size and class.
Without a login (the local annotator) the one user is LOCAL, an admin.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from wato_common.artifact_store import labelling_dir, local_path

from wato_ingest.annotate.classes import BY_NAME, from_pipeline

FORMAT = "wato_annotator_labels"
VERSION = 2  # 1: no owner / by / rev, read as unclaimed (load)

DRAFT = "draft"
ACCEPTED = "accepted"
EDITED = "edited"
INTERP = "interp"
REJECTED = "rejected"
STATUSES = (DRAFT, ACCEPTED, EDITED, INTERP, REJECTED)
EXPORTED = (ACCEPTED, EDITED, INTERP)
MOTION_OVERRIDES = ("parked", "moving")
VISIBILITIES = (1, 2, 3, 4)

# What the browser sends; the server adds who (a box's by, an object's owner).
_BOX_FIELDS = {"x", "y", "z", "yaw", "status", "visibility", "unsure", "note"}
_OBJ_FIELDS = {"cls_name", "size", "motion_override", "origin", "front_unverified"}
_BOX_KEYS = _BOX_FIELDS | {"by"}
_OBJ_KEYS = _OBJ_FIELDS | {"owner"}
_PATCH_KEYS = {"objects", "boxes", "frames", "dismissed"}
_MAX_NOTE = 2000
_KEEP_BACKUPS = 30

ANNOTATOR = "annotator"
REVIEWER = "reviewer"
ADMIN = "admin"
ROLES = (ANNOTATOR, REVIEWER, ADMIN)


@dataclass(frozen=True)
class Actor:
    """Who makes a change: a login's email and its role."""

    email: str
    role: str

    @property
    def privileged(self) -> bool:
        """Reviewers and admins change any object and mark frames done."""
        return self.role in (REVIEWER, ADMIN)


LOCAL = Actor("local", ADMIN)


class StoreError(ValueError):
    """A label store or a patch to it that breaks the layout above."""


class OwnershipError(StoreError):
    """A change the actor may not make: someone else's object, a box in a
    done frame, a frame's done flag (annotators)."""


def annotator_dir(bag_id: str) -> str:
    return os.path.join(local_path(labelling_dir(bag_id)), "annotator")


def store_path(bag_id: str, chunk_id: str) -> str:
    return os.path.join(annotator_dir(bag_id), chunk_id, "labels.json")


def edits_path(bag_id: str, chunk_id: str) -> str:
    return os.path.join(annotator_dir(bag_id), chunk_id, "edits.jsonl")


def all_store_paths(bag_id: str) -> list[str]:
    return sorted(glob.glob(os.path.join(annotator_dir(bag_id), "*", "labels.json")))


# --------------------------------------------------------------------------- #
# Creating, loading, saving.
# --------------------------------------------------------------------------- #


def new_store(
    bag_id: str,
    chunk_id: str,
    canonical_lidar: Optional[str],
    frames: list[tuple[int, int, bool]],
    drafts: Optional[list] = None,
    drafts_meta: Optional[dict] = None,
) -> dict:
    """A store for the chunk's frames ((sweep_id, t_ns, owned), time order),
    with the refined_labels rows in drafts (RefinedBox) as draft boxes in the
    owned frames, one object per track."""
    store: dict[str, Any] = dict(
        format=FORMAT,
        version=VERSION,
        bag_id=bag_id,
        chunk_id=chunk_id,
        canonical_lidar=canonical_lidar,
        created_ns=time.time_ns(),
        drafts=drafts_meta,
        next_obj_id=1,
        rev=0,
        frames={
            str(sid): dict(t_ns=int(t), owned=bool(owned), done=False)
            for sid, t, owned in frames
        },
        objects={},
        boxes={},
        dismissed={},
    )
    owned = {str(sid) for sid, _, o in frames if o}
    obj_of: dict[str, str] = {}
    for r in sorted(drafts or [], key=lambda r: (r.reference_timestamp_ns, r.track_id)):
        sid = str(r.sweep_id)
        if r.chunk_id != chunk_id or not r.owned or sid not in owned:
            continue
        oid = obj_of.get(r.track_id)
        if oid is None:
            oid = str(store["next_obj_id"])
            store["next_obj_id"] += 1
            obj_of[r.track_id] = oid
            store["objects"][oid] = dict(
                cls_name=from_pipeline(r.cls),
                size=[float(r.l), float(r.w), float(r.h)],
                motion_override=None,
                origin=f"draft:{r.track_id}",
                front_unverified=not r.heading_directed,
                owner=None,
            )
        store["boxes"].setdefault(sid, {})[oid] = dict(
            x=float(r.cx),
            y=float(r.cy),
            z=float(r.cz),
            yaw=float(r.heading),
            status=DRAFT,
            visibility=None,
            unsure=False,
            note="",
            by=None,
        )
    validate(store)
    return store


def load(path: str) -> dict:
    """Read a store; a v1 store comes back as v2 with every object unclaimed
    (saved as v2 on its first save)."""
    with open(path, encoding="utf-8") as fh:
        store = json.load(fh)
    if store.get("format") != FORMAT or store.get("version") not in (1, VERSION):
        raise StoreError(
            f"{path}: not a {FORMAT} v1 / v{VERSION} store "
            f"({store.get('format')!r} v{store.get('version')!r})"
        )
    if store["version"] == 1:
        store["version"] = VERSION
        store["rev"] = 0
        for o in store["objects"].values():
            o["owner"] = None
        for boxes in store["boxes"].values():
            for b in boxes.values():
                b["by"] = None
    validate(store)
    return store


def save(path: str, store: dict) -> None:
    """Write atomically: a crash mid-write leaves the previous file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(store, fh, separators=(",", ":"))
    os.replace(tmp, path)


def backup(path: str) -> Optional[str]:
    """Copy the store to backups/, keeping the newest _KEEP_BACKUPS."""
    if not os.path.exists(path):
        return None
    d = os.path.join(os.path.dirname(path), "backups")
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, time.strftime("labels-%Y%m%d-%H%M%S.json"))
    shutil.copyfile(path, dst)
    for old in sorted(glob.glob(os.path.join(d, "labels-*.json")))[:-_KEEP_BACKUPS]:
        os.remove(old)
    return dst


# --------------------------------------------------------------------------- #
# Validation.
# --------------------------------------------------------------------------- #


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _who(v: Any) -> bool:
    return v is None or (isinstance(v, str) and 0 < len(v) <= 320)


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_object(oid: str, o: Any) -> None:
    if not isinstance(o, dict) or set(o) != _OBJ_KEYS:
        raise StoreError(f"object {oid}: keys must be {sorted(_OBJ_KEYS)}")
    if o["cls_name"] not in BY_NAME:
        raise StoreError(f"object {oid}: unknown class {o['cls_name']!r}")
    size = o["size"]
    if not (
        isinstance(size, list)
        and len(size) == 3
        and all(_finite(v) and v > 0 for v in size)
    ):
        raise StoreError(f"object {oid}: size must be three positive numbers")
    if o["motion_override"] not in (None,) + MOTION_OVERRIDES:
        raise StoreError(f"object {oid}: motion_override {o['motion_override']!r}")
    if not isinstance(o["origin"], str) or not isinstance(o["front_unverified"], bool):
        raise StoreError(f"object {oid}: origin / front_unverified")
    if not _who(o["owner"]):
        raise StoreError(f"object {oid}: owner must be an email or null")


def _check_box(sid: str, oid: str, b: Any) -> None:
    where = f"box {oid} in frame {sid}"
    if not isinstance(b, dict) or set(b) != _BOX_KEYS:
        raise StoreError(f"{where}: keys must be {sorted(_BOX_KEYS)}")
    if not all(_finite(b[k]) for k in ("x", "y", "z", "yaw")):
        raise StoreError(f"{where}: x, y, z, yaw must be finite numbers")
    if b["status"] not in STATUSES:
        raise StoreError(f"{where}: status {b['status']!r} not in {STATUSES}")
    if b["visibility"] not in (None,) + VISIBILITIES:
        raise StoreError(f"{where}: visibility {b['visibility']!r}")
    if not isinstance(b["unsure"], bool):
        raise StoreError(f"{where}: unsure must be true or false")
    if not isinstance(b["note"], str) or len(b["note"]) > _MAX_NOTE:
        raise StoreError(f"{where}: note must be text under {_MAX_NOTE} characters")
    if not _who(b["by"]):
        raise StoreError(f"{where}: by must be an email or null")


def _check_frame(store: dict, sid: str) -> None:
    f = store["frames"][sid]
    if f["done"]:
        if not f["owned"]:
            raise StoreError(f"frame {sid} is owned by a neighbouring chunk")
        drafts = [
            oid
            for oid, b in store["boxes"].get(sid, {}).items()
            if b["status"] == DRAFT
        ]
        if drafts:
            raise StoreError(f"frame {sid} is done but has drafts {drafts}")


def validate(store: dict) -> None:
    for oid, o in store["objects"].items():
        _check_object(oid, o)
    for sid, boxes in store["boxes"].items():
        if sid not in store["frames"]:
            raise StoreError(f"boxes in unknown frame {sid}")
        for oid, b in boxes.items():
            if oid not in store["objects"]:
                raise StoreError(f"box in frame {sid} of unknown object {oid}")
            _check_box(sid, oid, b)
    for sid in store["frames"]:
        _check_frame(store, sid)
    for sid in store["dismissed"]:
        if sid not in store["frames"]:
            raise StoreError(f"dismissed suggestions in unknown frame {sid}")
    ids = [int(k) for k in store["objects"]]
    if ids and store["next_obj_id"] <= max(ids):
        raise StoreError("next_obj_id is not above every object id")
    if not _int(store["rev"]) or store["rev"] < 0:
        raise StoreError("rev must be a count of changes")


# --------------------------------------------------------------------------- #
# Changes: patches from the browser, claims, ids.
# --------------------------------------------------------------------------- #


class _Undo:
    """Puts that apply_patch / set_owner roll back when a check fails."""

    def __init__(self) -> None:
        self.steps: list[Callable[[], None]] = []

    def put(self, container: dict, key: str, value: Any) -> None:
        had, old = key in container, container.get(key)

        def restore() -> None:
            if had:
                container[key] = old
            else:
                container.pop(key, None)

        self.steps.append(restore)
        if value is None:
            container.pop(key, None)
        else:
            container[key] = value

    def rollback(self) -> None:
        for restore in reversed(self.steps):
            restore()


def _fields(what: str, v: Any, fields: set[str], keys: set[str]) -> dict:
    """The browser's copy of a box / object, without what the server sets
    (it may send back what it was given)."""
    if not isinstance(v, dict) or not fields <= set(v) <= keys:
        raise StoreError(f"{what}: keys must be {sorted(fields)}")
    return {k: v[k] for k in fields}


def _change(
    store: dict,
    objects: Iterable[str] = (),
    boxes: Iterable[tuple[str, str]] = (),
    frames: Iterable[str] = (),
    dismissed: Iterable[str] = (),
) -> dict:
    """What a change left in the store at the keys it touched (None: gone),
    for the edit log and the other browsers."""
    out: dict[str, Any] = dict(rev=store["rev"], objects={}, boxes={}, frames={})
    for oid in objects:
        out["objects"][oid] = store["objects"].get(oid)
    for sid, oid in boxes:
        out["boxes"].setdefault(sid, {})[oid] = store["boxes"].get(sid, {}).get(oid)
    for sid in frames:
        out["frames"][sid] = dict(done=store["frames"][sid]["done"])
    out["dismissed"] = {sid: list(store["dismissed"].get(sid, [])) for sid in dismissed}
    return out


def apply_patch(
    store: dict,
    patch: dict,
    origin: tuple[float, float, float],
    actor: Actor = LOCAL,
) -> dict:
    """Apply the browser's patch (positions relative to origin) in place, as
    actor; returns the change (_change).

    patch: {objects: {id: obj | null}, boxes: {sid: {id: box | null}},
    frames: {sid: {done}}, dismissed: {sid: {add: [ids], remove: [ids]}}}.
    A new object's id must be one reserve_ids handed out. All of it or none:
    StoreError (OwnershipError where the actor may not) leaves the store as
    it was.
    """
    undo = _Undo()
    put = undo.put
    try:
        unknown = set(patch) - _PATCH_KEYS
        if unknown:
            raise StoreError(f"unknown patch keys {sorted(unknown)}")
        owner_before = {oid: o["owner"] for oid, o in store["objects"].items()}
        claims: set[str] = set()

        def may_change(oid: str) -> None:
            if actor.privileged or oid not in owner_before:
                return
            owner = owner_before[oid]
            if owner is None:
                claims.add(oid)
            elif owner != actor.email:
                raise OwnershipError(
                    f"#{oid} is {owner}'s: they can release it, or an admin "
                    "can give it to you"
                )

        touched_frames: set[str] = set()
        objects: set[str] = set()
        boxes: set[tuple[str, str]] = set()
        deleted: set[str] = set()
        for oid, o in (patch.get("objects") or {}).items():
            may_change(oid)
            objects.add(oid)
            if o is None:
                deleted.add(oid)
                put(store["objects"], oid, None)
                continue
            if oid in owner_before:
                owner = owner_before[oid]
            elif not oid.isdigit() or int(oid) >= store["next_obj_id"]:
                raise StoreError(f"object {oid}: not an id the server handed out")
            else:
                owner = actor.email
            obj = dict(_fields(f"object {oid}", o, _OBJ_FIELDS, _OBJ_KEYS), owner=owner)
            _check_object(oid, obj)
            put(store["objects"], oid, obj)
        for sid, frame_boxes in (patch.get("boxes") or {}).items():
            if sid not in store["frames"]:
                raise StoreError(f"unknown frame {sid}")
            if frame_boxes and store["frames"][sid]["done"] and not actor.privileged:
                raise OwnershipError(
                    f"frame {sid} is done (reviewed): a reviewer has to reopen "
                    "it before its boxes change"
                )
            touched_frames.add(sid)
            if sid not in store["boxes"]:
                put(store["boxes"], sid, {})
            frame = store["boxes"][sid]
            for oid, b in frame_boxes.items():
                may_change(oid)
                boxes.add((sid, oid))
                if b is None:
                    put(frame, oid, None)
                    continue
                what = f"box {oid} in frame {sid}"
                b = dict(_fields(what, b, _BOX_FIELDS, _BOX_KEYS), by=actor.email)
                _check_box(sid, oid, b)
                if oid not in store["objects"]:
                    raise StoreError(f"box in frame {sid} of unknown object {oid}")
                b.update(
                    x=b["x"] + origin[0], y=b["y"] + origin[1], z=b["z"] + origin[2]
                )
                put(frame, oid, b)
            if not frame:
                put(store["boxes"], sid, None)
        frames_patch = patch.get("frames") or {}
        if frames_patch and not actor.privileged:
            raise OwnershipError("only reviewers mark frames done or reopen them")
        for sid, f in frames_patch.items():
            if sid not in store["frames"]:
                raise StoreError(f"unknown frame {sid}")
            if set(f) != {"done"} or not isinstance(f["done"], bool):
                raise StoreError(f"frame {sid}: only done (true / false) can change")
            touched_frames.add(sid)
            put(store["frames"], sid, dict(store["frames"][sid], done=f["done"]))
        dismissed = set()
        for sid, d in (patch.get("dismissed") or {}).items():
            if sid not in store["frames"]:
                raise StoreError(f"unknown frame {sid}")
            if not isinstance(d, dict) or not set(d) <= {"add", "remove"}:
                raise StoreError(
                    f"dismissed in frame {sid}: {{add: [ids], remove: [ids]}}"
                )
            add, remove = d.get("add") or [], d.get("remove") or []
            if not all(
                isinstance(ids, list) and all(isinstance(i, str) for i in ids)
                for ids in (add, remove)
            ):
                raise StoreError(f"dismissed in frame {sid}: lists of ids")
            ids = (set(store["dismissed"].get(sid, [])) | set(add)) - set(remove)
            put(store["dismissed"], sid, sorted(ids) or None)
            dismissed.add(sid)
        for oid in claims - deleted:
            if oid in store["objects"]:
                put(
                    store["objects"],
                    oid,
                    dict(store["objects"][oid], owner=actor.email),
                )
                objects.add(oid)
        if deleted:
            for sid, frame_boxes in store["boxes"].items():
                if deleted & set(frame_boxes):
                    raise StoreError(
                        f"object(s) {sorted(deleted & set(frame_boxes))} deleted "
                        f"but still boxed in frame {sid}"
                    )
        ids = [int(k) for k in store["objects"]]
        if ids and store["next_obj_id"] <= max(ids):
            raise StoreError("an object id is not below next_obj_id")
        for sid in touched_frames:
            _check_frame(store, sid)
        put(store, "rev", store["rev"] + 1)
    except (StoreError, KeyError, TypeError, ValueError, AttributeError) as exc:
        undo.rollback()
        if isinstance(exc, StoreError):
            raise
        raise StoreError(f"malformed patch: {exc!r}") from None
    return _change(store, objects, boxes, frames_patch, dismissed)


def set_owner(store: dict, oids: list, owner: Optional[str], actor: Actor) -> dict:
    """Give the objects to owner (None: unclaimed), as actor; returns the
    change. Anyone claims unclaimed objects (owner = themselves) and
    releases their own; an admin gives any object to anyone. All or none."""
    if not isinstance(oids, list) or not all(isinstance(o, str) for o in oids):
        raise StoreError("oids must be a list of object ids")
    if not _who(owner):
        raise StoreError("owner must be an email or null")
    for oid in oids:
        o = store["objects"].get(oid)
        if o is None:
            raise StoreError(f"no object {oid}")
        if actor.role == ADMIN:
            continue
        cur = o["owner"]
        if owner == actor.email and cur not in (None, actor.email):
            raise OwnershipError(f"#{oid} is {cur}'s: they can release it")
        if owner is None and cur not in (None, actor.email):
            raise OwnershipError(f"#{oid} is {cur}'s, not yours to release")
        if owner not in (None, actor.email):
            raise OwnershipError("only an admin gives objects to someone else")
    for oid in oids:
        store["objects"][oid] = dict(store["objects"][oid], owner=owner)
    store["rev"] += 1
    return _change(store, objects=oids)


def reserve_ids(store: dict, n: int) -> tuple[int, int]:
    """Hand out object ids [first, end) for one browser to create objects
    with; nobody else gets them (next_obj_id moves past them)."""
    first = store["next_obj_id"]
    store["next_obj_id"] = first + n
    return first, first + n


def append_edit(path: str, actor: Actor, change: dict) -> None:
    """One line of the chunk's edit log: who changed what (world frame)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = dict(rev=change["rev"], t_ns=time.time_ns(), user=actor.email, change=change)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, separators=(",", ":")) + "\n")


def _box_to_local(
    b: Optional[dict], origin: tuple[float, float, float]
) -> Optional[dict]:
    if b is None:
        return None
    return dict(b, x=b["x"] - origin[0], y=b["y"] - origin[1], z=b["z"] - origin[2])


def to_local(store: dict, origin: tuple[float, float, float]) -> dict:
    """The store with box positions relative to origin (for the browser)."""
    out = dict(store)
    out["boxes"] = {
        sid: {oid: _box_to_local(b, origin) for oid, b in boxes.items()}
        for sid, boxes in store["boxes"].items()
    }
    return out


def change_to_local(change: dict, origin: tuple[float, float, float]) -> dict:
    """A change (_change) with box positions relative to origin."""
    out = dict(change)
    out["boxes"] = {
        sid: {oid: _box_to_local(b, origin) for oid, b in boxes.items()}
        for sid, boxes in change["boxes"].items()
    }
    return out
