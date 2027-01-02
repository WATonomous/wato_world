"""A person riding a two-wheeler and the two-wheeler are one object.

The camera model sees two things, a person and a bicycle or motorcycle, and
every stage before this one keeps them apart: in one image nothing tells a
rider from someone standing beside a bicycle. Over a whole track it shows. A
label is one box around both, of the two-wheeler's class, as nuScenes labels
them.

`find`: a kept person track and a kept two-wheeler track are a rider when

- they are at one place (the tracker's own rule, places.same_thing: within half
  a thing) at most of the instants they share, and
- over those instants each moved further than its own largest side (Chen's test,
  the one a track's motion state is judged by).

Passing each other is not enough: two things are no longer within half a thing
before either has moved its own size. Neither is standing beside a bicycle:
nothing moves. Nor is the detector's word alone: without a two-wheeler track
there is no pair. Someone who pushes a bicycle closely passes too.

The verdict is the whole track's. A rider who waits stays one, and another
two-wheeler track at the rider's place at most of the instants they share (the
waiting bicycle, under its own id) is the same two-wheeler.

`join`: the object's observations, from every row of its tracks.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping, Optional

import numpy as np

from wato_common.geometry.objects import CLASS_GROUP
from wato_common.tracking import is_moving, track_motion
from wato_tracking import places
from wato_tracking.detections import Detection
from wato_tracking.summary import max_side
from wato_tracking.tracker import Observation

PERSON = "pedestrian"
TWO_WHEELER = "two_wheeler"

Key = tuple[str, int]  # chunk, sweep


def _kind(cls: Optional[str]) -> Optional[str]:
    return CLASS_GROUP.get(cls or "")


def _one_place(a: Detection, b: Detection) -> bool:
    return places.same_thing(
        replace(places.place(a), cls=None), replace(places.place(b), cls=None)
    )


def _together(
    a: list[Observation], b: list[Observation]
) -> list[tuple[Observation, Observation]]:
    """Both tracks' observations at the instants they are at one place; none
    unless that is most of the instants they share."""
    at = {o.frame.t_ns: o for o in b}
    shared = [(o, at[o.frame.t_ns]) for o in a if o.frame.t_ns in at]
    same = [(x, y) for x, y in shared if _one_place(x.det, y.det)]
    return same if 2 * len(same) > len(shared) else []


def _moved(part: Iterable[Observation], whole: list[Observation], ends: int) -> bool:
    xy = np.array([[o.filtered.cx, o.filtered.cy] for o in part])
    return is_moving(track_motion(xy, max_side(whole), ends)[1])


def find(
    lines: Mapping[str, list[Observation]],
    classes: Mapping[str, Optional[str]],
    endpoint_frames: int,
) -> list[list[str]]:
    """The riders, each the ids of its tracks. lines: every kept track's
    observations, one per instant in time order."""
    people = [t for t in lines if _kind(classes[t]) == PERSON]
    wheels = [t for t in lines if _kind(classes[t]) == TWO_WHEELER]
    beside = {
        (p, w): both
        for p in people
        for w in wheels
        if (both := _together(lines[p], lines[w]))
    }
    ridden = [
        (p, w)
        for (p, w), both in beside.items()
        if _moved((x for x, _ in both), lines[p], endpoint_frames)
        and _moved((y for _, y in both), lines[w], endpoint_frames)
    ]
    riders = {p for p, _ in ridden}
    groups: list[set[str]] = []
    for p, w in beside:
        if p not in riders:
            continue
        mine = {p, w}
        for g in [g for g in groups if g & mine]:
            groups.remove(g)
            mine |= g
        groups.append(mine)
    return [[t for t in lines if t in g] for g in groups]


def join(
    tracks: list[tuple[Optional[str], Mapping[Key, Observation]]],
) -> dict[Key, Observation]:
    """One rider's observations from its tracks' (class, observations)."""
    wheels = [obs for cls, obs in tracks if _kind(cls) == TWO_WHEELER]
    people = [obs for cls, obs in tracks if _kind(cls) == PERSON]
    ridden = [o for obs in wheels for o in obs.values()]
    size = tuple(np.median([(o.det.box.l, o.det.box.w) for o in ridden], axis=0))
    keys = {k for _, obs in tracks for k in obs}
    return {
        k: _both(
            [obs[k] for obs in wheels if k in obs],
            [obs[k] for obs in people if k in obs],
            size,
        )
        for k in sorted(keys)
    }


def _both(
    wheels: list[Observation], people: list[Observation], size: tuple[float, float]
) -> Observation:
    """One row around the two-wheeler and its rider: as long, as wide and
    pointing as the two-wheeler, from the lower bottom to the higher top. A row
    that saw only the person has the `size` (length, width) the two-wheeler had
    in its other rows: what was measured on the object goes before a class's
    mean."""
    seen = wheels + people
    base = max(wheels or people, key=lambda o: (o.det.confident, o.det.proposal.score))
    p, d = base.det.proposal, base.det
    length, width = (p.l, p.w) if wheels else size
    boxes = [o.det.box for o in seen]
    bottom = min(b.cz - b.h / 2 for b in boxes)
    top = max(b.cz + b.h / 2 for b in boxes)
    # The detector's box of a two-wheeler is of both; its box of a person isn't.
    detector = next(
        (
            b
            for o in seen
            if (b := o.det.proposal.detector) is not None
            and _kind(b.cls) == TWO_WHEELER
        ),
        None,
    )
    verdicts = [o.det.lift_verified for o in seen]
    agrees = [o.det.mask_agrees for o in seen]
    det = replace(
        d,
        proposal=replace(
            p,
            cz=(bottom + top) / 2,
            l=length,
            w=width,
            h=top - bottom,
            heading=p.heading if wheels else _heading(base),
            # Only the two-wheeler's rows say which it is.
            cls=p.cls if wheels else None,
            score=max(o.det.proposal.score for o in seen),
            lidar_point_count=max(o.det.proposal.lidar_point_count or 0 for o in seen),
            supporting_cam_ids=_union(o.det.proposal.supporting_cam_ids for o in seen),
            supporting_masklet_ids=_union(
                o.det.proposal.supporting_masklet_ids for o in seen
            ),
            detector=detector,
        ),
        strong=any(o.det.strong for o in seen),
        two_source=any(o.det.two_source for o in seen),
        has_lidar_mos=any(o.det.has_lidar_mos for o in seen),
        lift_verified=True if True in verdicts else d.lift_verified,
        mask_agrees=True if True in agrees else d.mask_agrees,
    )
    return replace(base, det=det, place=places.place(det))


def _heading(person: Observation) -> float:
    """Where a row without the two-wheeler points: as the detector's box of it,
    or the way it drives, else as the person's box."""
    b = person.det.proposal.detector
    if b is not None and _kind(b.cls) == TWO_WHEELER:
        return b.heading
    vx, vy = person.velocity[:2]
    if np.hypot(vx, vy) > places.HAS_DIRECTION_MPS:
        return float(np.arctan2(vy, vx))
    return person.det.proposal.heading


def _union(ids: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(i for some in ids for i in some))
