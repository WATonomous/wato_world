"""Low-scored detector boxes, let in where a track is missing one.

proposal_generation fuses a detector box no other source matched only when it
scores high enough to be an object by itself. The rest are not junk: most of
them are a real car's, in a frame where nothing else saw it. Whose they are is
a question about a track, so it is answered here, after the tracks exist
(ByteTrack's second association, over the whole chunk): a box fills a frame its
track missed, and never starts a track, moves one or takes another's frame.

The tracker has had every box from association.min_left_over_score up. What is
offered here is the rest, with enough returns in them. A box beside an object
already labelled in its frame is that object seen twice (config `duplicates`,
places.same_thing). The others are matched one to one to the tracks missing that
frame, at the place between their boxes before and after it, by the tracker's own
rule: within half a thing.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace

import numpy as np

from wato_common.artifacts.proposals import FUSED, Proposal
from wato_common.schemas import Box3D
from wato_tracking import detections, places
from wato_tracking.config import DuplicatesConfig, GapsConfig
from wato_tracking.detections import FUSION_DETECTOR, DetFrame, Detection
from wato_tracking.summary import track_class
from wato_tracking.tracker import Observation, one_to_one

log = logging.getLogger(__name__)


def between(obs: list[Observation], t_ns: int) -> Box3D:
    """The track's box at a time within its life: its own there, else moved
    straight between the ones before and after."""
    t = [o.frame.t_ns for o in obs]
    k = int(np.searchsorted(t, t_ns))
    if t[k] == t_ns:
        return obs[k].det.box
    a, b = obs[k - 1].filtered, obs[k].filtered
    w = (t_ns - t[k - 1]) / (t[k] - t[k - 1])
    nearer = a if w < 0.5 else b
    return Box3D(
        cx=(1 - w) * a.cx + w * b.cx,
        cy=(1 - w) * a.cy + w * b.cy,
        cz=(1 - w) * a.cz + w * b.cz,
        w=nearer.w,
        l=nearer.l,
        h=nearer.h,
        heading=nearer.heading,
    )


def _cost(obs: list[Observation], t_ns: int, d: Detection) -> float:
    """places.pair_cost of the detector's box and the track's place at a time
    it missed; inf where they can't be one thing."""
    k = int(np.searchsorted([o.frame.t_ns for o in obs], t_ns))
    a, b = obs[k - 1], obs[k]
    near = (a if t_ns - a.frame.t_ns < b.frame.t_ns - t_ns else b).place
    at = places.Place(between(obs, t_ns), near.size, near.whole, cls=track_class(obs))
    cost = places.pair_cost(at, places.place(d))
    return np.inf if cost is None else cost


def unused(rows: list[Proposal]) -> dict[int, list[Detection]]:
    """The detector's boxes no fused row holds, by sweep. They are never
    strong or confident: what they are worth is the track's business."""
    used = {m for p in rows if p.provenance == FUSED for m in p.member_proposal_ids}
    out: dict[int, list[Detection]] = defaultdict(list)
    for p in rows:
        if p.provenance == FUSION_DETECTOR and p.proposal_id not in used:
            out[p.sweep_id].append(
                Detection(
                    p,
                    strong=False,
                    key=None,
                    two_source=False,
                    has_lidar_mos=False,
                    detector_score=p.score,
                    can_birth=False,
                )
            )
    return out


def fill(
    tracks: list[list[Observation]],
    rows: list[Proposal],
    cfg: GapsConfig,
    duplicates: DuplicatesConfig,
    below: float,
) -> list[list[Observation]]:
    """The chunk's tracks with the frames they missed filled where the
    detector has a box for them scored under `below`, the score from which the
    tracker had them."""
    tracks = [list(obs) for obs in tracks]
    at: dict[int, dict[int, Detection]] = defaultdict(dict)
    for k, obs in enumerate(tracks):
        for o in obs:
            at[o.frame.t_ns][k] = o.det
    filled = 0
    for sweep_id, dets in unused(rows).items():
        dets = [
            d
            for d in dets
            if (d.proposal.lidar_point_count or 0) >= cfg.min_points
            and d.detector_score < below
        ]
        if not dets:
            continue
        t = dets[0].proposal.reference_timestamp_ns
        # Whatever a labelled box came from, it ranks before a leftover.
        labelled = [
            replace(d, strong=True, detector_score=None) for d in at[t].values()
        ]
        ours = {id(d) for d in labelled}
        if duplicates.enabled:
            dets = [
                d
                for d in detections.suppress_duplicates(labelled + dets, duplicates)
                if id(d) not in ours
            ]
        have = [places.place(d) for d in labelled]
        dets = [
            d
            for d in dets
            if not any(places.same_thing(p, places.place(d)) for p in have)
        ]
        missing = [
            k
            for k, obs in enumerate(tracks)
            if k not in at[t] and obs[0].frame.t_ns < t < obs[-1].frame.t_ns
        ]
        cost = np.array([[_cost(tracks[k], t, d) for k in missing] for d in dets])
        for i, j in one_to_one(cost.reshape(len(dets), len(missing))):
            obs = tracks[missing[j]]
            n = int(np.searchsorted([o.frame.t_ns for o in obs], t))
            obs.insert(
                n,
                Observation(
                    DetFrame(sweep_id, t, (dets[i],)),
                    dets[i],
                    dets[i].box,
                    obs[n - 1].velocity,
                    places.place(dets[i]),
                ),
            )
            filled += 1
    log.info("gaps: %d frames filled with the detector's low-scored boxes", filled)
    return tracks
