"""Instances: one object's masklets merged into one, within and across cameras.

perception_2d tracks objects per camera, and cross-camera identity is only
assigned by `tracking`, which runs after lifting — but proposal_generation
groups LiDAR points by lifted instance to fit one box per object, so a car
seen by two cameras, or tracked twice by one, must be one instance here.
Otherwise its two instances take turns: only the one with more points is boxed
in each frame, and tracking follows each as an object of its own.

What two masklets are is decided on where they are. Their class is an opinion
about the object, not evidence that there are two: a pickup is a car to one
camera and a truck to the next. So classes of one kind (same_kind)
merge, and the instance's class is voted (instance_class). Kinds never mix:
a person in front of a car, or on a bicycle, covers the same points and is
another object.

- Across cameras the evidence is geometric: two masklets that claim the same
  visible LiDAR points are looking at the same surface. A pair merges when,
  over the chunk, they share at least min_shared_points points and those are
  at least min_shared_fraction of the smaller masklet's claims in the sweeps
  where they overlap — so a road-sized mask that touches a car at its edge (a
  few of the car's points) doesn't absorb it.
- Within a camera a second mask on one object is dropped image by image before
  lifting (duplicates.py). Two masklets whose masks matched in every image that
  has both are one object, so what is left of them merges.

Same-camera duplicates go first, then the strongest cross-camera pairs, and a
merge is refused if the group would then hold two masklets that are different
objects:

- two masklets one camera saw in the same image that are not duplicates;
- two masklets whose claimed points are, at the median over the sweeps where
  both claim some, more than max_separation_m apart. A SAM2 masklet can drift
  from one object onto another (perception_2d's track-ending problem); without
  this, it links camera B's masklet on the first object to camera C's on the
  second, and chains of such links joined cars 60-125 m apart.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Collection

import numpy as np

from wato_common.artifacts.masklets import MaskletRecord
from wato_common.geometry.objects import same_kind
from wato_semantic_lifting.voting import Votes


class CoClaims:
    """Accumulates, over a chunk's sweeps, the points each pair of masklets
    both claim, and where each masklet's claimed points are. Pairs are
    (label, label), ascending. Same-camera competing masks provide no
    cross-camera identity evidence and are explicitly excluded."""

    def __init__(self) -> None:
        self.shared: Counter[tuple[int, int]] = Counter()
        # Σ over the sweeps where the pair shares points of the smaller of the
        # two masklets' claims in that sweep.
        self.smaller_claim: Counter[tuple[int, int]] = Counter()
        # label -> sweep_id -> median (x, y) of the points it claimed.
        self.positions: dict[int, dict[int, tuple[float, float]]] = {}

    def add(self, sweep_id: int, votes: Votes, xyz: np.ndarray) -> None:
        """One sweep's votes and its world-frame points."""
        if len(votes) == 0:
            return
        for label in np.unique(votes.label_idx).tolist():
            pts = xyz[votes.point_idx[votes.label_idx == label], :2]
            x, y = np.median(pts, axis=0).tolist()
            self.positions.setdefault(label, {})[sweep_id] = (x, y)
        order = np.lexsort((votes.label_idx, votes.point_idx))
        pts, labels = votes.point_idx[order], votes.label_idx[order]
        cameras = votes.cam_idx[order]
        starts = np.flatnonzero(np.r_[True, pts[1:] != pts[:-1]])
        sizes = np.diff(np.r_[starts, len(pts)])
        here: Counter[tuple[int, int]] = Counter()
        for s, k in zip(starts[sizes > 1].tolist(), sizes[sizes > 1].tolist()):
            ls = labels[s : s + k].tolist()
            for i in range(k):
                for j in range(i + 1, k):
                    if ls[i] != ls[j] and cameras[s + i] != cameras[s + j]:
                        here[(ls[i], ls[j])] += 1
        if not here:
            return
        claims = Counter(votes.label_idx.tolist())
        for (a, b), n in here.items():
            self.shared[(a, b)] += n
            self.smaller_claim[(a, b)] += min(claims[a], claims[b])


def _separation_m(co: CoClaims, a: int, b: int) -> float:
    """Median distance between where a's and b's claimed points are, over the
    sweeps where both claim some; 0 when they never do."""
    pa, pb = co.positions.get(a, {}), co.positions.get(b, {})
    common = pa.keys() & pb.keys()
    if not common:
        return 0.0
    return float(np.median([np.hypot(*np.subtract(pa[s], pb[s])) for s in common]))


def merge_masklets(
    records: list[MaskletRecord],
    co: CoClaims,
    duplicates: Collection[tuple[int, int]],
    *,
    min_shared_points: int,
    min_shared_fraction: float,
    max_separation_m: float,
) -> np.ndarray:
    """(L,) int64: each masklet's instance, as the index of the group's
    masklet with the smallest masklet_id (a lone masklet is its own).
    duplicates: the same-camera pairs that are one object, ascending."""
    frames = [set(r.frames_present) for r in records]

    def two_objects(p: int, q: int) -> bool:
        if records[p].cam_id == records[q].cam_id and frames[p] & frames[q]:
            return (min(p, q), max(p, q)) not in duplicates
        return _separation_m(co, p, q) > max_separation_m

    across = sorted(
        (
            pair
            for pair, n in co.shared.items()
            if n >= min_shared_points
            and n >= min_shared_fraction * co.smaller_claim[pair]
        ),
        key=lambda pair: (-co.shared[pair], pair),
    )
    group = list(range(len(records)))  # each masklet's group, by one member
    members = {i: [i] for i in group}
    for a, b in sorted(duplicates) + across:
        ga, gb = group[a], group[b]
        if ga == gb or not same_kind(records[a].cls, records[b].cls):
            continue
        if any(two_objects(p, q) for p in members[ga] for q in members[gb]):
            continue
        for q in members[gb]:
            group[q] = ga
        members[ga] += members.pop(gb)

    instance = np.empty(len(records), dtype=np.int64)
    for ms in members.values():
        instance[ms] = min(ms, key=lambda i: records[i].masklet_id)
    return instance


def instance_class(records: list[MaskletRecord], instance: np.ndarray) -> list[str]:
    """Each masklet's instance's class: every image's mask is a vote, weighted
    by its masklet's det_score (ties: the first in alphabetical order)."""
    votes: dict[int, Counter[str]] = defaultdict(Counter)
    for r, inst in zip(records, instance.tolist()):
        votes[inst][r.cls] += max(r.det_score, 1e-3) * len(r.frames_present)
    winner = {i: max(sorted(v), key=v.__getitem__) for i, v in votes.items()}
    return [winner[i] for i in instance.tolist()]
