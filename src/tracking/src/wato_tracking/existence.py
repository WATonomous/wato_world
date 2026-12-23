"""Whether a track is an object, from all of its evidence, for and against.

One frame says little: a camera mask lands on the hedge in front of a car, the
detector misses a real one. A whole track says much more, and what it is
missing counts too: a car in plain view that the detector never once saw, or
whose box the LiDAR's beams pass straight through, isn't there.

Each instant between a track's first and last frame gives what four witnesses
said (Instant):

  detector  the detector box in it: none, or how well it scored
  lift      a camera mask lifted to it: none, or whether a LiDAR segment
            backs it (proposal_generation's lidar_verified)
  motion    whether Step F saw it move
  beams     of the LiDAR beams that reached its box, how many ended in it
            rather than behind it

and how many beams reached it at all. A box far off or behind something gets
few, and there a witness's silence means little, so what each witness is worth
is measured separately by how many did.

Nothing says beforehand how reliable a witness is. Dawid & Skene (1979) find
out without the truth: every track is an object or not, each witness has its
own rate of saying each thing about objects and about the rest, and
expectation-maximization finds the rates and the tracks' memberships that
explain the recording best. It starts from what `confirmation` would have kept.
A track is kept when it is more likely an object than not.

Instants are not independent looks: the same hedge is there 50 ms later. A
track's log-likelihood ratio is therefore scaled by (1 - r) / (1 + r), r the
correlation of one instant's with the next's (the effective sample size of a
first-order autoregressive series).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from wato_common.artifacts.lidar_sweeps import read_world
from wato_common.schemas import Box3D

log = logging.getLogger(__name__)

WITNESSES = ("detector", "lift", "motion", "beams")
# Only how finely the rates are told apart, not what any of them is worth:
# quartiles of the beams that reach a box and quintiles of the scores and of
# the share that ends in it, on the July 7 drive.
_VIEW = (10.0, 30.0, 100.0)
_SCORE = (0.3, 0.5, 0.6, 0.7)
_ENDED = (0.5, 0.7, 0.8, 0.9)
_N_VIEW = len(_VIEW) + 1
_N_SAID = (len(_SCORE) + 2, 3, 2, len(_ENDED) + 2)
# Range noise: a return this near a box's face is on it.
_MARGIN_M = 0.2


@dataclass(frozen=True)
class Instant:
    detector_score: Optional[float]
    lift_verified: Optional[bool]
    has_lidar_mos: bool
    beams_in: int = 0  # ended in the box
    beams_through: int = 0  # reached it and ended behind

    def codes(self) -> tuple[int, ...]:
        """(view, what each witness said)."""
        reached = self.beams_in + self.beams_through
        return (
            int(np.searchsorted(_VIEW, reached, side="right")),
            0
            if self.detector_score is None
            else 1 + int(np.searchsorted(_SCORE, self.detector_score, side="right")),
            0 if self.lift_verified is None else 1 + int(self.lift_verified),
            int(self.has_lidar_mos),
            0
            if reached == 0
            else 1 + int(np.searchsorted(_ENDED, self.beams_in / reached, "right")),
        )


def beams(xyz: np.ndarray, origin: np.ndarray, box: Box3D) -> tuple[int, int]:
    """How many of a sweep's beams end in the box and how many pass through
    it, by where each beam's line enters and leaves it (the slab test). A beam
    stopped before the box never reached it."""
    c, s = math.cos(box.heading), math.sin(box.heading)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    at = (origin - [box.cx, box.cy, box.cz]) @ turn
    way = (xyz - origin) @ turn
    half = np.array([box.l, box.w, box.h]) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-half - at) / way, (half - at) / way
    enter, leave = np.fmin(a, b).max(1), np.fmax(a, b).min(1)
    # 1 is where the beam ended, as a share of its length.
    margin = _MARGIN_M / np.maximum(np.linalg.norm(way, axis=1), 1e-6)
    reached = (leave > enter) & (leave > 0) & (1 >= enter - margin)
    behind = 1 > leave + margin
    return int((reached & ~behind).sum()), int((reached & behind).sum())


def count_beams(args) -> list[tuple[int, int]]:
    """beams() of each box over a frame's sweeps. args: (the sweeps' world
    files, the boxes)."""
    paths, boxes = args
    out = np.zeros((len(boxes), 2), int)
    for path in paths:
        sweep = read_world(path)
        if sweep.origin is None:
            continue
        xyz, origin = sweep.xyz, sweep.origin
        azimuth = np.arctan2(xyz[:, 1] - origin[1], xyz[:, 0] - origin[0])
        order = np.argsort(azimuth)
        xyz, azimuth = xyz[order], azimuth[order]
        for i, b in enumerate(boxes):
            dx, dy = b.cx - origin[0], b.cy - origin[1]
            r, half = math.hypot(dx, dy), math.hypot(b.l, b.w) / 2
            if r <= half:  # around the sensor
                continue
            mid, wide = math.atan2(dy, dx), math.asin(half / r)
            parts = [
                xyz[slice(*np.searchsorted(azimuth, (mid - wide + k, mid + wide + k)))]
                for k in (-2 * math.pi, 0.0, 2 * math.pi)
            ]
            out[i] += beams(np.concatenate(parts), origin, b)
    return [(int(a), int(b)) for a, b in out]


@dataclass(frozen=True)
class Verdicts:
    log_odds: np.ndarray  # (N,) of each track being an object
    # Per witness, (views, things it can say): the log-likelihood ratio.
    worth: tuple[np.ndarray, ...]
    correlation: float


def judge(tracks: Sequence[Sequence[Instant]], likely: Sequence[bool]) -> Verdicts:
    """tracks: every track's instants, in time order. likely: where to start,
    the tracks that look like objects."""
    codes = [np.array([i.codes() for i in t], int) for t in tracks]
    member = np.asarray(likely, float)
    for _ in range(200):
        worth = []
        for w, n in enumerate(_N_SAID):
            # One of each to begin with, so nothing unseen is impossible.
            count = np.ones((2, _N_VIEW, n))
            for c, p in zip(codes, member):
                np.add.at(count[1], (c[:, 0], c[:, w + 1]), p)
                np.add.at(count[0], (c[:, 0], c[:, w + 1]), 1 - p)
            rate = np.log(count / count.sum(-1, keepdims=True))
            worth.append(rate[1] - rate[0])
        each = [
            sum(worth[w][c[:, 0], c[:, w + 1]] for w in range(len(worth)))
            for c in codes
        ]
        own = [x - x.mean() for x in each if len(x) > 2]
        a = np.concatenate([x[:-1] for x in own] or [np.zeros(1)])
        b = np.concatenate([x[1:] for x in own] or [np.zeros(1)])
        r = float(a @ b) / max(math.sqrt(float(a @ a) * float(b @ b)), 1e-12)
        r = min(max(r, 0.0), 0.99)
        prior = float(np.clip(member.mean(), 0.01, 0.99))
        odds = math.log(prior / (1 - prior)) + np.array(
            [x.sum() * (1 - r) / (1 + r) for x in each]
        )
        new = 1 / (1 + np.exp(-np.clip(odds, -50, 50)))
        done = np.abs(new - member).max() < 1e-3
        member = new
        if done:
            break
    log.info(
        "existence: %d of %d tracks more likely an object than not; share of "
        "independent looks %.2f; worth by view (rows) of %s",
        int((odds > 0).sum()),
        len(odds),
        (1 - r) / (1 + r),
        {n: np.round(x, 1).tolist() for n, x in zip(WITNESSES, worth)},
    )
    return Verdicts(odds, tuple(worth), r)


def instants(
    seen: Sequence[tuple[Box3D, Optional[float], Optional[bool], bool, tuple]],
    map_: Callable = map,
) -> list[Instant]:
    """An Instant per (box, detector score, lift verdict, Step F motion, the
    frame's world files), each frame's files read once."""
    of: dict[tuple, list[int]] = {}
    for i, x in enumerate(seen):
        of.setdefault(x[4], []).append(i)
    jobs = [(paths, [seen[i][0] for i in at]) for paths, at in of.items()]
    out: list[Optional[Instant]] = [None] * len(seen)
    for at, counts in zip(of.values(), map_(count_beams, jobs)):
        for i, (ended, through) in zip(at, counts):
            _, score, lift, moves, _ = seen[i]
            out[i] = Instant(score, lift, moves, ended, through)
    return out
