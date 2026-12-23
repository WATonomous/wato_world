"""Where two pose streams of one drive disagree about the ego's motion.

A SLAM front end that registers scans against a map its back end corrects
publishes poses that step whenever the map moves (a GNSS or loop-closure
factor): the car didn't move, its coordinates did. A step of up to 1.5 m between
two scans is under any speed limit a car can break, so one stream can't
show it. Two can: between the same two samples, the stream that follows
the corrections and the one that doesn't imply different motion.

The comparison is exact, not statistical. eidos publishes both streams from
the same scan match, so between corrections they agree to rounding
(1e-10 m on the July 7 2026 recording) and every disagreement is a correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from wato_common.geometry import PoseSample, interpolate_pose

# Rounding only: poses are doubles, and streams that agree do so far below
# this. Not a size below which a step is acceptable.
_ROUNDING_M = 1e-3
_ROUNDING_DEG = 1e-2


@dataclass(frozen=True)
class PoseStep:
    """The streams disagree about the motion from one shared sample to the next."""

    t_before_ns: int
    t_after_ns: int
    translation_m: float  # at the ego, not at either frame's origin
    rotation_deg: float

    def touches(self, t_ns: int) -> bool:
        """The step is inside, or at either end of, the stretch around t: a
        sweep stamped at the end of its scan was swept through the stretch."""
        return self.t_before_ns <= t_ns <= self.t_after_ns


def _matrix(s: PoseSample) -> np.ndarray:
    return interpolate_pose([s], s.timestamp_ns)[0]


def shared_timestamps(a: Sequence[PoseSample], b: Sequence[PoseSample]) -> list[int]:
    return sorted({s.timestamp_ns for s in a} & {s.timestamp_ns for s in b})


def pose_steps(a: Sequence[PoseSample], b: Sequence[PoseSample]) -> list[PoseStep]:
    """Every stretch between consecutive shared samples over which a and b
    imply different ego motion, in time order. Symmetric in a and b: it says
    that one of them steps, not which."""
    by_a = {s.timestamp_ns: s for s in a}
    by_b = {s.timestamp_ns: s for s in b}
    stamps = shared_timestamps(a, b)
    out: list[PoseStep] = []
    for t0, t1 in zip(stamps, stamps[1:]):
        move_a = np.linalg.inv(_matrix(by_a[t0])) @ _matrix(by_a[t1])
        move_b = np.linalg.inv(_matrix(by_b[t0])) @ _matrix(by_b[t1])
        diff = np.linalg.inv(move_a) @ move_b
        shift = float(np.linalg.norm(diff[:3, 3]))
        # atan2 of the skew and trace parts: arccos alone rounds a zero
        # rotation up to 1e-6 degrees and is undefined just past 1.
        skew = np.array(
            [diff[2, 1] - diff[1, 2], diff[0, 2] - diff[2, 0], diff[1, 0] - diff[0, 1]]
        )
        turn = float(
            np.degrees(np.arctan2(np.linalg.norm(skew), np.trace(diff[:3, :3]) - 1.0))
        )
        if shift > _ROUNDING_M or turn > _ROUNDING_DEG:
            out.append(PoseStep(t0, t1, shift, turn))
    return out
