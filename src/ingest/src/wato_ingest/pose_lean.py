"""Give a level pose stream the car's lean, from a second stream that has it.

Some recordings publish dense poses flattened to the ground plane, with roll
and pitch exactly 0, and the full pose only now and then (the nuScenes
converter: /odom at 50 Hz, and /tf's map -> base_link at the annotated samples,
2 Hz). Nobody drives level: a car leaning 3.7 degrees puts a return 30 m away
2 m too high or low, and since the lean changes while it drives, a parked car
climbs and sinks in such a world.

So each pose keeps its own x, y, z and yaw, and takes its lean, the rotation
left once the yaw is taken out, SLERPed between the two full poses around it.
Taking the yaw out first is what makes 2 Hz enough: the lean moves slowly, the
yaw doesn't. The two streams must be the same poses in the same frame, which is
checked at every full pose. z is kept too: nuScenes' maps are flat, so its full
poses have none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from wato_common.geometry import PoseSample, matrix_to_quat, quat_to_matrix, slerp
from wato_common.pose_lookup import PoseLookup

# The streams agree when they place the car within a LiDAR's own range noise,
# and turn it by less than that at 30 m. The same poses, flattened, agree to
# 4 mm and 0.03 degrees (docs/ingest_measurements.md); another estimate of the
# drive, or another frame, doesn't come close.
_SAME_PLACE_M = 0.03
_SAME_YAW_DEG = 0.05


class LeanError(ValueError):
    """The second stream can't give this pose stream its lean."""


@dataclass(frozen=True)
class Agreement:
    """How far apart the two streams were where they could be compared."""

    compared: int
    max_place_m: float
    max_yaw_deg: float


def is_level(samples: Sequence[PoseSample]) -> bool:
    """Roll and pitch are exactly 0 in every sample: flattened, not measured.
    One sample can't say: a SLAM starts at the identity."""
    return len(samples) > 1 and all(
        s.quat_xyzw[0] == 0 and s.quat_xyzw[1] == 0 for s in samples
    )


def _yaw(R: np.ndarray) -> float:
    return math.atan2(R[1, 0], R[0, 0])


def _about_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lean_of(quat_xyzw: np.ndarray) -> np.ndarray:
    """The rotation without its yaw, as a quaternion (xyzw)."""
    R = quat_to_matrix(*quat_xyzw)
    return np.array(matrix_to_quat(_about_z(-_yaw(R)) @ R))


def add_lean(
    samples: Sequence[PoseSample], full: Sequence[PoseSample], *, max_bracket_ns: int
) -> list[PoseSample]:
    """samples with their lean. Both sorted by time. Raises LeanError where the
    full poses around a sample are missing or over max_bracket_ns apart."""
    ts = np.array([s.timestamp_ns for s in full], dtype=np.int64)
    leans = [lean_of(s.quat_xyzw) for s in full]
    out = []
    for s in samples:
        i = int(np.searchsorted(ts, s.timestamp_ns))
        if i < len(ts) and ts[i] == s.timestamp_ns:
            lean = leans[i]
        elif i == 0 or i == len(ts):
            raise LeanError(
                f"no full pose {'before' if i == 0 else 'after'} the pose at "
                f"{s.timestamp_ns}, so its lean is unknown"
            )
        elif ts[i] - ts[i - 1] > max_bracket_ns:
            raise LeanError(
                f"the full poses around the pose at {s.timestamp_ns} are "
                f"{(ts[i] - ts[i - 1]) / 1e6:.0f} ms apart (at most "
                f"{max_bracket_ns / 1e6:.0f}), so its lean is unknown"
            )
        else:
            w = (s.timestamp_ns - ts[i - 1]) / (ts[i] - ts[i - 1])
            lean = slerp(leans[i - 1], leans[i], float(w))
        yaw = _yaw(quat_to_matrix(*s.quat_xyzw))
        R = _about_z(yaw) @ quat_to_matrix(*lean)
        out.append(replace(s, quat_xyzw=np.array(matrix_to_quat(R))))
    return out


def check_agreement(poses: PoseLookup, full: Sequence[PoseSample]) -> Agreement:
    """The two streams have the car at the same x, y and yaw at every full pose
    that `poses` can be interpolated to; LeanError names the first that isn't."""
    place, turn, n = 0.0, 0.0, 0
    for f in full:
        p = poses.at(f.timestamp_ns)
        if not p.valid:
            continue
        n += 1
        off = float(np.hypot(*(p.world_T_ego[:2, 3] - f.translation[:2])))
        d = _yaw(p.world_T_ego[:3, :3]) - _yaw(quat_to_matrix(*f.quat_xyzw))
        yaw = abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))
        if off > _SAME_PLACE_M or yaw > _SAME_YAW_DEG:
            raise LeanError(
                f"the two streams disagree at {f.timestamp_ns} by {off:.3f} m and "
                f"{yaw:.2f} degrees of yaw, so they aren't the same poses in the "
                "same frame"
            )
        place, turn = max(place, off), max(turn, yaw)
    return Agreement(n, place, turn)
