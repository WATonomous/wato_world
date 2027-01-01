"""The direction each return was fired in, where the driver recorded another.

A Velodyne's lasers fire one after another while it turns. The public ROS driver
gets two of the resulting directions wrong, each on one scanner:

- VLS-128: every third firing is given the direction of the one before it, so it
  lies one azimuth step (0.2 deg) behind;
- VLP-32C: all 32 returns of a firing are given the direction it started in,
  though the scanner turns another 0.25 deg until the last laser fires.

Both show in the cloud itself, and the cloud decides: a repaired driver, or a
recording that never had them, leaves nothing to correct, and correcting it
would put the same error back with the other sign.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

import numpy as np

from wato_common.artifacts.lidar_sweeps import RawSweep
from wato_common.sensor_model import SensorModel

# A VLS-128 packet holds three firings; the driver misdirects the third.
_FIRINGS_PER_PACKET = 3


@dataclass(frozen=True)
class DirectionFaults:
    """What a sweep's directions showed.

    checked:         the cloud is firings x rings in firing order, so it could be
                     checked at all.
    late_firings:    firings found in the direction of the one before.
    turn_missing:    the rings of a firing share its first direction; None where
                     the cloud fits neither that nor the turn (a cloud whose
                     points were moved for the car's driving fits neither).
    """

    checked: bool = False
    late_firings: int = 0
    turn_missing: Optional[bool] = None

    @property
    def any(self) -> bool:
        return self.late_firings > 0 or bool(self.turn_missing)


def _wrapped(deg: np.ndarray) -> np.ndarray:
    return (deg + 180.0) % 360.0 - 180.0


def _rings_of_columns(raw: RawSweep, beams: int) -> Optional[np.ndarray]:
    """(beams,) the ring in each place of a firing, or None when the cloud isn't
    firings x rings. A packet the driver gave up on leaves its firing with holes,
    so a place's ring is the one most firings have there."""
    if raw.ring is None or raw.n_points == 0 or raw.n_points % beams:
        return None
    grid = raw.ring.reshape(-1, beams)
    rings = np.median(grid, axis=0).astype(np.int64)
    if not np.array_equal(np.sort(rings), np.arange(beams)):
        return None
    return rings if ((grid == rings).mean(axis=0) > 0.5).all() else None


def _firing_steps(azimuth: np.ndarray) -> np.ndarray:
    """(firings - 1,) deg from each firing to the next: the median over the rings
    that returned in both, NaN where none did."""
    step = _wrapped(np.diff(azimuth, axis=0))
    out = np.full(len(step), np.nan)
    seen = np.isfinite(step).any(axis=1)
    if seen.any():
        out[seen] = np.nanmedian(step[seen], axis=1)
    return out


def _late_firings(steps: np.ndarray, step: float) -> np.ndarray:
    """(firings,) bool, the firings recorded in the direction of the one before.

    The next firing then lies two steps on, or more where a packet is missing. A
    firing with nothing to compare it with (the cloud's first, or one with no
    returns beside it) goes by the same place in the packets around it."""
    n = len(steps) + 1
    moved = np.round(steps / step)
    before = np.concatenate([[np.nan], moved])
    after = np.concatenate([moved, [np.nan]])
    late = (before == 0) & ~(after < 2)
    late_then = np.zeros(n, dtype=bool)
    late_then[_FIRINGS_PER_PACKET:] |= late[:-_FIRINGS_PER_PACKET]
    late_then[:-_FIRINGS_PER_PACKET] |= late[_FIRINGS_PER_PACKET:]
    late |= np.isnan(before) & late_then
    # The fault is in every packet. A few repeats are something else: points
    # moved for the car's driving shift against each other by a step too.
    measured = np.isfinite(before).sum()
    return (
        late if late.sum() * _FIRINGS_PER_PACKET > measured / 2 else np.zeros(n, bool)
    )


def _first_return(heading: np.ndarray) -> np.ndarray:
    """(firings, 1) one return's heading per firing, to count the others from."""
    first = np.isfinite(heading).argmax(axis=1)
    return heading[np.arange(len(heading)), first][:, None]


def _turn_missing(
    azimuth: np.ndarray, aside: np.ndarray, turn: np.ndarray
) -> Optional[bool]:
    """Whether the returns of one firing lie as far apart as their lasers point
    aside (`aside`, per place) and no further, or also by what the scanner turned
    until each fired (`turn`).

    Under the right one of the two, a firing's returns agree on the scanner's
    heading. None unless they agree to within half of what tells the two apart."""

    def disagreement(heading: np.ndarray) -> float:
        # About the firing's median: nuScenes writes a beam with no return as a
        # point at the sensor, in any direction.
        off = _wrapped(heading - _first_return(heading))
        return float(
            np.nanmedian(np.abs(off - np.nanmedian(off, axis=1, keepdims=True)))
        )

    azimuth = azimuth[np.isfinite(azimuth).any(axis=1)]
    if not len(azimuth):
        return None
    alone = disagreement(azimuth - aside)
    turned = disagreement(azimuth - aside - turn)
    apart = float(np.median(np.abs(turn - turn.mean())))
    return alone < turned if min(alone, turned) < apart / 2 else None


def correct_directions(
    raw: RawSweep, sensor: SensorModel
) -> tuple[RawSweep, DirectionFaults]:
    """The sweep with every return in the direction it was fired in, and what was
    wrong. Without a fault, or where the cloud can't be checked, the sweep itself.

    Returns turn about the scanner's own axis, and the cloud as a whole keeps its
    mean direction: the LiDAR's mounting and the camera angles were measured on
    clouds with the error in them, so they already hold its mean."""
    rings = _rings_of_columns(raw, sensor.beams)
    if rings is None:
        return raw, DirectionFaults()
    shape = (-1, sensor.beams)
    x = raw.x.reshape(shape).astype(np.float64)
    y = raw.y.reshape(shape).astype(np.float64)
    azimuth = np.degrees(np.arctan2(y, x))
    azimuth[(raw.ring.reshape(shape) != rings) | ~(np.hypot(x, y) > 0)] = np.nan

    steps = _firing_steps(azimuth)
    step = float(np.nanmedian(steps)) if np.isfinite(steps).any() else 0.0
    if len(azimuth) <= _FIRINGS_PER_PACKET or not (
        step < 0 if sensor.rotation_dir == "cw" else step > 0
    ):
        return raw, DirectionFaults()  # not in firing order

    late = _late_firings(steps, step)
    missing = None
    turn = np.zeros(sensor.beams)
    if sensor.beam_fired_us:
        turn = step * np.array(sensor.beam_fired_us)[rings] / sensor.firing_cycle_us
        missing = _turn_missing(azimuth, np.array(sensor.beam_azimuth_deg)[rings], turn)
    faults = DirectionFaults(True, int(late.sum()), missing)
    if not faults.any:
        return raw, faults

    by_deg = np.zeros_like(azimuth)
    by_deg[late] += step
    if missing:
        by_deg += turn
    returned = np.isfinite(azimuth).any(axis=1)
    by = np.radians(by_deg - by_deg[returned].mean())
    return (
        dataclasses.replace(
            raw,
            x=(x * np.cos(by) - y * np.sin(by)).reshape(-1).astype(raw.x.dtype),
            y=(x * np.sin(by) + y * np.cos(by)).reshape(-1).astype(raw.y.dtype),
        ),
        faults,
    )
