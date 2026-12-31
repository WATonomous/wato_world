"""When each return of a LiDAR sweep was fired.

A sweep has one stamp, but a rotating scanner takes a whole rotation to fire it.
Two things follow, and they are kept apart:

- when a return was fired (``SweepClock.offsets_ns``): where a moving object
  was, and where the ray started;
- whose pose places its point in the world (``SweepClock.placed_ns``): the
  sensor's when it fired, unless the recording already moved its points to
  where they were seen from at the stamp, as nuScenes does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from wato_common.artifact_store import chunk_root, lidar_sweeps_path, local_path
from wato_common.artifacts import ArtifactFormatError
from wato_common.artifacts.lidar_sweeps import RawSweep, read_raw
from wato_common.geometry import close_to_sensor
from wato_common.io.parquet_io import read_rows
from wato_common.manifest import component_manifest_name
from wato_common.sensor_model import SensorModel, get_sensor_model

POINT_TIME, AZIMUTH = "point_time", "azimuth"
_UNIT_NS = {"seconds": 1e9, "microseconds": 1e3, "nanoseconds": 1.0}
# Cap on per-point offsets (ns). A 5 Hz sweep is 200 ms = 2e8 ns; we accept
# up to 1 s. Anything bigger means `point_time_unit` is mis-configured.
_MAX_OFFSET_NS = 1_000_000_000


class NoPointTimesError(ValueError):
    """Nothing says when a sweep's returns were fired."""


def from_azimuth(
    xyz_lidar: np.ndarray, sweep_duration_ns: float, rotation_dir: str
) -> np.ndarray:
    """(N,) float64 ns from the first return, for a rotating scanner's (N, 3)
    sensor-frame returns in firing order; sweep_duration_ns is one rotation's.

    A sweep needn't be one rotation: a VLP-32C at 20 Hz packs 363 degrees into
    each, so its last returns have the azimuth of its first and were fired a
    rotation later. And its lasers point up to 4 degrees to either side, so
    some of the first firing's lie behind phi[0]. The azimuth is therefore
    followed from return to return, not taken modulo a turn.

    The sweep starts at phi[0]: a raw NPZ keeps the bag's point order, which is
    firing order for standard rosbag conversions. nuScenes' LIDAR_TOP starts at
    the back of the vehicle, not at phi = 0. rotation_dir: "cw" / "ccw", from
    the scanner's sensor_model profile."""
    if xyz_lidar.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    phi = np.arctan2(xyz_lidar[:, 1], xyz_lidar[:, 0])  # (-pi, pi]
    if rotation_dir == "ccw":
        delta = (phi - phi[0]) % (2.0 * np.pi)
    elif rotation_dir == "cw":
        delta = (phi[0] - phi) % (2.0 * np.pi)
    else:
        raise ValueError(f"rotation_dir must be 'ccw' or 'cw'; got {rotation_dir!r}")
    # The scanner only turns forwards, however wide a stretch returns nothing:
    # a step back is a laser pointing aside, by less than a quarter turn.
    step = np.diff(delta)
    step = (step + np.pi / 2) % (2.0 * np.pi) - np.pi / 2
    turned = np.concatenate([[0.0], np.cumsum(step)])
    delta += 2.0 * np.pi * np.round((turned - delta) / (2.0 * np.pi))
    return (delta / (2.0 * np.pi) * sweep_duration_ns).astype(np.float64)


@dataclass(frozen=True)
class SweepClock:
    """How a chunk's sweeps are timed: lidar_preprocessing's settings (its
    ComponentConfig says what each means)."""

    profile: str
    per_lidar: Mapping[str, str] = field(default_factory=dict)
    header_stamp_at: str = "sweep_start"
    synthesize_per_point_times: bool = True
    point_time_unit: str = "seconds"
    filter_nonfinite_points: bool = True
    remove_close_m: float = 0.0
    points_at_stamp: bool = False

    def __post_init__(self) -> None:
        if self.point_time_unit not in _UNIT_NS:
            raise ValueError(
                f"point_time_unit must be one of {list(_UNIT_NS)}, "
                f"got {self.point_time_unit!r}"
            )

    @classmethod
    def recorded(cls, bag_id: str, chunk_id: str) -> "SweepClock":
        """The settings the chunk's sweeps were deskewed with, from the
        manifest of the run that did it."""
        name = component_manifest_name("lidar_preprocessing")
        path = local_path(f"{chunk_root(bag_id, chunk_id)}/{name}")
        try:
            with open(path, encoding="utf-8") as fh:
                made = json.load(fh)["made_from"]["outputs"]["settings"]
            return cls._of(made)
        except (FileNotFoundError, KeyError, TypeError) as exc:
            raise ArtifactFormatError(
                path,
                "doesn't say how the sweeps were timed "
                f"({type(exc).__name__}: {exc}); re-run lidar_preprocessing",
            ) from exc

    @classmethod
    def _of(cls, settings: Mapping[str, Any]) -> "SweepClock":
        per = "sensor_model.per_lidar."
        return cls(
            settings["sensor_model.profile"],
            {k[len(per) :]: v for k, v in settings.items() if k.startswith(per)},
            settings["header_stamp_at"],
            settings["synthesize_per_point_times"],
            settings["point_time_unit"],
            settings["filter_nonfinite_points"],
            settings["remove_close_m"],
            # Records older than the setting: its default, as made_from takes it.
            settings.get("points_at_stamp", False),
        )

    def sensor(self, lidar_id: str) -> SensorModel:
        return get_sensor_model(self.per_lidar.get(lidar_id, self.profile))

    def kept(self, raw: RawSweep) -> np.ndarray:
        """(raw.n_points,) bool, the returns the world sweep holds, in order."""
        xyz = np.stack([raw.x, raw.y, raw.z], axis=1).astype(np.float64)
        keep = np.ones(len(xyz), dtype=bool)
        if self.filter_nonfinite_points:
            keep &= np.isfinite(xyz).all(axis=1)
        if self.remove_close_m > 0:
            # Returns off the roof, the sensor mount and the body: the nuScenes
            # devkit's remove_close square, in the sensor frame.
            keep &= ~close_to_sensor(xyz, self.remove_close_m)
        return keep

    def offsets_ns(
        self, raw: RawSweep, keep: np.ndarray, lidar_id: str, has_point_time: bool
    ) -> tuple[np.ndarray, str]:
        """((K,) float64, each kept return's time less the sweep's stamp; where
        it comes from: POINT_TIME, the sweep's own field, or AZIMUTH). The
        azimuth counts from the first kept return."""
        own = raw.t_offset_us[keep] if raw.t_offset_us is not None else None
        # A field that is there but all zero carries no timing: every return
        # would get the stamp. The WATO VLP-32C bags publish exactly that.
        if has_point_time and own is not None and (not len(own) or np.any(own != 0)):
            offset = own.astype(np.float64) * _UNIT_NS[self.point_time_unit]
            # A wrong point_time_unit is off by 1e3 or 1e9: kilometres.
            most = float(np.max(np.abs(offset))) if offset.size else 0.0
            if most > _MAX_OFFSET_NS:
                raise ValueError(
                    f"per-point time offsets exceed {_MAX_OFFSET_NS} ns "
                    f"(max |offset|={most:.0f} ns) — `point_time_unit` is likely "
                    "mis-configured for this lidar."
                )
            return offset, POINT_TIME
        if not self.synthesize_per_point_times or not keep.any():
            raise NoPointTimesError(
                "the sweep has no usable per-point times (missing or all zero) "
                "and synthesize_per_point_times is off"
                if keep.any()
                else "the sweep has no returns"
            )
        sensor = self.sensor(lidar_id)
        xyz = np.stack([raw.x[keep], raw.y[keep], raw.z[keep]], axis=1)
        offset = from_azimuth(
            xyz.astype(np.float64), sensor.sweep_duration_ns, sensor.rotation_dir
        )
        if self.header_stamp_at == "sweep_end":
            # The stamp marks the last-fired point, so the first-fired point
            # (offset 0) was measured one rotation earlier.
            offset = offset - sensor.sweep_duration_ns
        return offset, AZIMUTH

    def placed_ns(self, offsets_ns: np.ndarray) -> np.ndarray:
        """At which time's pose each return's point is to be placed, less the
        sweep's stamp, from when it was fired."""
        return np.zeros_like(offsets_ns) if self.points_at_stamp else offsets_ns


class SweepTimes:
    """When the returns of a chunk's world sweeps were fired."""

    def __init__(self, clock: SweepClock, rows: list[dict[str, Any]]) -> None:
        self._clock = clock
        self._rows = {r["sweep_id"]: r for r in rows}

    @classmethod
    def load(cls, bag_id: str, chunk_id: str) -> "SweepTimes":
        return cls(
            SweepClock.recorded(bag_id, chunk_id),
            read_rows(lidar_sweeps_path(bag_id, chunk_id)),
        )

    def sensor(self, sweep_id: int) -> SensorModel:
        """The scanner that made the sweep."""
        return self._clock.sensor(self._rows[sweep_id]["lidar_id"])

    def scanners(self) -> set[str]:
        """The names (SensorModel.name) of the scanners the sweeps are from."""
        return {self._clock.sensor(r["lidar_id"]).name for r in self._rows.values()}

    def fired_ns(self, sweep_id: int, n_points: int) -> np.ndarray:
        """(n_points,) int64: the time of each return of the world sweep, which
        holds n_points."""
        row = self._rows[sweep_id]
        try:
            raw = read_raw(row["lidar_path"])
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"no raw sweep at {row['lidar_path']}: its returns' times are "
                "read from it; re-run ingest"
            ) from exc
        keep = self._clock.kept(raw)
        if keep.sum() != n_points:
            raise ArtifactFormatError(
                row["lidar_path"],
                f"gives {keep.sum()} returns where the world sweep has {n_points}; "
                "re-run lidar_preprocessing",
            )
        if not n_points:
            return np.zeros(0, np.int64)
        offset, _ = self._clock.offsets_ns(
            raw, keep, row["lidar_id"], row["has_point_time"]
        )
        return row["header_timestamp_ns"] + np.rint(offset).astype(np.int64)
