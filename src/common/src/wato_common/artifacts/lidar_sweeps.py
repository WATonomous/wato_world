"""LiDAR sweeps: as ingest records them, and as lidar_preprocessing places them.

Raw sweep — written by ingest, read by lidar_preprocessing (deskew):

  lidar/<lidar_id>/<sweep_id:06d>.npz        sensor frame, as recorded
    x, y, z       float32 (N,)   may hold non-finite returns
    intensity     float32 (N,)   optional
    ring          uint16  (N,)   optional
    t_offset_us   float64 (N,)   optional; the PointCloud2's per-point time
                                 field in its own units (lidar_preprocessing's
                                 point_time_unit converts them)

  Its URI is recorded in lidar_sweeps.parquet (`lidar_path`); readers open it
  from there.

World sweep — written by lidar_preprocessing; read by perception_2d,
semantic_lifting (and lidar_preprocessing's later steps):

  lidar_proc/<sweep_id:06d>_world.npz        deskewed, world frame
    x, y, z       float64 (N,)   non-finite raw returns dropped, and returns
                                 within the profile's remove_close_m square
                                 of the sensor (the vehicle itself)
    origin        float64 (3,)   sensor position in the world, mid-sweep
    intensity     float32 (N,)   optional
    ring                  (N,)   optional, as recorded
    ground_mask   bool    (N,)   optional; Patchwork++ ground
  lidar_proc/<sweep_id:06d>_dynamic_mask.npy
    bool (N,)     Step B's dynamic verdict (True = dynamic),
                  same N and order as the world sweep; length 0 for an empty
                  sweep. Precision-oriented: ~mask is trusted static.
  lidar_proc_index.parquet
    one ProcessedSweepMeta per sweep (schemas.PROCESSED_SWEEPS_SCHEMA), with
    both files' URIs; valid=False rows have neither file. frame_id groups the
    sweeps of one frame_sync tick: ProcessedSweeps.frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from wato_common.artifact_store import (
    dynamic_mask_path,
    lidar_proc_index_path,
    lidar_sweep_path,
    lidar_world_path,
    local_path,
)
from wato_common.artifacts import ArtifactFormatError
from wato_common.io.parquet_io import read_rows
from wato_common.schemas import ProcessedSweepMeta


def _optional(d, key: str) -> Optional[np.ndarray]:
    return d[key] if key in d.files else None


def _need(d, path: str, keys: tuple[str, ...]) -> None:
    missing = [k for k in keys if k not in d.files]
    if missing:
        raise ArtifactFormatError(path, f"missing arrays {missing}")


# ---------------------------------------------------------------------------
# Raw sweep (ingest -> lidar_preprocessing).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RawSweep:
    x: np.ndarray  # float32 (N,)
    y: np.ndarray
    z: np.ndarray
    intensity: Optional[np.ndarray] = None  # float32 (N,)
    ring: Optional[np.ndarray] = None  # uint16 (N,)
    t_offset_us: Optional[np.ndarray] = None  # float64 (N,), source units

    @property
    def n_points(self) -> int:
        return int(self.x.shape[0])


def write_raw(
    bag_id: str, chunk_id: str, lidar_id: str, sweep_id: int, sweep: RawSweep
) -> str:
    """Save a decoded sweep; returns the URI to record as its `lidar_path`."""
    uri = lidar_sweep_path(bag_id, chunk_id, lidar_id, sweep_id)
    arrays = {
        "x": sweep.x.astype(np.float32),
        "y": sweep.y.astype(np.float32),
        "z": sweep.z.astype(np.float32),
    }
    if sweep.intensity is not None:
        arrays["intensity"] = sweep.intensity.astype(np.float32)
    if sweep.ring is not None:
        arrays["ring"] = sweep.ring.astype(np.uint16)
    if sweep.t_offset_us is not None:
        arrays["t_offset_us"] = sweep.t_offset_us.astype(np.float64)
    np.savez_compressed(local_path(uri), **arrays)
    return uri


def read_raw(lidar_path: str) -> RawSweep:
    """The raw sweep at a `lidar_path` URI recorded in lidar_sweeps.parquet."""
    path = local_path(lidar_path)
    with np.load(path) as d:
        _need(d, path, ("x", "y", "z"))
        return RawSweep(
            x=d["x"],
            y=d["y"],
            z=d["z"],
            intensity=_optional(d, "intensity"),
            ring=_optional(d, "ring"),
            t_offset_us=_optional(d, "t_offset_us"),
        )


# ---------------------------------------------------------------------------
# World sweep + dynamic mask (lidar_preprocessing -> consumers).
# ---------------------------------------------------------------------------


# Two returns of a ring closer than this are of one direction. Velodyne scanners
# step 0.1 degrees or more, and number azimuths by 0.01.
_ONE_DIRECTION_DEG = 0.05


@dataclass(frozen=True)
class WorldSweep:
    x: np.ndarray  # float64 (N,)
    y: np.ndarray
    z: np.ndarray
    origin: Optional[np.ndarray] = None  # float64 (3,)
    intensity: Optional[np.ndarray] = None  # float32 (N,)
    ring: Optional[np.ndarray] = None
    ground_mask: Optional[np.ndarray] = None  # bool (N,)

    @property
    def n_points(self) -> int:
        return int(self.x.shape[0])

    @property
    def xyz(self) -> np.ndarray:
        """(N, 3) float64."""
        return np.stack([self.x, self.y, self.z], axis=1).astype(np.float64, copy=False)

    def azimuth_res_deg(self) -> float:
        """The step between two neighbouring beams of one ring, measured on the
        sweep; 0 when no ring has two returns. SensorModel.azimuth_res_deg is the
        data sheet's. ValueError without `ring` or `origin`.

        Where a beam came back empty its neighbours lie two or more steps apart,
        so the step is the first quartile: right while over a quarter of the
        neighbours are one step apart. Two returns in one direction (a beam's
        first and last, or the azimuths the VLS-128's driver repeats, in sweeps
        made before lidar_preprocessing corrected them) are no step."""
        if not self.n_points:
            return 0.0
        if self.ring is None or self.origin is None:
            raise ValueError("no ring or no origin, so no azimuth step")
        by_ring = np.argsort(self.ring, kind="stable")  # firing order in a ring
        azimuth = np.arctan2(self.y - self.origin[1], self.x - self.origin[0])
        step = np.diff(np.degrees(azimuth)[by_ring])
        step = np.abs((step + 180.0) % 360.0 - 180.0)
        same_ring = np.diff(self.ring[by_ring].astype(np.int64)) == 0
        step = step[same_ring & (step > _ONE_DIRECTION_DEG)]
        return float(np.quantile(step, 0.25)) if step.size else 0.0


def write_world(bag_id: str, chunk_id: str, sweep_id: int, sweep: WorldSweep) -> str:
    """Save a deskewed sweep; returns the URI to record as its `world_path`."""
    uri = lidar_world_path(bag_id, chunk_id, sweep_id)
    arrays = {"x": sweep.x, "y": sweep.y, "z": sweep.z}
    for key in ("origin", "intensity", "ring", "ground_mask"):
        value = getattr(sweep, key)
        if value is not None:
            arrays[key] = value
    n = sweep.n_points
    bad = [k for k, a in arrays.items() if k != "origin" and a.shape != (n,)]
    if bad:
        raise ValueError(f"{uri}: arrays {bad} are not ({n},)")
    np.savez_compressed(local_path(uri), **arrays)
    return uri


def read_world(world_path: str) -> WorldSweep:
    """The world sweep at a `world_path` URI from lidar_proc_index.parquet."""
    path = local_path(world_path)
    with np.load(path) as d:
        _need(d, path, ("x", "y", "z"))
        origin = _optional(d, "origin")
        sweep = WorldSweep(
            x=d["x"],
            y=d["y"],
            z=d["z"],
            origin=np.asarray(origin, dtype=np.float64) if origin is not None else None,
            intensity=_optional(d, "intensity"),
            ring=_optional(d, "ring"),
            ground_mask=_optional(d, "ground_mask"),
        )
    n = sweep.n_points
    for key in ("y", "z", "intensity", "ring", "ground_mask"):
        value = getattr(sweep, key)
        if value is not None and value.shape != (n,):
            raise ArtifactFormatError(
                path, f"{key} has shape {value.shape}, not ({n},)"
            )
    return sweep


def write_dynamic_mask(
    bag_id: str, chunk_id: str, sweep_id: int, mask: np.ndarray
) -> str:
    """Save the sweep's dynamic verdict (aligned to its world sweep); returns the URI."""
    uri = dynamic_mask_path(bag_id, chunk_id, sweep_id)
    if mask.dtype != np.bool_ or mask.ndim != 1:
        raise ValueError(
            f"{uri}: dynamic mask must be 1-D bool, got {mask.dtype}{mask.shape}"
        )
    np.save(local_path(uri), mask)
    return uri


def read_dynamic_mask(
    dynamic_mask_path_uri: str, *, n_points: Optional[int] = None
) -> np.ndarray:
    """A sweep's dynamic mask. Pass the world sweep's N to check the alignment."""
    path = local_path(dynamic_mask_path_uri)
    mask = np.load(path)
    if mask.dtype != np.bool_ or mask.ndim != 1:
        raise ArtifactFormatError(
            path, f"not a 1-D bool mask: {mask.dtype}{mask.shape}"
        )
    if n_points is not None and mask.shape[0] != n_points:
        raise ArtifactFormatError(
            path, f"{mask.shape[0]} entries but the world sweep has {n_points} points"
        )
    return mask


class CanonicalLidarError(ValueError):
    """The canonical LiDAR named by a consumer's config doesn't anchor the
    chunk's frames: lidar_preprocessing ran with a different frame_sync."""


@dataclass(frozen=True)
class Frame:
    """One frame_sync tick: a canonical-LiDAR sweep and the other LiDARs'
    sweeps matched to it, or one sweep alone."""

    # lidar_proc_index's frame_id; None for a sweep frame_sync matched to no
    # canonical sweep. Without a canonical LiDAR it is a per-LiDAR ordinal and
    # not unique across LiDARs; reference_sweep_id always is.
    frame_id: Optional[int]
    reference_sweep_id: int  # the canonical LiDAR's sweep, or the lone sweep
    sweep_ids: tuple[int, ...]  # ascending, reference_sweep_id among them
    reference_timestamp_ns: int  # the reference sweep's


class ProcessedSweeps:
    """A chunk's valid processed sweeps, by sweep_id (reads the index once)."""

    def __init__(self, rows: list[ProcessedSweepMeta]):
        self.rows = rows
        self._by_id: dict[int, ProcessedSweepMeta] = {}
        for r in rows:
            self._by_id.setdefault(r.sweep_id, r)

    @classmethod
    def load(cls, bag_id: str, chunk_id: str) -> "ProcessedSweeps":
        rows = [
            ProcessedSweepMeta(**r)
            for r in read_rows(lidar_proc_index_path(bag_id, chunk_id))
            if r.get("valid") is not False
        ]
        return cls(rows)

    def get(self, sweep_id: int) -> Optional[ProcessedSweepMeta]:
        return self._by_id.get(sweep_id)

    def frames(self, canonical_lidar: Optional[str]) -> list[Frame]:
        """The chunk's frames in time order, grouped as lidar_preprocessing's
        frame_sync grouped them.

        canonical_lidar must be the one lidar_preprocessing ran with (None on
        a bag without one: every sweep is its own frame). CanonicalLidarError
        when a frame has no sweep, or several, from it.
        """
        if canonical_lidar is None:
            frames = [
                Frame(r.frame_id, r.sweep_id, (r.sweep_id,), r.reference_timestamp_ns)
                for r in self.rows
            ]
            return sorted(
                frames, key=lambda f: (f.reference_timestamp_ns, f.reference_sweep_id)
            )

        groups: dict[int, list[ProcessedSweepMeta]] = {}
        frames = []
        for r in self.rows:
            if r.frame_id is None:
                frames.append(
                    Frame(None, r.sweep_id, (r.sweep_id,), r.reference_timestamp_ns)
                )
            else:
                groups.setdefault(r.frame_id, []).append(r)
        for frame_id, rows in groups.items():
            anchors = [r for r in rows if r.lidar_id == canonical_lidar]
            if len(anchors) != 1:
                raise CanonicalLidarError(
                    f"frame {frame_id} has {len(anchors)} sweeps from canonical "
                    f"LiDAR {canonical_lidar!r} (LiDARs "
                    f"{sorted(r.lidar_id for r in rows)}); lidar_preprocessing's "
                    "frame_sync.canonical_lidar differs from this config"
                )
            ref = anchors[0]
            frames.append(
                Frame(
                    frame_id,
                    ref.sweep_id,
                    tuple(sorted(r.sweep_id for r in rows)),
                    ref.reference_timestamp_ns,
                )
            )
        return sorted(
            frames, key=lambda f: (f.reference_timestamp_ns, f.reference_sweep_id)
        )

    def world(self, sweep_id: int) -> WorldSweep:
        """KeyError when the sweep isn't a valid row; FileNotFoundError when
        its world NPZ is missing."""
        return read_world(self._by_id[sweep_id].world_path)

    def world_and_dynamic_mask(self, sweep_id: int) -> tuple[WorldSweep, np.ndarray]:
        """The world sweep and its index-aligned dynamic mask."""
        meta = self._by_id[sweep_id]
        sweep = read_world(meta.world_path)
        return sweep, read_dynamic_mask(meta.dynamic_mask_path, n_points=sweep.n_points)
