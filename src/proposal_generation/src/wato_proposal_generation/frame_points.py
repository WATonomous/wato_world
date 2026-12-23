"""One frame's points that any proposal source can claim, as one table.

Every non-ground point enters, including returns neither lifting nor motion
labelled: scan-cluster refinement must be able to recover them. Each row keeps
its (sweep_id, point_index), the key both sources share for fusion. Ground is
excluded using each world sweep's stored Patchwork++ mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wato_common.artifacts import (
    ArtifactFormatError,
    lifted_candidates,
    lifted_labels,
    motion_proposals,
)
from wato_common.artifacts.lidar_sweeps import Frame, ProcessedSweeps


@dataclass(frozen=True)
class LiftedSeed:
    """One independent hypothesis, with camera confidence per original return."""

    point_indices: np.ndarray  # int64 (S,) into this frame's point table
    confidences: np.ndarray  # float32 (S,), aligned with point_indices


@dataclass(frozen=True)
class FramePoints:
    sweep_id: np.ndarray  # int64 (P,)
    point_index: np.ndarray  # int64 (P,) into the sweep's world NPZ
    xyz: np.ndarray  # float64 (P, 3) world frame
    instance_id: np.ndarray  # str (P,); "" = no lifted label
    cls: np.ndarray  # str (P,); "" = no lifted label
    confidence: np.ndarray  # float32 (P,); 0 = no lifted label
    cluster_id: np.ndarray  # int64 (P,); -1 = in no gated cluster
    # Sparse independent claims; a return may occur in several seeds. None is
    # only for callers constructing a frame from an exclusive label table.
    lifted_seeds: dict[str, LiftedSeed] | None = None
    # Each seeded instance's 2D box frustum (frame rows, every non-ground
    # return inside its masks' rectangles, visible or not), for LiDAR
    # verification. None for hand-built frames without one.
    lifted_frustums: dict[str, np.ndarray] | None = None

    def frustums(self) -> dict[str, np.ndarray]:
        if self.lifted_frustums is None:
            raise ValueError("this frame was built without lifted frustums")
        return self.lifted_frustums

    def seeds(self) -> dict[str, LiftedSeed]:
        if self.lifted_seeds is not None:
            return self.lifted_seeds
        return {
            str(iid): LiftedSeed(
                np.flatnonzero(self.instance_id == iid),
                self.confidence[self.instance_id == iid],
            )
            for iid in np.unique(self.instance_id[self.instance_id != ""])
        }

    @property
    def n(self) -> int:
        return int(self.sweep_id.shape[0])

    @classmethod
    def empty(cls) -> "FramePoints":
        return cls(
            sweep_id=np.zeros(0, np.int64),
            point_index=np.zeros(0, np.int64),
            xyz=np.zeros((0, 3)),
            instance_id=np.zeros(0, np.str_),
            cls=np.zeros(0, np.str_),
            confidence=np.zeros(0, np.float32),
            cluster_id=np.zeros(0, np.int64),
            lifted_seeds={},
            lifted_frustums={},
        )


class StaticNeighbours:
    """Other scans' static returns around a frame, for the verification
    bank's multi-frame clustering (CPD, Wu et al., CVPR 2024, Sec. 3.1: the
    2n+1 consecutive frames, the current one whole, moving points removed
    from the others).

    around(i) is every non-ground return outside Step B's dynamic mask
    (lidar_preprocessing's contract for excluding movers: `~mask` is trusted
    static) of the frames within half_window of frames[i] in the chunk's
    frame order, frames[i] itself left out. World sweeps already share one
    world frame. Frames are meant to be visited in order: a sweep is read
    once while its frame is in the window.

    With voxel_m > 0 the pooled returns are voxel-sampled first, one return
    per voxel_m cube (the last in sweep order), as CPD samples its pooled
    cloud before DBSCAN (voxel_sample). Only the neighbours are: the frame's
    own rows are each judged, so they stay whole."""

    def __init__(
        self,
        sweeps: ProcessedSweeps,
        frames: list[Frame],
        half_window: int,
        voxel_m: float = 0.0,
    ):
        if half_window < 0:
            raise ValueError("half_window must be >= 0")
        if not voxel_m >= 0:
            raise ValueError("voxel_m must be >= 0")
        self.sweeps = sweeps
        self.frames = frames
        self.half_window = half_window
        self.voxel_m = voxel_m
        self._cache: dict[int, np.ndarray] = {}

    def _static(self, sid: int) -> np.ndarray:
        if sid not in self._cache:
            world, dynamic = self.sweeps.world_and_dynamic_mask(sid)
            if world.ground_mask is None:
                raise ArtifactFormatError(
                    self.sweeps.get(sid).world_path,
                    "no ground_mask: multi-frame verification needs Patchwork++ "
                    "ground; re-run lidar_preprocessing",
                )
            self._cache[sid] = world.xyz[~world.ground_mask & ~dynamic]
        return self._cache[sid]

    def window(self, index: int) -> list[int]:
        """Indices into frames of index's neighbours, in order."""
        lo = max(0, index - self.half_window)
        hi = min(len(self.frames), index + self.half_window + 1)
        return [j for j in range(lo, hi) if j != index]

    def around(self, index: int) -> np.ndarray:
        """(M, 3) float64 world points of the neighbours' static returns."""
        window = self.window(index)
        keep = {s for j in window + [index] for s in self.frames[j].sweep_ids}
        for sid in [s for s in self._cache if s not in keep]:
            del self._cache[sid]
        parts = [self._static(s) for j in window for s in self.frames[j].sweep_ids]
        pooled = np.concatenate(parts) if parts else np.zeros((0, 3))
        return voxel_sample(pooled, self.voxel_m) if self.voxel_m > 0 else pooled


def voxel_sample(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    """One point per occupied voxel_m cube of a world-aligned grid, the last
    of its points in input order, kept in input order.

    CPD (Wu et al., CVPR 2024; code cpd/unsupervised_core/outline_utils.py
    voxel_sampling, 0.1 m on all three axes, the last point per voxel)
    samples the pooled frames this way before DBSCAN. A denser LiDAR then
    pools to the same surface density as a sparse one wherever its returns
    are closer together than the voxel, so the bank's size and DBSCAN's
    min_samples mean the same on every sensor: 11 VLS-128 scans pooled whole
    are ~1.6M returns and 3-6e9 neighbour pairs within the bank's largest
    radius."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    if len(xyz) == 0:
        return xyz
    cells = np.floor(xyz / voxel_m).astype(np.int64)
    cells -= cells.min(axis=0)
    dims = cells.max(axis=0) + 1
    key = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    # np.unique's index is a key's first occurrence: of the reversed keys,
    # the last.
    _, first_reversed = np.unique(key[::-1], return_index=True)
    keep = np.sort(len(key) - 1 - first_reversed)
    return xyz[keep]


def load(
    bag_id: str,
    chunk_id: str,
    frame: Frame,
    sweeps: ProcessedSweeps,
    gated_cluster_ids: np.ndarray,
) -> FramePoints:
    """All non-ground points and independent seeds, preserving sweep point keys.

    The exclusive labels remain a provisional diagnostic view. The pipeline
    rebuilds motion class evidence from accepted 3D owners; lifted proposals
    use retained candidates, including losing labels.
    Missing candidate files require rerunning lifting; owned labels cannot
    reconstruct their lost hypotheses.
    """
    parts: list[FramePoints] = []
    seed_parts: dict[str, list[LiftedSeed]] = {}
    frustum_parts: dict[str, list[np.ndarray]] = {}
    offset = 0
    for sid in frame.sweep_ids:
        meta = sweeps.get(sid)
        # Both artifacts index the world sweep; n_points_total is its size.
        n_points = meta.n_points_total
        labels = lifted_labels.read_sweep(bag_id, chunk_id, sid, n_points=n_points)
        candidates = lifted_candidates.read_sweep(
            bag_id, chunk_id, sid, n_points=n_points
        )
        clusters = motion_proposals.read_sweep(
            bag_id, chunk_id, sid, n_points=n_points
        ).cluster_id
        world = sweeps.world(sid)
        if world.n_points != n_points:
            raise ArtifactFormatError(
                meta.world_path,
                f"{world.n_points} points but lidar_proc_index says {n_points}",
            )
        if world.ground_mask is None:
            raise ArtifactFormatError(
                meta.world_path,
                "no ground_mask: scan refinement needs Patchwork++ ground; "
                "re-run lidar_preprocessing",
            )
        if (
            world.ground_mask[labels.point_indices].any()
            or world.ground_mask[candidates.point_indices].any()
            or world.ground_mask[candidates.frustum_point_indices].any()
        ):
            raise ArtifactFormatError(
                meta.world_path,
                "lifted labels include ground points; re-run semantic_lifting",
            )
        idx = np.flatnonzero(~world.ground_mask)
        if idx.size == 0:
            continue

        n = idx.size
        instance_id = np.full(n, "", dtype=labels.instance_ids.dtype)
        cls = np.full(n, "", dtype=labels.classes.dtype)
        confidence = np.zeros(n, np.float32)
        at = np.searchsorted(idx, labels.point_indices)
        instance_id[at] = labels.instance_ids
        cls[at] = labels.classes
        confidence[at] = labels.confidences
        for iid in np.unique(candidates.instance_ids):
            claimed = candidates.instance_ids == iid
            at = np.searchsorted(idx, candidates.point_indices[claimed])
            seed_parts.setdefault(str(iid), []).append(
                LiftedSeed(at + offset, candidates.confidences[claimed])
            )
        # Every instance's frustum in this sweep, even one with no seed here:
        # on a multi-sweep frame its other sweeps' frustum rows still count.
        for iid in np.unique(candidates.frustum_instance_ids):
            inside = candidates.frustum_instance_ids == iid
            at = np.searchsorted(idx, candidates.frustum_point_indices[inside])
            frustum_parts.setdefault(str(iid), []).append(at + offset)
        cluster_id = clusters[idx].astype(np.int64)
        cluster_id[~np.isin(cluster_id, gated_cluster_ids)] = -1
        parts.append(
            FramePoints(
                sweep_id=np.full(n, sid, np.int64),
                point_index=idx,
                xyz=world.xyz[idx],
                instance_id=instance_id,
                cls=cls,
                confidence=confidence,
                cluster_id=cluster_id,
            )
        )
        offset += n
    if not parts:
        return FramePoints.empty()
    return FramePoints(
        sweep_id=np.concatenate([p.sweep_id for p in parts]),
        point_index=np.concatenate([p.point_index for p in parts]),
        xyz=np.concatenate([p.xyz for p in parts]),
        instance_id=np.concatenate([p.instance_id for p in parts]),
        cls=np.concatenate([p.cls for p in parts]),
        confidence=np.concatenate([p.confidence for p in parts]),
        cluster_id=np.concatenate([p.cluster_id for p in parts]),
        lifted_seeds={
            iid: LiftedSeed(
                np.concatenate([p.point_indices for p in claims]),
                np.concatenate([p.confidences for p in claims]),
            )
            for iid, claims in seed_parts.items()
        },
        # Only instances seeded in the frame are ever verified.
        lifted_frustums={
            iid: np.concatenate(rows)
            for iid, rows in frustum_parts.items()
            if iid in seed_parts
        },
    )
