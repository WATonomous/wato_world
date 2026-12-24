"""Per-camera-frame inputs to lifting, built once and shared across sweeps.

A camera frame is paired with every sweep it is nearest to (~4.9 sweeps per
frame on the 3-LiDAR WATO rig), so pooled depth is cached instead of being
re-read for every sweep. The masks are the chunk's, already without repeated
ones (duplicates.py), each kept as its bounding rectangle.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from wato_common.artifact_store import depth_2d_path, local_path
from wato_common.artifacts import ArtifactFormatError, depth
from wato_common.artifacts.frame_index import CameraFrame
from wato_semantic_lifting.visibility import pooled_occluder


@dataclass(frozen=True)
class MaskClaim:
    """One independent mask, stored in its own image-space bounding rectangle."""

    label: int  # masklet index in MaskletIndex.records
    x0: int
    y0: int
    pixels: np.ndarray  # cropped (h, w) bool, owns its storage

    @classmethod
    def from_mask(cls, label: int, mask: np.ndarray) -> "MaskClaim":
        rows = np.flatnonzero(mask.any(axis=1))
        if not rows.size:
            return cls(label, 0, 0, np.zeros((0, 0), bool))
        cols = np.flatnonzero(mask.any(axis=0))
        x0, y0 = int(cols[0]), int(rows[0])
        # Copy is essential: a slice would retain the dense image's backing
        # storage even when this object's rectangle is only a few pixels.
        pixels = mask[y0 : rows[-1] + 1, x0 : cols[-1] + 1].copy()
        return cls(label, x0, y0, pixels)

    def in_rect(self, ui: np.ndarray, vi: np.ndarray) -> np.ndarray:
        """Membership of the mask's bounding rectangle at image pixels: the 2D
        box frustum, holes and all. An empty mask's rectangle is empty."""
        u, v = ui - self.x0, vi - self.y0
        h, w = self.pixels.shape
        return (u >= 0) & (u < w) & (v >= 0) & (v < h)

    def sample(self, ui: np.ndarray, vi: np.ndarray) -> np.ndarray:
        """Mask membership at image pixels; outside the crop is background."""
        inside = self.in_rect(ui, vi)
        out = np.zeros(ui.shape, bool)
        out[inside] = self.pixels[vi[inside] - self.y0, ui[inside] - self.x0]
        return out

    def iou(self, other: "MaskClaim") -> float:
        """Pixel IoU of two masks of one image; 0 when both are empty."""
        x0, y0 = max(self.x0, other.x0), max(self.y0, other.y0)
        x1 = min(self.x0 + self.pixels.shape[1], other.x0 + other.pixels.shape[1])
        y1 = min(self.y0 + self.pixels.shape[0], other.y0 + other.pixels.shape[0])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        a, b = (
            m.pixels[y0 - m.y0 : y1 - m.y0, x0 - m.x0 : x1 - m.x0]
            for m in (self, other)
        )
        both = int(np.count_nonzero(a & b))
        either = np.count_nonzero(self.pixels) + np.count_nonzero(other.pixels) - both
        return both / either if either else 0.0


@dataclass(frozen=True)
class ImageMasks:
    """One image's masks, in table order."""

    shape: tuple[int, int]  # (H, W) of the image they were decoded from
    claims: tuple[MaskClaim, ...]


@dataclass(frozen=True)
class FrameData:
    occluder_m: np.ndarray  # (H, W) float32, visibility.pooled_occluder
    masks: tuple[MaskClaim, ...]

    @property
    def size(self) -> tuple[int, int]:
        """(W, H)."""
        return int(self.occluder_m.shape[1]), int(self.occluder_m.shape[0])


class FrameCache:
    """Least-recently-used cache of FrameData, keyed by (cam_id, camera_seq).

    Process sweeps in time order: a frame is reused only by sweeps close to
    it in time, so a few frames per camera suffice.
    """

    def __init__(
        self,
        bag_id: str,
        chunk_id: str,
        masks: Mapping[tuple[str, int], ImageMasks],
        *,
        neighborhood: int,
        max_frames: int,
    ):
        self.bag_id = bag_id
        self.chunk_id = chunk_id
        self.masks = masks  # (cam_id, camera_seq) -> its masks
        self.neighborhood = neighborhood
        self.max_frames = max_frames
        self._cache: OrderedDict[tuple[str, int], Optional[FrameData]] = OrderedDict()
        self.n_no_depth = 0  # distinct frames with masklets but no depth artifact

    def get(self, ref: CameraFrame) -> Optional[FrameData]:
        """The frame's data; None when it has no masklets (nothing to vote
        for) or no depth artifact (perception_2d's depth fit failed)."""
        key = (ref.cam_id, ref.camera_seq)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        data = self._load(ref)
        self._cache[key] = data
        if len(self._cache) > self.max_frames:
            self._cache.popitem(last=False)
        return data

    def _load(self, ref: CameraFrame) -> Optional[FrameData]:
        masks = self.masks.get((ref.cam_id, ref.camera_seq))
        if masks is None:
            return None
        frame = depth.read_frame(self.bag_id, self.chunk_id, ref.cam_id, ref.camera_seq)
        if frame is None:
            self.n_no_depth += 1
            return None
        if masks.shape != frame.depth_m.shape:
            raise ArtifactFormatError(
                local_path(
                    depth_2d_path(
                        self.bag_id, self.chunk_id, ref.cam_id, ref.camera_seq
                    )
                ),
                f"depth {frame.depth_m.shape} and mask {masks.shape} differ "
                f"for {ref.cam_id} frame {ref.camera_seq}",
            )
        return FrameData(
            occluder_m=pooled_occluder(frame.depth_m, self.neighborhood),
            masks=masks.claims,
        )
