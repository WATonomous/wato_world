"""Is what the camera's mask shows where its LiDAR returns are?

A mask's returns are only candidates for the object: they are whatever its
rays hit first, the car or the hedge in front of a car no beam reached.
verification.py asks one half of the question, whether they are a distinct
thing inside the mask. A strip of hedge under a parked car's windows is one.
The other half is asked here, in the image that shows most of the mask: which
box, seen by the camera, is the mask's? A box is when its rectangle in the
image matches the mask's at IoU > 0.5 (how Find n' Propagate, ECCV 2024,
scores a 3D box against a 2D one, at PASCAL VOC's threshold for one object).

- the detector's, whatever it scored, is its opinion of which returns are the
  object. When that box shares the lifted box's returns (fusion.py's rule for
  one object) they are; when it lies elsewhere on the same rays, they are not;
- with no detector box for the mask, the box on the returns must be the
  mask's itself. The hedge's leaves the car above it out.

The verdict (mask_agrees) says whether the frame is evidence that the object
exists: tracking's confirmation counts it. It does not say the box is bad. A
real car's box on a few returns often misses its mask, so a track that is
confirmed still takes its geometry from every lidar_verified frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.frame_index import CameraFrame, FrameIndex
from wato_common.artifacts.lidar_sweeps import Frame
from wato_common.artifacts.masklets import MaskletIndex
from wato_common.geometry import CameraModel, invert_se3, project_with_depth
from wato_common.schemas import Box3D
from wato_common.tracking import box_corners_3d
from wato_proposal_generation.boxes import SourceBox, box_of
from wato_proposal_generation.config import FusionConfig
from wato_proposal_generation.fusion import shares_points

HERE = "here"
ELSEWHERE = "elsewhere"


@dataclass(frozen=True)
class Sight:
    iou: float  # of the lifted box's rectangle and the mask's
    detector: Optional[str]  # HERE, ELSEWHERE, or None: it has no box for it

    def on_object(self, min_iou: float) -> bool:
        if self.detector is not None:
            return self.detector == HERE
        return self.iou > min_iou


def rectangle(
    box: Box3D, model: CameraModel, cam_T_world: np.ndarray, size: tuple[int, int]
) -> Optional[np.ndarray]:
    """(u0, v0, u1, v1) of the box in a (W, H) image, clipped to it; None when
    part of it is behind the camera or none of it is in the image."""
    uv, z = project_with_depth(box_corners_3d(box), model, cam_T_world)
    if not (z > 0.1).all():
        return None
    lo, hi = np.clip(uv.min(0), 0, size), np.clip(uv.max(0), 0, size)
    return np.r_[lo, hi] if (hi > lo).all() else None


def _iou(a: Optional[np.ndarray], b: np.ndarray) -> float:
    if a is None:
        return 0.0
    shared = np.prod(
        np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None)
    )
    area = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])
    return float(shared / (area - shared))


def judge(
    mask: np.ndarray,
    lifted: SourceBox,
    detected: Sequence[SourceBox],
    model: CameraModel,
    cam_T_world: np.ndarray,
    fusion: FusionConfig,
    min_iou: float,
) -> Sight:
    """One image's: mask (H, W), a lifted box and the frame's detector boxes."""
    vs, us = np.nonzero(mask)
    size = (mask.shape[1], mask.shape[0])
    seen = np.array([us.min(), vs.min(), us.max() + 1, vs.max() + 1], float)

    def iou(b: SourceBox) -> float:
        return _iou(rectangle(box_of(b.proposal), model, cam_T_world, size), seen)

    found = None
    for d in detected:
        if iou(d) <= min_iou:
            continue
        if shares_points(lifted.members, d.members, fusion):
            found = HERE
            break
        found = ELSEWHERE
    return Sight(iou(lifted), found)


class Eyes:
    """A chunk's images and masks."""

    def __init__(self, bag_id: str, chunk_id: str):
        self.calib = Calibration.load(bag_id)
        self.frames = FrameIndex.load(bag_id, chunk_id)
        self.masklets = MaskletIndex.load(bag_id, chunk_id)
        self.by_id = {r.masklet_id: r for r in self.masklets.records}

    def _best(
        self, images: list[CameraFrame], masklet_ids: Sequence[str]
    ) -> Optional[tuple[CameraFrame, np.ndarray]]:
        """The image showing most of the instance, and its mask there."""
        best, out = 0, None
        for f in images:
            masks = [
                self.masklets.mask(r, f.camera_seq)
                for r in (self.by_id[m] for m in masklet_ids)
                if r.cam_id == f.cam_id and f.camera_seq in r.frames_present
            ]
            if not masks:
                continue
            mask = np.logical_or.reduce(masks)
            n = int(mask.sum())
            if n > best:
                best, out = n, (f, mask)
        return out

    def look(
        self,
        frame: Frame,
        lifts: list[SourceBox],
        detected: list[SourceBox],
        fusion: FusionConfig,
        min_iou: float,
    ) -> dict[str, Sight]:
        """{lifted row's proposal_id: Sight} of the frame's rows whose segment
        verified; one no posed image shows is left out."""
        images = {
            (f.cam_id, f.camera_seq): f
            for sweep_id in frame.sweep_ids
            for f in self.frames.for_sweep(sweep_id)
            if f.world_T_ego is not None
        }
        out = {}
        for b in lifts:
            if not b.proposal.lidar_verified:
                continue
            seen = self._best(list(images.values()), b.proposal.supporting_masklet_ids)
            if seen is None:
                continue
            f, mask = seen
            cam = self.calib.camera(f.cam_id)
            out[b.proposal.proposal_id] = judge(
                mask,
                b,
                detected,
                cam.model,
                invert_se3(f.world_T_ego @ cam.ego_T_cam),
                fusion,
                min_iou,
            )
        return out


def apply(
    lifts: list[SourceBox], sights: dict[str, Sight], min_iou: float
) -> list[SourceBox]:
    """The lifted rows with their mask_agrees."""
    out = []
    for b in lifts:
        s = sights.get(b.proposal.proposal_id)
        agrees = None if s is None else s.on_object(min_iou)
        out.append(replace(b, proposal=replace(b.proposal, mask_agrees=agrees)))
    return out
