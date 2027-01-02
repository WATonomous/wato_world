"""Helpers for boxing one object's LiDAR points.

Shared by proposal_generation (boxes around lifted instances and Step F
clusters) and label_refinement (one box from a parked track's points over
every frame).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import cKDTree

from wato_common.artifacts.ground import GroundGrid
from wato_common.schemas import Box3D

# Mean box size (length, width, height; metres) of each class on nuScenes:
# CenterPoint's anchor sizes, which are within 1 % of the
# statistical_box_size OpenBox (NeurIPS 2025) sizes and gates its lifted
# boxes with (boxgen/configs/waymo.yaml at 987df20). One table for every
# stage that needs a class's size: label_refinement's SLF prior and
# ClassSizeGate.
CLASS_MEAN_SIZE_M: dict[str, tuple[float, float, float]] = {
    "car": (4.63, 1.97, 1.74),
    "truck": (6.94, 2.51, 2.84),
    "bus": (11.19, 2.94, 3.47),
    "pedestrian": (0.73, 0.67, 1.77),
    "bicycle": (1.70, 0.60, 1.28),
    "motorcycle": (2.11, 0.77, 1.47),
}

# Which kind of thing each class names: DetZero's class groups (Waymo's Vehicle /
# Pedestrian / Cyclist) over this pipeline's taxonomy. Classes of one kind are
# opinions about one object: a pickup is a car to one camera and a truck to the
# next. One table for lifting, fusion and the evals.
CLASS_GROUP: dict[str, str] = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "pedestrian": "pedestrian",
    "bicycle": "two_wheeler",
    "motorcycle": "two_wheeler",
}


def same_kind(a: str, b: str) -> bool:
    """Whether two classes can be two opinions about one object. Kinds never
    mix: a person in front of a car covers the same points and is another
    object. So is a person on a bicycle, in one frame: nothing there tells a
    rider from someone beside it. Over a whole track it shows, and tracking
    joins the two (wato_tracking/riders.py). A class without a group is a kind
    of its own."""
    return CLASS_GROUP.get(a, a) == CLASS_GROUP.get(b, b)


class ClassSizeGate(BaseModel):
    """OpenBox's too-large gate (NeurIPS 2025; boxgen/openbox_boxgen/
    single_frame.py and deformable.py, ``too_big_ratio``): a box fit to one
    object's points whose length, width or height exceeds ``max_ratio`` times
    its class's mean is not that object, and OpenBox drops it. It catches a
    camera mask's support bled onto the wall or the row of cars behind it.

    Length is the box's longer BEV side and width the shorter, as OpenBox's
    fit turns its box until it is longer than wide. The gate is applied to
    the fit before its bottom is lowered to the ground, as OpenBox gates
    before it snaps the bottom. A box of no class, or of a class without a
    mean size, passes."""

    model_config = ConfigDict(extra="forbid")

    # OpenBox's too_big_ratio. null disables the gate.
    max_ratio: Optional[float] = Field(default=1.5, gt=0)
    class_size_m: dict[str, tuple[float, float, float]] = Field(
        default_factory=lambda: dict(CLASS_MEAN_SIZE_M)
    )

    def too_big(self, box: Box3D, cls: Optional[str]) -> bool:
        if self.max_ratio is None or cls is None:
            return False
        mean = self.class_size_m.get(cls)
        if mean is None:
            return False
        dims = (max(box.l, box.w), min(box.l, box.w), box.h)
        return any(d > self.max_ratio * m for d, m in zip(dims, mean))


def largest_group(xyz: np.ndarray, radius_m: float) -> np.ndarray:
    """Indices of the largest set of points chained within radius_m, on a tie
    the one with the lowest row.

    Each set grows from its lowest row: the points within the radius of those
    added last come next. No pair of points is listed: a truck beside a VLS-128
    has hundreds of millions within 2 m.
    """
    xyz = np.asarray(xyz, np.float64)
    left = np.arange(xyz.shape[0])
    best = left[:0]
    while len(left) > len(best):
        new, left = left[:1], left[1:]
        group = [new]
        while len(new) and len(left):
            near = cKDTree(xyz[new]).query(xyz[left])[1]
            d = xyz[left] - xyz[new[near]]
            within = (d * d).sum(axis=1) <= radius_m * radius_m
            new, left = left[within], left[~within]
            group.append(new)
        found = np.concatenate(group)
        if len(found) > len(best):
            best = found
    return np.sort(best)


def to_ground(box: Box3D, ground: Optional[GroundGrid]) -> Box3D:
    """The box with its bottom lowered to the ground under its centre.

    Object points rarely reach the road: lifted labels exclude Patchwork++
    ground, and Step F's boxes stop at its height floor (0.25 m on WATO), so
    wheels and feet are cut off. The bottom is never raised. No grid (Step C
    found no ground for the chunk): the box is unchanged.
    """
    if ground is None:
        return box
    ground_z = float(ground.height_at(np.array([[box.cx, box.cy]]))[0])
    top = box.cz + box.h / 2.0
    bottom = min(box.cz - box.h / 2.0, ground_z)
    return Box3D(
        cx=box.cx,
        cy=box.cy,
        cz=(top + bottom) / 2.0,
        w=box.w,
        l=box.l,
        h=top - bottom,
        heading=box.heading,
    )
