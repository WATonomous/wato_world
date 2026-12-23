"""OpenBox's cleanup of a deformable object's support before its box is fit.

A pedestrian's or bicycle's mask is narrow, so the few returns that bleed past
its edge onto whatever is behind it are a large share of its support: a streak
of them along the ray boxed pedestrians 1.5-1.8 m long, which the size gate
then drops (docs/proposal_generation_measurements.md, "Size gate"). OpenBox
boxes these classes per frame (``DeformableBoxGen.process_instance``,
boxgen/openbox_boxgen/deformable.py) from the largest HDBSCAN cluster of the
instance's points, after statistical outlier removal, and only then applies
its too-large gate. This is that cleanup on the same algorithms: the
``hdbscan`` package OpenBox calls, and open3d's
``PointCloud.remove_statistical_outlier`` ported to scipy (it keeps the same
points as open3d 0.19 on 400 test clouds; open3d is not in this image).

A gated box OpenBox then extends to at least its class's mean size and stands
on the ground at the class's mean height (``gen_bbox``,
``boxes.refine_z_deform``): the cleaned support is the visible part of a
person, short of its head and feet and one side deep. Here the mean is the
least height, not the height: the box reaches its own highest return, since a
rider sits up to half a metre over a bicycle's mean. class_box does that
for every box fit to points under a deformable class (lifted, a
camera-classed Step F box, a lidar_mos + lifted pair: the size gate's scope),
and lowers any other box to the ground.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Optional

import hdbscan
import numpy as np
from scipy.spatial import cKDTree

from wato_common.artifacts.ground import GroundGrid
from wato_common.geometry.objects import CLASS_MEAN_SIZE_M, ClassSizeGate, to_ground
from wato_common.schemas import Box3D
from wato_common.tracking.boxes import bev_corners
from wato_proposal_generation.config import DeformableConfig


def statistical_inliers(
    xyz: np.ndarray, nb_neighbors: int, std_ratio: float
) -> np.ndarray:
    """Indices of the points of xyz (N, 3) that open3d's
    remove_statistical_outlier keeps.

    A point's score is its mean distance to its nb_neighbors nearest points,
    itself among them (open3d's KNN search returns the query point). A point
    is kept when its score is positive and below the cloud's mean score plus
    std_ratio standard deviations. As in open3d, the mean and the
    Bessel-corrected deviation sum only positive scores but divide by every
    point, so a point with only duplicates for neighbours (score 0) is
    dropped, and with nb_neighbors 1 every point is.
    """
    n = xyz.shape[0]
    if nb_neighbors < 1 or std_ratio <= 0:
        raise ValueError("nb_neighbors and std_ratio must be positive")
    if n == 0:
        return np.empty(0, np.int64)
    d, _ = cKDTree(xyz).query(xyz, k=nb_neighbors)
    score = d.reshape(n, -1).mean(axis=1)
    positive = score > 0
    mean = score[positive].sum() / n
    std = np.sqrt(((score[positive] - mean) ** 2).sum() / (n - 1)) if n > 1 else 0.0
    return np.flatnonzero(positive & (score < mean + std_ratio * std))


def cleanup(xyz: np.ndarray, cfg: DeformableConfig) -> np.ndarray:
    """Indices into xyz (N, 3) of the points OpenBox fits a deformable box to:
    the largest HDBSCAN cluster (from cfg.min_points_for_clustering points;
    a size tie goes to the lowest label), then its statistical inliers (from
    two points). Empty when HDBSCAN finds only noise."""
    xyz = np.asarray(xyz, np.float64)
    idx = np.arange(xyz.shape[0])
    if idx.size >= cfg.min_points_for_clustering:
        labels = (
            hdbscan.HDBSCAN(
                min_cluster_size=cfg.hdbscan.min_cluster_size,
                min_samples=cfg.hdbscan.min_samples,
                cluster_selection_epsilon=cfg.hdbscan.cluster_selection_epsilon,
            )
            .fit(xyz)
            .labels_
        )
        clustered = labels[labels != -1]
        if clustered.size == 0:
            return np.empty(0, np.int64)
        idx = idx[labels == np.argmax(np.bincount(clustered))]
    if idx.size > 1:
        idx = idx[
            statistical_inliers(
                xyz[idx],
                idx.size // cfg.outlier_neighbour_fraction,
                cfg.outlier_std_ratio,
            )
        ]
    return idx


def class_means(
    size_gate: Optional[ClassSizeGate],
) -> Mapping[str, tuple[float, float, float]]:
    """The class means the size gate judges by (OpenBox's one
    statistical_box_size feeds both its gate and this extension)."""
    return size_gate.class_size_m if size_gate is not None else CLASS_MEAN_SIZE_M


def extend_to_class_mean(
    box: Box3D, mean: tuple[float, float, float], ground: Optional[GroundGrid]
) -> Box3D:
    """OpenBox's deformable box from a fit (l >= w, as fit_bev_box returns
    it): length and width at least the class mean's (l, w) about its centre;
    then the bottom on the ground, and the height the class's mean or up to the
    fit's top, whichever is higher (OpenBox: the mean).

    Where no ground was seen under the box, its cell holds the nearest seen
    cell's height, right beside a kerb and wrong 25 m away. There the box is
    the mean's height around the fit, as near that ground as it can be.
    With no ground grid (OpenBox: no point around the box) the bottom stays."""
    lowest, top = box.cz - box.h / 2.0, box.cz + box.h / 2.0
    box = replace(box, l=max(box.l, mean[0]), w=max(box.w, mean[1]))
    if ground is None:
        bottom = lowest
    else:
        bottom = float(ground.height_at(np.array([[box.cx, box.cy]]))[0])
        if not ground.measured_under(bev_corners(box)):
            bottom = min(lowest, max(bottom, top - mean[2]))
    height = max(top - bottom, mean[2])
    return replace(box, cz=bottom + height / 2.0, h=height)


def class_box(
    fit: Box3D,
    cls: Optional[str],
    ground: Optional[GroundGrid],
    cfg: Optional[DeformableConfig],
    means: Mapping[str, tuple[float, float, float]],
) -> Box3D:
    """The box a source emits for a fit under ``cls``, after its size gate:
    a deformable class's extended to its mean (cfg.extend_to_class_mean),
    any other lowered to the ground (to_ground)."""
    mean = means.get(cls) if cls is not None else None
    if (
        cfg is None
        or not cfg.extend_to_class_mean
        or cls not in cfg.classes
        or mean is None
    ):
        return to_ground(fit, ground)
    return extend_to_class_mean(fit, mean, ground)
