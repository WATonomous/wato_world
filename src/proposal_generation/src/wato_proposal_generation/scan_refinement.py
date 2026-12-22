"""SAL Appendix A.1: replace lifted seeds with best-IoU non-ground clusters.

The six-scale bank sees all frame points, independently of labels and motion.
Only IoU strictly above the threshold replaces a seed; otherwise its original
indices survive, including DBSCAN noise. Matching is independent per instance:
no union, class gate, expansion cap, or exclusive-cluster allocation is added.

SAL leaves min_samples, metric, backend, and ties unspecified. We use exact
Euclidean XYZ DBSCAN, counting self, with core-only expansion
(_dbscan_kernel: every radius from one neighbour pass). Input point order
resolves border ties; published scale order resolves equal mask IoUs.
See docs/research/sal_scan_cluster_refinement.md for these choices and the
adaptation from per-camera masks to this pipeline's merged instance labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wato_proposal_generation._dbscan_kernel import multiscale_dbscan
from wato_proposal_generation.config import ScanRefinementConfig


@dataclass(frozen=True)
class RefinedMask:
    seed_indices: np.ndarray
    point_indices: np.ndarray
    # Best candidate, even when its IoU fails the replacement threshold.
    radius_m: float | None
    cluster_id: int | None
    iou: float
    # replaced | iou_not_above_threshold | no_overlap | disabled; the separate
    # legacy adapter uses largest_group, never as a failed-match fallback.
    status: str


@dataclass(frozen=True)
class Scale:
    """One DBSCAN partition of the frame: labels per row (-1 noise) and the
    size of each cluster."""

    radius_m: float
    labels: np.ndarray
    sizes: np.ndarray


Bank = list[Scale]


def build_bank(xyz: np.ndarray, radii_m: tuple[float, ...], min_samples: int) -> Bank:
    """The frame's DBSCAN partitions, one per radius in the given order.

    xyz must contain the full NON-GROUND frame, in stable sweep/index order:
    refinement and verification both index it by frame row.
    """
    if not len(xyz):
        return []
    labels = multiscale_dbscan(xyz, radii_m, min_samples)
    return [
        Scale(radius, row, np.bincount(row[row >= 0]))
        for radius, row in zip(radii_m, labels)
    ]


def restrict(bank: Bank, n_rows: int) -> Bank:
    """A bank built on the frame's rows followed by other scans' points
    (CPD's multi-frame clustering), seen through the frame's own rows: each
    scale's labels for rows [0, n_rows) and each cluster's size counted over
    them. The other scans only decide which of the frame's returns belong
    together; matches and frustum shares are judged on the frame's returns,
    the only ones a seed or a frustum names. A cluster without a frame row
    keeps its id at size 0 and is never matched (no seed row holds it)."""
    out = []
    for scale in bank:
        if len(scale.labels) < n_rows:
            raise ValueError(
                f"bank labels {len(scale.labels)} rows, fewer than the frame's {n_rows}"
            )
        labels = scale.labels[:n_rows].copy()
        sizes = np.bincount(labels[labels >= 0], minlength=len(scale.sizes))
        out.append(Scale(scale.radius_m, labels, sizes))
    return out


def build_pooled_bank(
    xyz: np.ndarray,
    others: np.ndarray,
    radii_m: tuple[float, ...],
    min_samples: int,
) -> Bank:
    """CPD's multi-frame clustering: the bank of xyz (the frame's NON-GROUND
    rows) pooled with other scans' points, seen through xyz's rows
    (restrict)."""
    pooled = np.concatenate([xyz, np.asarray(others, np.float64).reshape(-1, 3)])
    return restrict(build_bank(pooled, radii_m, min_samples), len(xyz))


def best_match(seed: np.ndarray, scale: Scale) -> tuple[float, int | None]:
    """(IoU, cluster id) of the scale's cluster with the highest point-set IoU
    against the seed's rows; (0.0, None) when every seed row is noise. Equal
    IoUs keep the lower cluster id."""
    hits = scale.labels[seed]
    clusters, intersections = np.unique(hits[hits >= 0], return_counts=True)
    if not clusters.size:
        return 0.0, None
    ious = intersections / (len(seed) + scale.sizes[clusters] - intersections)
    k = int(np.argmax(ious))
    return float(ious[k]), int(clusters[k])


def refine(
    xyz: np.ndarray,
    seeds: dict[str, np.ndarray],
    cfg: ScanRefinementConfig,
    bank: Bank | None = None,
) -> dict[str, RefinedMask]:
    """Refine every nonempty instance against one bank, in shared row indices.

    xyz must contain the full NON-GROUND frame, in stable sweep/index order.
    All overlaps use original row indices; no downsampling or coordinate-based
    deduplication changes the IoU denominators. Empty/disabled banks retain
    original support. Disabling never substitutes the former radius filter.
    ``bank``, when given, is build_bank's for the same xyz and cfg (shared with
    verification); a disabled config ignores it.
    """
    if not seeds:
        return {}
    if not cfg.enabled:
        bank = []
    elif bank is None:
        bank = build_bank(xyz, cfg.radii_m, cfg.min_samples)

    out = {}
    for iid, seed in sorted(seeds.items()):
        best_iou = 0.0
        best_radius = None
        best_cluster = None
        best_labels = None
        for scale in bank:
            iou, cluster = best_match(seed, scale)
            if cluster is not None and iou > best_iou:
                best_iou = iou
                best_radius = scale.radius_m
                best_cluster = cluster
                best_labels = scale.labels
        replaced = best_labels is not None and best_iou > cfg.min_iou
        if replaced:
            indices = np.flatnonzero(best_labels == best_cluster)
            status = "replaced"
        else:
            indices = seed
            if not cfg.enabled:
                status = "disabled"
            elif best_labels is None:
                status = "no_overlap"
            else:
                status = "iou_not_above_threshold"
        out[str(iid)] = RefinedMask(
            seed, indices, best_radius, best_cluster, best_iou, status
        )
    return out
