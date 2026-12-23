"""The camera's outline of a tracked object: where its mask starts and ends
across the image.

An outline is one image of one track frame: the two planes through the camera
that touch the object, one along its mask's left edge and one along its right.
estimate.py asks its box to touch both. Unlike a LiDAR return, an edge is where
the object ends whether or not its far side is lit, so it is the third opinion
on how long an object is, beside the detector's box and the returns (noise.py).

Only a mask that shows both of the object's own edges is one:

- neither edge at the image's border;
- no other masklet's mask against either edge: one of the two hides the other
  there, and the edge may be the neighbour's;
- the mask in one piece, but for specks: a pole or a tree across an object
  splits it, and may as well cover its end.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.masklets import read_mask
from wato_common.artifacts.tracks import TrackFrame
from wato_common.geometry import CameraModel
from wato_label_refinement.views import Chunk

# A tracker leaves a few pixels free between two masks that touch.
_NEAR_PX = 6
# Of the mask's pixels, in its largest piece.
_ONE_PIECE = 0.95


@dataclass(frozen=True)
class Outline:
    cam_id: str
    dt: float  # s, the image's time less the frame's
    origin: np.ndarray  # (3,) the camera, world
    # (2, 3) unit normals of the left and right edges' planes, world, each
    # away from the object: normals @ (p - origin) <= 0 for its every point p.
    normals: np.ndarray


def edges(
    mask: np.ndarray, others: Iterable[np.ndarray]
) -> tuple[float, float, float] | None:
    """(left edge, right edge, middle row) of a (H, W) mask in pixels, or None
    where it doesn't show both of the object's own edges (module docstring)."""
    from scipy import ndimage

    ys, xs = np.nonzero(mask)
    if not xs.size:
        return None
    y0, x0 = ys.min(), xs.min()
    pieces, n = ndimage.label(mask[y0 : ys.max() + 1, x0 : xs.max() + 1])
    if n > 1:
        size = np.bincount(pieces.ravel())[1:]
        if size.max() < _ONE_PIECE * size.sum():
            return None
        ys, xs = np.nonzero(pieces == 1 + size.argmax())
        ys, xs = ys + y0, xs + x0
    u0, u1 = int(xs.min()), int(xs.max())
    if u0 <= 1 or u1 >= mask.shape[1] - 2:
        return None
    rows = slice(int(ys.min()), int(ys.max()) + 1)
    for o in others:
        band = o[rows]
        if (
            band[:, max(u0 - _NEAR_PX, 0) : u0].any()
            or band[:, u1 + 1 : u1 + 1 + _NEAR_PX].any()
        ):
            return None
    # A pixel's centre is its integer coordinate (the shared projector's).
    return u0 - 0.5, u1 + 0.5, (rows.start + rows.stop - 1) / 2


def tangents(
    model: CameraModel, left: float, right: float, row: float, world_R_cam: np.ndarray
) -> np.ndarray:
    """Outline.normals of two image columns, at a row."""
    out = []
    for u, away in ((left, -1.0), (right, 1.0)):
        up, down, beyond = model.rays(
            np.array([[u, row - 10], [u, row + 10], [u + 10 * away, row]], float)
        )
        n = np.cross(up, down)
        out.append(n / np.linalg.norm(n) * np.sign(n @ beyond))
    return np.array(out) @ world_R_cam.T


def _image(args) -> list[tuple[int, tuple[float, float, float]]]:
    """One image's edges(), of each (key, masklet ids) in it."""
    bag_id, chunk_id, seq, wanted, present = args
    masks = {m: read_mask(bag_id, chunk_id, m, seq) for m in present}
    out = []
    for key, ids in wanted:
        e = edges(
            np.logical_or.reduce([masks[m] for m in ids]),
            [m for i, m in masks.items() if i not in ids],
        )
        if e is not None:
            out.append((key, e))
    return out


def find(
    bag_id: str,
    lines: dict[str, list[TrackFrame]],
    chunks: dict[str, Chunk],
    calib: Calibration,
    map_: Callable = map,
) -> dict[str, list[tuple[int, Outline]]]:
    """{track: [(index into its frames, outline), ...]} in frame order."""
    views, images = [], defaultdict(list)
    for tid, frames in lines.items():
        for k, f in enumerate(frames):
            ch = chunks[f.chunk_id]
            mine = [ch.by_id[m] for m in f.supporting_masklet_ids if m in ch.by_id]
            for cf in ch.frame_index.for_sweep(f.sweep_id):
                ids = tuple(
                    r.masklet_id
                    for r in mine
                    if r.cam_id == cf.cam_id and cf.camera_seq in r.frames_present
                )
                if cf.world_T_ego is None or not ids:
                    continue
                images[(f.chunk_id, cf.cam_id, cf.camera_seq)].append((len(views), ids))
                views.append((tid, k, f, cf))
    jobs = [
        (
            bag_id,
            cid,
            seq,
            wanted,
            [r.masklet_id for r in chunks[cid].masklets.at(cam_id, seq)],
        )
        for (cid, cam_id, seq), wanted in images.items()
    ]
    out: dict[str, list[tuple[int, Outline]]] = defaultdict(list)
    for key, (left, right, row) in sorted(
        (x for found in map_(_image, jobs) for x in found), key=lambda x: x[0]
    ):
        tid, k, f, cf = views[key]
        cam = calib.camera(cf.cam_id)
        world_T_cam = cf.world_T_ego @ cam.ego_T_cam
        out[tid].append(
            (
                k,
                Outline(
                    cf.cam_id,
                    (cf.timestamp_ns - f.reference_timestamp_ns) * 1e-9,
                    world_T_cam[:3, 3],
                    tangents(cam.model, left, right, row, world_T_cam[:3, :3]),
                ),
            )
        )
    return dict(out)
