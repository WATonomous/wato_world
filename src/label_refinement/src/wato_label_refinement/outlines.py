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

What stands in front of an end has no mask of its own when it is a bush, a sign
or a post, but the scanner sees it: returns just beyond the edge, at the
vehicle's heights and nearer than its own (`covered`). The vehicle then reaches
at least that far, and the edge says no more.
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
from wato_common.schemas import Box3D
from wato_common.sensor_model import SensorModel
from wato_label_refinement.views import Chunk

# A tracker leaves a few pixels free between two masks that touch.
_NEAR_PX = 6
# Of the mask's pixels, in its largest piece.
_ONE_PIECE = 0.95


@dataclass(frozen=True)
class Beside:
    """One sweep's returns just beyond an outline's edges, within one azimuth
    step of its scanner, that aren't on the vehicle's observed box."""

    edge: np.ndarray  # (M,) 0 left, 1 right
    range_m: np.ndarray  # (M,) horizontal, from the camera
    slope: np.ndarray  # (M,) rise per metre of it
    scanner: SensorModel


@dataclass(frozen=True)
class Outline:
    cam_id: str
    dt: float  # s, the image's time less the frame's
    origin: np.ndarray  # (3,) the camera, world
    # (2, 3) unit normals of the left and right edges' planes, world, each
    # away from the object: normals @ (p - origin) <= 0 for its every point p.
    normals: np.ndarray
    beside: tuple[Beside, ...] = ()


def beside(o: Outline, xyz: np.ndarray, box: Box3D, scanner: SensorModel) -> Beside:
    """Of a sweep's returns xyz (N, 3) that aren't on the vehicle in this box."""
    ray = xyz - o.origin
    ray = ray[ray[:, :2] @ (np.array([box.cx, box.cy]) - o.origin[:2]) > 0]
    beyond = ray @ o.normals.T
    step = np.sin(np.radians(scanner.azimuth_res_deg))
    m = beyond > 0
    m &= beyond <= step * np.linalg.norm(ray, axis=1)[:, None]
    row, edge = np.nonzero(m)
    range_m = np.hypot(ray[row, 0], ray[row, 1])
    return Beside(edge, range_m, ray[row, 2] / range_m, scanner)


def covered(
    o: Outline, own: np.ndarray, box: Box3D, velocity: np.ndarray
) -> np.ndarray:
    """(2,) bool: whether something nearer than the vehicle stands at the left
    and at the right edge: at least half of the returns beyond it, at the
    vehicle's heights. own: (M, 3) its own returns' x, y and time (s, less the
    frame's stamp)."""
    out = np.zeros(2, bool)
    if not len(own) or not o.beside:
        return out
    at = own[:, :2] + (o.dt - own[:, 2:]) * velocity - o.origin[:2]
    range_m = np.hypot(*at.T)
    ray = np.column_stack([at, np.full(len(at), box.cz - o.origin[2])])
    ray /= np.linalg.norm(ray, axis=1)[:, None]
    angle = np.arcsin(np.clip(ray @ o.normals.T, -1, 1))
    step = np.radians(max(b.scanner.azimuth_res_deg for b in o.beside))
    for e in (0, 1):
        # Where the vehicle's own returns are, at that edge.
        r = range_m[angle[:, e] >= angle[:, e].max() - step].min()
        low, high = (box.cz + s * box.h / 2 - o.origin[2] for s in (-1, 1))
        nearer = every = 0
        for b in o.beside:
            m = (b.edge == e) & (b.slope * r > low) & (b.slope * r < high)
            every += int(m.sum())
            nearer += int((b.range_m[m] < r - b.scanner.range_sigma_m).sum())
        out[e] = nearer > 0 and 2 * nearer >= every
    return out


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
