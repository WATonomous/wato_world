"""Measure each camera's tilt, pan and roll error from a processed recording.

    ./watod run semantic_lifting camera-angles --bag <bag_id>

Two measures, neither built from labels made with the angles under test:

- masks: the LiDAR returns of objects the detector boxed, moved to the image's
  time; the share of an object's returns inside its best mask.
- depth: per image, the correlation of the LiDAR's inverse depth with Depth
  Anything's at the projected pixels. depth_m is one scale and shift per image
  away from the network's output, so the angles it was fitted with don't matter.

The angles are fitted to the masks; both measures judge them on clips the fit
did not see. README, "Check camera angles", has the rules and what they find.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from itertools import combinations, groupby
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from wato_common.artifact_store import bag_root, calibration_path, local_path
from wato_common.artifacts import depth, detections_3d, masklets
from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.frame_index import FrameIndex
from wato_common.artifacts.lidar_sweeps import ProcessedSweeps
from wato_common.artifacts.masklets import MaskletIndex
from wato_common.chunk_spans import owned_windows
from wato_common.geometry import CameraModel
from wato_common.pose_lookup import PoseLookup
from wato_common.schemas import Box3D
from wato_common.tracking import MultiObjectTracker, points_in_box

from wato_semantic_lifting.io import load_chunks
from wato_semantic_lifting.projection import compute_cam_T_world, pixel_indices

log = logging.getLogger(__name__)

AXES = ("tilt", "pan", "roll")  # degrees about the camera's x, y, z
LATE = "late"  # the image's own time offset, fitted like an axis
CLASSES = {*detections_3d.CLASSES} - {"barrier", "traffic_cone"}
MIN_SCORE = 0.5
MIN_SEEN_S = 1.0  # a track shorter than this has no velocity to speak of
STEP_S = 0.2  # between the sweeps looked at
VIEWS_PER_OBJECT = 6  # per camera, spread over the time it is seen
POINTS_PER_VIEW, MIN_POINTS = 30, 10
IMAGES, IMAGE_SPACING_M, IMAGES_PER_BLOCK = 120, 2.0, 4
POINTS_PER_IMAGE, DEPTH_RANGE_M, DEPTH_LIMIT_M = 600, (2.0, 60.0), 249.0
SEARCH_DEG = 4.0  # farthest angle looked at
SLOWEST_TURN_S = 0.1  # a 10 Hz LiDAR
# Drawn again and again from a recording's 113-130 objects, 20 is where the 95%
# interval holds the full result about as often as it says (tilt 95%, pan 90%,
# roll 94%; at 10: 86, 88, 92). Half of them in each half of the recording.
MIN_OBJECTS = 20
RESAMPLES = 400


# --- The two measures. params: tilt, pan, roll (deg), then two time offsets (s):
# of the image against the poses, and of the returns against their sweep.


def rotation(angles) -> np.ndarray:
    """Q in cam_T_ego' = Q @ cam_T_ego."""
    return Rotation.from_euler("xyz", angles, degrees=True).as_matrix()


@dataclass
class Points:
    """LiDAR points in a camera's frame at the image's time, by view."""

    cam_id: str
    model: CameraModel
    size: np.ndarray  # (width, height)
    turn_s: float  # one LiDAR turn: the most a return's time can be off
    xyz: np.ndarray  # (N, 3)
    ego_rate: np.ndarray  # (N, 3) m/s in that frame, from the car's own motion
    object_rate: np.ndarray  # (N, 3) and from the object's
    view: np.ndarray  # (N,)
    unit: np.ndarray  # (views,) what is resampled: an object, a block of images
    half: np.ndarray  # (units,) 0 / 1: which half of the recording

    def __post_init__(self) -> None:
        self.n = np.bincount(self.unit, minlength=len(self.half)).astype(float)

    def project(self, params):
        xyz = self.xyz + params[3] * self.ego_rate + params[4] * self.object_rate
        q = xyz @ rotation(params[:3]).T
        uv, z, ok = self.model.project(q, np.eye(4), self.size)
        col, row = pixel_indices(np.nan_to_num(uv), *self.size)
        return col, row, z, ok

    def scores(self, params: np.ndarray) -> np.ndarray:
        """(k, units): each unit's sum over its views, for k parameter sets."""
        return np.stack(
            [
                np.bincount(self.unit, self.per_view(p), minlength=len(self.half))
                for p in params
            ]
        )

    @cached_property
    def coarse(self) -> np.ndarray:
        return self.scores(_COARSE)


@dataclass
class MaskPoints(Points):
    #: Per view: the crop's corner and, for every second pixel, which of the
    #: image's masks cover it (bit k: mask k).
    crops: list[tuple[int, int, np.ndarray]]

    def __post_init__(self) -> None:
        super().__post_init__()
        self.corner = np.array([(x, y) for x, y, _ in self.crops])
        self.shape = np.array([c.shape for _, _, c in self.crops])
        self.start = np.r_[0, np.cumsum(self.shape.prod(1))][:-1]
        self.pixels = np.concatenate([c.ravel() for _, _, c in self.crops])
        self.crops = []

    def per_view(self, params) -> np.ndarray:
        """Share of the view's returns inside its best mask."""
        col, row, _, ok = self.project(params)
        x, y = ((np.stack([col, row], 1) - self.corner[self.view]) // 2).T
        height, width = self.shape[self.view].T
        ok = ok & (x >= 0) & (y >= 0) & (x < width) & (y < height)
        at = np.where(ok, y * width + x, 0) + self.start[self.view]
        masks = np.where(ok, self.pixels[at], 0)
        best = np.zeros(len(self.unit))
        while masks.any():
            inside = np.bincount(self.view, masks & 1, minlength=len(best))
            best = np.maximum(best, inside)
            masks = masks >> 1
        return best / np.bincount(self.view, minlength=len(best))


@dataclass
class DepthPoints(Points):
    inverse: np.ndarray  # (views, H / 2, W / 2) 1 / depth, NaN = none

    def per_view(self, params) -> np.ndarray:
        """Correlation of the LiDAR's inverse depth with the image's."""
        col, row, z, ok = self.project(params)
        seen = self.inverse[self.view, row // 2, col // 2].astype(np.float64)
        ok = ok & np.isfinite(seen)
        n_views = len(self.unit)
        view, a, b = self.view[ok], 1.0 / z[ok], seen[ok]
        n = np.maximum(np.bincount(view, minlength=n_views), 1)

        def mean(x):
            return np.bincount(view, x, minlength=n_views) / n

        ma, mb = mean(a), mean(b)
        spread = (mean(a * a) - ma**2) * (mean(b * b) - mb**2)
        return (mean(a * b) - ma * mb) / np.sqrt(np.maximum(spread, 1e-18))


# --- Fitting.

_COARSE = np.stack(
    np.meshgrid(
        np.arange(-3.0, 3.1, 0.75),
        np.arange(-3.0, 3.1, 0.75),
        np.arange(-4.0, 4.1, 2.0),
        [0.0],
        [0.0],
        indexing="ij",
    ),
    -1,
).reshape(-1, 5)


def _peaks(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(b, d): where a quadratic through each column of Y (k, b) over the
    design X (k, d) in [-1, 1]^d is highest within that box."""
    d = X.shape[1]
    i, j = np.triu_indices(d)
    A = np.column_stack([np.ones(len(X)), X, X[:, i] * X[:, j]])
    c = np.linalg.lstsq(A, Y, rcond=None)[0]
    H = np.zeros((Y.shape[1], d, d))
    H[:, i, j] = c[1 + d :].T
    H = H + H.transpose(0, 2, 1)
    lam, vec = np.linalg.eigh(H)
    # A direction the score says nothing about (a time offset while the car
    # stands) must not decide the others: keep the form concave.
    lam = np.minimum(lam, -1e-2 * np.abs(lam).max(1, keepdims=True) - 1e-12)
    H = np.einsum("bij,bj,bkj->bik", vec, lam, vec)
    g = c[1 : 1 + d].T
    x = np.zeros_like(g)
    for _ in range(100):
        for k in range(d):
            slope = g[:, k] + np.einsum("bj,bj->b", H[:, k], x)
            x[:, k] = np.clip(x[:, k] - slope / H[:, k, k], -1, 1)
    return x


def fit(points: Points, free, weight) -> tuple[np.ndarray, np.ndarray]:
    """params (5,) at the best weighted mean score, and the (RESAMPLES, 5)
    refits on redrawn units. `free` names the axes that may move; the returns'
    own time offset always may."""
    rng = np.random.default_rng(0)
    use = [k for k, a in enumerate((*AXES, LATE)) if a in free] + [4]
    turn, W = points.turn_s, redraw(weight, RESAMPLES, rng)
    W = np.column_stack([weight, W])
    limit = np.array([SEARCH_DEG] * 3 + [turn] * 2)

    def peaks(box, density):
        X = np.zeros((density * len(use), 5))
        X[1:, use] = rng.uniform(-1, 1, (len(X) - 1, len(use)))
        Y = points.scores(centre + X * box) @ W / (points.n @ W)
        out = np.zeros((W.shape[1], 5))
        # The refits redraw the design too, a tenth of them at a time: where its
        # points fall moves a flat peak as much as which objects were seen.
        out[0, use] = _peaks(X[:, use], Y[:, :1])[0]
        for some in np.array_split(np.arange(1, len(out)), 10):
            drawn = rng.integers(0, len(X), len(X))
            out[np.ix_(some, use)] = _peaks(X[np.ix_(drawn, use)], Y[drawn][:, some])
        return out

    rows = (_COARSE[:, [k for k in range(3) if k not in use]] == 0).all(1)
    centre = _COARSE[rows][np.argmax(points.coarse[rows] @ weight)].copy()
    for radius in (1.5, 0.8):
        step = peaks(np.array([radius, radius, 1.5 * radius, turn, turn]), 12)[0]
        centre[:3] = np.clip(
            centre + step * np.array([radius, radius, 1.5 * radius, turn, turn]),
            -limit,
            limit,
        )[:3]
    # Two angles can make up for each other (on a camera that sees its objects
    # on one side, tilt and roll do): the score is then a long ridge, and a box
    # that ends on it would cut the interval short. Grow it until the refits
    # lie inside.
    box = np.array([0.5, 0.5, 0.75, turn / 2, turn / 2])
    for _ in range(12):
        steps = peaks(box, 80)
        found = np.clip(centre + steps * box, -limit, limit)
        cut = (np.abs(steps) > 0.95).mean(0) > 0.05
        cut[3:] = False
        if not cut.any() and (np.abs(found[0] - centre) < 0.7 * box).all():
            break
        centre, box = found[0], np.minimum(np.where(cut, 1.5, 1) * box, limit / 2)
    else:
        log.warning("%s: a fit did not settle in 12 rounds", points.cam_id)
    return found[0], found[1:]


def redraw(weight: np.ndarray, resamples: int, rng) -> np.ndarray:
    """(units, resamples): how often each unit is drawn, with replacement."""
    units = np.flatnonzero(weight)
    p = np.full(len(units), 1 / len(units))
    out = np.zeros((len(weight), resamples))
    out[units] = rng.multinomial(len(units), p, resamples).T
    return out


def interval(samples: np.ndarray) -> np.ndarray:
    return np.percentile(samples, [2.5, 97.5], axis=0)


def held_out_gain(points: Points, with_axis, without) -> tuple[float, float, float]:
    """Mean gain of one pair of fits over the other, each scored on the half
    it wasn't fitted on, and its 95% interval."""
    n, gain = points.n, np.zeros(len(points.n))
    for half in (0, 1):
        s = points.scores(np.stack([with_axis[1 - half], without[1 - half]]))
        gain += (s[0] - s[1]) * (points.half == half)
    W = redraw(np.ones(len(n)), RESAMPLES, np.random.default_rng(1))
    lo, hi = interval(gain @ W / (n @ W))
    return float(gain.sum() / n.sum()), float(lo), float(hi)


def measure(masks: MaskPoints, depths: Optional[DepthPoints]) -> dict:
    """One camera's result: the axes to change, and why the others stay."""
    everything = np.ones(len(masks.n))
    # Masks and depth maps are read at every second pixel.
    finest = np.degrees(2 / masks.model.K[0, 0])

    @lru_cache(maxsize=None)
    def half_fits(free: tuple):
        return [fit(masks, free, (masks.half == h).astype(float))[0] for h in (0, 1)]

    def gains(free: tuple, axis: str) -> dict:
        """What unseen clips lose when the rest is fitted again without `axis`."""
        fits = half_fits(free), half_fits(tuple(a for a in free if a != axis))
        measures = {"masks": masks, "depth maps": depths}
        return {k: held_out_gain(p, *fits) for k, p in measures.items() if p}

    # While the car drives, an image stamped late looks turned. Left free, that
    # offset trades with pan and blurs it; so it too must help on unseen clips.
    found = gains((*AXES, LATE), LATE).values()
    late = any(g[1] > 0 for g in found) and all(g[0] > 0 for g in found)
    extra = (LATE,) if late else ()

    def judge(free: tuple) -> tuple[float, dict]:
        """(masks' score, {axis: what speaks for and against it}) of the fit
        with only these axes free."""
        params, samples = fit(masks, (*free, *extra), everything)
        # An axis held at 0 isn't known to be 0, and the others make up for it:
        # an interval spans the fit with all three free as well.
        lo, hi = interval(samples)
        lo, hi = np.minimum(lo, all_free[0]), np.maximum(hi, all_free[1])
        lo_late, hi_late = interval(fit(masks, (*free, LATE), everything)[1])
        axes = {}
        for axis in free:
            k = AXES.index(axis)
            gain = gains((*free, *extra), axis)
            why = [
                f"no gain in the {m} of unseen clips"
                for m, g in gain.items()
                if g[1] <= 0
            ]
            if depths is None:
                why.append("no depth maps to check it")
            if abs(params[k]) < finest:
                why.append("less than two pixels")
            if lo[k] <= 0 <= hi[k]:
                why.append("interval includes 0")
            elif lo_late[k] <= 0 <= hi_late[k]:
                why.append("a late image would explain it as well")
            axes[axis] = {
                "angle": float(params[k]),
                "interval": [float(lo[k]), float(hi[k])],
                "interval_if_late": [float(lo_late[k]), float(hi_late[k])],
                "halves": [float(p[k]) for p in half_fits((*free, *extra))],
                "gain": gain,
                "why": why,
            }
        return masks.scores(params[None]).sum(), axes

    params, samples = fit(masks, (*AXES, *extra), everything)
    all_free = interval(samples)
    result: dict = {
        "axes": judge(AXES)[1],
        "change": {},
        "image_late_ms": 1e3 * float(params[3]) if late else None,
    }
    # Only an axis that holds while the others may move: alone, it could be
    # standing in for one of them. Of those, the most that hold together.
    able = [a for a in AXES if not result["axes"][a]["why"]]
    for size in range(len(able), 0, -1):
        judged = [judge(free) for free in combinations(able, size)]
        hold = [j for j in judged if not any(a["why"] for a in j[1].values())]
        if hold:
            axes = max(hold, key=lambda j: j[0])[1]
            result["axes"] |= axes
            result["change"] = {a: axes[a]["angle"] for a in axes}
            break
    if depths is not None:
        params, samples = fit(depths, (*AXES, *extra), np.ones(len(depths.n)))
        rows = np.column_stack([params, *interval(samples)])[:3].tolist()
        result["depth_alone"] = dict(zip(AXES, rows))
    return result


# --- Reading a recording.


def follow(detections: list) -> list[list]:
    """[(velocity (vx, vy), detection), ...] per object. `detections` are
    (time in s, Box3D, anything) rows."""
    tracker = MultiObjectTracker()
    tracks: dict[int, list] = {}
    rows = sorted(detections, key=lambda r: r[0])
    for t, group in groupby(rows, key=lambda r: r[0]):
        now = list(group)
        for k, row in zip(tracker.step(t, [r[1] for r in now]), now):
            tracks.setdefault(k, []).append(row)
    out = []
    for track in tracks.values():
        t = np.array([r[0] for r in track])
        if np.ptp(t) < MIN_SEEN_S:
            continue
        xy = np.array([(r[1].cx, r[1].cy) for r in track])
        out.append([(_velocity(t - r[0], xy), r[2]) for r in track])
    return out


def _velocity(dt: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """m/s: the slope of the places within half a second."""
    near = np.abs(dt) <= 0.5
    dt = dt[near] - dt[near].mean()
    return dt @ xy[near] / (dt @ dt) if np.ptp(dt) > 0.15 else np.zeros(2)


class _Clip:
    def __init__(self, bag_id: str, chunk_id: str, calib: Calibration):
        self.bag_id, self.chunk_id, self.calib = bag_id, chunk_id, calib
        self.frames = FrameIndex.load(bag_id, chunk_id)
        self.sweeps = ProcessedSweeps.load(bag_id, chunk_id)
        self.poses = PoseLookup.load(bag_id, chunk_id)
        has_masks = masklets.exists(bag_id, chunk_id)
        self.masks = MaskletIndex.load(bag_id, chunk_id) if has_masks else None
        self.has_depth = any(depth.count(bag_id, chunk_id, c) for c in calib.cameras)

    def place(self, frame, points, velocity=(0.0, 0.0), since_s=0.0):
        """World points in the camera at the image's time, `since_s` after
        their sweep, and how they move there with the car and with their own
        velocity; None without a trusted pose around the image."""
        ego_T_cam = self.calib.camera(frame.cam_id).ego_T_cam
        poses = [self.poses.at(frame.timestamp_ns + d) for d in (0, -(10**7), 10**7)]
        if not all(p.valid for p in poses):
            return None
        T, before, after = (
            compute_cam_T_world(p.world_T_ego, ego_T_cam) for p in poses
        )
        velocity = np.array([*velocity, 0.0])
        points = points + velocity * since_s
        rate = (after - before) / 0.02
        return (
            points @ T[:3, :3].T + T[:3, 3],
            points @ rate[:3, :3].T + rate[:3, 3],
            np.tile(T[:3, :3] @ velocity, (len(points), 1)),
        )

    def inner(self, cam_id: str, xyz: np.ndarray):
        """(pixels, which of the camera-frame points stay in the image however
        the search turns it)."""
        cal = self.calib.camera(cam_id)
        size = _image_size(cal)
        uv, _, ok = cal.model.project(xyz, np.eye(4), size)
        with np.errstate(invalid="ignore"):
            return uv, ok & (np.minimum(uv, size - uv) > _margin(cal)).all(1)

    def mask_view(self, frame, d, velocity, xyz, rng):
        """One object in one image: its placed returns and the masks near them."""
        records = self.masks.at(frame.cam_id, frame.camera_seq)
        points = xyz[points_in_box(xyz, _box(d))]
        if not records or len(points) < MIN_POINTS:
            return None
        points = rng.permutation(points)[:POINTS_PER_VIEW]
        since_s = (frame.timestamp_ns - d.reference_timestamp_ns) * 1e-9
        placed = self.place(frame, points, velocity, since_s)
        if placed is None:
            return None
        # A vehicle cut off by the image's edge has no mask past it.
        uv, ok = self.inner(frame.cam_id, placed[0])
        if not ok.all():
            return None
        pad = 1.5 * _margin(self.calib.camera(frame.cam_id))
        x0, y0 = np.maximum(uv.min(0) - pad, 0).astype(int)
        x1, y1 = (uv.max(0) + pad).astype(int)
        masks = self.read_masks(frame.cam_id, frame.camera_seq)
        near = [c for m in masks if (c := m[y0:y1:2, x0:x1:2]).any()]
        if len(near) > 64:  # one bit each
            log.warning("%s: %d masks near one object", frame.cam_id, len(near))
            near = sorted(near, key=np.count_nonzero)[-64:]
        crop = np.zeros(masks[0][y0:y1:2, x0:x1:2].shape, np.uint64)
        for k, m in enumerate(near):
            crop |= m.astype(np.uint64) << np.uint64(k)
        return *placed, (x0, y0, crop)

    @lru_cache(maxsize=1)
    def read_masks(self, cam_id: str, seq: int) -> list[np.ndarray]:
        return [self.masks.mask(r, seq) for r in self.masks.at(cam_id, seq)]

    def depth_view(self, frame, xyz, rng):
        """One image: static returns across it and its inverse depth."""
        placed = self.place(frame, xyz)
        if placed is None:
            return None
        z = placed[0][:, 2]
        ok = self.inner(frame.cam_id, placed[0])[1]
        at = np.flatnonzero(ok & (z > DEPTH_RANGE_M[0]) & (z < DEPTH_RANGE_M[1]))
        if len(at) < POINTS_PER_IMAGE / 2:
            return None
        read = depth.read_frame(
            self.bag_id, self.chunk_id, frame.cam_id, frame.camera_seq
        )
        if read is None:
            return None
        at = rng.permutation(at)[:POINTS_PER_IMAGE]
        d = read.depth_m[::2, ::2]
        good = (d > 0) & (d < DEPTH_LIMIT_M)
        inverse = np.where(good, 1 / np.where(good, d, 1), np.nan).astype(np.float16)
        return *(p[at] for p in placed), inverse


def _box(d) -> Box3D:
    return Box3D(cx=d.cx, cy=d.cy, cz=d.cz, w=d.w, l=d.l, h=d.h, heading=d.heading)


def _image_size(cal) -> np.ndarray:
    if cal.width is None or cal.height is None:
        raise ValueError(f"camera {cal.cam_id}: the calibration has no image size")
    return np.array([cal.width, cal.height])


def _margin(cal) -> int:
    """Pixels a point near the image centre moves over the search range."""
    return int(cal.K[0, 0] * np.tan(np.radians(SEARCH_DEG)))


def _spread(items: list, n: int) -> list:
    at = np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int)
    return [items[i] for i in at]


def collect(
    bag_id: str, calib: Calibration, chunk_ids: Optional[list[str]] = None
) -> dict[str, tuple[Optional[MaskPoints], Optional[DepthPoints]]]:
    """{camera: (its objects in the masks, its images with depth maps)}."""
    windows = owned_windows(load_chunks(bag_id))
    clips: dict[str, _Clip] = {}
    detections = []
    instants: list[tuple] = []  # (time in s, clip, sweep), STEP_S apart
    for c in sorted(chunk_ids or windows, key=lambda c: windows[c][0]):
        clips[c] = _Clip(bag_id, c, calib)
        lo, hi = windows[c]
        frames, found = detections_3d.read(bag_id, c)
        for f in sorted(frames, key=lambda f: f.reference_timestamp_ns):
            t = f.reference_timestamp_ns
            if lo <= t < hi and clips[c].sweeps.get(f.sweep_id) is not None:
                if not instants or t * 1e-9 - instants[-1][0] >= STEP_S:
                    instants.append((t * 1e-9, c, f.sweep_id))
        detections += [
            (d.reference_timestamp_ns * 1e-9, _box(d), (c, d))
            for d in found
            if d.cls in CLASSES
            and d.score >= MIN_SCORE
            and lo <= d.reference_timestamp_ns < hi
        ]
    # Every other clip is one half; a single clip is cut in the middle.
    middle = np.median([t for t, _, _ in instants])
    half = {
        (c, s): list(clips).index(c) % 2 if len(clips) > 1 else int(t >= middle)
        for t, c, s in instants
    }

    todo: dict[tuple, list] = {key: [] for key in half}
    objects = follow(detections)
    log.info("%d objects in %d clips", len(objects), len(clips))
    for k, track in enumerate(objects):
        views: dict[str, list] = {}
        for velocity, (c, d) in track:
            if (c, d.sweep_id) not in half or clips[c].masks is None:
                continue
            for f in clips[c].frames.for_sweep(d.sweep_id):
                placed = clips[c].place(f, np.array([[d.cx, d.cy, d.cz]]))
                if placed is not None and clips[c].inner(f.cam_id, placed[0])[1][0]:
                    views.setdefault(f.cam_id, []).append(
                        ((c, d.sweep_id), f, d, velocity)
                    )
        for seen in views.values():
            # An object belongs to one half of the recording.
            h = int(np.mean([half[v[0]] for v in seen]) > 0.5)
            for key, *view in _spread(
                [v for v in seen if half[v[0]] == h], VIEWS_PER_OBJECT
            ):
                todo[key].append(((k, h), *view))

    images = []  # sweeps whose images are compared with their depth maps
    last = np.full(3, np.inf)
    for t, c, s in instants:
        pose = clips[c].poses.at(int(t * 1e9))
        here = pose.world_T_ego[:3, 3]
        if clips[c].has_depth and pose.valid:
            if not np.linalg.norm(here - last) < IMAGE_SPACING_M:
                images.append((c, s))
                last = here
    images = _spread(images, IMAGES)
    block = {key: (i // IMAGES_PER_BLOCK, half[key]) for i, key in enumerate(images)}

    rng = np.random.default_rng(0)
    out: dict = {cam: ([], []) for cam in calib.cameras}
    for key, wanted in todo.items():
        if not wanted and key not in block:
            continue
        clip = clips[key[0]]
        world, dynamic = clip.sweeps.world_and_dynamic_mask(key[1])
        solid = np.ones(world.n_points, bool)
        if world.ground_mask is not None:
            solid = ~world.ground_mask
        xyz = world.xyz[solid]
        for unit, frame, d, velocity in sorted(wanted, key=lambda w: w[1].cam_id):
            view = clip.mask_view(frame, d, velocity, xyz, rng)
            if view is not None:
                out[frame.cam_id][0].append((unit, *view))
        for frame in clip.frames.for_sweep(key[1]) if key in block else ():
            view = clip.depth_view(frame, xyz[~dynamic[solid]], rng)
            if view is not None:
                out[frame.cam_id][1].append((block[key], *view))
    turn_s = _turn_s(clip.sweeps)
    return {
        cam: tuple(
            kind(
                cam, calib.camera(cam).model, _image_size(calib.camera(cam)), turn_s, *v
            )
            if (v := _stack(views))
            else None
            for kind, views in zip((MaskPoints, DepthPoints), out.pop(cam))
        )
        for cam in list(out)
    }


def _turn_s(sweeps: ProcessedSweeps) -> float:
    """Seconds between one LiDAR's sweeps."""
    first = sweeps.rows[0].lidar_id
    times = [r.reference_timestamp_ns for r in sweeps.rows if r.lidar_id == first]
    return min(float(np.median(np.diff(np.sort(times)))) * 1e-9, SLOWEST_TURN_S)


def _stack(views: list):
    """((unit, half), points, rates, rates, picture) views -> Points' arrays."""
    if not views:
        return None
    units, *arrays, pictures = zip(*views)
    keys = sorted(set(units))
    return (
        *(np.concatenate(a) for a in arrays),
        np.repeat(np.arange(len(views)), [len(a) for a in arrays[0]]),
        np.array([keys.index(u) for u in units]),
        np.array([h for _, h in keys]),
        pictures if isinstance(pictures[0], tuple) else np.stack(pictures),
    )


# --- The command.


def run(
    bag_id: str,
    calibration_file: Optional[str] = None,
    chunk_ids: Optional[list[str]] = None,
    out_dir: Optional[str] = None,
    workers: Optional[int] = None,
) -> dict:
    """Score a calibration (the recording's own by default); write
    camera_angles.json and, if anything is to change, calibration_candidate.json."""
    source = Path(calibration_file or local_path(calibration_path(bag_id)))
    raw = source.read_bytes()
    calib = Calibration.from_dict(json.loads(raw), source=str(source))
    out = Path(out_dir or Path(local_path(bag_root(bag_id))) / "camera_angles")
    report = {
        "bag_id": bag_id,
        "chunks": chunk_ids or "all",
        "calibration": {
            "file": str(source),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "version": calib.version,
        },
        "cameras": {},
    }
    points = collect(bag_id, calib, chunk_ids)
    results = report["cameras"]
    # Spawned, not forked: numpy's threads don't survive a fork. One math thread
    # each: the cameras already share the processors.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    workers = workers or len(os.sched_getaffinity(0))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(points)), context) as pool:
        jobs = {}
        for cam in list(points):
            masks, depths = points.pop(cam)
            sides = [0, 0] if masks is None else np.bincount(masks.half, minlength=2)
            results[cam] = {"objects": [int(n) for n in sides], "change": {}}
            if min(sides) < MIN_OBJECTS / 2:
                results[cam]["not_enough"] = (
                    f"{sum(sides)} objects ({sides[0]} + {sides[1]} in the two "
                    f"halves); needs {MIN_OBJECTS // 2} in each"
                )
                continue
            if depths is not None and len(set(depths.half)) < 2:
                depths = None
            jobs[cam] = pool.submit(measure, masks, depths)
        for cam, result in results.items():
            if cam in jobs:
                result.update(jobs[cam].result())
            for line in _lines(cam, result):
                log.info(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera_angles.json").write_text(json.dumps(report, indent=2) + "\n")
    candidate = out / "calibration_candidate.json"
    candidate.unlink(missing_ok=True)
    changes = {c: r["change"] for c, r in report["cameras"].items() if r["change"]}
    if changes:
        turned = apply(calib, changes, report)
        candidate.write_text(json.dumps(turned.to_dict(), indent=2) + "\n")
        log.info("wrote %s", candidate)
    else:
        log.info("no change recommended")
    log.info("wrote %s", out / "camera_angles.json")
    return report


def apply(calib: Calibration, changes: dict, report: dict) -> Calibration:
    """The calibration with only the given cameras turned."""
    cameras = dict(calib.cameras)
    for cam, change in changes.items():
        ego_T_cam = cameras[cam].ego_T_cam.copy()
        ego_T_cam[:3, :3] @= rotation([change.get(a, 0.0) for a in AXES]).T
        cameras[cam] = replace(cameras[cam], ego_T_cam=ego_T_cam)
    note = (
        f"camera-angles on {report['bag_id']} turned these cameras, degrees about "
        f"the camera's x/y/z (tilt/pan/roll), cam_T_ego' = R cam_T_ego: "
        f"{json.dumps(changes)}; the rest is {report['calibration']['version']!r} "
        f"(sha256 {report['calibration']['sha256']})"
    )
    checks = dict(calib.checks)
    checks["notes"] = "; ".join(filter(None, [checks.get("notes"), note]))
    version = f"{calib.version}+camera_angles"
    return replace(calib, cameras=cameras, checks=checks, version=version)


def _lines(cam: str, result: dict):
    if "not_enough" in result:
        yield f"{cam}: not enough: {result['not_enough']}"
        return
    a, b = result["objects"]
    yield f"{cam}: {a} + {b} objects"
    for axis in AXES:
        change = result["change"].get(axis)
        c = result["axes"][axis]
        lo, hi = c["interval"]
        text = (
            f"  {axis:4s} {c['angle']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            f"  halves {c['halves'][0]:+.2f} / {c['halves'][1]:+.2f}"
        )
        if "depth_alone" in result:
            text += "  depth maps alone {:+.2f} [{:+.2f}, {:+.2f}]".format(
                *result["depth_alone"][axis]
            )
        why = ", ".join(c["why"]) or "doesn't hold without the others"
        yield text + (
            f"  CHANGE {change:+.2f}" if change is not None else f"  stays: {why}"
        )
