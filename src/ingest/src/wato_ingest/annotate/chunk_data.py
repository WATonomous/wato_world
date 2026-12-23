"""What the annotator's views draw for one chunk: frames, points, images,
camera geometry and the possible-miss suggestions.

Everything goes to the browser relative to the chunk's origin (its first
valid ego position, rounded to the metre), so float32 coordinates keep
millimetre precision however far the bag's world frame reaches. What is sent
per frame is kept small, since the browser is usually at the far end of an
SSH tunnel: points packed to 8 bytes each, camera thumbnails scaled down.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from PIL import Image

from wato_common import provenance
from wato_common.artifact_store import (
    calibration_path,
    chunks_index_path,
    detections_3d_path,
    frame_index_path,
    lidar_proc_index_path,
    local_path,
    poses_path,
    proposals_path,
    refined_labels_path,
)
from wato_common.artifacts import detections_3d, proposals, refined_labels
from wato_common.artifacts.calibration import Calibration
from wato_common.artifacts.frame_index import FrameIndex
from wato_common.artifacts.lidar_sweeps import Frame, ProcessedSweeps
from wato_common.chunk_spans import owned_windows
from wato_common.eval.motion import MAX_NET_DISPLACEMENT_M, MAX_SPEED_MPS
from wato_common.io.parquet_io import read_rows
from wato_common.pose_lookup import PoseLookup

from wato_ingest.annotate import store as label_store
from wato_ingest.annotate.classes import CLASSES

# Detector boxes below this score are never offered (the UI's slider starts
# higher); BEVFusion writes 200 a frame, most near zero.
MIN_DETECTOR_SCORE = 0.05
GROUND_BIT = 1
DYNAMIC_BIT = 2
# Points go to the browser as int16 steps of POINT_STEP_M from the ego: 1 cm,
# below the LiDAR's own noise, reaching POINT_RANGE_M.
POINT_STEP_M = 0.01
POINT_RANGE_M = 32767 * POINT_STEP_M
# Thumbnail widths are rounded to this step (bounds the server's cache).
THUMB_STEP_PX = 80
THUMB_CACHE = 4096


def pack_points(
    xyz: np.ndarray,
    intensity: np.ndarray,
    flags: np.ndarray,
    offset: Optional[np.ndarray] = None,
) -> bytes:
    """ChunkData.points' encoding (the page's unpackPoints reads it): float32
    offset (3,), uint32 N, int16 (N, 3) steps of POINT_STEP_M from the
    offset, uint8 (N,) intensity clipped to 0-255, uint8 (N,) flags. Points
    beyond POINT_RANGE_M of the offset on any axis are left out."""
    offset = np.round(np.zeros(3) if offset is None else np.asarray(offset), 2)
    q = np.round((np.asarray(xyz, np.float64) - offset) / POINT_STEP_M)
    keep = (np.abs(q) <= 32767).all(axis=1)
    return b"".join(
        [
            offset.astype(np.float32).tobytes(),
            np.uint32(int(keep.sum())).tobytes(),
            q[keep].astype(np.int16).tobytes(),
            np.clip(np.round(np.asarray(intensity)[keep]), 0, 255)
            .astype(np.uint8)
            .tobytes(),
            np.asarray(flags, np.uint8)[keep].tobytes(),
        ]
    )


class ChunkChangedError(RuntimeError):
    """A served file changed on disk after the server started, so what the
    server holds in memory (poses, camera pairing) is of another ingest."""


def _stat(path: str) -> Optional[tuple[int, int]]:
    """A file's (size, mtime in ns); None when it isn't there."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def data_version(
    what: Iterable[object], stats: dict[str, Optional[tuple[int, int]]]
) -> str:
    """A name for the data the page is sent: it changes whenever what it
    identifies, or any file's path, size or modification time, does. Browsers
    keep frames and images for a day by address, and the address holds this,
    so another clip, or this one re-ingested, is never read from the last
    one's cache."""
    h = hashlib.sha256(repr(tuple(what)).encode())
    for path in sorted(stats):
        h.update(repr((path, stats[path])).encode())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class FrameInfo:
    frame: Frame
    owned: bool
    world_T_ego: Optional[np.ndarray]  # None in an untrusted pose stretch


def _yaw(m: np.ndarray) -> float:
    return math.atan2(m[1, 0], m[0, 0])


class ChunkData:
    def __init__(self, bag_id: str, chunk_id: str, canonical_lidar: Optional[str]):
        self.bag_id, self.chunk_id = bag_id, chunk_id
        self.canonical_lidar = canonical_lidar
        self.sweeps = ProcessedSweeps.load(bag_id, chunk_id)
        lidars = sorted({r.lidar_id for r in self.sweeps.rows})
        if canonical_lidar is None and len(lidars) > 1:
            raise ValueError(
                f"chunk {chunk_id} has LiDARs {lidars}: pass --canonical-lidar "
                "(lidar_preprocessing's frame_sync.canonical_lidar)"
            )
        poses = PoseLookup.load(bag_id, chunk_id)
        lo, hi = owned_windows(read_rows(chunks_index_path(bag_id)))[chunk_id]
        self.frames: list[FrameInfo] = []
        for f in self.sweeps.frames(canonical_lidar):
            pose = poses.at(f.reference_timestamp_ns)
            m = pose.world_T_ego if pose.valid else None
            owned = m is not None and lo <= f.reference_timestamp_ns < hi
            self.frames.append(FrameInfo(f, owned, m))
        valid = [fi for fi in self.frames if fi.world_T_ego is not None]
        if not valid:
            raise ValueError(f"chunk {chunk_id}: no frame has a valid pose")
        self.origin = tuple(float(round(v)) for v in valid[0].world_T_ego[:3, 3])
        self.frame_index = FrameIndex.load(bag_id, chunk_id)
        self.calib = Calibration.load(bag_id)
        self._detections = self._load_detections()
        self._proposals = self._load_proposals()
        # The files each request reads, as they were when the rest was loaded.
        self._live = {p: _stat(p) for p in self._live_files()}
        self.version = self._version()
        self._thumbs: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._thumbs_lock = threading.Lock()  # request threads share the cache

    # --------------------------------------------------------------- version
    def _live_files(self) -> set[str]:
        out = set()
        for i, fi in enumerate(self.frames):
            for sid in fi.frame.sweep_ids:
                out.update(self._sweep_files(sid))
            out.update(
                cf.image_path
                for cf in self.frame_index.for_sweep(fi.frame.reference_sweep_id)
            )
        return out

    def _sweep_files(self, sweep_id: int) -> list[str]:
        row = self.sweeps.get(sweep_id)
        uris = (row.world_path, row.dynamic_mask_path)
        return [local_path(uri) for uri in uris if uri]

    def _version(self) -> str:
        bag, chunk = self.bag_id, self.chunk_id
        tables = [
            calibration_path(bag),
            poses_path(bag, chunk),
            frame_index_path(bag, chunk),
            lidar_proc_index_path(bag, chunk),
            detections_3d_path(bag, chunk),
            proposals_path(bag, chunk),
        ]
        stats = {p: _stat(p) for p in map(local_path, tables)}
        # This file packs what is sent, so a release that changes it is new
        # data too.
        code = (
            provenance.environment()["git_commit"],
            provenance.file_sha256(os.path.abspath(__file__)),
        )
        return data_version(
            (bag, chunk, self.canonical_lidar, *code), {**stats, **self._live}
        )

    def _check_unchanged(self, paths: Iterable[str]) -> None:
        for p in paths:
            if _stat(p) != self._live[p]:
                raise ChunkChangedError(
                    f"{p} changed since the annotator started: restart it, then "
                    "reload the page"
                )

    # ------------------------------------------------------------------ meta
    def _rel(self, m: np.ndarray) -> list[float]:
        r = np.array(m, dtype=np.float64, copy=True)
        r[:3, 3] -= self.origin
        return r.reshape(-1).tolist()

    def meta(self) -> dict:
        frames = []
        t0 = self.frames[0].frame.reference_timestamp_ns
        for i, fi in enumerate(self.frames):
            m = fi.world_T_ego
            frames.append(
                dict(
                    i=i,
                    sweep_id=fi.frame.reference_sweep_id,
                    t_ns=str(fi.frame.reference_timestamp_ns),
                    t_rel=(fi.frame.reference_timestamp_ns - t0) * 1e-9,
                    owned=fi.owned,
                    pose_valid=m is not None,
                    ego=None if m is None else [*(m[:3, 3] - self.origin), _yaw(m)],
                )
            )
        cameras = []
        for cam_id in sorted(self.calib.cameras):
            cam = self.calib.camera(cam_id)
            if cam.ego_T_cam is None:
                continue
            model = cam.model
            width, height = cam.width, cam.height
            if width is None or height is None:
                # Boxes project in the stored image's pixels; the browser
                # may only have its thumbnail, so it needs the real size.
                shots = self.frame_index.by_camera().get(cam_id) or []
                if shots:
                    with Image.open(shots[0].image_path) as im:
                        width, height = im.size
            cameras.append(
                dict(
                    cam_id=cam_id,
                    width=width,
                    height=height,
                    K=np.asarray(model.K).reshape(-1).tolist(),
                    distortion=list(model.distortion),
                    distortion_model=model.distortion_model,
                    ego_T_cam=np.asarray(cam.ego_T_cam).reshape(-1).tolist(),
                )
            )
        return dict(
            bag_id=self.bag_id,
            chunk_id=self.chunk_id,
            version=self.version,
            canonical_lidar=self.canonical_lidar,
            origin=list(self.origin),
            frames=frames,
            cameras=cameras,
            classes=[
                dict(
                    name=c.name, cls=c.cls, color=c.color, size=list(c.size), key=c.key
                )
                for c in CLASSES
            ],
            statuses=list(label_store.STATUSES),
            exported_statuses=list(label_store.EXPORTED),
            motion_rule=dict(
                max_net_m=MAX_NET_DISPLACEMENT_M, max_speed_mps=MAX_SPEED_MPS
            ),
            has_detector=bool(self._detections),
            has_proposals=bool(self._proposals),
        )

    def store_frames(self) -> list[tuple[int, int, bool]]:
        return [
            (fi.frame.reference_sweep_id, fi.frame.reference_timestamp_ns, fi.owned)
            for fi in self.frames
        ]

    def drafts(self) -> tuple[list, Optional[dict]]:
        """refined_labels rows (all chunks; new_store keeps this chunk's owned
        rows) and where they came from; ([], None) when there are none."""
        if not refined_labels.exists(self.bag_id):
            return [], None
        path = local_path(refined_labels_path(self.bag_id))
        rows = refined_labels.read(self.bag_id)
        return rows, dict(
            source="refined_labels",
            path=path,
            mtime_ns=os.stat(path).st_mtime_ns,
            rows=sum(r.chunk_id == self.chunk_id and r.owned for r in rows),
        )

    # ---------------------------------------------------------------- points
    def points(self, i: int) -> bytes:
        """The frame's points, packed small for a remote browser (8 bytes a
        point instead of 20): a header of float32 x, y, z (the offset,
        relative to the origin) and uint32 N, then int16 (N, 3) centimetres
        from the offset, uint8 (N,) intensity (clipped to 0-255), uint8 (N,)
        flags (GROUND_BIT, DYNAMIC_BIT: Step B's dynamic mask). The offset is
        the frame's ego position; points over POINT_RANGE_M from it along
        any axis are left out (no LiDAR here reaches that far)."""
        xyz, inten, flags = [], [], []
        for sid in self.frames[i].frame.sweep_ids:
            self._check_unchanged(self._sweep_files(sid))
            try:
                w, dyn = self.sweeps.world_and_dynamic_mask(sid)
            except (FileNotFoundError, ValueError):
                w, dyn = self.sweeps.world(sid), None
            xyz.append(np.column_stack([w.x, w.y, w.z]) - self.origin)
            inten.append(
                w.intensity if w.intensity is not None else np.zeros(w.n_points)
            )
            f = np.zeros(w.n_points, np.uint8)
            if w.ground_mask is not None:
                f |= np.where(w.ground_mask, GROUND_BIT, 0).astype(np.uint8)
            if dyn is not None:
                f |= np.where(dyn, DYNAMIC_BIT, 0).astype(np.uint8)
            flags.append(f)
        if not xyz:
            return pack_points(np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.uint8))
        p = np.concatenate(xyz)
        m = self.frames[i].world_T_ego
        offset = (m[:3, 3] - self.origin) if m is not None else p.mean(axis=0)
        return pack_points(p, np.concatenate(inten), np.concatenate(flags), offset)

    # ---------------------------------------------------------------- images
    def images(self, i: int) -> list[dict]:
        out = []
        for cf in self.frame_index.for_sweep(self.frames[i].frame.reference_sweep_id):
            out.append(
                dict(
                    cam_id=cf.cam_id,
                    t_ns=str(cf.timestamp_ns),
                    dt_ms=(
                        cf.timestamp_ns - self.frames[i].frame.reference_timestamp_ns
                    )
                    * 1e-6,
                    world_T_ego=None
                    if cf.world_T_ego is None
                    else self._rel(cf.world_T_ego),
                    # Relative, like every path the page uses: it may be
                    # served under a prefix.
                    url=f"api/image/{self.version}/{i}/{cf.cam_id}",
                )
            )
        return sorted(out, key=lambda d: d["cam_id"])

    def image_path(self, i: int, cam_id: str) -> Optional[str]:
        for cf in self.frame_index.for_sweep(self.frames[i].frame.reference_sweep_id):
            if cf.cam_id == cam_id:
                self._check_unchanged([cf.image_path])
                return cf.image_path
        return None

    def thumbnail(self, path: str, width: int) -> bytes:
        """The image scaled to width (rounded up to THUMB_STEP_PX, at most
        the image's own) as a JPEG; kept for the next request."""
        width = max(THUMB_STEP_PX, -(-width // THUMB_STEP_PX) * THUMB_STEP_PX)
        key = (path, width)
        with self._thumbs_lock:
            if key in self._thumbs:
                self._thumbs.move_to_end(key)
                return self._thumbs[key]
        with Image.open(path) as im:
            im.draft("RGB", (width, width))  # JPEG: decode at 1/2, 1/4 … scale
            im = im.convert("RGB")
            if im.width > width:
                im = im.resize((width, round(im.height * width / im.width)))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=75)
        data = buf.getvalue()
        with self._thumbs_lock:
            self._thumbs[key] = data
            while len(self._thumbs) > THUMB_CACHE:
                self._thumbs.popitem(last=False)
        return data

    # ----------------------------------------------------------- suggestions
    def _load_detections(self) -> dict[int, list[dict]]:
        if not detections_3d.exists(self.bag_id, self.chunk_id):
            return {}
        _, dets = detections_3d.read(self.bag_id, self.chunk_id)
        out: dict[int, list[dict]] = defaultdict(list)
        for d in dets:
            if d.score < MIN_DETECTOR_SCORE:
                continue
            out[d.sweep_id].append(
                dict(
                    id=f"det:{d.detection_id}",
                    kind="detector",
                    cls=d.cls,
                    score=float(d.score),
                    box=self._box(d),
                )
            )
        return out

    def _load_proposals(self) -> dict[int, list[dict]]:
        if not proposals.exists(self.bag_id, self.chunk_id):
            return {}
        out: dict[int, list[dict]] = defaultdict(list)
        for p in proposals.fused(proposals.read(self.bag_id, self.chunk_id)):
            out[p.sweep_id].append(
                dict(
                    id=f"prop:{p.proposal_id}",
                    kind="proposal",
                    cls=p.cls,
                    score=float(p.score),
                    box=self._box(p),
                    lidar_points=p.lidar_point_count,
                    verified=p.lidar_verified,
                )
            )
        return out

    def _box(self, b) -> dict:
        return dict(
            x=b.cx - self.origin[0],
            y=b.cy - self.origin[1],
            z=b.cz - self.origin[2],
            l=b.l,
            w=b.w,
            h=b.h,
            yaw=b.heading,
        )

    def frame_bundle(self, i: int) -> bytes:
        """Everything a frame needs in one response (each request costs a
        round trip through the tunnel): uint32 length of a JSON {images,
        suggestions}, the JSON (UTF-8, space-padded to a multiple of 4 bytes
        so what follows stays aligned), then points()."""
        js = json.dumps(
            dict(images=self.images(i), suggestions=self.suggestions(i)),
            separators=(",", ":"),
        ).encode()
        js += b" " * (-len(js) % 4)
        return np.uint32(len(js)).tobytes() + js + self.points(i)

    def suggestions(self, i: int) -> list[dict]:
        sid = self.frames[i].frame.reference_sweep_id
        return self._detections.get(sid, []) + self._proposals.get(sid, [])
