"""The annotator stopped on one clip and started on another at the same
address: a browser's day-long cache and its open pages must not mix the two."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from wato_common.artifact_store import (
    calibration_path,
    camera_image_path,
    chunks_index_path,
    lidar_proc_dir,
    lidar_proc_index_path,
    local_path,
    poses_path,
)
from wato_common.artifacts import frame_index, lidar_sweeps
from wato_common.io.parquet_io import write_table
from wato_common.schemas import (
    CHUNK_SCHEMA,
    POSES_SCHEMA,
    PROCESSED_SWEEPS_SCHEMA,
    FrameIndexRow,
    ProcessedSweepMeta,
)
from wato_ingest.annotate import server
from wato_ingest.annotate import store as label_store

BAG, CAM = "bag", "cam_front"
SWEEPS = (3, 4)  # the same ids in every chunk: sweep_id restarts per chunk
S = 1_000_000_000


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _write_poses(chunk: str, x: float) -> None:
    k = int(chunk)
    rows = [
        dict(
            bag_id=BAG,
            chunk_id=chunk,
            timestamp_ns=(100 * k + t) * S,
            x=x + 0.1 * t,
            y=0.0,
            z=0.0,
            qx=0.0,
            qy=0.0,
            qz=0.0,
            qw=1.0,
            world_T_ego_flat=np.eye(4).flatten().tolist(),
            source="/odom",
            valid=True,
            interval_drop_reason=None,
        )
        for t in range(6)
    ]
    write_table(rows, POSES_SCHEMA, poses_path(BAG, chunk))


def _write_chunk(chunk: str, x: float) -> None:
    """Two frames of one LiDAR and one camera, everything at world x."""
    k = int(chunk)
    _write_poses(chunk, x)
    proc, frames = [], []
    for n, sid in enumerate(SWEEPS):
        t = (100 * k + 1 + n) * S
        for d in (
            lidar_proc_dir(BAG, chunk),
            os.path.dirname(camera_image_path(BAG, chunk, CAM, n, "png")),
        ):
            os.makedirs(local_path(d), exist_ok=True)
        world = lidar_sweeps.write_world(
            BAG,
            chunk,
            sid,
            lidar_sweeps.WorldSweep(
                x=np.full(4, x + 5.0),
                y=np.arange(4.0),
                z=np.zeros(4),
                origin=np.array([x, 0.0, 2.0]),
                intensity=np.full(4, 10.0 * k),
                ring=None,
                ground_mask=np.zeros(4, bool),
            ),
        )
        mask = lidar_sweeps.write_dynamic_mask(BAG, chunk, sid, np.zeros(4, bool))
        proc.append(
            ProcessedSweepMeta(
                bag_id=BAG,
                chunk_id=chunk,
                sweep_id=sid,
                lidar_id="lidar_cc",
                reference_timestamp_ns=t,
                n_points_total=4,
                n_points_static=4,
                n_points_dynamic=0,
                n_points_ground=0,
                world_path=world,
                dynamic_mask_path=mask,
                has_intensity=True,
                deskewed=True,
                frame_id=n,
                valid=True,
            ).model_dump()
        )
        img = local_path(camera_image_path(BAG, chunk, CAM, n, "png"))
        Image.new("RGB", (64, 48), (90 * k, 0, 0)).save(img)
        frames.append(
            FrameIndexRow(
                frame_id=f"{sid}_{CAM}",
                bag_id=BAG,
                chunk_id=chunk,
                sweep_id=sid,
                lidar_id="lidar_cc",
                lidar_path="",
                reference_timestamp_ns=t,
                cam_id=CAM,
                image_path=img,
                camera_seq=n,
                camera_timestamp_ns=t,
                valid_camera=True,
                valid_pose=True,
            )
        )
    write_table(proc, PROCESSED_SWEEPS_SCHEMA, lidar_proc_index_path(BAG, chunk))
    frame_index.write(BAG, chunk, frames)


@pytest.fixture
def bag(artifact_root):
    for k, x in ((1, 100.0), (2, 900.0)):
        _write_chunk(f"{k:04d}", x)
    write_table(
        [
            dict(
                bag_id=BAG,
                chunk_id=f"{k:04d}",
                t_start_ns=100 * k * S,
                t_end_ns=(100 * k + 5) * S,
                t_overlap_start_ns=100 * k * S,
                t_overlap_end_ns=(100 * k + 5) * S,
            )
            for k in (1, 2)
        ],
        CHUNK_SCHEMA,
        chunks_index_path(BAG),
    )
    with open(local_path(calibration_path(BAG)), "w", encoding="utf-8") as fh:
        json.dump({"cameras": {}, "lidars": {}}, fh)


class Browser:
    """What of a page and its browser matters here: the cache, by address."""

    def __init__(self, app: server.Annotator, base: str, cache: dict):
        self.app, self.base, self.cache = app, base, cache

    def request(self, path: str, body=None) -> tuple[int, bytes]:
        if body is None and path in self.cache:
            return 200, self.cache[path]
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(self.base + path, data) as r:
                out = r.read()
                if "immutable" in (r.headers["Cache-Control"] or ""):
                    self.cache[path] = out
                return r.status, out
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def meta(self) -> dict:
        return json.loads(self.request("/api/meta")[1])

    def frame(self, meta: dict, i: int = 0) -> tuple[dict, bytes]:
        status, buf = self.request(f"/api/frame/{meta['version']}/{i}")
        assert status == 200
        n = int(np.frombuffer(buf, np.uint32, 1)[0])
        return json.loads(buf[4 : 4 + n]), buf[4 + n :]


@contextmanager
def serving(chunk: str, cache: dict):
    app = server.Annotator(BAG, chunk, "lidar_cc")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server._handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield Browser(app, f"http://127.0.0.1:{httpd.server_address[1]}", cache)
    finally:
        httpd.shutdown()
        httpd.server_close()


def _object(oid: str) -> dict:
    return {
        "objects": {
            oid: dict(
                cls_name="car",
                size=[4.5, 1.9, 1.6],
                motion_override=None,
                origin="manual",
                front_unverified=False,
            )
        },
        "boxes": {
            str(SWEEPS[0]): {
                oid: dict(
                    x=1.0,
                    y=0.0,
                    z=0.8,
                    yaw=0.0,
                    status="edited",
                    visibility=None,
                    unsure=False,
                    note="",
                )
            }
        },
    }


def test_another_clip_is_not_read_from_the_cache(bag):
    cache: dict = {}
    with serving("0001", cache) as b:
        meta = b.meta()
        js1, points1 = b.frame(meta)
        image1 = b.request("/" + js1["images"][0]["url"])[1]
        n = len(cache)
        b.frame(meta)
        assert len(cache) == n == 2  # still cached for as long as it is the same
    with serving("0002", cache) as b:
        js2, points2 = b.frame(b.meta())
        image2 = b.request("/" + js2["images"][0]["url"])[1]
    assert points2 != points1
    assert image2 != image1


def test_the_same_clip_keeps_its_addresses_until_its_poses_change(bag):
    cache: dict = {}
    with serving("0001", cache) as b:
        first = b.meta()
        js1, _ = b.frame(first)
    with serving("0001", cache) as b:
        assert b.meta()["clip"] == first["clip"]  # a restart: pages go on
    _write_poses("0001", 100.25)
    with serving("0001", cache) as b:
        js2, _ = b.frame(b.meta())
    pose = "world_T_ego"
    assert js2["images"][0][pose][3] == pytest.approx(js1["images"][0][pose][3] + 0.25)


def test_a_file_replaced_under_a_running_server_is_refused(bag):
    with serving("0001", {}) as b:
        meta = b.meta()
        _write_chunk("0001", 300.0)
        status, err = b.request(f"/api/frame/{meta['version']}/0")
    assert status == 409 and b"restart" in err


@pytest.mark.parametrize("after", ["another chunk", "a new store"])
def test_a_page_open_on_the_old_clip_cannot_change_the_new_labels(bag, after):
    with serving("0001", {}) as b:
        old = b.meta()
        ids = json.loads(b.request(f"/api/session?clip={old['clip']}", {})[1])["ids"]
    chunk = "0002"
    if after == "a new store":
        chunk = "0001"
        os.remove(label_store.store_path(BAG, chunk))
    with serving(chunk, {}) as b:
        clip = b.meta()["clip"]
        # The other clip's page has made the same ids, so nothing in the patch
        # itself says it is of another clip.
        b.request(f"/api/session?clip={clip}", {})
        before = json.dumps(b.app.store)
        patch = _object(str(ids[0]))
        for given in (f"?clip={old['clip']}", ""):  # "": a page from before this
            for path, body in (
                ("/api/labels/patch", patch),
                ("/api/claim", {"oids": [str(ids[0])]}),
                ("/api/session", {}),
                ("/api/ids", {}),
                ("/api/export", {}),
                ("/api/labels", None),
            ):
                status, err = b.request(path + given, body)
                assert status == 409, path
                assert chunk.encode() in err and b"Reload" in err
            sep = "&" if given else "?"
            assert b.request(f"/api/changes{given}{sep}since=0")[0] == 409
        assert json.dumps(b.app.store) == before
        assert b.request(f"/api/labels/patch?clip={clip}", patch)[0] == 200
        assert b.app.store["boxes"]
