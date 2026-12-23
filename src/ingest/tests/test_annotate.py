"""wato_ingest.annotate: the label store and its export to gt_boxes.

Runs without ROS (the annotator imports only wato_common).
"""

from __future__ import annotations

import copy
import json
import math
import threading
import urllib.error
import urllib.request
from collections import deque
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

import pytest

from wato_common.artifacts import gt_boxes
from wato_common.artifacts.refined_labels import RefinedBox
from wato_ingest.annotate import export, login, server, store
from wato_ingest.annotate.store import Actor, OwnershipError, StoreError

BAG, CHUNK = "bag", "0001"
ORIGIN = (100.0, 200.0, 10.0)
# (sweep_id, t_ns, owned): frame 0 belongs to the previous chunk.
FRAMES = [
    (10, 1_000_000_000, False),
    (11, 1_100_000_000, True),
    (12, 1_200_000_000, True),
    (13, 1_300_000_000, True),
]


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")


def _refined(track, sweep, x, chunk=CHUNK, owned=True, directed=True, cls="car"):
    return RefinedBox(
        track_id=track,
        chunk_id=chunk,
        sweep_id=sweep,
        reference_timestamp_ns=dict((s, t) for s, t, _ in FRAMES)[sweep],
        cx=x,
        cy=200.0,
        cz=10.8,
        w=1.9,
        l=4.5,
        h=1.6,
        heading=0.1,
        heading_directed=directed,
        cls=cls,
        motion_state="moving",
        size_source="percentile",
        confidence=1.0,
        owned=owned,
    )


def _store():
    rows = [
        _refined("0001-3", 10, 100.0),  # frame owned by the previous chunk: skipped
        _refined("0001-3", 11, 101.0),
        _refined("0001-3", 12, 102.0),
        _refined("0001-7", 12, 120.0, directed=False, cls=None),
        _refined("0000-9", 12, 130.0, chunk="0000"),  # another chunk's row
        _refined("0001-8", 13, 140.0, owned=False),  # not owned
    ]
    return store.new_store(BAG, CHUNK, "lidar_cc", FRAMES, rows, {"source": "test"})


def _box(x, status="edited", **kw):
    b = dict(
        x=x,
        y=0.0,
        z=0.8,
        yaw=0.0,
        status=status,
        visibility=None,
        unsure=False,
        note="",
    )
    b.update(kw)
    return b


def test_drafts_are_the_chunks_owned_rows_one_object_per_track():
    s = _store()
    assert set(s["objects"]) == {"1", "2"}
    assert s["objects"]["1"]["origin"] == "draft:0001-3"
    assert s["objects"]["2"] == dict(
        cls_name="other",
        size=[4.5, 1.9, 1.6],
        motion_override=None,
        origin="draft:0001-7",
        front_unverified=True,
        owner=None,
    )
    assert set(s["boxes"]) == {"11", "12"}
    assert set(s["boxes"]["12"]) == {"1", "2"}
    assert all(
        b["status"] == store.DRAFT for f in s["boxes"].values() for b in f.values()
    )
    assert s["next_obj_id"] == 3
    assert s["rev"] == 0


def test_patch_positions_are_relative_to_the_origin():
    s = _store()
    store.apply_patch(s, {"boxes": {"11": {"1": _box(1.5, y=-0.5)}}}, ORIGIN)
    b = s["boxes"]["11"]["1"]
    assert (b["x"], b["y"], b["z"]) == (101.5, 199.5, 10.8)
    assert store.to_local(s, ORIGIN)["boxes"]["11"]["1"]["x"] == 1.5


@pytest.mark.parametrize(
    "patch, match",
    [
        ({"frames": {"12": {"done": True}}}, "has drafts"),
        ({"frames": {"10": {"done": True}}}, "neighbouring chunk"),
        ({"objects": {"1": None}}, "still boxed"),
        ({"boxes": {"11": {"9": _box(0.0)}}}, "unknown object"),
        ({"boxes": {"11": {"1": _box(0.0, status="great")}}}, "status"),
        ({"boxes": {"11": {"1": dict(_box(0.0), extra=1)}}}, "keys"),
        (
            {
                "objects": {
                    "5": dict(
                        cls_name="car",
                        size=[1, 1, 1],
                        motion_override=None,
                        origin="manual",
                        front_unverified=False,
                    )
                }
            },
            "handed out",
        ),
        ({"boxes": {"99": {}}}, "unknown frame"),
        ({"next_obj_id": 9}, "unknown patch keys"),
        ({"dismissed": {"12": ["det:2"]}}, "add"),
    ],
)
def test_a_bad_patch_changes_nothing(patch, match):
    s = _store()
    before = copy.deepcopy(s)
    # An acceptable change in the same patch must be rolled back too.
    patch = {"dismissed": {"11": {"add": ["det:1"]}}, **patch}
    with pytest.raises(StoreError, match=match):
        store.apply_patch(s, patch, ORIGIN)
    assert s == before


def test_save_load_round_trip(tmp_path):
    s = _store()
    path = store.store_path(BAG, CHUNK)
    store.save(path, s)
    assert store.load(path) == s
    assert store.backup(path) is not None


def _obj(cls):
    return dict(
        cls_name=cls,
        size=[4.0, 2.0, 1.5],
        motion_override=None,
        origin="manual",
        front_unverified=False,
    )


def _labelled():
    """Frame 11 done with an accepted draft and a new pedestrian; frame 12
    done with an interpolated box, a rejected draft and a region; frame 13
    done and empty; nothing in the not-done frames is exported."""
    s = _store()
    obj = _obj
    assert store.reserve_ids(s, 2) == (3, 5)
    store.apply_patch(
        s,
        {
            "objects": {"3": obj("pedestrian"), "4": obj("ignore_region")},
            "boxes": {
                "11": {
                    "1": dict(
                        s["boxes"]["11"]["1"], status="accepted", x=1.0, y=0.0, z=0.8
                    ),
                    "3": _box(5.0, visibility=2, unsure=True, note="hidden"),
                },
                "12": {
                    "1": dict(
                        s["boxes"]["12"]["1"],
                        status="interp",
                        x=1.4,
                        y=0.0,
                        z=0.8,
                        yaw=7.0,
                    ),
                    "2": dict(
                        s["boxes"]["12"]["2"], status="rejected", x=20.0, y=0.0, z=0.8
                    ),
                    "4": _box(40.0),
                },
            },
            "frames": {
                "11": {"done": True},
                "12": {"done": True},
                "13": {"done": True},
            },
        },
        ORIGIN,
    )
    return s


def test_export_store():
    out = export.export_store(_labelled())
    assert [i.timestamp_ns for i in out.instants] == [
        1_100_000_000,
        1_200_000_000,
        1_300_000_000,
    ]
    by = {(b.instance_id, b.timestamp_ns): b for b in out.boxes}
    assert set(by) == {
        ("0001-1", 1_100_000_000),
        ("0001-1", 1_200_000_000),
        ("0001-3", 1_100_000_000),
        ("0001-4", 1_200_000_000),
    }
    car = by[("0001-1", 1_200_000_000)]
    assert (car.cx, car.cls, car.l, car.w) == (101.4, "car", 4.5, 1.9)
    assert car.heading == pytest.approx(math.remainder(7.0, 2 * math.pi))
    # 0.4 m in 0.1 s is 4 m/s: moving.
    assert car.motion_state == "moving"
    ped = by[("0001-3", 1_100_000_000)]
    assert (ped.unsure, ped.visibility, ped.motion_state) == (True, 2, None)
    region = by[("0001-4", 1_200_000_000)]
    assert (region.ignore_region, region.cls, region.motion_state) == (True, None, None)


def test_motion_override_wins():
    s = _labelled()
    s["objects"]["1"]["motion_override"] = "parked"
    assert {
        b.motion_state
        for b in export.export_store(s).boxes
        if b.instance_id == "0001-1"
    } == {"parked"}


def test_export_bag_keeps_other_sources():
    other = gt_boxes.GtBox(
        source="nuscenes_markers",
        timestamp_ns=5,
        instance_id="x",
        cx=0,
        cy=0,
        cz=0,
        w=1,
        l=1,
        h=1,
        heading=0,
        cls="car",
        source_class="vehicle.car",
        motion_state=None,
    )
    gt_boxes.write(BAG, [other])
    store.save(store.store_path(BAG, CHUNK), _labelled())
    summary = export.export_bag(BAG)
    assert (
        summary["instants"] == 3
        and summary["boxes"] == 4
        and summary["other_sources_kept"] == 1
    )
    boxes, instants = gt_boxes.read_all(BAG)
    assert other in boxes
    assert {i.timestamp_ns for i in instants if i.source == "annotator"} == {
        1_100_000_000,
        1_200_000_000,
        1_300_000_000,
    }
    # Exporting again replaces the annotator's rows rather than adding to them.
    export.export_bag(BAG)
    assert len(gt_boxes.read(BAG)) == 5


ALICE = Actor("alice@example.org", store.ANNOTATOR)
BOB = Actor("bob@example.org", store.ANNOTATOR)
REV = Actor("rev@example.org", store.REVIEWER)
ADMIN = Actor("admin@example.org", store.ADMIN)


def _local(s, sid, oid, **kw):
    """The browser's copy of a stored box (positions relative to ORIGIN)."""
    b = store.to_local(s, ORIGIN)["boxes"][sid][oid]
    return dict(b, **kw)


def test_changing_an_unclaimed_object_claims_it():
    s = _store()
    change = store.apply_patch(
        s,
        {"boxes": {"11": {"1": _local(s, "11", "1", status="accepted")}}},
        ORIGIN,
        ALICE,
    )
    assert s["objects"]["1"]["owner"] == ALICE.email
    assert s["boxes"]["11"]["1"]["by"] == ALICE.email
    assert change["rev"] == s["rev"] == 1
    assert change["objects"]["1"]["owner"] == ALICE.email
    assert change["boxes"]["11"]["1"]["status"] == "accepted"


def test_someone_elses_object_is_refused_whole():
    s = _store()
    store.apply_patch(s, {"boxes": {"11": {"1": _local(s, "11", "1")}}}, ORIGIN, ALICE)
    before = copy.deepcopy(s)
    patch = {
        "boxes": {
            "12": {
                "2": _local(s, "12", "2", status="accepted"),  # unclaimed: fine alone
                "1": _local(s, "12", "1", status="rejected"),  # alice's
            }
        }
    }
    with pytest.raises(OwnershipError, match="alice"):
        store.apply_patch(s, patch, ORIGIN, BOB)
    assert s == before
    with pytest.raises(OwnershipError):
        store.apply_patch(s, {"objects": {"1": None}}, ORIGIN, BOB)
    # A reviewer changes it, and it stays alice's.
    store.apply_patch(s, {"boxes": {"12": {"1": _local(s, "12", "1")}}}, ORIGIN, REV)
    assert s["objects"]["1"]["owner"] == ALICE.email
    assert s["boxes"]["12"]["1"]["by"] == REV.email


def test_reviewers_own_the_done_flag_and_done_frames():
    s = _store()
    with pytest.raises(OwnershipError, match="reviewers"):
        store.apply_patch(s, {"frames": {"13": {"done": True}}}, ORIGIN, ALICE)
    store.apply_patch(s, {"frames": {"13": {"done": True}}}, ORIGIN, REV)
    assert store.reserve_ids(s, 1) == (3, 4)
    new = {"objects": {"3": _obj("car")}, "boxes": {"13": {"3": _box(1.0)}}}
    with pytest.raises(OwnershipError, match="done"):
        store.apply_patch(s, new, ORIGIN, ALICE)
    store.apply_patch(s, new, ORIGIN, REV)
    assert s["objects"]["3"]["owner"] == REV.email  # a new object is its maker's


def test_object_ids_come_from_the_server():
    s = _store()
    a, b = store.reserve_ids(s, 4), store.reserve_ids(s, 4)
    assert a == (3, 7) and b == (7, 11) and s["next_obj_id"] == 11
    store.apply_patch(s, {"objects": {"8": _obj("car")}}, ORIGIN, BOB)
    assert s["objects"]["8"]["owner"] == BOB.email
    with pytest.raises(StoreError, match="handed out"):
        store.apply_patch(s, {"objects": {"11": _obj("car")}}, ORIGIN, BOB)
    # The browser may send back the owner it was given; the server keeps its own.
    with pytest.raises(OwnershipError):
        store.apply_patch(
            s, {"objects": {"8": dict(_obj("truck"), owner=ALICE.email)}}, ORIGIN, ALICE
        )
    store.apply_patch(
        s, {"objects": {"8": dict(_obj("truck"), owner=ALICE.email)}}, ORIGIN, BOB
    )
    assert s["objects"]["8"]["owner"] == BOB.email


def test_dismissals_merge():
    s = _store()
    store.apply_patch(s, {"dismissed": {"11": {"add": ["d:1", "d:2"]}}}, ORIGIN, ALICE)
    store.apply_patch(s, {"dismissed": {"11": {"add": ["d:3"]}}}, ORIGIN, BOB)
    change = store.apply_patch(
        s, {"dismissed": {"11": {"remove": ["d:1"]}}}, ORIGIN, ALICE
    )
    assert s["dismissed"]["11"] == ["d:2", "d:3"] == change["dismissed"]["11"]
    store.apply_patch(s, {"dismissed": {"11": {"remove": ["d:2", "d:3"]}}}, ORIGIN)
    assert "11" not in s["dismissed"]


def test_set_owner():
    s = _store()
    store.set_owner(s, ["1", "2"], ALICE.email, ALICE)
    with pytest.raises(OwnershipError):
        store.set_owner(s, ["2"], BOB.email, BOB)
    with pytest.raises(OwnershipError):
        store.set_owner(s, ["1"], None, BOB)
    with pytest.raises(OwnershipError, match="admin"):
        store.set_owner(s, ["1"], BOB.email, ALICE)
    store.set_owner(s, ["1"], None, ALICE)
    store.set_owner(s, ["2"], BOB.email, ADMIN)
    assert [s["objects"][o]["owner"] for o in "12"] == [None, BOB.email]
    with pytest.raises(StoreError, match="no object"):
        store.set_owner(s, ["9"], None, ADMIN)
    assert s["rev"] == 3


def test_a_v1_store_loads_unclaimed(tmp_path):
    s = _store()
    v1 = copy.deepcopy(s)
    v1["version"] = 1
    del v1["rev"]
    for o in v1["objects"].values():
        del o["owner"]
    for f in v1["boxes"].values():
        for b in f.values():
            del b["by"]
    path = str(tmp_path / "labels.json")
    store.save(path, v1)
    assert store.load(path) == s


def _app(app_login="header", roles=None):
    """An Annotator over _store() without the chunk's data."""
    app = object.__new__(server.Annotator)
    app.data = SimpleNamespace(
        origin=ORIGIN, bag_id=BAG, chunk_id=CHUNK, version="0123abcd"
    )
    app.path = store.store_path(BAG, CHUNK)
    app.edits = store.edits_path(BAG, CHUNK)
    if app_login == "header":
        app_login = login.HeaderLogin("X-Forwarded-Email", roles)
    app.login = app_login
    app.lock = threading.Lock()
    app.changes_kept = deque(maxlen=server.KEEP_CHANGES)
    app.store = _store()
    app._last_backup = 0.0
    return app


def test_changes_feed_and_edit_log():
    app = _app()
    assert app.changes(0) == {"rev": 0, "changes": []}
    app.patch(ALICE, {"boxes": {"11": {"1": _local(app.store, "11", "1", x=2.0)}}})
    app.set_owner(BOB, ["2"], BOB.email)
    feed = app.changes(0)
    assert [(c["rev"], c["user"]) for c in feed["changes"]] == [
        (1, ALICE.email),
        (2, BOB.email),
    ]
    assert feed["changes"][0]["change"]["boxes"]["11"]["1"]["x"] == 2.0  # local
    assert [c["rev"] for c in app.changes(1)["changes"]] == [2]
    with open(app.edits, encoding="utf-8") as fh:
        log = [json.loads(line) for line in fh]
    assert [e["user"] for e in log] == [ALICE.email, BOB.email]
    assert log[0]["change"]["boxes"]["11"]["1"]["x"] == 102.0  # world
    # A browser further back than the kept changes, or ahead (a restored
    # store), reloads.
    app.changes_kept.popleft()
    assert app.changes(0) == {"rev": 2, "reload": True}
    assert app.changes(5) == {"rev": 2, "reload": True}


def test_server_wants_the_login_header():
    app = _app(roles={"rev@example.org": store.REVIEWER})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server._handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, who=None, body=None):
        req = urllib.request.Request(
            f"{base}{path}{'&' if '?' in path else '?'}clip={app.clip}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"X-Forwarded-Email": who} if who else {},
        )
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert call("/api/labels")[0] == 401
        status, me = call("/api/session", "Rev@Example.org", {})
        assert status == 200 and me["role"] == store.REVIEWER and me["login"]
        assert me["user"] == "rev@example.org" and me["ids"] == [3, 3 + server.ID_BLOCK]
        assert call("/api/session", ALICE.email, {})[1]["role"] == store.ANNOTATOR
        assert call("/api/claim", ALICE.email, {"oids": ["1"]})[0] == 200
        status, err = call("/api/claim", BOB.email, {"oids": ["1"]})
        assert status == 403 and "alice" in err["error"]
        assert (
            call("/api/assign", BOB.email, {"oids": ["1"], "owner": BOB.email})[0]
            == 403
        )
        assert call("/api/export", REV.email, {})[0] == 403
        assert call("/api/changes?since=0", BOB.email)[1]["rev"] == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_load_users(tmp_path):
    path = tmp_path / "users.yaml"
    path.write_text("admins: [Boss@x.org]\nreviewers: [r@x.org, boss@x.org]\n")
    assert login.load_users(str(path)) == {
        "boss@x.org": "admin",
        "r@x.org": "reviewer",
    }
    path.write_text("annotators: [a@x.org]\n")
    with pytest.raises(ValueError):
        login.load_users(str(path))


def test_packed_points_round_trip_to_a_centimetre():
    from wato_ingest.annotate.chunk_data import POINT_STEP_M, pack_points

    rng = np.random.default_rng(0)
    offset = np.array([120.37, -40.12, 1.5])
    xyz = offset + rng.uniform(-150, 150, (500, 3))
    xyz[0] = offset + [400.0, 0, 0]  # beyond int16 reach: left out
    inten = rng.uniform(-5, 300, 500)
    flags = rng.integers(0, 4, 500).astype(np.uint8)
    buf = pack_points(xyz, inten, flags, offset)
    head = np.frombuffer(buf, np.float32, 3)
    n = int(np.frombuffer(buf, np.uint32, 1, 12)[0])
    q = np.frombuffer(buf, np.int16, 3 * n, 16).reshape(n, 3)
    got_i = np.frombuffer(buf, np.uint8, n, 16 + 6 * n)
    got_f = np.frombuffer(buf, np.uint8, n, 16 + 7 * n)
    assert n == 499 and len(buf) == 16 + 8 * n
    assert np.abs(head + q * POINT_STEP_M - xyz[1:]).max() <= POINT_STEP_M / 2 + 1e-4
    assert (got_i == np.clip(np.round(inten[1:]), 0, 255)).all()
    assert (got_f == flags[1:]).all()
