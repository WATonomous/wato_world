"""The annotator's HTTP server: the static app plus a small JSON / binary API.

  GET  /                          the app (static/index.html)
  GET  /static/<file>             its scripts and styles
  GET  /api/meta                  frames, cameras, classes, origin, the served
                                  data's version and the labels' clip
  GET  /api/labels                the label store, positions relative to origin
  POST /api/session               who you are, your role, a block of object ids
  POST /api/ids                   another block of object ids
  POST /api/labels/patch          apply a patch (store.apply_patch), save
  GET  /api/changes?since=<rev>   the changes after rev, everyone's, or
                                  {reload: true} when they are no longer kept
  POST /api/claim {oids}          take unclaimed objects (store.set_owner)
  POST /api/release {oids}        give yours back
  POST /api/assign {oids, owner}  an admin gives objects to owner (null: nobody)
  GET  /api/frame/<version>/<i>   the frame's camera images and their poses,
                                  detector boxes and fused proposals, and
                                  packed points (ChunkData.frame_bundle)
  GET  /api/image/<version>/<i>/<cam_id>
                                  one image file; ?w=<px> a scaled-down JPEG
  POST /api/export                every chunk store → gt_boxes (export.py);
                                  only without a login

The server is stopped and started on another chunk at the same address, so
nothing a browser holds may be taken for the new chunk's. Browsers keep frames
and images for a day, by address, and the address holds the data's version
(ChunkData.version). Every request that reads or changes labels or hands out
ids carries ?clip=<meta's clip>, which names that version and the label store:
a page still open on another chunk, or on this one before a re-ingest or before
its store was started again, gets 409 and changes nothing. Its frame and object
ids mean something else here.

JSON and points are gzipped for a browser that accepts it: the page is
usually used through an SSH tunnel or from off the machine, where bytes are
the cost. Paths in the page are relative, so it can be served under a prefix.

Several people label one chunk at once: each request's user comes from a
login (login.py: a trusted proxy header, or Teleport's verified JWT), the
store's ownership rules decide what they may change (store.py), and every
browser polls /api/changes for the others' edits. Without a login the one
user is store.LOCAL.
"""

from __future__ import annotations

import gzip
import json
import logging
import mimetypes
import os
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from wato_ingest.annotate import export as label_export
from wato_ingest.annotate import store as label_store
from wato_ingest.annotate.chunk_data import ChunkChangedError, ChunkData

log = logging.getLogger(__name__)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
BACKUP_EVERY_S = 600.0
GZIP_MIN_BYTES = 1024
# Object ids a browser gets at a time (it asks for more as it runs low);
# ids it never uses are skipped, never reused.
ID_BLOCK = 32
# Changes kept for /api/changes; a browser further behind reloads the store.
KEEP_CHANGES = 5000
_FRAME_ROUTE = re.compile(r"^/api/frame/([0-9a-f]+)/(\d+)$")
_IMAGE_ROUTE = re.compile(r"^/api/image/([0-9a-f]+)/(\d+)/([A-Za-z0-9_.\-]+)$")


class OtherClipError(RuntimeError):
    """A request from a page that was opened on other data than is served."""


class Annotator:
    """The chunk's data and its label store, shared by request threads."""

    def __init__(
        self,
        bag_id: str,
        chunk_id: str,
        canonical_lidar: Optional[str],
        drafts: bool = True,
        login=None,
    ):
        self.data = ChunkData(bag_id, chunk_id, canonical_lidar)
        self.path = label_store.store_path(bag_id, chunk_id)
        self.edits = label_store.edits_path(bag_id, chunk_id)
        # None: one local user; else login.HeaderLogin / TeleportLogin.
        self.login = login
        self.lock = threading.Lock()
        self.changes_kept: deque[dict] = deque(maxlen=KEEP_CHANGES)
        frames = self.data.store_frames()
        if os.path.exists(self.path):
            store = label_store.load(self.path)
            self._check_matches(store, frames)
            label_store.backup(self.path)
            log.info("label store %s (%d objects)", self.path, len(store["objects"]))
        else:
            rows, meta = self.data.drafts() if drafts else ([], None)
            store = label_store.new_store(
                bag_id, chunk_id, canonical_lidar, frames, rows, meta
            )
            label_store.save(self.path, store)
            log.info(
                "new label store %s: %d draft objects", self.path, len(store["objects"])
            )
        self.store = store
        self._last_backup = time.monotonic()

    def _check_matches(self, store: dict, frames: list[tuple[int, int, bool]]) -> None:
        d = self.data
        if (store["bag_id"], store["chunk_id"]) != (d.bag_id, d.chunk_id):
            raise label_store.StoreError(
                f"{self.path} labels {store['bag_id']}/{store['chunk_id']}"
            )
        if store["canonical_lidar"] != d.canonical_lidar:
            raise label_store.StoreError(
                f"{self.path} was made with --canonical-lidar "
                f"{store['canonical_lidar']!r}, not {d.canonical_lidar!r}"
            )
        want = {str(sid): (t, owned) for sid, t, owned in frames}
        have = {sid: (f["t_ns"], f["owned"]) for sid, f in store["frames"].items()}
        if want != have:
            raise label_store.StoreError(
                f"{self.path}: the chunk's frames changed since its labels were "
                "made (re-ingested or rerun lidar_preprocessing?); move the store "
                "aside to start again"
            )

    @property
    def clip(self) -> str:
        """Names the data served and the label store its labels go to."""
        return f"{self.data.version}-{self.store.get('created_ns')}"

    def meta(self) -> dict:
        return dict(self.data.meta(), clip=self.clip)

    def check_clip(self, given: Optional[str], served: str) -> None:
        if given != served:
            raise OtherClipError(
                f"The annotator now serves {self.data.bag_id} chunk "
                f"{self.data.chunk_id}; this page was opened on another clip, or "
                "on this one before its data or labels were replaced. Reload the "
                "page. Edits it has not saved cannot go into these labels."
            )

    def actor(self, headers) -> Optional[label_store.Actor]:
        """The request's user; None when the login refuses the request."""
        if self.login is None:
            return label_store.LOCAL
        return self.login.actor(headers)

    def session(self, actor: label_store.Actor) -> dict:
        with self.lock:
            first, end = label_store.reserve_ids(self.store, ID_BLOCK)
            label_store.save(self.path, self.store)
            return dict(
                user=actor.email,
                role=actor.role,
                ids=[first, end],
                login=self.login is not None,
            )

    def more_ids(self) -> dict:
        with self.lock:
            first, end = label_store.reserve_ids(self.store, ID_BLOCK)
            label_store.save(self.path, self.store)
            return dict(ids=[first, end])

    def labels(self) -> dict:
        with self.lock:
            return label_store.to_local(self.store, self.data.origin)

    def _applied(self, actor: label_store.Actor, change: dict) -> dict:
        """Save the store after a change, log it; the browser's copy."""
        if time.monotonic() - self._last_backup > BACKUP_EVERY_S:
            label_store.backup(self.path)
            self._last_backup = time.monotonic()
        label_store.save(self.path, self.store)
        label_store.append_edit(self.edits, actor, change)
        local = label_store.change_to_local(change, self.data.origin)
        self.changes_kept.append(
            dict(rev=change["rev"], user=actor.email, change=local)
        )
        return local

    def patch(self, actor: label_store.Actor, patch: dict) -> dict:
        with self.lock:
            change = label_store.apply_patch(self.store, patch, self.data.origin, actor)
            return self._applied(actor, change)

    def set_owner(
        self, actor: label_store.Actor, oids: list, owner: Optional[str]
    ) -> dict:
        with self.lock:
            change = label_store.set_owner(self.store, oids, owner, actor)
            return self._applied(actor, change)

    def changes(self, since: int) -> dict:
        """Every change after rev since, or reload when they aren't all kept
        (the server restarted, or the browser was away too long)."""
        with self.lock:
            rev = self.store["rev"]
            kept = self.changes_kept
            if since == rev:
                return dict(rev=rev, changes=[])
            if since > rev or not kept or kept[0]["rev"] > since + 1:
                return dict(rev=rev, reload=True)
            return dict(rev=rev, changes=[c for c in kept if c["rev"] > since])

    def export(self) -> dict:
        with self.lock:
            label_store.save(self.path, self.store)
            return label_export.export_bag(self.data.bag_id)


def _handler(app: Annotator):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            log.debug("%s %s", self.address_string(), fmt % args)

        def _send(
            self,
            status: int,
            ctype: str,
            body: bytes,
            cache: bool = False,
            compress: bool = False,
        ) -> None:
            gz = (
                compress
                and len(body) >= GZIP_MIN_BYTES
                and "gzip" in (self.headers.get("Accept-Encoding") or "")
            )
            if gz:
                body = gzip.compress(body, compresslevel=1)
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header(
                "Cache-Control", "max-age=86400, immutable" if cache else "no-store"
            )
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200, cache: bool = False) -> None:
            self._send(
                status,
                "application/json",
                json.dumps(obj, separators=(",", ":")).encode(),
                cache,
                compress=True,
            )

        def _error(self, status: int, msg: str) -> None:
            self._json({"error": msg}, status)

        def _check_clip(self, query: str) -> None:
            app.check_clip(parse_qs(query).get("clip", [None])[0], app.clip)

        def _frame(self, version: str, i: str) -> Optional[int]:
            app.check_clip(version, app.data.version)
            k = int(i)
            if not 0 <= k < len(app.data.frames):
                self._error(404, f"no frame {k}")
                return None
            return k

        def _static(self, rel: str) -> None:
            path = os.path.realpath(os.path.join(STATIC_DIR, rel))
            if not path.startswith(STATIC_DIR + os.sep) or not os.path.isfile(path):
                self._error(404, f"no file {rel}")
                return
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            if path.endswith(".js"):
                ctype = "text/javascript"
            with open(path, "rb") as fh:
                self._send(200, ctype + "; charset=utf-8", fh.read())

        def _actor(self) -> Optional[label_store.Actor]:
            actor = app.actor(self.headers)
            if actor is None:
                self._error(
                    401,
                    f"no valid {app.login.header} header: open the annotator "
                    "through its login",
                )
            return actor

        def do_GET(self) -> None:  # noqa: N802 — http.server's name
            url = urlparse(self.path)
            path = url.path
            try:
                if self._actor() is None:
                    return
                if path in ("/", "/index.html"):
                    self._static("index.html")
                elif path.startswith("/static/"):
                    self._static(path[len("/static/") :])
                elif path == "/api/meta":
                    self._json(app.meta())
                elif path == "/api/labels":
                    self._check_clip(url.query)
                    self._json(app.labels())
                elif path == "/api/changes":
                    self._check_clip(url.query)
                    since = parse_qs(url.query).get("since", ["0"])[0]
                    self._json(app.changes(int(since)))
                elif m := _FRAME_ROUTE.match(path):
                    k = self._frame(m.group(1), m.group(2))
                    if k is None:
                        return
                    self._send(
                        200,
                        "application/octet-stream",
                        app.data.frame_bundle(k),
                        cache=True,
                        compress=True,
                    )
                elif m := _IMAGE_ROUTE.match(path):
                    k = self._frame(m.group(1), m.group(2))
                    if k is None:
                        return
                    img = app.data.image_path(k, m.group(3))
                    if img is None or not os.path.isfile(img):
                        self._error(404, f"no image {m.group(3)} in frame {k}")
                        return
                    width = parse_qs(url.query).get("w")
                    if width:
                        body = app.data.thumbnail(img, int(width[0]))
                        self._send(200, "image/jpeg", body, cache=True)
                        return
                    with open(img, "rb") as fh:
                        ctype = mimetypes.guess_type(img)[0] or "image/jpeg"
                        self._send(200, ctype, fh.read(), cache=True)
                else:
                    self._error(404, f"no route {path}")
            except (OtherClipError, ChunkChangedError) as exc:
                self._error(409, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # noqa: BLE001 — report to the page, keep serving
                log.exception("GET %s", path)
                self._error(500, repr(exc))

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            path = url.path
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                actor = self._actor()
                if actor is None:
                    return
                if not isinstance(body, dict):
                    raise label_store.StoreError("the body must be a JSON object")
                self._check_clip(url.query)
                if path == "/api/session":
                    self._json(app.session(actor))
                elif path == "/api/ids":
                    self._json(app.more_ids())
                elif path == "/api/labels/patch":
                    change = app.patch(actor, body)
                    self._json({"ok": True, "rev": change["rev"], "change": change})
                elif path in ("/api/claim", "/api/release", "/api/assign"):
                    if path == "/api/claim":
                        owner = actor.email
                    elif path == "/api/release":
                        owner = None
                    else:
                        given = body.get("owner")
                        if isinstance(given, str):
                            given = given.strip().lower() or None
                        owner = given  # set_owner rejects anything but an email
                        if actor.role != label_store.ADMIN:
                            raise label_store.OwnershipError(
                                "only admins assign objects"
                            )
                    change = app.set_owner(actor, body.get("oids"), owner)
                    self._json({"ok": True, "rev": change["rev"], "change": change})
                elif path == "/api/export":
                    if app.login is not None:
                        self._error(
                            403,
                            "exporting is done on the host: "
                            "./watod run ingest export-labels --bag <bag>",
                        )
                        return
                    self._json(app.export())
                else:
                    self._error(404, f"no route {path}")
            except label_store.OwnershipError as exc:
                self._error(403, str(exc))
            except label_store.StoreError as exc:
                self._error(400, str(exc))
            except json.JSONDecodeError as exc:
                self._error(400, f"malformed JSON: {exc}")
            except (OtherClipError, ChunkChangedError) as exc:
                self._error(409, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # noqa: BLE001
                log.exception("POST %s", path)
                self._error(500, repr(exc))

    return Handler


def serve(
    bag_id: str,
    chunk_id: str,
    canonical_lidar: Optional[str],
    host: str,
    port: int,
    drafts: bool = True,
    login=None,
) -> None:
    app = Annotator(bag_id, chunk_id, canonical_lidar, drafts, login)
    server = ThreadingHTTPServer((host, port), _handler(app))
    server.daemon_threads = True
    who = login.describe() if login else "one local user (no login)"
    print(
        f"annotator for {bag_id} chunk {chunk_id}: http://localhost:{port}\n"
        f"labels: {app.path}\n{who}",
        flush=True,
    )
    if login and not login.can_review():
        print("no reviewers (--users): nobody can mark frames done", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with app.lock:
            label_store.save(app.path, app.store)
