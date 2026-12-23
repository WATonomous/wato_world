"""TeleportLogin: Teleport app access's signed JWT decides who a request is
from. A JWKS with two keys is served over HTTP to PyJWT's real key client,
so picking the key by kid is exercised too."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

jwt = pytest.importorskip("jwt")
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
from jwt.algorithms import RSAAlgorithm  # noqa: E402

from wato_ingest.annotate import login, server, store  # noqa: E402

ISS = "watonomous.teleport.sh"
AUD = "http://eve-annotator.eve.svc.cluster.local:8770"


def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


SIGNING, OTHER, STRANGER = _key(), _key(), _key()


def _jwk(key, kid):
    d = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    return dict(d, kid=kid, alg="RS256", use="sig")


@pytest.fixture(scope="module")
def jwks_url():
    body = json.dumps(
        {"keys": [_jwk(OTHER, "other"), _jwk(SIGNING, "current")]}
    ).encode()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/.well-known/jwks.json"
    httpd.shutdown()
    httpd.server_close()


def _token(key=SIGNING, kid="current", **over):
    now = int(time.time())
    claims = dict(
        iss=ISS,
        aud=[AUD],
        sub="Alice-GH",
        username="Alice-GH",
        roles=["eve-labeller"],
        traits={},
        nbf=now - 5,
        exp=now + 3600,
    )
    claims.update(over)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})


@pytest.fixture()
def tl(jwks_url):
    return login.TeleportLogin(jwks_url, ISS, AUD, reviewer_role="eve-reviewer")


def _actor(tl, token):
    return tl.actor({login.TELEPORT_HEADER: token} if token else {})


def test_the_user_is_the_tokens_login_lowercased(tl):
    assert _actor(tl, _token()) == store.Actor("alice-gh", store.ANNOTATOR)


def test_reviewers_hold_the_reviewer_role(tl):
    a = _actor(tl, _token(roles=["eve-labeller", "eve-reviewer"]))
    assert a == store.Actor("alice-gh", store.REVIEWER)


@pytest.mark.parametrize(
    "token",
    [
        None,
        "not-a-jwt",
        _token(exp=int(time.time()) - 3600),  # expired
        _token(exp=None),  # never expires: refused
        _token(aud=["http://other.eve.svc.cluster.local:8770"]),
        _token(aud=None),
        _token(iss="evil.teleport.sh"),
        _token(key=STRANGER),  # signed by a key the cluster doesn't hold
        _token(key=SIGNING, kid="other"),  # kid names a different key
        _token(key=SIGNING, kid="unknown"),
        _token(username=None, sub=None),
        _token(roles="eve-reviewer"),  # a string, not a list
    ],
    ids=[
        "missing",
        "garbage",
        "expired",
        "no-exp",
        "wrong-aud",
        "no-aud",
        "wrong-iss",
        "wrong-key",
        "kid-mismatch",
        "unknown-kid",
        "no-user",
        "roles-not-list",
    ],
)
def test_anything_else_is_refused(tl, token):
    assert _actor(tl, token) is None


def test_hs256_with_the_public_key_is_refused(tl):
    """The algorithm-confusion attack: an HMAC token keyed with the public
    key's PEM (PyJWT won't make one, so it is built by hand). Only RS256 is
    accepted."""
    import base64
    import hashlib
    import hmac

    from cryptography.hazmat.primitives import serialization

    def b64(raw: bytes) -> bytes:
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    pem = SIGNING.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "current"}).encode())
    body = b64(
        json.dumps(
            dict(iss=ISS, aud=AUD, username="mallory", exp=int(time.time()) + 60)
        ).encode()
    )
    sig = b64(hmac.new(pem, head + b"." + body, hashlib.sha256).digest())
    assert _actor(tl, (head + b"." + body + b"." + sig).decode()) is None


def test_the_server_answers_401_without_a_valid_token(tl, tmp_path, monkeypatch):
    from .test_annotate import _app

    monkeypatch.setenv("ARTIFACT_ROOT_URI", f"file://{tmp_path}")

    app = _app(app_login=tl)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server._handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, token=None, body=None):
        req = urllib.request.Request(
            f"{base}{path}?clip={app.clip}",
            data=None if body is None else json.dumps(body).encode(),
            headers={login.TELEPORT_HEADER: token} if token else {},
        )
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        assert call("/api/labels")[0] == 401
        assert call("/api/labels", _token(iss="x"))[0] == 401
        # The old proxy header means nothing here.
        req = urllib.request.Request(
            base + "/api/labels", headers={"X-Forwarded-Email": "a@b.c"}
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 401
        status, me = call("/api/session", _token(roles=["eve-reviewer"]), {})
        assert status == 200 and me["login"]
        assert me["user"] == "alice-gh" and me["role"] == store.REVIEWER
        assert call("/api/export", _token(roles=["eve-reviewer"]), {})[0] == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_make_login():
    assert login.make_login(None, None, None, "r") is None
    assert isinstance(login.make_login("X-H", None, None, "r"), login.HeaderLogin)
    with pytest.raises(ValueError):
        login.make_login(None, "users.yaml", None, "r")
    with pytest.raises(ValueError):
        login.make_login("X-H", None, ("u", ISS, AUD), "r")
