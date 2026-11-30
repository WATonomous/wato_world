"""Who a request is from, when several people label one chunk.

Two logins, chosen by `annotate`'s flags:

- HeaderLogin trusts a login proxy's header (oauth2-proxy's
  X-Forwarded-Email) as sent, so its port must be reachable only through the
  proxy; reviewers and admins are listed in users.yaml.
- TeleportLogin verifies the signed JWT Teleport's app access puts on every
  request (Teleport-Jwt-Assertion): RS256 against the cluster's JWKS, the key
  picked by the token's kid, with exp, iss and aud checked. The username is
  the Teleport user (a GitHub login through a GitHub connector), and the
  reviewer role is a Teleport role in the token, so membership is managed in
  GitHub teams, not here. A forged header without the cluster's key is
  refused even from inside the network.

Either returns None for a request it doesn't accept; the server answers 401.
Users are compared lowercased (emails and GitHub logins are case-insensitive).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import yaml

from wato_ingest.annotate import store as label_store

log = logging.getLogger(__name__)

TELEPORT_HEADER = "Teleport-Jwt-Assertion"
# Clock skew allowed on exp / nbf between Teleport and this machine.
LEEWAY_S = 30


def load_users(path: Optional[str]) -> dict[str, str]:
    """users.yaml → {email: role}: `admins: [emails]`, `reviewers: [emails]`;
    everyone else who logs in is an annotator."""
    if path is None:
        return {}
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    if not isinstance(doc, dict) or not set(doc) <= {"admins", "reviewers"}:
        raise ValueError(f"{path}: only admins and reviewers lists")
    roles: dict[str, str] = {}
    for key, role in (
        ("reviewers", label_store.REVIEWER),
        ("admins", label_store.ADMIN),
    ):
        emails = doc.get(key) or []
        if not isinstance(emails, list) or not all(isinstance(e, str) for e in emails):
            raise ValueError(f"{path}: {key} must be a list of emails")
        roles.update({e.strip().lower(): role for e in emails})
    return roles


class HeaderLogin:
    """The user is a trusted proxy's header; roles from users.yaml."""

    def __init__(self, header: str, roles: Optional[dict[str, str]] = None):
        self.header = header
        self.roles = roles or {}

    def describe(self) -> str:
        n = sum(r != label_store.ANNOTATOR for r in self.roles.values())
        return f"users from the {self.header} header; {n} reviewers / admins"

    def can_review(self) -> bool:
        return any(r != label_store.ANNOTATOR for r in self.roles.values())

    def actor(self, headers) -> Optional[label_store.Actor]:
        user = (headers.get(self.header) or "").strip().lower()
        if not user:
            return None
        return label_store.Actor(user, self.roles.get(user, label_store.ANNOTATOR))


class TeleportLogin:
    """The user is the verified Teleport JWT's username; reviewers hold
    reviewer_role among its roles. Teleport has no admin role here: nobody
    reassigns objects (reviewers still change any object)."""

    header = TELEPORT_HEADER

    def __init__(
        self,
        jwks_url: str,
        issuer: str,
        audience: str,
        reviewer_role: str,
        jwks_client=None,
    ):
        import jwt  # PyJWT[crypto]: only this login needs it

        self._jwt = jwt
        self.issuer = issuer
        self.audience = audience
        self.reviewer_role = reviewer_role
        # Caches the key set (5 min) and refetches it for a kid it hasn't
        # seen, so Teleport's key rotation needs no restart.
        self._jwks = jwks_client or jwt.PyJWKClient(jwks_url)

    def describe(self) -> str:
        return (
            f"users from Teleport ({self.header}; iss {self.issuer}, "
            f"aud {self.audience}); reviewers hold role {self.reviewer_role}"
        )

    def can_review(self) -> bool:
        return True

    def actor(self, headers) -> Optional[label_store.Actor]:
        token = (headers.get(self.header) or "").strip()
        if not token:
            return None
        jwt = self._jwt
        try:
            key = self._jwks.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token,
                key.key,
                algorithms=["RS256"],
                audience=self.audience,
                issuer=self.issuer,
                leeway=LEEWAY_S,
                options={"require": ["exp", "iss", "aud"]},
            )
        except (jwt.InvalidAudienceError, jwt.InvalidIssuerError) as exc:
            # Name what the token carries, so a wrong --teleport-audience /
            # --teleport-issuer is one log line away from fixed.
            seen = jwt.decode(token, options={"verify_signature": False})
            log.warning(
                "Teleport JWT refused: %s (token iss %r, aud %r)",
                exc,
                seen.get("iss"),
                seen.get("aud"),
            )
            return None
        except (jwt.PyJWTError, jwt.PyJWKClientError) as exc:
            log.warning("Teleport JWT refused: %s", exc)
            return None
        user = claims.get("username") or claims.get("sub")
        roles = claims.get("roles") or []
        if not isinstance(user, str) or not user.strip():
            log.warning("Teleport JWT without a username")
            return None
        if not isinstance(roles, list):
            log.warning("Teleport JWT roles claim is not a list")
            return None
        role = (
            label_store.REVIEWER
            if self.reviewer_role in roles
            else label_store.ANNOTATOR
        )
        return label_store.Actor(user.strip().lower(), role)


def make_login(
    user_header: Optional[str],
    users: Optional[str],
    teleport: Optional[Sequence[str]],
    reviewer_role: str,
):
    """The login for annotate's flags: None (one local user), HeaderLogin or
    TeleportLogin. teleport is (jwks_url, issuer, audience) or None."""
    if teleport and (user_header or users):
        raise ValueError("Teleport login and --user-header / --users don't mix")
    if teleport:
        return TeleportLogin(*teleport, reviewer_role=reviewer_role)
    if users and not user_header:
        raise ValueError("--users needs --user-header")
    if user_header:
        return HeaderLogin(user_header, load_users(users))
    return None
