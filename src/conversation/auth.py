"""RS256 access-token verification against the configured DATN Auth Service JWKS."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import jwt
from jwt import PyJWKClient, PyJWKClientConnectionError
from jwt.exceptions import PyJWKClientError


class InvalidAccessToken(Exception):
    """The supplied bearer token is absent, malformed, expired or not trusted."""


class AuthKeyServiceUnavailable(Exception):
    """The configured JWKS endpoint could not be reached or did not provide a key."""


@lru_cache(maxsize=2)
def _client(jwks_url: str) -> PyJWKClient:
    # PyJWT caches JWKS responses; bound key retrieval below the chat deadline.
    return PyJWKClient(jwks_url, cache_jwk_set=True, lifespan=300, timeout=3)


def verify_bearer_token(authorization: str | None) -> str | None:
    """Return the verified JWT subject, or None for an anonymous guest request."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise InvalidAccessToken("Bearer token required.")
    issuer = os.getenv("AUTH_JWT_ISSUER", "maternal-healthcare-auth")
    audience = os.getenv("AUTH_JWT_AUDIENCE", "maternal-healthcare-api")
    jwks_url = os.getenv("AUTH_JWKS_URL", "http://127.0.0.1:8080/.well-known/jwks.json")
    try:
        signing_key = _client(jwks_url).get_signing_key_from_jwt(token.strip())
    except PyJWKClientConnectionError as exc:
        raise AuthKeyServiceUnavailable(type(exc).__name__) from exc
    except PyJWKClientError as exc:
        raise InvalidAccessToken("Invalid bearer token.") from exc
    except Exception as exc:
        raise AuthKeyServiceUnavailable(type(exc).__name__) from exc
    try:
        claims: dict[str, Any] = jwt.decode(
            token.strip(),
            signing_key.key,
            algorithms=["RS256"],
            issuer=issuer,
            audience=audience,
            options={"require": ["exp", "iat", "iss", "aud", "sub", "jti", "role"]},
        )
    except jwt.InvalidTokenError as exc:
        raise InvalidAccessToken("Invalid bearer token.") from exc
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject or len(subject) > 200:
        raise InvalidAccessToken("Invalid bearer subject.")
    if not isinstance(claims.get("role"), str) or not claims["role"]:
        raise InvalidAccessToken("Invalid bearer role.")
    return subject
