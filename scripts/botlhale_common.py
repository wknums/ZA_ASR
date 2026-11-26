"""Shared Botlhale errors and token transport, without chatbot dependencies."""

import json
import re
from http.client import HTTPException, HTTPSConnection
from typing import Any, Callable


class TranslationError(RuntimeError):
    """Safe-to-display provider failure; never include credentials or response bodies."""

    def __init__(
        self, message: str, *, status_code: int = 502, provider_status: int | None = None
    ):
        super().__init__(message)
        self.status_code = status_code
        self.provider_status = provider_status


def validate_access_token(value: object) -> str:
    """Reject malformed credentials before use in HTTP headers or private env files."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value):
        raise TranslationError("Authentication response has no valid bearer token.")
    return value


def post_json(
    path: str,
    payload: dict[str, str],
    *,
    token: str | None = None,
    connection_factory: Callable[..., HTTPSConnection] = HTTPSConnection,
) -> dict[str, Any]:
    """Use TLS with a finite timeout and never follow credential-bearing redirects."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    connection = connection_factory("api.botlhale.ai", timeout=30)
    try:
        connection.request(
            "POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers
        )
        response = connection.getresponse()
        if response.status != 200:
            raise TranslationError(
                f"Botlhale {path}: HTTP {response.status}", provider_status=response.status
            )
        body = response.read()
    except (OSError, HTTPException) as exc:
        raise TranslationError(
            f"Botlhale {path}: transport failure ({type(exc).__name__})"
        ) from None
    finally:
        connection.close()
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        raise TranslationError(f"Botlhale {path}: invalid JSON response") from None
    if not isinstance(data, dict):
        raise TranslationError(f"Botlhale {path}: expected a JSON object")
    return data
