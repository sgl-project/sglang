# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Governance helpers for streaming sessions: timeouts, capacity, and ownership."""

from __future__ import annotations

import hashlib
import math
import secrets
import time
from collections import OrderedDict
from collections.abc import Mapping
from http import HTTPStatus
from typing import Optional

SESSION_TOKEN_HEADER = "x-session-token"
SESSION_OWNER_HEADER = "x-session-owner"
AUTHORIZATION_HEADER = "authorization"
SESSION_TOKEN_RESPONSE_HEADER = "X-Session-Token"

# bounds the frontend owner-digest cache when sessions expire without /close_session
DEFAULT_MAX_OWNER_ENTRIES = 16384


class SessionGovernanceError(ValueError):
    """Boundary refusal carrying an HTTP status and machine-readable code."""

    def __init__(self, message: str, *, status_code: int, error_code: str):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class SessionCapacityError(SessionGovernanceError):
    """Raised when --max-streaming-sessions is reached."""

    def __init__(self, message: str):
        super().__init__(
            message,
            status_code=HTTPStatus.TOO_MANY_REQUESTS,
            error_code="too_many_sessions",
        )


class SessionUnauthorizedError(SessionGovernanceError):
    """Raised when a caller attempts to access another owner's session."""

    def __init__(self, message: str = "Unauthorized access to session."):
        super().__init__(
            message,
            status_code=HTTPStatus.FORBIDDEN,
            error_code="session_unauthorized",
        )


def validate_timeout(
    timeout: Optional[float], *, flag_name: str = "timeout"
) -> Optional[float]:
    if timeout is None:
        return None
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError(
            f"{flag_name} must be a finite positive number (got {timeout!r})."
        )
    return float(timeout)


def resolve_streaming_session_timeout(
    requested_timeout: Optional[float],
    *,
    streaming: bool,
    default_timeout: Optional[float],
    max_timeout: Optional[float],
) -> Optional[float]:
    validated = validate_timeout(requested_timeout)
    if not streaming:
        return validated
    if validated is None:
        return default_timeout if default_timeout is not None else max_timeout
    return min(validated, max_timeout) if max_timeout is not None else validated


def mint_session_token() -> str:
    return secrets.token_urlsafe(32)


def format_session_token(token: str) -> str:
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Session token must be a non-empty string.")
    return f"token:{token.strip()}"


def extract_explicit_owner_token_from_headers(
    headers: Mapping[str, str], *, explicit_token: Optional[str] = None
) -> Optional[str]:
    """Extract explicit session-owner identity, ignoring shared Authorization Bearer."""
    if explicit_token is not None:
        return format_session_token(explicit_token)
    for hdr, prefix in (
        (SESSION_TOKEN_HEADER, "token:"),
        (SESSION_OWNER_HEADER, "owner:"),
    ):
        val = headers.get(hdr)
        if val is not None and val.strip():
            return f"{prefix}{val.strip()}"
    return None


def extract_owner_token_from_headers(
    headers: Mapping[str, str], *, explicit_token: Optional[str] = None
) -> Optional[str]:
    """Extract namespaced owner token: X-Session-Token > X-Session-Owner > Bearer."""
    explicit = extract_explicit_owner_token_from_headers(
        headers, explicit_token=explicit_token
    )
    if explicit is not None:
        return explicit
    auth = headers.get(AUTHORIZATION_HEADER)
    if auth is not None:
        parts = auth.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return f"bearer:{parts[1].strip()}"
    return None


def hash_owner_token(owner_token: Optional[str]) -> Optional[str]:
    if owner_token is None:
        return None
    if not isinstance(owner_token, str) or not owner_token:
        raise ValueError("Session owner token must be a non-empty string.")
    return hashlib.sha256(owner_token.encode("utf-8")).hexdigest()


def owner_matches(
    expected_digest: Optional[str], provided_digest: Optional[str]
) -> bool:
    if expected_digest is None:
        return True
    if provided_digest is None:
        return False
    return secrets.compare_digest(expected_digest, provided_digest)


class SessionOwnerTable:
    """Bounded frontend owner-digest cache for pre-tokenization authorization.

    Authoritative enforcement remains in SessionController on the scheduler.
    """

    def __init__(self, max_entries: int = DEFAULT_MAX_OWNER_ENTRIES):
        self._max_entries = max_entries
        # session_id -> (owner_digest, timeout_secs, deadline_monotonic)
        self._entries: OrderedDict[
            str, tuple[str, Optional[float], Optional[float]]
        ] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def _evict_expired(self, now: float) -> None:
        for sid in [
            k for k, (_, _, dl) in self._entries.items() if dl is not None and now > dl
        ]:
            del self._entries[sid]

    def register(
        self,
        session_id: str,
        owner_digest: Optional[str],
        timeout: Optional[float] = None,
    ) -> None:
        if owner_digest is None:
            self._entries.pop(session_id, None)
            return
        now = time.monotonic()
        if len(self._entries) >= self._max_entries:
            self._evict_expired(now)
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
        deadline = now + timeout if timeout is not None else None
        self._entries[session_id] = (owner_digest, timeout, deadline)
        self._entries.move_to_end(session_id)

    def verify(self, session_id: str, provided_digest: Optional[str]) -> None:
        entry = self._entries.get(session_id)
        if entry is None:
            return
        expected_digest, _, deadline = entry
        if deadline is not None and time.monotonic() > deadline:
            del self._entries[session_id]
            return
        if not owner_matches(expected_digest, provided_digest):
            raise SessionUnauthorizedError()

    def touch(self, session_id: str) -> None:
        entry = self._entries.get(session_id)
        if entry is None:
            return
        expected_digest, timeout, _ = entry
        deadline = time.monotonic() + timeout if timeout is not None else None
        self._entries[session_id] = (expected_digest, timeout, deadline)
        self._entries.move_to_end(session_id)

    def remove(self, session_id: str) -> None:
        self._entries.pop(session_id, None)
