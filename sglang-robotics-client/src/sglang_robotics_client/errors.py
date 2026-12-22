# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised by the client.

Local validation failures raise ``ValueError`` and timeouts raise
``TimeoutError``. Everything else raises ``ActionClientError``, with ``status``
set when the failure came from HTTP. ``DeadlineExpiredError`` is the one
subclass: the server dropped the request because ``deadline_ms`` passed, and
the connection is still usable.
"""

from __future__ import annotations

from typing import Any


class ActionClientError(Exception):
    """A request failed: transport, server rejection, malformed reply or metadata change."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        detail: Any = None,
    ) -> None:
        """Create an error.

        Args:
            message: Human-readable summary.
            status: HTTP status code, if the failure came from HTTP.
            detail: Server-provided message or payload, if any.
        """
        super().__init__(message)
        self.status = status
        self.detail = detail


class DeadlineExpiredError(ActionClientError):
    """``runtime.deadline_ms`` expired before the server started the request."""
