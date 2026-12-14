# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

from typing import Optional

import msgspec


class Ballot(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's part of a vote."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is
