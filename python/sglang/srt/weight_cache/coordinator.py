# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, TypeVar

import msgspec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

T = TypeVar("T", bound=msgspec.Struct)


class RankMessage(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's input to a collective sync step."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is


def decode_payloads(messages: list[RankMessage], payload_type: type[T]) -> list[T]:
    """Decode each message's msgpack payload into a typed ``payload_type`` struct."""
    return [
        msgspec.msgpack.decode(msg.payload, type=payload_type, strict=True)
        for msg in messages
    ]


def sync_ranks(
    *, group: Optional[GroupCoordinator], message: RankMessage
) -> list[RankMessage]:
    """A barrier, then one gather of every rank's message, in rank order.

    ``group`` is every rank of the load (see utils.resolve_load_group);
    None is a rank that decides alone, which gets ``[message]`` after the same
    checks.
    Raises the same report, naming each failing rank, on every rank if any
    message has an error or the agree values differ.
    """
    raise NotImplementedError("the coordinator lands with sgl-project/sglang#50943 C1")
