# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, TypeVar

import msgspec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

T = TypeVar("T", bound=msgspec.Struct)


class Ballot(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's part of a vote."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is


def decode_ballots(ballots: list[Ballot], payload_type: type[T]) -> list[T]:
    """Decode each ballot's msgpack payload into a typed ``payload_type`` struct."""
    return [
        msgspec.msgpack.decode(ballot.payload, type=payload_type, strict=True)
        for ballot in ballots
    ]


def vote(*, group: Optional[GroupCoordinator], ballot: Ballot) -> list[Ballot]:
    """A barrier, then one gather of every rank's ballot, in rank order.

    ``group`` is every rank of the load (see utils.resolve_load_group);
    None is a rank that decides alone, which gets ``[ballot]`` after the same
    checks.
    Raises the same report, naming each failing rank, on every rank if any ballot
    has an error or the agree values differ.
    """
    raise NotImplementedError("the coordinator lands with sgl-project/sglang#50943 C1")
