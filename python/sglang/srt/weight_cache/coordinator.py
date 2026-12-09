# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import msgspec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


class Ballot(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's part of a vote."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is


# Revision of the snapshot loader's ballots. It is in the agree value of the
# pre-load and of the first publish vote, so ranks of different revisions stop
# at that vote; a payload of another revision, or one that does not decode,
# fails every rank.
BALLOT_REVISION = 1


def ballot_values(ballots: list[Ballot], *types: type) -> list[list[Any]]:
    """Decode each ballot's payload as [BALLOT_REVISION, *values of ``types``]."""
    decoded = []
    for ballot in ballots:
        value = msgspec.msgpack.decode(ballot.payload)
        if (
            not isinstance(value, list)
            or len(value) != 1 + len(types)
            or type(value[0]) is not int
            or value[0] != BALLOT_REVISION
            or not all(type(v) is t for v, t in zip(value[1:], types))
        ):
            raise RuntimeError(f"A rank voted an unknown ballot payload: {value!r}")
        decoded.append(value[1:])
    return decoded


def vote(*, group: Optional[GroupCoordinator], ballot: Ballot) -> list[Ballot]:
    """A barrier, then one gather of every rank's ballot, in rank order.

    ``group`` is every rank of the load (see utils.resolve_load_group);
    None is a rank that decides alone, which gets ``[ballot]`` after the same
    checks.
    Raises the same report, naming each failing rank, on every rank if any ballot
    has an error or the agree values differ.
    """
    raise NotImplementedError("the coordinator lands with sgl-project/sglang#50943 C1")
