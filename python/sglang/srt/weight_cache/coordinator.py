# SPDX-License-Identifier: Apache-2.0
"""The coordinator: every rank of a load makes the same decision, or all fail."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Optional, TypeVar

import msgspec

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

T = TypeVar("T", bound=msgspec.Struct)

# A gather allocates the largest message once per rank, on every rank.
_MAX_MESSAGE_BYTES = 1 << 20
_MAX_ERROR_CHARS = 4000
_MAX_REPORT_CHARS = 16000


class RankMessage(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's input to a collective sync step."""

    error: Optional[str] = None  # why this rank cannot go on
    agree: bytes = b""  # must be equal on every rank
    payload: bytes = b""  # gathered and returned as is


class RankSyncError(RuntimeError):
    """A rank sync failed. Every rank that gathered the messages raises the same text."""


def syncs_alone(group: Optional[GroupCoordinator]) -> bool:
    """Whether a rank sync over ``group`` involves this rank only."""
    return group is None or group.world_size == 1


class _Wire(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """A RankMessage as it travels: every field is sent, and no other is read."""

    error: Optional[str]
    agree: bytes
    payload: bytes


def _wire(error: str) -> bytes:
    return msgspec.msgpack.encode(_Wire(error=error, agree=b"", payload=b""))


_UNSENDABLE = _wire("this rank's message cannot be sent")


def decode_payloads(messages: list[RankMessage], payload_type: type[T]) -> list[T]:
    """Decode each message's msgpack payload into a typed ``payload_type`` struct."""
    return [
        msgspec.msgpack.decode(msg.payload, type=payload_type, strict=True)
        for msg in messages
    ]


def _pack(message: RankMessage) -> bytes:
    """Encode ``message`` for all-gather. An unsendable message is replaced by
    this rank's error so no peer is left waiting in the gather."""
    try:
        if type(message) is not RankMessage:
            raise TypeError("it is not a RankMessage")
        error, agree, payload = message.error, message.agree, message.payload
        if error is not None and type(error) is not str:
            raise TypeError("RankMessage.error is not a str")
        if type(agree) is not bytes or type(payload) is not bytes:
            raise TypeError("RankMessage.agree and RankMessage.payload must be bytes")
        if error is not None:
            error = (
                error[:_MAX_ERROR_CHARS].encode("utf-8", "backslashreplace").decode()
            )
        packed = msgspec.msgpack.encode(
            _Wire(error=error, agree=agree, payload=payload)
        )
        if len(packed) > _MAX_MESSAGE_BYTES:
            raise ValueError(
                f"it is {len(packed)} bytes, the limit is {_MAX_MESSAGE_BYTES}"
            )
        return packed
    except Exception as e:
        try:
            return _wire(f"this rank's message cannot be sent: {type(e).__name__}: {e}")
        except Exception:
            return _UNSENDABLE


def _unpack(packed: object) -> RankMessage:
    try:
        if type(packed) is not bytes or len(packed) > _MAX_MESSAGE_BYTES:
            raise ValueError("not a rank message")
        wire = msgspec.msgpack.decode(packed, type=_Wire)
        # Canonical encoding only: a duplicate field on the wire would overwrite earlier ones.
        if msgspec.msgpack.encode(wire) != packed:
            raise ValueError("not as a rank message is encoded")
        return RankMessage(error=wire.error, agree=wire.agree, payload=wire.payload)
    except Exception as e:
        return RankMessage(error=f"its message cannot be read: {type(e).__name__}")


def _held(agree: bytes) -> str:
    return f"{len(agree)} bytes with digest {hashlib.sha256(agree).hexdigest()[:16]}"


def _ranks(ranks: list[int]) -> str:
    return f"rank {ranks[0]}" if len(ranks) == 1 else f"ranks {ranks}"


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
    packed = _pack(message)
    if group is None or group.world_size == 1:
        gathered = [packed]
    elif getattr(group, "cpu_group", None) is None:
        raise RankSyncError("The load group has no CPU process group to sync over")
    else:
        # A process group numbers its members in ascending order of their global
        # rank, and the messages come back in that order.
        members = list(getattr(group, "ranks", None) or ())
        if members != sorted(members):
            raise RankSyncError(
                f"The ranks of the load group are not in ascending order: {members}"
            )
        group.barrier()
        gathered = group.all_gather_object(packed)
    messages = [_unpack(raw) for raw in gathered]
    # Built from gathered messages only so every rank raises the exact same text.
    failed: dict[str, list[int]] = {}
    ranks_by_value: dict[bytes, list[int]] = {}
    for rank, msg in enumerate(messages):
        if msg.error is not None:
            failed.setdefault(msg.error, []).append(rank)
        else:
            ranks_by_value.setdefault(msg.agree, []).append(rank)
    room = max(_MAX_REPORT_CHARS // max(len(failed), 1), 64)
    problems = [
        f"{_ranks(ranks)}: {error if len(error) <= room else error[:room] + '...'}"
        for error, ranks in failed.items()
    ]
    if len(ranks_by_value) > 1:
        problems.append(
            "the ranks disagree: "
            + "; ".join(
                f"{_ranks(ranks)} hold {_held(value)}"
                for value, ranks in ranks_by_value.items()
            )
        )
    if problems:
        raise RankSyncError(
            f"{len(messages)} rank(s) synced and cannot go on together: "
            + "; ".join(problems)
        )
    return messages
