"""PD control-plane messages shared by every transfer backend.

Each struct is what a backend's legacy (pre-negotiation) parser produces and
what its handlers take; the frames are built and parsed in ``common.legacy``
and each backend's ``wire.legacy``.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional

import msgspec

logger = logging.getLogger(__name__)


class WireError(ValueError):
    """A received message this rank must drop."""


class _Message(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    pass


class KvStatus(_Message):
    """Prefill rank -> decode rank: bootstrap readiness or transfer outcome."""

    room: int
    status: int
    prefill_rank: int
    failure_reason: Optional[str] = None
    generation: Optional[int] = None


class AbortNotification(_Message):
    """Decode rank -> prefill rank. The return address and generation are absent
    when decode does not wait for an ack."""

    room: int
    decode_ip: Optional[str] = None
    decode_port: Optional[int] = None
    generation: Optional[int] = None

    def deferred_ack_target(self) -> Optional[AckTarget]:
        if self.decode_ip is None or self.decode_port is None:
            return None
        if self.generation is None:
            # Normal for a decode that did not arm (e.g. a prealloc abort before
            # metadata was published): it does not wait for an ACK. An older
            # decode that does wait falls back to its release timeout.
            logger.debug(
                "Generation-less ABORT for room %s; no deferred ACK", self.room
            )
            return None
        return AckTarget(self.decode_ip, self.decode_port, self.generation)


class AbortAck(_Message):
    """Prefill rank -> decode rank: the aborted room's transfer drained."""

    room: int
    prefill_rank: int
    generation: Optional[int] = None


class AckTarget(NamedTuple):
    ip: str
    port: int
    generation: int


class Bootstrap(_Message):
    """Decode rank -> prefill rank under deferred decode allocation: the
    endpoint to tell when the room's prefill is ready."""

    room: int
    host: str
    port: int
    required_dst_info_num: int
    generation: Optional[int] = None


class ChunkReady(_Message):
    """Prefill rank -> decode rank: a staging chunk's RDMA write completed."""

    room: int
    chunk_idx: int
    page_start: int
    num_pages: int
    # The prefill's key for the decode rank, which names the chunk's writer.
    writer_id: str
    prefill_rank: Optional[int] = None


class StagingReq(_Message):
    """Prefill rank -> decode rank: allocate staging for one chunk."""

    room: int
    chunk_idx: int
    num_pages: int
    # The prefill's key for this decode rank, echoed in StagingRsp and Watermark.
    session_id: str
    pp_rank: Optional[int] = None


class StagingRsp(_Message):
    """Decode rank -> prefill rank: where the chunk's staging region is."""

    room: int
    chunk_idx: int
    offset: int
    round: int
    end: int
    session_id: str


class Watermark(_Message):
    """Decode rank -> prefill rank: how far the staging ring has been freed."""

    round: int
    tail: int
    session_id: str
