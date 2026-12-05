"""PD control-plane messages shared by every transfer backend.

Each struct is what a backend's legacy (pre-negotiation) parser produces
and, except for the staging messages, also the body of a v1 message. Legacy
frames are built and parsed in ``common.legacy`` and each backend's
``wire.legacy``; which struct a v1 message carries is fixed by each backend's
``wire`` package. The
staging messages' legacy structs carry the prefill's transport key for the
decode rank; their ``*V1`` bodies name the decode rank by address instead,
like every other v1 message. Bodies are ``array_like`` (fields go on the wire
by position) and receivers reject unknown trailing fields, so changing a body's
fields needs a new Transport Ver. Large index arrays travel as separate ZMQ
frames referenced by ``BlobRef``.
"""

from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Sequence

import msgspec
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

# 0-based index into the message's ZMQ frames[1:].
BlobRef = int


class WireVersion(NamedTuple):
    """A (Header Ver, Transport Ver) pair; (0, 0) is a backend's legacy format."""

    header_ver: int
    transport_ver: int


LEGACY_WIRE = WireVersion(header_ver=0, transport_ver=0)


class WireError(ValueError):
    """A received message this rank must drop."""


class Inbound(msgspec.Struct, frozen=True, gc=False):
    """A received message: its body, and the frames its BlobRefs index."""

    version: WireVersion
    body: msgspec.Struct
    blobs: Sequence[bytes] = ()

    def blob(self, ref: BlobRef) -> bytes:
        if not 0 <= ref < len(self.blobs):
            raise WireError(f"blob {ref} of {len(self.blobs)}")
        return self.blobs[ref]

    def int32s(self, ref: BlobRef) -> npt.NDArray[np.int32]:
        buf = self.blob(ref)
        if len(buf) % 4:
            raise WireError(f"int32 blob {ref} has {len(buf)} bytes")
        return np.frombuffer(buf, dtype="<i4")


def int32_blob(values) -> bytes:
    return np.ascontiguousarray(values, dtype="<i4").tobytes()


class _Message(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    pass


class Register(_Message):
    """Decode rank -> prefill rank, once per rank pair before any Transfer."""

    host: str
    port: int
    # Transport-private buffer description, decoded by the header's Transport Ver.
    export: BlobRef
    tp_rank: int
    attn_tp_size: int
    # 0 when a pool has no full-token contiguous KV.
    kv_item_len: int
    kv_item_lens: List[int] = []
    # None unless the decode exchanges metadata buffer sizes.
    aux_item_lens: Optional[List[int]] = None
    state_item_lens: List[List[int]] = []
    state_dim_per_tensor: List[List[int]] = []
    kv_layer_ids: List[int] = []
    state_layer_ids: List[List[int]] = []
    dcp_size: int = 1
    dcp_rank: int = 0
    draft_rows_dcp_collapsed: bool = False
    num_draft_entries: Optional[int] = None
    needs_full_draft_kv: bool = True
    staging_total_size: int = 0
    staging_slot_layer_ids: List[int] = []


class Transfer(_Message):
    """Decode rank -> prefill rank, per request: where to write its KV."""

    room: int
    # The sending decode rank; (host, port) is the peer key.
    host: str
    port: int
    required_dst_info_num: int
    is_dummy: bool = False
    # int32 page indices; None on a dummy rank.
    kv_indices: Optional[BlobRef] = None
    aux_index: Optional[int] = None
    # One int32 blob per state component, parallel to the receiver's state_types.
    state_indices: List[BlobRef] = []
    decode_prefix_len: int = 0
    device_kv_indices: Optional[BlobRef] = None


class KvStatus(_Message):
    """Prefill rank -> decode rank: bootstrap readiness or transfer outcome."""

    room: int
    status: int
    prefill_rank: int
    failure_reason: Optional[str] = None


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


class AuxData(_Message):
    """Prefill rank -> decode rank: one metadata buffer row sent over TCP."""

    room: int
    buffer_index: int
    aux_index: int
    data: BlobRef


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
