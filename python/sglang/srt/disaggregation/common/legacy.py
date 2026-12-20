"""Legacy (pre-negotiation) frames of the control messages every backend shares.

Frozen: build and parse them byte for byte as releases before the versioned
wire format did. Each message is a tag frame followed by one decimal ASCII
frame per field, except that AUX_DATA ends with a big-endian u32 length frame
and the raw row. Backend-specific legacy frames live in each backend's own
``wire.legacy`` module.
"""

from __future__ import annotations

import logging
import struct
from typing import Callable, Dict, List, Optional, Type

import msgspec

from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AuxData,
    Bootstrap,
    ChunkReady,
    StagingReq,
    StagingRsp,
    Watermark,
    WireError,
)

logger = logging.getLogger(__name__)

ABORT_TAG = b"ABORT"
ABORT_ACK_TAG = b"ABORT_ACK"
AUX_DATA_TAG = b"AUX_DATA"
BOOTSTRAP_TAG = b"BOOTSTRAP"
CHUNK_READY_TAG = b"CHUNK_READY"
STAGING_REQ_TAG = b"STAGING_REQ"
STAGING_RSP_TAG = b"STAGING_RSP"
WATERMARK_TAG = b"WATERMARK"


def _ascii(value) -> bytes:
    return str(value).encode("ascii")


# ======== ABORT ========


def parse_abort(msg: List[bytes]) -> Optional[AbortNotification]:
    if len(msg) < 2:
        logger.warning("Malformed ABORT message: too few frames (%d)", len(msg))
        return None

    try:
        room = int(msg[1].decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        logger.warning("Malformed ABORT message: invalid room field %r", msg[1])
        return None

    if len(msg) < 4:
        return AbortNotification(room=room)

    try:
        decode_ip = msg[2].decode("ascii")
        decode_port = int(msg[3].decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        logger.warning("Malformed ABORT message: invalid return address")
        return AbortNotification(room=room)

    generation = None
    if len(msg) >= 5:
        try:
            generation = int(msg[4].decode("ascii"))
        except (ValueError, UnicodeDecodeError):
            logger.warning("Malformed ABORT message: invalid generation")
    return AbortNotification(
        room=room,
        decode_ip=decode_ip,
        decode_port=decode_port,
        generation=generation,
    )


def _encode_abort(body: AbortNotification) -> List[bytes]:
    frames = [ABORT_TAG, _ascii(body.room)]
    if body.decode_ip is not None and body.decode_port is not None:
        frames.extend([body.decode_ip.encode("ascii"), _ascii(body.decode_port)])
        if body.generation is not None:
            frames.append(_ascii(body.generation))
    return frames


# ======== ABORT_ACK ========


def parse_abort_ack(msg: List[bytes]) -> Optional[AbortAck]:
    if len(msg) < 3:
        logger.warning("Incomplete ABORT_ACK received")
        return None
    try:
        return AbortAck(
            room=int(msg[1].decode("ascii")),
            prefill_rank=int(msg[2].decode("ascii")),
            generation=(int(msg[3].decode("ascii")) if len(msg) >= 4 else None),
        )
    except (ValueError, UnicodeDecodeError):
        logger.warning("Malformed ABORT_ACK received")
        return None


def _encode_abort_ack(body: AbortAck) -> List[bytes]:
    frames = [ABORT_ACK_TAG, _ascii(body.room), _ascii(body.prefill_rank)]
    if body.generation is not None:
        frames.append(_ascii(body.generation))
    return frames


# ======== AUX_DATA ========


def parse_aux_data(msg: List[bytes]) -> AuxData:
    room = int(msg[1].decode("ascii"))
    buffer_index = int(msg[2].decode("ascii"))
    aux_index = int(msg[3].decode("ascii"))
    data_length = struct.unpack(">I", msg[4])[0]
    data = msg[5]
    if len(data) != data_length:
        raise WireError(f"AUX_DATA length mismatch for bootstrap_room {room}")
    return AuxData(room=room, buffer_index=buffer_index, aux_index=aux_index, data=data)


def _encode_aux_data(body: AuxData) -> List[bytes]:
    return [
        AUX_DATA_TAG,
        _ascii(body.room),
        _ascii(body.buffer_index),
        _ascii(body.aux_index),
        struct.pack(">I", len(body.data)),
        body.data,
    ]


# ======== BOOTSTRAP ========


def _encode_bootstrap(body: Bootstrap) -> List[bytes]:
    return [
        BOOTSTRAP_TAG,
        _ascii(body.room),
        body.host.encode("ascii"),
        _ascii(body.port),
        _ascii(body.required_dst_info_num),
    ]


# ======== CHUNK_READY ========


def parse_chunk_ready(msg: List[bytes]) -> Optional[ChunkReady]:
    try:
        room, chunk_idx, page_start, num_pages = (
            int(part.decode("ascii")) for part in msg[1:5]
        )
        writer_id = msg[5].decode("ascii")
        prefill_rank = int(msg[6].decode("ascii")) if len(msg) > 6 and msg[6] else None
    except (IndexError, ValueError, UnicodeDecodeError):
        logger.warning("Dropping malformed CHUNK_READY message")
        return None
    return ChunkReady(
        room=room,
        chunk_idx=chunk_idx,
        page_start=page_start,
        num_pages=num_pages,
        writer_id=writer_id,
        prefill_rank=prefill_rank,
    )


def _encode_chunk_ready(body: ChunkReady) -> List[bytes]:
    frames = [
        CHUNK_READY_TAG,
        _ascii(body.room),
        _ascii(body.chunk_idx),
        _ascii(body.page_start),
        _ascii(body.num_pages),
        body.writer_id.encode("ascii"),
    ]
    if body.prefill_rank is not None:
        frames.append(_ascii(body.prefill_rank))
    return frames


# ======== STAGING_REQ ========


def parse_staging_req(msg: List[bytes]) -> StagingReq:
    return StagingReq(
        room=int(msg[1].decode("ascii")),
        chunk_idx=int(msg[2].decode("ascii")),
        num_pages=int(msg[3].decode("ascii")),
        session_id=msg[4].decode("ascii"),
        pp_rank=int(msg[5].decode("ascii")) if len(msg) > 5 else None,
    )


def _encode_staging_req(body: StagingReq) -> List[bytes]:
    frames = [
        STAGING_REQ_TAG,
        _ascii(body.room),
        _ascii(body.chunk_idx),
        _ascii(body.num_pages),
        body.session_id.encode("ascii"),
    ]
    if body.pp_rank is not None:
        frames.append(_ascii(body.pp_rank))
    return frames


# ======== STAGING_RSP ========


def parse_staging_rsp(msg: List[bytes]) -> StagingRsp:
    return StagingRsp(
        room=int(msg[1].decode("ascii")),
        chunk_idx=int(msg[2].decode("ascii")),
        offset=int(msg[3].decode("ascii")),
        round=int(msg[4].decode("ascii")),
        end=int(msg[5].decode("ascii")),
        session_id=msg[6].decode("ascii"),
    )


def _encode_staging_rsp(body: StagingRsp) -> List[bytes]:
    return [
        STAGING_RSP_TAG,
        _ascii(body.room),
        _ascii(body.chunk_idx),
        _ascii(body.offset),
        _ascii(body.round),
        _ascii(body.end),
        body.session_id.encode("ascii"),
    ]


# ======== WATERMARK ========


def parse_watermark(msg: List[bytes]) -> Watermark:
    return Watermark(
        round=int(msg[1].decode("ascii")),
        tail=int(msg[2].decode("ascii")),
        session_id=msg[3].decode("ascii") if len(msg) > 3 else "",
    )


def _encode_watermark(body: Watermark) -> List[bytes]:
    return [
        WATERMARK_TAG,
        _ascii(body.round),
        _ascii(body.tail),
        body.session_id.encode("ascii"),
    ]


_ENCODERS: Dict[Type[msgspec.Struct], Callable[..., List[bytes]]] = {
    AbortNotification: _encode_abort,
    AbortAck: _encode_abort_ack,
    AuxData: _encode_aux_data,
    Bootstrap: _encode_bootstrap,
    ChunkReady: _encode_chunk_ready,
    StagingReq: _encode_staging_req,
    StagingRsp: _encode_staging_rsp,
    Watermark: _encode_watermark,
}


def encode(body: msgspec.Struct) -> List[bytes]:
    """The legacy frames of a shared message."""
    return _ENCODERS[type(body)](body)
