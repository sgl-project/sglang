"""Mooncake's legacy (pre-negotiation) REGISTER, TRANSFER and AUX_DATA frames.

Frozen: build and parse them byte for byte as releases before the versioned
wire format did. Parsers return what the handlers use (KVArgsRegisterInfo,
TransferInfo, AuxData); encoders take the sender's values.
"""

from __future__ import annotations

import struct
from typing import Callable, List, Optional, Sequence, Union

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.legacy import (
    ABORT_ACK_TAG,
    ABORT_TAG,
    CHUNK_READY_TAG,
    STAGING_REQ_TAG,
    STAGING_RSP_TAG,
    WATERMARK_TAG,
)
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    ChunkReady,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireError,
)
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.common.utils import pack_int_lists, unpack_int_lists
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeBufferDesc
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)


class AuxData(msgspec.Struct, frozen=True):
    """One metadata buffer row a prefill rank sends a decode rank over TCP."""

    room: int
    buffer_index: int
    aux_index: int
    data: bytes


AUX_DATA_TAG = b"AUX_DATA"
# Frame 0 of a legacy REGISTER, where a TRANSFER carries its room.
_LEGACY_REGISTER_ROOM = b"None"


def _pack_u64s(values: Sequence[int]) -> bytes:
    return struct.pack(f"{len(values)}Q", *values)


def _unpack_u64s(buf: bytes) -> List[int]:
    return list(struct.unpack(f"{len(buf) // 8}Q", buf))


def _ascii(value) -> bytes:
    return str(value).encode("ascii")


def _int_or(msg: List[bytes], index: int, default):
    return (
        int(msg[index].decode("ascii")) if len(msg) > index and msg[index] else default
    )


# ======== REGISTER ========


def encode_register(registration: KVArgsRegisterInfo) -> List[bytes]:
    """The decode rank's own registration, as REGISTER frames."""
    layout = registration.layout
    if layout.staging_total_size < 0:
        raise ValueError(
            f"REGISTER has a negative staging size: {layout.staging_total_size}"
        )
    staging = registration.has_staging
    bases = registration.desc.bases
    if staging:
        if not bases:
            raise ValueError("Staging registration has no exported buffers")
        kv, aux, state = registration.keys.unflatten(bases[:-1])
    else:
        kv, aux, state = registration.keys.unflatten(bases)
    return [
        _LEGACY_REGISTER_ROOM,
        registration.endpoint.encode("ascii"),
        _ascii(registration.dst_port),
        registration.session_id.encode("ascii"),
        _pack_u64s(kv),
        _pack_u64s(aux),
        # Always sent, empty unless the decode exchanges aux item lengths.
        b"" if layout.aux_item_lens is None else _pack_u64s(layout.aux_item_lens),
        pack_int_lists(state, "Q"),
        _ascii(layout.tp_rank),
        _ascii(layout.attn_tp_size),
        _ascii(layout.kv_item_len),
        pack_int_lists(layout.state_item_lens, "I"),
        pack_int_lists(layout.state_dim_per_tensor, "I"),
        struct.pack(f"{len(layout.kv_layer_ids)}I", *layout.kv_layer_ids),
        pack_int_lists(layout.state_layer_ids, "I"),
        struct.pack("Q", registration.desc.bases[-1]) if staging else b"",
        _ascii(layout.staging_total_size) if staging else b"",
        _ascii(layout.dcp_size),
        _ascii(layout.dcp_rank),
        _pack_u64s(layout.staging_slot_layer_ids),
        _pack_u64s(layout.kv_item_lens),
        b"1" if layout.draft_rows_dcp_collapsed else b"0",
        b"" if layout.num_draft_entries is None else _ascii(layout.num_draft_entries),
        b"1" if layout.needs_full_draft_kv else b"0",
        b"" if layout.dsa_index_k_layout is None else _ascii(layout.dsa_index_k_layout),
    ]


def parse_register(msg: List[bytes]) -> KVArgsRegisterInfo:
    """Frames appended after the first release parse as absent from an older peer."""
    staging_base_ptr = (
        struct.unpack("Q", msg[15])[0] if len(msg) > 15 and len(msg[15]) == 8 else 0
    )
    staging_total_size = _int_or(msg, 16, 0)
    kv, aux, state = (
        _unpack_u64s(msg[4]),
        _unpack_u64s(msg[5]),
        unpack_int_lists(msg[7], "Q"),
    )
    bases = [*kv, *aux]
    for ptrs in state:
        bases.extend(ptrs)
    if staging_total_size > 0:
        bases.append(staging_base_ptr)
    return KVArgsRegisterInfo(
        endpoint=msg[1].decode("ascii"),
        dst_port=int(msg[2].decode("ascii")),
        keys=BufferKeys.for_buffers(kv, aux, state),
        desc=MooncakeBufferDesc(session_id=msg[3].decode("ascii"), bases=bases),
        layout=PeerLayout(
            aux_item_lens=_unpack_u64s(msg[6]) if msg[6] else None,
            tp_rank=int(msg[8].decode("ascii")),
            attn_tp_size=int(msg[9].decode("ascii")),
            kv_item_len=int(msg[10].decode("ascii")),
            state_item_lens=unpack_int_lists(msg[11], "I") if len(msg) > 11 else [],
            state_dim_per_tensor=(
                unpack_int_lists(msg[12], "I") if len(msg) > 12 else []
            ),
            kv_layer_ids=(
                list(struct.unpack(f"{len(msg[13]) // 4}I", msg[13]))
                if len(msg) > 13 and msg[13]
                else []
            ),
            state_layer_ids=(
                unpack_int_lists(msg[14], "I") if len(msg) > 14 and msg[14] else []
            ),
            staging_total_size=staging_total_size,
            dcp_size=_int_or(msg, 17, 1),
            dcp_rank=_int_or(msg, 18, 0),
            kv_item_lens=_unpack_u64s(msg[20]) if len(msg) > 20 and msg[20] else [],
            draft_rows_dcp_collapsed=len(msg) > 21 and msg[21] == b"1",
            num_draft_entries=_int_or(msg, 22, None),
            needs_full_draft_kv=len(msg) <= 23 or msg[23] != b"0",
            staging_slot_layer_ids=_unpack_u64s(msg[19])
            if len(msg) > 19 and msg[19]
            else [],
            dsa_index_k_layout=(
                msg[24].decode("ascii") if len(msg) > 24 and msg[24] else None
            ),
        ),
    )


def is_register(msg: List[bytes]) -> bool:
    return msg[0] == _LEGACY_REGISTER_ROOM


# ======== TRANSFER ========


def encode_transfer(
    *,
    room: int,
    host: str,
    port: int,
    session_id: str,
    kv_indices: npt.NDArray[np.int32],
    aux_index: Optional[int],
    state_indices: Optional[List],
    required_dst_info_num: int,
    decode_prefix_len: Optional[int],
    is_dummy: bool,
    device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
) -> List[bytes]:
    return [
        _ascii(room),
        host.encode("ascii"),
        _ascii(port),
        session_id.encode("ascii"),
        b"" if is_dummy else np.asarray(kv_indices, dtype=np.int32).tobytes(),
        b"" if is_dummy else _ascii(aux_index),
        pack_int_lists(state_indices, "i") if not is_dummy and state_indices else b"",
        _ascii(required_dst_info_num),
        _ascii(decode_prefix_len or 0),
        (
            np.asarray(device_kv_indices, dtype=np.int32).tobytes()
            if not is_dummy and device_kv_indices is not None
            else b""
        ),
    ]


def parse_transfer(msg: List[bytes]) -> TransferInfo:
    """A legacy TRANSFER's rank is dummy iff it has neither KV nor aux index."""
    is_dummy = msg[4] == b"" and msg[5] == b""
    if is_dummy:
        dst_kv_indices = np.array([], dtype=np.int32)
        dst_aux_index = None
        dst_state_indices = []
    else:
        dst_kv_indices = np.frombuffer(msg[4], dtype=np.int32)
        dst_aux_index = int(msg[5].decode("ascii"))
        dst_state_indices = unpack_int_lists(msg[6], "i")
    return TransferInfo(
        room=int(msg[0].decode("ascii")),
        endpoint=msg[1].decode("ascii"),
        dst_port=int(msg[2].decode("ascii")),
        mooncake_session_id=msg[3].decode("ascii"),
        dst_kv_indices=dst_kv_indices,
        dst_aux_index=dst_aux_index,
        dst_state_indices=dst_state_indices,
        required_dst_info_num=int(msg[7].decode("ascii")),
        is_dummy=is_dummy,
        decode_prefix_len=_int_or(msg, 8, None),
        dst_device_kv_indices=(
            np.frombuffer(msg[9], dtype=np.int32) if len(msg) > 9 and msg[9] else None
        ),
    )


# ======== AUX_DATA ========


def encode_aux_data(aux: AuxData) -> List[bytes]:
    return [
        AUX_DATA_TAG,
        _ascii(aux.room),
        _ascii(aux.buffer_index),
        _ascii(aux.aux_index),
        struct.pack(">I", len(aux.data)),
        aux.data,
    ]


def parse_aux_data(msg: List[bytes]) -> AuxData:
    data = msg[5]
    if len(data) != struct.unpack(">I", msg[4])[0]:
        raise WireError(f"AUX_DATA length mismatch for bootstrap_room {msg[1]}")
    return AuxData(
        room=int(msg[1].decode("ascii")),
        buffer_index=int(msg[2].decode("ascii")),
        aux_index=int(msg[3].decode("ascii")),
        data=data,
    )


# ======== dispatch ========


PrefillInbound = Union[
    Watermark, StagingRsp, AbortNotification, KVArgsRegisterInfo, TransferInfo
]
DecodeInbound = Union[AuxData, ChunkReady, StagingReq, AbortAck, KvStatus]


def parse_to_prefill(msg: List[bytes]) -> Optional[PrefillInbound]:
    """A legacy message to a prefill rank, or None when it is to be dropped."""
    tag = msg[0]
    if tag == WATERMARK_TAG:
        return legacy.parse_watermark(msg)
    if tag == STAGING_RSP_TAG:
        return legacy.parse_staging_rsp(msg)
    if tag == ABORT_TAG:
        return legacy.parse_abort(msg)
    if is_register(msg):
        return parse_register(msg)
    return parse_transfer(msg)


def parse_to_decode(
    msg: List[bytes],
    *,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[DecodeInbound]:
    """A legacy message to a decode rank, or None when it is to be dropped.
    KV_STATUS has no tag, so anything unrecognized is parsed as one."""
    tag = msg[0]
    if tag == AUX_DATA_TAG:
        return parse_aux_data(msg)
    if tag == CHUNK_READY_TAG:
        return legacy.parse_chunk_ready(msg)
    if tag == STAGING_REQ_TAG:
        return legacy.parse_staging_req(msg)
    if tag == ABORT_ACK_TAG:
        if not accept_abort_ack:
            return None
        return legacy.parse_abort_ack(msg)
    return parse_kv_status(msg)
