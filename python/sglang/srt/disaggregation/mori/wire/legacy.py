"""Mori's legacy (pre-negotiation) REGISTER, TRANSFER and AUX_DATA frames.

Frames 0..16 are frozen byte for byte to match releases before the versioned
wire format; REGISTER appends optional trailing frame 17 (dst_aux_item_lens),
which older peers ignore and parse_register treats as optional. Parsers return
what the handlers use (KVArgsRegisterInfo, TransferInfo, AuxData); encoders
take the sender's values.
"""

from __future__ import annotations

import struct
from typing import Callable, List, Optional, Union

import msgspec
import numpy as np
import numpy.typing as npt
from mori.io import EngineDesc

from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.legacy import ABORT_ACK_TAG, ABORT_TAG
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    KvStatus,
    WireError,
)
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.common.utils import pack_int_lists, unpack_int_lists
from sglang.srt.disaggregation.mori.buffers import BufferKeys, MoriBufferDesc
from sglang.srt.disaggregation.mori.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)

# Frame 0 of every REGISTER, TRANSFER and KV_STATUS.
GUARD = b"MoriMsgGuard"
AUX_DATA_TAG = b"AUX_DATA"
# Where a TRANSFER carries its room, after GUARD.
_REGISTER_ROOM = b"None"


class AuxData(msgspec.Struct, frozen=True):
    """One metadata buffer row a prefill rank sends a decode rank over TCP."""

    room: int
    buffer_index: int
    aux_index: int
    data: bytes


def _ascii(value) -> bytes:
    return str(value).encode("ascii")


def _has(msg: List[bytes], index: int) -> bool:
    return len(msg) > index and msg[index] != b""


def _pack_state_indices(
    state_indices: Optional[List[Optional[npt.NDArray[np.int32]]]],
) -> bytes:
    if not state_indices:
        return b""
    lists = [(arr.tolist() if arr is not None else []) for arr in state_indices]
    return pack_int_lists(lists, "i")


def _unpack_state_indices(buf: bytes) -> List[npt.NDArray[np.int32]]:
    if not buf:
        return []
    return [np.asarray(lst, dtype=np.int32) for lst in unpack_int_lists(buf, "i")]


_mem_desc_list_decoder = msgspec.msgpack.Decoder(List[bytes])
_mem_desc_lists_decoder = msgspec.msgpack.Decoder(List[List[Optional[bytes]]])


def _pack_mem_desc_list(packed_descs: List[Optional[bytes]]) -> bytes:
    if not packed_descs:
        return b""
    return msgspec.msgpack.encode(packed_descs)


def _unpack_mem_desc_list(blob: bytes) -> List[bytes]:
    if not blob:
        return []
    return _mem_desc_list_decoder.decode(blob)


def _pack_mem_desc_lists(packed_descs_per_comp: List[List[Optional[bytes]]]) -> bytes:
    if not packed_descs_per_comp:
        return b""
    return msgspec.msgpack.encode(packed_descs_per_comp)


def _unpack_mem_desc_lists(blob: bytes) -> List[List[Optional[bytes]]]:
    if not blob:
        return []
    return _mem_desc_lists_decoder.decode(blob)


# ======== REGISTER ========


def encode_register(registration: KVArgsRegisterInfo) -> List[bytes]:
    """The decode rank's own registration, as REGISTER frames."""
    layout = registration.layout
    desc = registration.desc
    kv, aux, state = registration.keys.unflatten(desc.mem_descs)
    return [
        GUARD,
        _REGISTER_ROOM,
        registration.endpoint.encode("ascii"),
        _ascii(registration.dst_port),
        desc.engine_desc,
        _pack_mem_desc_list(kv),
        _pack_mem_desc_list(aux),
        _pack_mem_desc_lists(state),
        _ascii(registration.gpu_id),
        _ascii(layout.attn_tp_size),
        _ascii(layout.tp_rank),
        _ascii(layout.kv_item_len),
        pack_int_lists(layout.state_item_lens, "I"),
        pack_int_lists(layout.state_dim_per_tensor, "I"),
        _ascii(layout.dcp_size),
        _ascii(layout.dcp_rank),
        pack_int_lists(layout.state_layer_ids, "I"),
        struct.pack(f"<{len(layout.kv_layer_ids)}I", *layout.kv_layer_ids),
        (
            struct.pack(f"<{len(layout.aux_item_lens)}Q", *layout.aux_item_lens)
            if layout.aux_item_lens is not None
            else b""
        ),
    ]


def parse_register(msg: List[bytes]) -> KVArgsRegisterInfo:
    """``msg`` is a REGISTER after GUARD. Frames appended after the first
    release parse as absent from an older peer."""
    kv = _unpack_mem_desc_list(msg[4])
    aux = _unpack_mem_desc_list(msg[5])
    state = _unpack_mem_desc_lists(msg[6])
    mem_descs: List[Optional[bytes]] = [*kv, *aux]
    for descs in state:
        mem_descs.extend(descs)
    return KVArgsRegisterInfo(
        endpoint=msg[1].decode("ascii"),
        dst_port=int(msg[2].decode("ascii")),
        keys=BufferKeys.for_buffers(kv, aux, state),
        desc=MoriBufferDesc(
            engine_key=EngineDesc.unpack(msg[3]).key,
            engine_desc=msg[3],
            mem_descs=mem_descs,
        ),
        layout=PeerLayout(
            tp_rank=int(msg[9].decode("ascii")),
            attn_tp_size=int(msg[8].decode("ascii")),
            kv_item_len=int(msg[10].decode("ascii")),
            state_item_lens=unpack_int_lists(msg[11], "I") if _has(msg, 11) else [],
            state_dim_per_tensor=(
                unpack_int_lists(msg[12], "I") if _has(msg, 12) else []
            ),
            dcp_size=int(msg[13].decode("ascii")) if _has(msg, 13) else 1,
            dcp_rank=int(msg[14].decode("ascii")) if _has(msg, 14) else 0,
            state_layer_ids=unpack_int_lists(msg[15], "I") if _has(msg, 15) else [],
            kv_layer_ids=(
                list(struct.unpack(f"<{len(msg[16]) // 4}I", msg[16]))
                if _has(msg, 16)
                else []
            ),
            # Absent from a decode built before the frame existed.
            aux_item_lens=(
                list(struct.unpack(f"<{len(msg[17]) // 8}Q", msg[17]))
                if _has(msg, 17)
                else None
            ),
        ),
        gpu_id=int(msg[7].decode("ascii")),
    )


# ======== TRANSFER ========


def encode_transfer(
    *,
    room: int,
    host: str,
    port: int,
    engine_key: str,
    kv_indices: npt.NDArray[np.int32],
    aux_index: Optional[int],
    state_indices: Optional[List[Optional[npt.NDArray[np.int32]]]],
    required_dst_info_num: int,
    decode_prefix_len: Optional[int],
    is_dummy: bool,
) -> List[bytes]:
    """``state_indices`` holds one flat int32 array per state component, None
    for a component with none."""
    if is_dummy:
        kv_indices_bytes = aux_bytes = state_bytes = b""
    else:
        kv_indices_bytes = (
            np.asarray(kv_indices, dtype=np.int32).tobytes() if kv_indices.size else b""
        )
        aux_bytes = _ascii(aux_index) if aux_index is not None else b""
        state_bytes = _pack_state_indices(state_indices)
    return [
        GUARD,
        _ascii(room),
        host.encode("ascii"),
        _ascii(port),
        engine_key.encode("ascii"),
        kv_indices_bytes,
        aux_bytes,
        state_bytes,
        _ascii(required_dst_info_num),
        (
            _ascii(int(decode_prefix_len))
            if decode_prefix_len is not None and decode_prefix_len > 0
            else b""
        ),
    ]


def parse_transfer(msg: List[bytes]) -> TransferInfo:
    """``msg`` is a TRANSFER after GUARD."""
    room = int(msg[0].decode("ascii"))
    endpoint = msg[1].decode("ascii")
    dst_port = int(msg[2].decode("ascii"))
    engine_key = msg[3].decode("ascii")

    if msg[4]:
        dst_kv_indices = np.frombuffer(msg[4], dtype=np.int32)
    else:
        dst_kv_indices = np.array([], dtype=np.int32)

    if msg[5]:
        dst_aux_index = int(msg[5].decode("ascii"))
    else:
        dst_aux_index = -1

    dst_state_indices = _unpack_state_indices(msg[6]) if _has(msg, 6) else []
    required_dst_info_num = int(msg[7].decode("ascii")) if len(msg) > 7 else 1
    decode_prefix_len = int(msg[8].decode("ascii")) if _has(msg, 8) else None

    # A transfer is "dummy" only when the receiver does not need any
    # kv/aux/state delivered. When decode_prefix_len > 0 and the delta is
    # exactly zero (full prefix hit), dst_kv_indices is empty but aux is
    # still needed -> not dummy.
    is_dummy = dst_kv_indices.size == 0 and dst_aux_index < 0 and not decode_prefix_len
    return TransferInfo(
        room=room,
        endpoint=endpoint,
        dst_port=dst_port,
        engine_key=engine_key,
        dst_kv_indices=dst_kv_indices,
        dst_aux_index=dst_aux_index,
        dst_state_indices=dst_state_indices,
        required_dst_info_num=required_dst_info_num,
        is_dummy=is_dummy,
        decode_prefix_len=decode_prefix_len,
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
    room = int(msg[1].decode("ascii"))
    buffer_index = int(msg[2].decode("ascii"))
    aux_index = int(msg[3].decode("ascii"))
    data_length = struct.unpack(">I", msg[4])[0]
    data = msg[5]
    if len(data) != data_length:
        raise WireError(f"AUX_DATA length mismatch for bootstrap_room {room}")
    return AuxData(room=room, buffer_index=buffer_index, aux_index=aux_index, data=data)


# ======== dispatch ========


PrefillInbound = Union[AbortNotification, KVArgsRegisterInfo, TransferInfo]
DecodeInbound = Union[AuxData, AbortAck, KvStatus]


def parse_to_prefill(msg: List[bytes]) -> Optional[PrefillInbound]:
    """A legacy message to a prefill rank, or None when it is to be dropped.
    Raises WireError on an unknown tag or a frame that does not parse."""
    try:
        return _parse_to_prefill(msg)
    except (IndexError, struct.error) as e:
        raise WireError(f"truncated or misaligned frame: {e}") from e


def _parse_to_prefill(msg: List[bytes]) -> Optional[PrefillInbound]:
    tag = msg[0]
    if tag == ABORT_TAG:
        return legacy.parse_abort(msg)
    if tag != GUARD:
        raise WireError(f"unexpected message tag {tag[:20]!r}")
    payload = msg[1:]
    if payload[0] == _REGISTER_ROOM:
        return parse_register(payload)
    return parse_transfer(payload)


def parse_to_decode(
    msg: List[bytes],
    *,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[DecodeInbound]:
    """A legacy message to a decode rank, or None when it is to be dropped.
    Raises WireError on an unknown tag or a frame that does not parse."""
    try:
        return _parse_to_decode(
            msg, accept_abort_ack=accept_abort_ack, parse_kv_status=parse_kv_status
        )
    except (IndexError, struct.error) as e:
        raise WireError(f"truncated or misaligned frame: {e}") from e


def _parse_to_decode(
    msg: List[bytes],
    *,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[DecodeInbound]:
    tag = msg[0]
    if tag == AUX_DATA_TAG:
        return parse_aux_data(msg)
    if tag == ABORT_ACK_TAG:
        if not accept_abort_ack:
            return None
        return legacy.parse_abort_ack(msg)
    if tag == GUARD:
        return parse_kv_status(msg)
    raise WireError(f"unexpected message tag {tag[:20]!r}")
