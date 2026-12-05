"""Mooncake's legacy (pre-negotiation) REGISTER, TRANSFER and AUX_DATA frames.

Frozen: build and parse them byte for byte as releases before the versioned
wire format did. A legacy REGISTER's buffers are repacked into the Transport
Ver 1 export, so its parser yields the same structs a v1 one does.
"""

from __future__ import annotations

import struct
from typing import Callable, List, Optional, Sequence

import msgspec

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
    LEGACY_WIRE,
    AuxData,
    Inbound,
    KvStatus,
    Register,
    Transfer,
    WireError,
)
from sglang.srt.disaggregation.common.utils import (
    pack_int_lists,
    pack_list_of_buffers,
    unpack_int_lists,
    unpack_list_of_buffers,
)


class MooncakeExport(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    """A decode rank's Mooncake buffers, opaque to the shared protocol."""

    session_id: str
    kv_ptrs: List[int]
    aux_ptrs: List[int]
    state_data_ptrs: List[List[int]] = []
    staging_base_ptr: int = 0


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(MooncakeExport)


def encode_export(export: MooncakeExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes) -> MooncakeExport:
    try:
        return _export_decoder.decode(buf)
    except msgspec.DecodeError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e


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


def encode_register(register: Register, export: MooncakeExport) -> List[bytes]:
    staging = export.staging_base_ptr != 0 or register.staging_total_size != 0
    return [
        _LEGACY_REGISTER_ROOM,
        register.host.encode("ascii"),
        _ascii(register.port),
        export.session_id.encode("ascii"),
        _pack_u64s(export.kv_ptrs),
        _pack_u64s(export.aux_ptrs),
        # Always sent, empty unless the decode exchanges aux item lengths.
        b"" if register.aux_item_lens is None else _pack_u64s(register.aux_item_lens),
        pack_int_lists(export.state_data_ptrs, "Q"),
        _ascii(register.tp_rank),
        _ascii(register.attn_tp_size),
        _ascii(register.kv_item_len),
        pack_int_lists(register.state_item_lens, "I"),
        pack_int_lists(register.state_dim_per_tensor, "I"),
        struct.pack(f"{len(register.kv_layer_ids)}I", *register.kv_layer_ids),
        pack_int_lists(register.state_layer_ids, "I"),
        struct.pack("Q", export.staging_base_ptr) if staging else b"",
        _ascii(register.staging_total_size) if staging else b"",
        _ascii(register.dcp_size),
        _ascii(register.dcp_rank),
        _pack_u64s(register.staging_slot_layer_ids),
        _pack_u64s(register.kv_item_lens),
        b"1" if register.draft_rows_dcp_collapsed else b"0",
        (
            b""
            if register.num_draft_entries is None
            else _ascii(register.num_draft_entries)
        ),
        b"1" if register.needs_full_draft_kv else b"0",
    ]


def parse_register(msg: List[bytes]) -> Inbound:
    """Frames appended after the first release parse as absent from an older peer."""
    staging_base_ptr = (
        struct.unpack("Q", msg[15])[0] if len(msg) > 15 and len(msg[15]) == 8 else 0
    )
    staging_total_size = _int_or(msg, 16, 0)
    has_staging = staging_base_ptr != 0 or staging_total_size != 0
    export = MooncakeExport(
        session_id=msg[3].decode("ascii"),
        kv_ptrs=_unpack_u64s(msg[4]),
        aux_ptrs=_unpack_u64s(msg[5]),
        state_data_ptrs=unpack_int_lists(msg[7], "Q"),
        staging_base_ptr=staging_base_ptr,
    )
    register = Register(
        host=msg[1].decode("ascii"),
        port=int(msg[2].decode("ascii")),
        export=0,
        tp_rank=int(msg[8].decode("ascii")),
        attn_tp_size=int(msg[9].decode("ascii")),
        kv_item_len=int(msg[10].decode("ascii")),
        kv_item_lens=_unpack_u64s(msg[20]) if len(msg) > 20 and msg[20] else [],
        aux_item_lens=_unpack_u64s(msg[6]) if msg[6] else None,
        state_item_lens=unpack_int_lists(msg[11], "I") if len(msg) > 11 else [],
        state_dim_per_tensor=(unpack_int_lists(msg[12], "I") if len(msg) > 12 else []),
        kv_layer_ids=(
            list(struct.unpack(f"{len(msg[13]) // 4}I", msg[13]))
            if len(msg) > 13 and msg[13]
            else []
        ),
        state_layer_ids=(
            unpack_int_lists(msg[14], "I") if len(msg) > 14 and msg[14] else []
        ),
        dcp_size=_int_or(msg, 17, 1),
        dcp_rank=_int_or(msg, 18, 0),
        draft_rows_dcp_collapsed=len(msg) > 21 and msg[21] == b"1",
        num_draft_entries=_int_or(msg, 22, None),
        needs_full_draft_kv=len(msg) <= 23 or msg[23] != b"0",
        staging_total_size=staging_total_size,
        staging_slot_layer_ids=(
            _unpack_u64s(msg[19]) if has_staging and len(msg) > 19 and msg[19] else []
        ),
    )
    return Inbound(version=LEGACY_WIRE, body=register, blobs=[encode_export(export)])


def is_register(msg: List[bytes]) -> bool:
    return msg[0] == _LEGACY_REGISTER_ROOM


# ======== TRANSFER ========


def encode_transfer(
    transfer: Transfer, blobs: Sequence[bytes], *, session_id: str
) -> List[bytes]:
    def blob(ref: Optional[int]) -> bytes:
        return b"" if ref is None else blobs[ref]

    return [
        _ascii(transfer.room),
        transfer.host.encode("ascii"),
        _ascii(transfer.port),
        session_id.encode("ascii"),
        blob(transfer.kv_indices),
        b"" if transfer.is_dummy else _ascii(transfer.aux_index),
        pack_list_of_buffers([blobs[ref] for ref in transfer.state_indices]),
        _ascii(transfer.required_dst_info_num),
        _ascii(transfer.decode_prefix_len),
        blob(transfer.device_kv_indices),
    ]


def parse_transfer(msg: List[bytes]) -> Inbound:
    """A legacy TRANSFER's rank is dummy iff it has neither KV nor aux index.
    Its last blob is the sender's session id; read it with transfer_session_id."""
    room = int(msg[0].decode("ascii"))
    host = msg[1].decode("ascii")
    port = int(msg[2].decode("ascii"))
    required_dst_info_num = int(msg[7].decode("ascii"))
    decode_prefix_len = _int_or(msg, 8, 0)
    if msg[4] == b"" and msg[5] == b"":
        transfer = Transfer(
            room=room,
            host=host,
            port=port,
            required_dst_info_num=required_dst_info_num,
            is_dummy=True,
            decode_prefix_len=decode_prefix_len,
        )
        return Inbound(version=LEGACY_WIRE, body=transfer, blobs=[msg[3]])
    state_blobs = unpack_list_of_buffers(msg[6])
    blobs = [msg[4], *state_blobs]
    device_kv_indices = None
    if len(msg) > 9 and msg[9]:
        device_kv_indices = len(blobs)
        blobs.append(msg[9])
    blobs.append(msg[3])
    transfer = Transfer(
        room=room,
        host=host,
        port=port,
        required_dst_info_num=required_dst_info_num,
        kv_indices=0,
        aux_index=int(msg[5].decode("ascii")),
        state_indices=list(range(1, 1 + len(state_blobs))),
        decode_prefix_len=decode_prefix_len,
        device_kv_indices=device_kv_indices,
    )
    return Inbound(version=LEGACY_WIRE, body=transfer, blobs=blobs)


def transfer_session_id(inbound: Inbound) -> str:
    """The Mooncake session id a legacy TRANSFER carries for its sender."""
    return inbound.blobs[-1].decode("ascii")


# ======== AUX_DATA ========


def encode_aux_data(aux: AuxData, data: bytes) -> List[bytes]:
    return [
        AUX_DATA_TAG,
        _ascii(aux.room),
        _ascii(aux.buffer_index),
        _ascii(aux.aux_index),
        struct.pack(">I", len(data)),
        data,
    ]


def parse_aux_data(msg: List[bytes]) -> Inbound:
    data = msg[5]
    if len(data) != struct.unpack(">I", msg[4])[0]:
        raise WireError(f"AUX_DATA length mismatch for bootstrap_room {msg[1]}")
    aux = AuxData(
        room=int(msg[1].decode("ascii")),
        buffer_index=int(msg[2].decode("ascii")),
        aux_index=int(msg[3].decode("ascii")),
        data=0,
    )
    return Inbound(version=LEGACY_WIRE, body=aux, blobs=[data])


# ======== dispatch ========


def parse_to_prefill(msg: List[bytes]) -> Optional[Inbound]:
    """A legacy message to a prefill rank, or None when it is to be dropped."""
    tag = msg[0]
    if tag == WATERMARK_TAG:
        return Inbound(version=LEGACY_WIRE, body=legacy.parse_watermark(msg))
    if tag == STAGING_RSP_TAG:
        return Inbound(version=LEGACY_WIRE, body=legacy.parse_staging_rsp(msg))
    if tag == ABORT_TAG:
        notification = legacy.parse_abort(msg)
        if notification is None:
            return None
        return Inbound(version=LEGACY_WIRE, body=notification)
    if is_register(msg):
        return parse_register(msg)
    return parse_transfer(msg)


def parse_to_decode(
    msg: List[bytes],
    *,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[Inbound]:
    """A legacy message to a decode rank, or None when it is to be dropped.
    KV_STATUS has no tag, so anything unrecognized is parsed as one."""
    tag = msg[0]
    if tag == AUX_DATA_TAG:
        return parse_aux_data(msg)
    if tag == CHUNK_READY_TAG:
        chunk = legacy.parse_chunk_ready(msg)
        return None if chunk is None else Inbound(version=LEGACY_WIRE, body=chunk)
    if tag == STAGING_REQ_TAG:
        return Inbound(version=LEGACY_WIRE, body=legacy.parse_staging_req(msg))
    if tag == ABORT_ACK_TAG:
        if not accept_abort_ack:
            return None
        ack = legacy.parse_abort_ack(msg)
        return None if ack is None else Inbound(version=LEGACY_WIRE, body=ack)
    status = parse_kv_status(msg)
    return None if status is None else Inbound(version=LEGACY_WIRE, body=status)
