"""Mooncake's versioned wire bodies and REGISTER export blob, and the conversions
between the ``Wire*`` bodies and what the handlers take (KVArgsRegisterInfo,
TransferInfo, AuxData), as ``wire.legacy`` does for legacy frames.

Transport Ver 2 requires the CAKE KV layout in the Mooncake export. The
message bodies and all other blobs are unchanged from Transport Ver 1.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    Bootstrap,
    Inbound,
    KvStatus,
    WireAuxData,
    WireChunkReady,
    WireError,
    WireRegister,
    WireStagingReq,
    WireStagingRsp,
    WireTransfer,
    WireWatermark,
    int32_blob,
)
from sglang.srt.disaggregation.common.staging_handler import StagingRegisterInfo
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.wire.legacy import AuxData

TRANSPORT_VER = 1
CAKE_TRANSPORT_VER = 2

BODIES = {
    (MsgType.REGISTER, TRANSPORT_VER): WireRegister,
    (MsgType.TRANSFER, TRANSPORT_VER): WireTransfer,
    (MsgType.KV_STATUS, TRANSPORT_VER): KvStatus,
    (MsgType.ABORT, TRANSPORT_VER): AbortNotification,
    (MsgType.ABORT_ACK, TRANSPORT_VER): AbortAck,
    (MsgType.CHUNK_READY, TRANSPORT_VER): WireChunkReady,
    (MsgType.STAGING_REQ, TRANSPORT_VER): WireStagingReq,
    (MsgType.STAGING_RSP, TRANSPORT_VER): WireStagingRsp,
    (MsgType.WATERMARK, TRANSPORT_VER): WireWatermark,
    (MsgType.AUX_DATA, TRANSPORT_VER): WireAuxData,
    (MsgType.BOOTSTRAP, TRANSPORT_VER): Bootstrap,
}
BODIES.update(
    {(message, CAKE_TRANSPORT_VER): body for (message, _), body in BODIES.items()}
)


class MooncakeExport(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    """A decode rank's Mooncake buffers, opaque to the shared protocol: one base
    address per exported buffer, in the WireRegister's export order (KV, aux,
    each state type's, then the staging ring when staging_total_size > 0)."""

    session_id: str
    bases: List[int]


class MooncakeCakeExport(MooncakeExport):
    cake_kv_layout: str


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(MooncakeExport)
_cake_export_decoder = msgspec.msgpack.Decoder(MooncakeCakeExport)


def encode_export(export: MooncakeExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes, *, transport_ver: int = TRANSPORT_VER) -> MooncakeExport:
    decoder = (
        _cake_export_decoder if transport_ver == CAKE_TRANSPORT_VER else _export_decoder
    )
    try:
        return decoder.decode(buf)
    except ValueError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e


# ======== REGISTER ========


def encode_register(
    info: KVArgsRegisterInfo, *, transport_ver: int = TRANSPORT_VER
) -> Tuple[WireRegister, List[bytes]]:
    """The decode rank's own registration: the body and its export blob."""
    has_staging = info.staging_total_size > 0
    bases = [*info.dst_kv_ptrs, *info.dst_aux_ptrs]
    for ptrs in info.dst_state_data_ptrs:
        bases.extend(ptrs)
    if has_staging:
        bases.append(info.staging_base_ptr)
    if transport_ver == CAKE_TRANSPORT_VER:
        if info.cake_kv_layout is None:
            raise WireError("CAKE REGISTER requires the decode KV layout")
        export = MooncakeCakeExport(
            info.mooncake_session_id, bases, info.cake_kv_layout
        )
    else:
        export = MooncakeExport(session_id=info.mooncake_session_id, bases=bases)
    register = WireRegister(
        host=info.endpoint,
        port=info.dst_port,
        export=0,
        tp_rank=info.dst_tp_rank,
        attn_tp_size=info.dst_attn_tp_size,
        kv_item_len=info.dst_kv_item_len,
        num_kv_buffers=len(info.dst_kv_ptrs),
        num_aux_buffers=len(info.dst_aux_ptrs),
        num_state_buffers=[len(ptrs) for ptrs in info.dst_state_data_ptrs],
        kv_item_lens=list(info.dst_kv_item_lens),
        aux_item_lens=(
            None if info.dst_aux_item_lens is None else list(info.dst_aux_item_lens)
        ),
        state_item_lens=[list(lens) for lens in info.dst_state_item_lens],
        state_dim_per_tensor=[list(dims) for dims in info.dst_state_dim_per_tensor],
        kv_layer_ids=list(info.dst_kv_layer_ids),
        state_layer_ids=[list(ids) for ids in info.dst_state_layer_ids],
        dcp_size=info.dst_dcp_size,
        dcp_rank=info.dst_dcp_rank,
        draft_rows_dcp_collapsed=info.dst_draft_rows_dcp_collapsed,
        num_draft_entries=info.num_draft_entries,
        needs_full_draft_kv=info.dst_needs_full_draft_kv,
        staging_total_size=info.staging_total_size,
        staging_slot_layer_ids=(
            list(info.staging.slot_layer_ids) if info.staging is not None else []
        ),
    )
    return register, [encode_export(export)]


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    """Raises WireError when the export does not decode or its bases do not
    match the WireRegister's counts."""
    register: WireRegister = inbound.body
    export = decode_export(
        inbound.blob(register.export), transport_ver=inbound.version.transport_ver
    )
    counts = [
        register.num_kv_buffers,
        register.num_aux_buffers,
        *register.num_state_buffers,
    ]
    if min(counts) < 0:
        raise WireError(f"REGISTER has a negative buffer count: {counts}")
    has_staging = register.staging_total_size > 0
    expected = sum(counts) + has_staging
    bases = export.bases
    if len(bases) != expected:
        raise WireError(
            f"REGISTER exports {len(bases)} buffers, its counts say {expected}"
        )
    num_kv, num_aux = register.num_kv_buffers, register.num_aux_buffers
    kv, aux, i = bases[:num_kv], bases[num_kv : num_kv + num_aux], num_kv + num_aux
    state = []
    for n in register.num_state_buffers:
        state.append(bases[i : i + n])
        i += n
    staging_base_ptr = bases[i] if has_staging else 0
    staging = None
    if has_staging:
        staging = StagingRegisterInfo(
            base_ptr=staging_base_ptr,
            total_size=register.staging_total_size,
            slot_layer_ids=list(register.staging_slot_layer_ids),
        )
    return KVArgsRegisterInfo(
        endpoint=register.host,
        dst_port=register.port,
        mooncake_session_id=export.session_id,
        dst_kv_ptrs=kv,
        dst_aux_ptrs=aux,
        dst_aux_item_lens=(
            None if register.aux_item_lens is None else list(register.aux_item_lens)
        ),
        dst_state_data_ptrs=state,
        dst_tp_rank=register.tp_rank,
        dst_attn_tp_size=register.attn_tp_size,
        dst_kv_item_len=register.kv_item_len,
        dst_state_item_lens=[list(lens) for lens in register.state_item_lens],
        dst_state_dim_per_tensor=[list(dims) for dims in register.state_dim_per_tensor],
        dst_kv_layer_ids=list(register.kv_layer_ids),
        dst_state_layer_ids=[list(ids) for ids in register.state_layer_ids],
        staging_base_ptr=staging_base_ptr,
        staging_total_size=register.staging_total_size,
        dst_dcp_size=register.dcp_size,
        dst_dcp_rank=register.dcp_rank,
        dst_kv_item_lens=list(register.kv_item_lens),
        dst_draft_rows_dcp_collapsed=register.draft_rows_dcp_collapsed,
        num_draft_entries=register.num_draft_entries,
        dst_needs_full_draft_kv=register.needs_full_draft_kv,
        cake_kv_layout=(
            export.cake_kv_layout if isinstance(export, MooncakeCakeExport) else None
        ),
        staging=staging,
    )


# ======== TRANSFER ========


def encode_transfer(
    *,
    room: int,
    host: str,
    port: int,
    kv_indices: npt.NDArray[np.int32],
    aux_index: Optional[int],
    state_indices: Optional[List],
    required_dst_info_num: int,
    decode_prefix_len: Optional[int],
    is_dummy: bool,
    device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
) -> Tuple[WireTransfer, List[bytes]]:
    """The TRANSFER body and the blobs it references."""
    prefix_len = decode_prefix_len or 0
    if is_dummy:
        return (
            WireTransfer(
                room=room,
                host=host,
                port=port,
                required_dst_info_num=required_dst_info_num,
                is_dummy=True,
                decode_prefix_len=prefix_len,
            ),
            [],
        )
    blobs = [int32_blob(kv_indices)]
    blobs.extend(int32_blob(indices) for indices in state_indices or [])
    state_refs = list(range(1, len(blobs)))
    device_ref = None
    if device_kv_indices is not None:
        device_ref = len(blobs)
        blobs.append(int32_blob(device_kv_indices))
    return (
        WireTransfer(
            room=room,
            host=host,
            port=port,
            required_dst_info_num=required_dst_info_num,
            is_dummy=False,
            kv_indices=0,
            aux_index=aux_index,
            state_indices=state_refs,
            decode_prefix_len=prefix_len,
            device_kv_indices=device_ref,
        ),
        blobs,
    )


def parse_transfer(inbound: Inbound, *, session_id: str) -> TransferInfo:
    """``session_id`` is the one the sender registered under: a WireTransfer
    names its sender by (host, port) only."""
    transfer: WireTransfer = inbound.body
    if transfer.is_dummy:
        dst_kv_indices = np.array([], dtype=np.int32)
        dst_state_indices = []
    else:
        if transfer.kv_indices is None or transfer.aux_index is None:
            raise WireError(
                f"TRANSFER for bootstrap_room {transfer.room} is not dummy "
                "but has no KV indices or aux index"
            )
        dst_kv_indices = inbound.int32s(transfer.kv_indices)
        dst_state_indices = [
            inbound.int32s(ref).tolist() for ref in transfer.state_indices
        ]
    return TransferInfo(
        room=transfer.room,
        endpoint=transfer.host,
        dst_port=transfer.port,
        mooncake_session_id=session_id,
        dst_kv_indices=dst_kv_indices,
        dst_aux_index=None if transfer.is_dummy else transfer.aux_index,
        dst_state_indices=dst_state_indices,
        required_dst_info_num=transfer.required_dst_info_num,
        is_dummy=transfer.is_dummy,
        decode_prefix_len=transfer.decode_prefix_len,
        dst_device_kv_indices=(
            None
            if transfer.device_kv_indices is None
            else inbound.int32s(transfer.device_kv_indices)
        ),
    )


# ======== AUX_DATA ========


def encode_aux_data(aux: AuxData) -> Tuple[WireAuxData, List[bytes]]:
    """Unlike legacy, no length frame: the blob frame carries the length."""
    return (
        WireAuxData(
            room=aux.room,
            buffer_index=aux.buffer_index,
            aux_index=aux.aux_index,
            data=0,
        ),
        [aux.data],
    )


def parse_aux_data(inbound: Inbound) -> AuxData:
    body: WireAuxData = inbound.body
    return AuxData(
        room=body.room,
        buffer_index=body.buffer_index,
        aux_index=body.aux_index,
        data=inbound.blob(body.data),
    )
