"""Mooncake's Transport Ver 1 (tv1): the body each message type carries, the
REGISTER export, which travels as its own blob frame, and the conversions
between the ``Wire*`` bodies and what the handlers take (KVArgsRegisterInfo,
TransferInfo, AuxData), as ``wire.legacy`` does for legacy frames.
"""

from __future__ import annotations

from typing import List, Tuple

import msgspec

from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    Inbound,
    WireAuxData,
    WireError,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeBufferDesc
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.wire.legacy import AuxData

TRANSPORT_VER = 1
# Transport Ver 2 keeps every shared body of tv1 byte for byte and only widens
# Mooncake's own REGISTER export, so a tv1 peer still parses what it knows.
TRANSPORT_VER_2 = 2

BODIES = {
    **common_v1.shared_bodies(TRANSPORT_VER),
    **common_v1.shared_bodies(TRANSPORT_VER_2),
    (MsgType.AUX_DATA, TRANSPORT_VER): WireAuxData,
    (MsgType.AUX_DATA, TRANSPORT_VER_2): WireAuxData,
}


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


class MooncakeExportV2(MooncakeExport):
    """tv2 adds what the prefill needs to plan a DCP DSA index-K transfer:
    whether the decode keeps the whole index-K on every rank."""

    dsa_index_k_replicated: bool = False


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(MooncakeExport)
_export_v2_decoder = msgspec.msgpack.Decoder(MooncakeExportV2)


def encode_export(export: MooncakeExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes, transport_ver: int = TRANSPORT_VER) -> MooncakeExport:
    try:
        decoder = (
            _export_v2_decoder if transport_ver >= TRANSPORT_VER_2 else _export_decoder
        )
        return decoder.decode(buf)
    except ValueError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e


# ======== REGISTER ========


def encode_register(
    registration: KVArgsRegisterInfo,
    transport_ver: int = TRANSPORT_VER,
) -> Tuple[WireRegister, List[bytes]]:
    """The decode rank's own registration: the body and its export blob."""
    layout = registration.layout
    if layout.staging_total_size < 0:
        raise ValueError(
            f"REGISTER has a negative staging size: {layout.staging_total_size}"
        )
    if len(registration.desc.bases) != len(registration.export_keys):
        raise ValueError(
            f"REGISTER exports {len(registration.desc.bases)} buffers, "
            f"its keys say {len(registration.export_keys)}"
        )
    register = WireRegister(
        host=registration.endpoint,
        port=registration.dst_port,
        export=0,
        tp_rank=layout.tp_rank,
        attn_tp_size=layout.attn_tp_size,
        kv_item_len=layout.kv_item_len,
        num_kv_buffers=len(registration.keys.kv),
        num_aux_buffers=len(registration.keys.aux),
        num_state_buffers=[len(keys) for keys in registration.keys.state],
        kv_item_lens=list(layout.kv_item_lens),
        aux_item_lens=(
            None if layout.aux_item_lens is None else list(layout.aux_item_lens)
        ),
        state_item_lens=[list(lens) for lens in layout.state_item_lens],
        state_dim_per_tensor=[list(dims) for dims in layout.state_dim_per_tensor],
        kv_layer_ids=list(layout.kv_layer_ids),
        state_layer_ids=[list(ids) for ids in layout.state_layer_ids],
        dcp_size=layout.dcp_size,
        dcp_rank=layout.dcp_rank,
        draft_rows_dcp_collapsed=layout.draft_rows_dcp_collapsed,
        num_draft_entries=layout.num_draft_entries,
        needs_full_draft_kv=layout.needs_full_draft_kv,
        staging_total_size=layout.staging_total_size,
        staging_slot_layer_ids=layout.staging_slot_layer_ids,
    )
    if transport_ver >= TRANSPORT_VER_2:
        export = MooncakeExportV2(
            session_id=registration.desc.session_id,
            bases=registration.desc.bases,
            dsa_index_k_replicated=layout.dsa_index_k_replicated,
        )
    else:
        export = MooncakeExport(
            session_id=registration.desc.session_id, bases=registration.desc.bases
        )
    return register, [encode_export(export)]


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    """Raises WireError when the export does not decode or its bases do not
    match the WireRegister's counts."""
    register: WireRegister = inbound.body
    export = decode_export(inbound.blob(register.export), inbound.version.transport_ver)
    bases = common_v1.split_register_bases(register, export.bases)
    return KVArgsRegisterInfo(
        endpoint=register.host,
        dst_port=register.port,
        keys=BufferKeys.for_buffers(bases.kv, bases.aux, bases.state),
        desc=MooncakeBufferDesc(session_id=export.session_id, bases=export.bases),
        layout=PeerLayout(
            aux_item_lens=(
                None if register.aux_item_lens is None else list(register.aux_item_lens)
            ),
            tp_rank=register.tp_rank,
            attn_tp_size=register.attn_tp_size,
            kv_item_len=register.kv_item_len,
            state_item_lens=[list(lens) for lens in register.state_item_lens],
            state_dim_per_tensor=[list(dims) for dims in register.state_dim_per_tensor],
            kv_layer_ids=list(register.kv_layer_ids),
            state_layer_ids=[list(ids) for ids in register.state_layer_ids],
            staging_total_size=register.staging_total_size,
            dcp_size=register.dcp_size,
            dcp_rank=register.dcp_rank,
            kv_item_lens=list(register.kv_item_lens),
            draft_rows_dcp_collapsed=register.draft_rows_dcp_collapsed,
            num_draft_entries=register.num_draft_entries,
            needs_full_draft_kv=register.needs_full_draft_kv,
            dsa_index_k_replicated=getattr(export, "dsa_index_k_replicated", False),
            staging_slot_layer_ids=register.staging_slot_layer_ids,
        ),
    )


# ======== TRANSFER ========


def parse_transfer(inbound: Inbound, *, session_id: str) -> TransferInfo:
    """``session_id`` is the one the sender registered under: a WireTransfer
    names its sender by (host, port) only."""
    transfer: WireTransfer = inbound.body
    indices = common_v1.parse_transfer_indices(inbound)
    return TransferInfo(
        room=transfer.room,
        endpoint=transfer.host,
        dst_port=transfer.port,
        mooncake_session_id=session_id,
        dst_kv_indices=indices.kv,
        dst_aux_index=indices.aux,
        dst_state_indices=[state.tolist() for state in indices.state],
        required_dst_info_num=transfer.required_dst_info_num,
        is_dummy=transfer.is_dummy,
        decode_prefix_len=transfer.decode_prefix_len,
        dst_device_kv_indices=indices.device_kv,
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
