"""Mori's Transport Ver 1 (tv1): the body each message type carries, the
REGISTER export, which travels as its own blob frame, and the conversions
between the ``Wire*`` bodies and what the handlers take (KVArgsRegisterInfo,
TransferInfo, AuxData), as ``wire.legacy`` does for legacy frames.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt
from mori.io import EngineDesc

from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    Inbound,
    WireAuxData,
    WireError,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.mori.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mori.wire.legacy import AuxData

TRANSPORT_VER = 1

BODIES = {
    **common_v1.shared_bodies(TRANSPORT_VER),
    (MsgType.AUX_DATA, TRANSPORT_VER): WireAuxData,
}


class MoriExport(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    """A decode rank's Mori engine and buffers, opaque to the shared protocol.
    ``mem_descs`` lists one packed MemoryDesc per exported buffer in the
    WireRegister's export order (KV, aux, then each state type's); None marks
    a zero-length state buffer, which has no MemoryDesc."""

    engine_desc: bytes
    mem_descs: List[Optional[bytes]]


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(MoriExport)


def encode_export(export: MoriExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes) -> MoriExport:
    try:
        return _export_decoder.decode(buf)
    except ValueError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e


# ======== REGISTER ========


def encode_register(info: KVArgsRegisterInfo) -> Tuple[WireRegister, List[bytes]]:
    """The decode rank's own registration: the body and its export blob. The
    WireRegister fields Mori's legacy REGISTER has no frame for keep their
    defaults, and parse_register ignores them."""
    mem_descs = [*info.dst_kv_mem_descs, *info.dst_aux_mem_descs]
    for descs in info.dst_state_mem_descs:
        mem_descs.extend(descs)
    export = MoriExport(engine_desc=info.engine_desc, mem_descs=mem_descs)
    register = WireRegister(
        host=info.endpoint,
        port=info.dst_port,
        export=0,
        tp_rank=info.decode_tp_rank,
        attn_tp_size=info.decode_tp_size,
        kv_item_len=info.dst_kv_item_len,
        num_kv_buffers=len(info.dst_kv_mem_descs),
        num_aux_buffers=len(info.dst_aux_mem_descs),
        num_state_buffers=[len(descs) for descs in info.dst_state_mem_descs],
        aux_item_lens=(
            None if info.dst_aux_item_lens is None else list(info.dst_aux_item_lens)
        ),
        state_item_lens=[list(lens) for lens in info.dst_state_item_lens],
        state_dim_per_tensor=[list(dims) for dims in info.dst_state_dim_per_tensor],
        kv_layer_ids=list(info.dst_kv_layer_ids),
        state_layer_ids=[list(ids) for ids in info.dst_state_layer_ids],
        dcp_size=info.dst_dcp_size,
        dcp_rank=info.dst_dcp_rank,
    )
    return register, [encode_export(export)]


def _split_mem_descs(
    register: WireRegister, mem_descs: List[Optional[bytes]]
) -> Tuple[List[bytes], List[bytes], List[List[Optional[bytes]]]]:
    """The export's KV, aux and per-state-type descriptors. Raises WireError
    when they do not match the WireRegister's counts or a KV or aux buffer has
    none."""
    counts = [
        register.num_kv_buffers,
        register.num_aux_buffers,
        *register.num_state_buffers,
    ]
    if min(counts) < 0:
        raise WireError(f"REGISTER has a negative buffer count: {counts}")
    if len(mem_descs) != sum(counts):
        raise WireError(
            f"REGISTER exports {len(mem_descs)} buffers, its counts say {sum(counts)}"
        )
    num_kv, num_aux = register.num_kv_buffers, register.num_aux_buffers
    kv = mem_descs[:num_kv]
    aux = mem_descs[num_kv : num_kv + num_aux]
    if None in kv or None in aux:
        raise WireError("REGISTER exports a KV or aux buffer without a MemoryDesc")
    i = num_kv + num_aux
    state = []
    for n in register.num_state_buffers:
        state.append(mem_descs[i : i + n])
        i += n
    return kv, aux, state


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    """Raises WireError when the export does not decode or does not match the
    WireRegister's counts."""
    register: WireRegister = inbound.body
    export = decode_export(inbound.blob(register.export))
    kv, aux, state = _split_mem_descs(register, export.mem_descs)
    return KVArgsRegisterInfo(
        endpoint=register.host,
        dst_port=register.port,
        engine_key=EngineDesc.unpack(export.engine_desc).key,
        engine_desc=export.engine_desc,
        dst_kv_mem_descs=kv,
        dst_aux_mem_descs=aux,
        dst_state_mem_descs=state,
        gpu_id=None,
        decode_tp_size=register.attn_tp_size,
        decode_tp_rank=register.tp_rank,
        dst_kv_item_len=register.kv_item_len,
        dst_state_item_lens=[list(lens) for lens in register.state_item_lens],
        dst_state_dim_per_tensor=[list(dims) for dims in register.state_dim_per_tensor],
        dst_dcp_size=register.dcp_size,
        dst_dcp_rank=register.dcp_rank,
        dst_state_layer_ids=[list(ids) for ids in register.state_layer_ids],
        dst_kv_layer_ids=list(register.kv_layer_ids),
        dst_aux_item_lens=(
            None if register.aux_item_lens is None else list(register.aux_item_lens)
        ),
    )


# ======== TRANSFER ========


def parse_transfer(inbound: Inbound, *, engine_key: str) -> TransferInfo:
    """``engine_key`` is the one the sender registered under: a WireTransfer
    names its sender by (host, port) only. A missing aux index reads as -1 and
    a zero decode prefix as None, as the legacy parse gives them. is_dummy is
    the sender's flag, which a legacy TRANSFER infers from its empty fields."""
    transfer: WireTransfer = inbound.body
    if transfer.is_dummy:
        kv = np.array([], dtype=np.int32)
        aux = -1
        state: List[npt.NDArray[np.int32]] = []
    else:
        if transfer.kv_indices is None or transfer.aux_index is None:
            raise WireError(
                f"TRANSFER for bootstrap_room {transfer.room} is not dummy "
                "but has no KV indices or aux index"
            )
        kv = inbound.int32s(transfer.kv_indices)
        aux = transfer.aux_index
        # Read state blobs as int32 views directly; common_v1.parse_transfer_indices
        # converts them to Python lists for Mooncake and NIXL.
        state = [inbound.int32s(ref) for ref in transfer.state_indices]
    return TransferInfo(
        room=transfer.room,
        endpoint=transfer.host,
        dst_port=transfer.port,
        engine_key=engine_key,
        dst_kv_indices=kv,
        dst_aux_index=aux,
        dst_state_indices=state,
        required_dst_info_num=transfer.required_dst_info_num,
        is_dummy=transfer.is_dummy,
        decode_prefix_len=transfer.decode_prefix_len or None,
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
