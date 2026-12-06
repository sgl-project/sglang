"""NIXL's Transport Ver 1 (tv1): the shared tv1 bodies, the REGISTER export,
which travels as its own blob frame, and the conversions between the ``Wire*``
bodies and what the handlers take (KVArgsRegisterInfo, TransferInfo), as
``wire.legacy`` does for legacy frames.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common import tv1
from sglang.srt.disaggregation.common.messages import (
    Inbound,
    WireError,
    WireRegister,
    WireTransfer,
)
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
    normalize_kv_mem_kinds,
)

TRANSPORT_VER = tv1.TRANSPORT_VER

BODIES = dict(tv1.SHARED_BODIES)

# The only unified-memory layout version tv1 carries; another needs a new
# Transport Ver.
_UNIFIED_LAYOUT_VERSION = 1


class _ExportStruct(
    msgspec.Struct,
    array_like=True,
    forbid_unknown_fields=True,
    omit_defaults=True,
    frozen=True,
):
    pass


class NixlUnifiedLayout(_ExportStruct):
    """A unified-memory decode's whole-entry layout, which prefill requires to
    equal its own."""

    page_size: int
    state_types: List[str]
    state_wire_keys: List[Optional[str]]


class NixlExport(_ExportStruct):
    """A decode rank's NIXL buffers, opaque to the shared protocol. ``bases``
    lists one address per exported buffer in the WireRegister's export order
    (KV, aux, each state type's, then the staging ring when
    staging_total_size > 0); ``kv_mem_kinds`` and ``state_data_lens`` are
    parallel to its KV and state buffers."""

    agent_name: str
    agent_metadata: bytes
    gpu_id: int
    bases: List[int]
    kv_mem_kinds: List[str]
    # Slots every KV buffer can address, for the prepared remote dlists.
    num_slots: int
    state_data_lens: List[List[int]] = []
    # None unless the decode runs unified memory.
    unified_layout: Optional[NixlUnifiedLayout] = None


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(NixlExport)


def encode_export(export: NixlExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes) -> NixlExport:
    try:
        return _export_decoder.decode(buf)
    except ValueError as e:
        raise WireError(f"REGISTER export does not decode: {e}") from e


def _encode_unified_layout(layout: Optional[dict]) -> Optional[NixlUnifiedLayout]:
    if layout is None:
        return None
    if layout["version"] != _UNIFIED_LAYOUT_VERSION:
        raise ValueError(f"tv1 cannot carry unified layout {layout}")
    return NixlUnifiedLayout(
        page_size=layout["page_size"],
        state_types=[StateType(t).value for t in layout["state_types"]],
        state_wire_keys=list(layout["state_wire_keys"]),
    )


def _decode_unified_layout(layout: Optional[NixlUnifiedLayout]) -> Optional[dict]:
    """The dict NixlKVManager._unified_wire_layout() builds, so prefill compares
    it to its own as it does a legacy peer's."""
    if layout is None:
        return None
    return {
        "version": _UNIFIED_LAYOUT_VERSION,
        "page_size": layout.page_size,
        "state_types": list(layout.state_types),
        "state_wire_keys": list(layout.state_wire_keys),
    }


# ======== REGISTER ========


def encode_register(info: KVArgsRegisterInfo) -> Tuple[WireRegister, List[bytes]]:
    """The decode rank's own registration: the body and its export blob."""
    has_staging = info.staging_total_size > 0
    bases = [*info.dst_kv_ptrs, *info.dst_aux_ptrs]
    for ptrs in info.dst_state_data_ptrs:
        bases.extend(ptrs)
    if has_staging:
        bases.append(info.staging_base_ptr)
    export = NixlExport(
        agent_name=info.agent_name,
        agent_metadata=info.agent_metadata,
        gpu_id=info.gpu_id,
        bases=bases,
        kv_mem_kinds=list(info.dst_kv_mem_kinds),
        num_slots=info.dst_num_slots,
        state_data_lens=[list(lens) for lens in info.dst_state_data_lens],
        unified_layout=_encode_unified_layout(info.dst_unified_layout),
    )
    register = WireRegister(
        host=info.endpoint,
        port=info.dst_port,
        export=0,
        tp_rank=info.decode_tp_rank,
        attn_tp_size=info.decode_tp_size,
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
        staging_total_size=info.staging_total_size,
    )
    return register, [encode_export(export)]


def _check_counts(register: WireRegister, export: NixlExport) -> None:
    counts = [
        register.num_kv_buffers,
        register.num_aux_buffers,
        *register.num_state_buffers,
    ]
    if min(counts) < 0:
        raise WireError(f"REGISTER has a negative buffer count: {counts}")
    expected = sum(counts) + (register.staging_total_size > 0)
    if len(export.bases) != expected:
        raise WireError(
            f"REGISTER exports {len(export.bases)} buffers, its counts say {expected}"
        )
    if len(export.kv_mem_kinds) != register.num_kv_buffers:
        raise WireError(
            f"REGISTER has {len(export.kv_mem_kinds)} KV memory kinds "
            f"for {register.num_kv_buffers} KV buffers"
        )
    if len(register.kv_item_lens) != register.num_kv_buffers:
        raise WireError(
            f"REGISTER has {len(register.kv_item_lens)} KV item lengths "
            f"for {register.num_kv_buffers} KV buffers"
        )
    # Empty from a decode whose state buffers have no registered lengths.
    if (
        export.state_data_lens
        and [len(lens) for lens in export.state_data_lens] != register.num_state_buffers
    ):
        raise WireError(
            f"REGISTER state data lengths {export.state_data_lens} do not match "
            f"its state buffer counts {register.num_state_buffers}"
        )


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    """Raises WireError when the export does not decode or does not match the
    WireRegister's counts."""
    register: WireRegister = inbound.body
    export = decode_export(inbound.blob(register.export))
    _check_counts(register, export)
    try:
        kv_mem_kinds = normalize_kv_mem_kinds(
            export.kv_mem_kinds, register.num_kv_buffers
        )
    except ValueError as e:
        raise WireError(f"REGISTER export: {e}") from e
    bases = export.bases
    num_kv, num_aux = register.num_kv_buffers, register.num_aux_buffers
    kv, aux, i = bases[:num_kv], bases[num_kv : num_kv + num_aux], num_kv + num_aux
    state = []
    for n in register.num_state_buffers:
        state.append(bases[i : i + n])
        i += n
    has_staging = register.staging_total_size > 0
    return KVArgsRegisterInfo(
        room="None",
        endpoint=register.host,
        dst_port=register.port,
        agent_name=export.agent_name,
        agent_metadata=export.agent_metadata,
        dst_kv_ptrs=kv,
        dst_kv_mem_kinds=kv_mem_kinds,
        dst_aux_ptrs=aux,
        dst_state_data_ptrs=state,
        gpu_id=export.gpu_id,
        decode_tp_size=register.attn_tp_size,
        decode_tp_rank=register.tp_rank,
        dst_kv_item_len=register.kv_item_len,
        dst_kv_item_lens=list(register.kv_item_lens),
        dst_kv_layer_ids=list(register.kv_layer_ids),
        dst_dcp_size=register.dcp_size,
        dst_dcp_rank=register.dcp_rank,
        dst_draft_rows_dcp_collapsed=register.draft_rows_dcp_collapsed,
        dst_num_slots=export.num_slots,
        dst_state_item_lens=[list(lens) for lens in register.state_item_lens],
        dst_state_dim_per_tensor=[list(dims) for dims in register.state_dim_per_tensor],
        dst_state_layer_ids=[list(ids) for ids in register.state_layer_ids],
        staging_base_ptr=bases[i] if has_staging else 0,
        staging_total_size=register.staging_total_size,
        dst_state_data_lens=[list(lens) for lens in export.state_data_lens],
        dst_aux_item_lens=(
            None if register.aux_item_lens is None else list(register.aux_item_lens)
        ),
        dst_unified_layout=_decode_unified_layout(export.unified_layout),
    )


# ======== TRANSFER ========


def parse_transfer(inbound: Inbound, *, agent_name: str) -> TransferInfo:
    """``agent_name`` is the one the sender registered under: a WireTransfer
    names its sender by (host, port) only."""
    transfer: WireTransfer = inbound.body
    indices = tv1.parse_transfer_indices(inbound)
    return TransferInfo(
        room=transfer.room,
        endpoint=transfer.host,
        dst_port=transfer.port,
        agent_name=agent_name,
        dst_kv_indices=indices.kv,
        dst_aux_index=indices.aux,
        required_dst_info_num=transfer.required_dst_info_num,
        dst_state_indices=indices.state,
        decode_prefix_len=transfer.decode_prefix_len,
        is_dummy=transfer.is_dummy,
    )
