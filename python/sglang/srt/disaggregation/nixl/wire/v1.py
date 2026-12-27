"""NIXL's versioned control protocol: the shared bodies, the REGISTER export,
which travels as its own blob frame, and the conversions between the ``Wire*``
bodies and what the handlers take (KVArgsRegisterInfo, TransferInfo), as
``wire.legacy`` does for legacy frames.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.messages import (
    AbortNotificationV2,
    Inbound,
    WireError,
    WireRegister,
    WireTransfer,
    WireTransferV2,
)
from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    NixlBufferDesc,
    buffer_devices,
)
from sglang.srt.disaggregation.nixl.peer import NixlPeerLayout
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
    normalize_kv_mem_kinds,
)

# TV2 adds the DSA KV format to the REGISTER export. All message bodies
# and the TV1 export remain byte-compatible with their original versions.
# TV3 adds the prompt fingerprint to the shared TRANSFER and ABORT bodies.
TRANSPORT_VER = 1
PROMPT_FINGERPRINT_TRANSPORT_VER = 3
BODIES = {
    **common_v1.shared_bodies(TRANSPORT_VER),
    **common_v1.shared_bodies(2),
    **common_v1.shared_bodies(
        PROMPT_FINGERPRINT_TRANSPORT_VER,
        transfer=WireTransferV2,
        abort=AbortNotificationV2,
    ),
}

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


class NixlExportV2(NixlExport):
    dsa_kv_format: Optional[str] = None


_export_encoder = msgspec.msgpack.Encoder()
_export_decoder = msgspec.msgpack.Decoder(NixlExport)
_export_v2_decoder = msgspec.msgpack.Decoder(NixlExportV2)


def encode_export(export: NixlExport) -> bytes:
    return _export_encoder.encode(export)


def decode_export(buf: bytes, transport_ver: int = 1) -> NixlExport:
    try:
        decoder = _export_v2_decoder if transport_ver >= 2 else _export_decoder
        return decoder.decode(buf)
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


def encode_register(
    registration: KVArgsRegisterInfo, transport_ver: int = 1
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
    if len(registration.desc.devices) != len(registration.desc.bases):
        raise ValueError(
            f"REGISTER exports {len(registration.desc.bases)} bases and "
            f"{len(registration.desc.devices)} devices"
        )
    export_type = NixlExportV2 if transport_ver >= 2 else NixlExport
    export = export_type(
        agent_name=registration.desc.agent_name,
        agent_metadata=registration.desc.metadata,
        gpu_id=registration.gpu_id,
        bases=list(registration.desc.bases),
        kv_mem_kinds=list(layout.kv_mem_kinds),
        num_slots=layout.num_slots,
        state_data_lens=[list(lens) for lens in layout.state_data_lens],
        unified_layout=_encode_unified_layout(layout.unified_layout),
        **({"dsa_kv_format": layout.dsa_kv_format} if transport_ver >= 2 else {}),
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
        staging_total_size=layout.staging_total_size,
    )
    return register, [encode_export(export)]


def _check_counts(register: WireRegister, export: NixlExport) -> None:
    """The NIXL-only lists the shared buffer counts also size."""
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
    export = decode_export(inbound.blob(register.export), inbound.version.transport_ver)
    bases = common_v1.split_register_bases(register, export.bases)
    _check_counts(register, export)
    try:
        kv_mem_kinds = normalize_kv_mem_kinds(
            export.kv_mem_kinds, register.num_kv_buffers
        )
    except ValueError as e:
        raise WireError(f"REGISTER export: {e}") from e
    keys = BufferKeys.for_buffers(bases.kv, bases.aux, bases.state)
    devices = buffer_devices(
        keys=keys,
        kv_mem_kinds=kv_mem_kinds,
        gpu_id=export.gpu_id,
        has_staging=register.staging_total_size > 0,
    )
    return KVArgsRegisterInfo(
        endpoint=register.host,
        dst_port=register.port,
        gpu_id=export.gpu_id,
        keys=keys,
        desc=NixlBufferDesc(
            agent_name=export.agent_name,
            metadata=export.agent_metadata,
            bases=list(export.bases),
            devices=devices,
        ),
        layout=NixlPeerLayout(
            attn_tp_size=register.attn_tp_size,
            tp_rank=register.tp_rank,
            kv_item_len=register.kv_item_len,
            kv_item_lens=list(register.kv_item_lens),
            aux_item_lens=(
                None if register.aux_item_lens is None else list(register.aux_item_lens)
            ),
            kv_layer_ids=list(register.kv_layer_ids),
            dcp_size=register.dcp_size,
            dcp_rank=register.dcp_rank,
            draft_rows_dcp_collapsed=register.draft_rows_dcp_collapsed,
            state_item_lens=[list(lens) for lens in register.state_item_lens],
            state_dim_per_tensor=[list(dims) for dims in register.state_dim_per_tensor],
            state_layer_ids=[list(ids) for ids in register.state_layer_ids],
            staging_total_size=register.staging_total_size,
            kv_mem_kinds=kv_mem_kinds,
            num_slots=export.num_slots,
            state_data_lens=[list(lens) for lens in export.state_data_lens],
            unified_layout=_decode_unified_layout(export.unified_layout),
            dsa_kv_format=export.dsa_kv_format
            if isinstance(export, NixlExportV2)
            else None,
        ),
    )


# ======== TRANSFER ========


def parse_transfer(inbound: Inbound, *, agent_name: str) -> TransferInfo:
    """``agent_name`` is the one the sender registered under: a WireTransfer
    names its sender by (host, port) only."""
    transfer: WireTransfer = inbound.body
    indices = common_v1.parse_transfer_indices(inbound)
    return TransferInfo(
        room=transfer.room,
        endpoint=transfer.host,
        dst_port=transfer.port,
        agent_name=agent_name,
        dst_kv_indices=indices.kv,
        dst_aux_index=indices.aux,
        required_dst_info_num=transfer.required_dst_info_num,
        dst_state_indices=[state.tolist() for state in indices.state],
        decode_prefix_len=transfer.decode_prefix_len,
        is_dummy=transfer.is_dummy,
        prompt_fingerprint=(
            transfer.prompt_fingerprint
            if isinstance(transfer, WireTransferV2)
            else None
        ),
    )
