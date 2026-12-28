"""Mooncake's Transport Ver 2 (tv2): extends tv1 REGISTER and TRANSFER with
optional decode host KV buffer export and per-request KVTransferDestination.

tv1 stays frozen on the wire so older prefill/decode peers negotiate tv1
automatically and fall back to DEVICE transfers without breaking framing.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.base.conn import KVTransferDestination
from sglang.srt.disaggregation.common import v1 as common_v1
from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    Inbound,
    WireAuxData,
    WireError,
    WireRegister,
    WireTransfer,
    int32_blob,
)
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, MooncakeBufferDesc
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.wire.v1 import (
    MooncakeExport,
    decode_export,
    encode_export,
)

TRANSPORT_VER = 2


class WireRegisterV2(WireRegister):
    """tv2 REGISTER body: appends decode host KV buffer metadata after tv1."""

    num_host_kv_buffers: int = 0
    host_kv_item_lens: List[int] = []


class WireTransferV2(WireTransfer):
    """tv2 TRANSFER body: appends per-request destination (0=DEVICE, 1=HOST)."""

    destination: int = 0


BODIES = {
    **common_v1.shared_bodies(TRANSPORT_VER),
    (MsgType.REGISTER, TRANSPORT_VER): WireRegisterV2,
    (MsgType.TRANSFER, TRANSPORT_VER): WireTransferV2,
    (MsgType.AUX_DATA, TRANSPORT_VER): WireAuxData,
}


# ======== REGISTER ========


def encode_register(
    registration: KVArgsRegisterInfo,
) -> Tuple[WireRegisterV2, List[bytes]]:
    """The decode rank's tv2 registration: device KV, aux, state, staging, and host KV."""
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
    register = WireRegisterV2(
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
        staging_slot_layer_ids=list(layout.staging_slot_layer_ids),
        num_host_kv_buffers=len(registration.keys.host_kv),
        host_kv_item_lens=list(layout.host_kv_item_lens),
    )
    export = MooncakeExport(
        session_id=registration.desc.session_id, bases=registration.desc.bases
    )
    return register, [encode_export(export)]


def parse_register(inbound: Inbound) -> KVArgsRegisterInfo:
    register: WireRegisterV2 = inbound.body
    if register.num_host_kv_buffers < 0:
        raise WireError(
            f"REGISTER has negative num_host_kv_buffers: {register.num_host_kv_buffers}"
        )
    export = decode_export(inbound.blob(register.export))
    n_host = register.num_host_kv_buffers
    if n_host > len(export.bases):
        raise WireError(
            f"REGISTER exports {len(export.bases)} buffers, fewer than "
            f"num_host_kv_buffers={n_host}"
        )
    core_bases = export.bases[: len(export.bases) - n_host]
    host_kv_ptrs = list(export.bases[len(export.bases) - n_host :])
    bases = common_v1.split_register_bases(register, core_bases)
    return KVArgsRegisterInfo(
        endpoint=register.host,
        dst_port=register.port,
        keys=BufferKeys.for_buffers(bases.kv, bases.aux, bases.state, host_kv_ptrs),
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
            staging_slot_layer_ids=list(register.staging_slot_layer_ids),
            host_kv_item_lens=list(register.host_kv_item_lens),
        ),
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
    destination: KVTransferDestination = KVTransferDestination.DEVICE,
) -> Tuple[WireTransferV2, List[bytes]]:
    prefix_len = decode_prefix_len or 0
    dest_code = 1 if destination == KVTransferDestination.HOST else 0
    if is_dummy:
        return (
            WireTransferV2(
                room=room,
                host=host,
                port=port,
                required_dst_info_num=required_dst_info_num,
                is_dummy=True,
                decode_prefix_len=prefix_len,
                destination=dest_code,
            ),
            [],
        )
    blobs = [int32_blob(kv_indices)]
    blobs.extend(
        int32_blob([] if indices is None else indices)
        for indices in state_indices or []
    )
    state_refs = list(range(1, len(blobs)))
    device_ref = None
    if device_kv_indices is not None:
        device_ref = len(blobs)
        blobs.append(int32_blob(device_kv_indices))
    return (
        WireTransferV2(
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
            destination=dest_code,
        ),
        blobs,
    )


def parse_transfer(inbound: Inbound, *, session_id: str) -> TransferInfo:
    transfer: WireTransferV2 = inbound.body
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
        destination=(
            KVTransferDestination.HOST
            if transfer.destination == 1
            else KVTransferDestination.DEVICE
        ),
    )
