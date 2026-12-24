import itertools

import msgspec

from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    BufferKind,
    NixlBufferDesc,
    NixlBufferKey,
    buffer_devices,
)
from sglang.srt.disaggregation.nixl.peer import NixlPeer, NixlPeerLayout
from sglang.srt.disaggregation.nixl.peer_info import KVArgsRegisterInfo
from sglang.srt.disaggregation.nixl.transport import NixlTransport, Registration


def _device(key: NixlBufferKey, gpu_id: int) -> int:
    return -1 if key.kind == BufferKind.AUX else gpu_id


def nixl_peer_layout(**fields) -> NixlPeerLayout:
    """A decode's NixlPeerLayout: an empty TP1 layout with `fields` overriding it."""
    empty = dict(
        tp_rank=0,
        attn_tp_size=1,
        kv_item_len=0,
        state_item_lens=[],
        state_dim_per_tensor=[],
        kv_layer_ids=[],
        state_layer_ids=[],
    )
    return NixlPeerLayout(**{**empty, **fields})


def nixl_registration(
    agent_name,
    *,
    endpoint="127.0.0.1",
    dst_port=1234,
    gpu_id=0,
    metadata=None,
    kv=(),
    aux=(),
    state=(),
    staging=0,
    kv_mem_kinds=None,
    layout=None,
) -> KVArgsRegisterInfo:
    """A KVArgsRegisterInfo for tests, with buffers built from base addresses."""
    ptrs = (list(kv), list(aux), [list(s) for s in state])
    keys = BufferKeys.for_buffers(*ptrs)
    if layout is None:
        layout = nixl_peer_layout(
            kv_mem_kinds=(
                list(kv_mem_kinds)
                if kv_mem_kinds is not None
                else ["VRAM"] * len(keys.kv)
            ),
            staging_total_size=1 if staging else 0,
        )
    elif kv_mem_kinds is not None:
        layout = msgspec.structs.replace(layout, kv_mem_kinds=list(kv_mem_kinds))
    elif not layout.kv_mem_kinds and keys.kv:
        layout = msgspec.structs.replace(layout, kv_mem_kinds=["VRAM"] * len(keys.kv))
    has_staging = layout.staging_total_size > 0
    bases = [ptr for _, ptr in keys.pair(*ptrs)]
    if has_staging:
        bases.append(staging)
    devices = buffer_devices(
        keys=keys,
        kv_mem_kinds=layout.kv_mem_kinds,
        gpu_id=gpu_id,
        has_staging=has_staging,
    )
    return KVArgsRegisterInfo(
        endpoint=endpoint,
        dst_port=dst_port,
        gpu_id=gpu_id,
        keys=keys,
        desc=NixlBufferDesc(
            agent_name=agent_name,
            metadata=agent_name.encode("ascii") if metadata is None else metadata,
            bases=bases,
            devices=devices,
        ),
        layout=layout,
    )


def nixl_peer(
    transport,
    agent_name,
    *,
    addr=("127.0.0.1", 1234),
    gpu_id=0,
    metadata=None,
    kv=(),
    aux=(),
    state=(),
    staging=0,
    kv_mem_kinds=None,
    layout=None,
    dcp_token_item_lens=None,
    layout_rejection=None,
    dcp_dst_region_indices=None,
    dst_homogeneous_mem_kind=None,
    kv_xfer_segments=None,
    slice_dst=None,
) -> NixlPeer:
    """A NixlPeer whose buffers `transport` imported at the given base addresses."""
    registration = nixl_registration(
        agent_name,
        endpoint=addr[0],
        dst_port=addr[1],
        gpu_id=gpu_id,
        metadata=metadata,
        kv=kv,
        aux=aux,
        state=state,
        staging=staging,
        kv_mem_kinds=kv_mem_kinds,
        layout=layout,
    )
    remote = (
        transport.import_buffers(registration.desc, registration.export_keys)
        if transport is not None and layout_rejection is None
        else None
    )
    return NixlPeer(
        addr=registration.addr,
        agent_name=registration.agent_name,
        remote=remote,
        layout_rejection=layout_rejection,
        layout=registration.layout,
        dcp_token_item_lens=dcp_token_item_lens,
        keys=registration.keys,
        state_registered=registration.state_registered,
        dcp_dst_region_indices=dcp_dst_region_indices,
        dst_homogeneous_mem_kind=dst_homogeneous_mem_kind,
        kv_xfer_segments=kv_xfer_segments,
        slice_dst=slice_dst,
    )


def attach_nixl_transport(
    manager,
    agent,
    *,
    gpu_id=0,
    kv=(),
    aux=(),
    state=(),
    staging=(),
    peers=(),
    peer_kv=(),
    peer_aux=(),
    peer_state=(),
    peer_staging=0,
    peer_gpu_id=0,
    peer_kv_mem_kinds=None,
    peer_layout=None,
    peer_dcp_token_item_lens=None,
    peer_dcp_dst_region_indices=None,
    peer_dst_homogeneous_mem_kind=None,
    peer_kv_xfer_segments=None,
    peer_slice_dst=None,
):
    """Give `manager` a real NixlTransport over `agent`: this side's buffers
    registered, and a NixlPeer in manager._peers for every agent name in
    `peers`, importing the peer's buffers. Aux buffers are host memory; the
    others sit on the given GPU."""
    transport = NixlTransport(agent=agent)
    staging_keys = {
        ptr: NixlBufferKey(BufferKind.STAGING, i) for i, ptr in enumerate(staging)
    }
    local = (list(kv), list(aux), [list(s) for s in state])
    local_keys = BufferKeys.for_buffers(*local)
    local_buffers = local_keys.pair(*local)
    local_buffers += [(key, ptr) for ptr, key in staging_keys.items()]
    transport.register_all(
        [
            Registration(key=key, ptr=ptr, length=1, device=_device(key, gpu_id))
            for key, ptr in local_buffers
        ]
    )
    manager.transport = transport
    manager._staging_keys = staging_keys
    manager._staging_key_indices = itertools.count(len(staging_keys))
    manager._state_layout_indices = itertools.count()
    manager._local_keys = local_keys
    manager._peers = {
        name: nixl_peer(
            transport,
            name,
            gpu_id=peer_gpu_id,
            kv=peer_kv,
            aux=peer_aux,
            state=peer_state,
            staging=peer_staging,
            kv_mem_kinds=peer_kv_mem_kinds,
            layout=peer_layout,
            dcp_token_item_lens=peer_dcp_token_item_lens,
            dcp_dst_region_indices=peer_dcp_dst_region_indices,
            dst_homogeneous_mem_kind=peer_dst_homogeneous_mem_kind,
            kv_xfer_segments=peer_kv_xfer_segments,
            slice_dst=peer_slice_dst,
        )
        for name in peers
    }
    return transport
