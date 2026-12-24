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
    addr=("127.0.0.1", 1234),
    gpu_id=0,
    metadata=None,
    kv=(),
    aux=(),
    state=(),
    staging=0,
    layout=None,
) -> KVArgsRegisterInfo:
    """A KVArgsRegisterInfo for tests, with buffers built from base addresses."""
    keys = BufferKeys.for_buffers(kv, aux, state)
    if layout is None:
        layout = nixl_peer_layout(staging_total_size=1 if staging else 0)
    if not layout.kv_mem_kinds and keys.kv:
        layout = msgspec.structs.replace(layout, kv_mem_kinds=["VRAM"] * len(keys.kv))
    has_staging = layout.staging_total_size > 0
    bases = [ptr for _, ptr in keys.pair(kv, aux, state)]
    if has_staging:
        bases.append(staging)
    devices = buffer_devices(
        keys=keys,
        kv_mem_kinds=layout.kv_mem_kinds,
        gpu_id=gpu_id,
        has_staging=has_staging,
    )
    return KVArgsRegisterInfo(
        endpoint=addr[0],
        dst_port=addr[1],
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
    dcp_token_item_lens=None,
    dcp_dst_region_indices=None,
    dst_homogeneous_mem_kind=None,
    **registration_fields,
) -> NixlPeer:
    """Build a peer from a test registration, importing it if a transport is supplied."""
    registration = nixl_registration(agent_name, **registration_fields)
    remote = None
    if transport is not None:
        remote = transport.import_buffers(registration.desc, registration.export_keys)
    return NixlPeer(
        addr=registration.addr,
        agent_name=registration.agent_name,
        remote=remote,
        layout_rejection=None,
        layout=registration.layout,
        dcp_token_item_lens=dcp_token_item_lens,
        keys=registration.keys,
        state_registered=registration.state_registered,
        dcp_dst_region_indices=dcp_dst_region_indices,
        dst_homogeneous_mem_kind=dst_homogeneous_mem_kind,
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
    peer_gpu_id=0,
    peer_layout=None,
    peer_dst_homogeneous_mem_kind=None,
):
    """Give `manager` a real NixlTransport over `agent`: this side's buffers
    registered, and a NixlPeer in manager._peers for every agent name in
    `peers`, importing the peer's buffers. Aux buffers are host memory; the
    others sit on the given GPU."""
    transport = NixlTransport(agent=agent)
    staging_keys = {
        ptr: NixlBufferKey(BufferKind.STAGING, i) for i, ptr in enumerate(staging)
    }
    local_keys = BufferKeys.for_buffers(kv, aux, state)
    local_buffers = local_keys.pair(kv, aux, state)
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
            layout=peer_layout,
            dst_homogeneous_mem_kind=peer_dst_homogeneous_mem_kind,
        )
        for name in peers
    }
    return transport
