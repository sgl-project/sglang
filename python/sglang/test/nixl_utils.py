import msgspec

from sglang.srt.disaggregation.nixl.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.peer import (
    KVArgsRegisterInfo,
    NixlPeer,
    NixlPeerLayout,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlBufferExport,
    NixlTransport,
    Registration,
)


def _device(key: NixlBufferKey, gpu_id: int) -> int:
    return -1 if key.kind == BufferKind.AUX else gpu_id


def nixl_peer_layout(**fields) -> NixlPeerLayout:
    """A decode's NixlPeerLayout: an empty TP1 layout with `fields` overriding it."""
    empty = dict(
        dst_tp_rank=0,
        dst_attn_tp_size=1,
        dst_kv_item_len=0,
        dst_state_item_lens=[],
        dst_state_dim_per_tensor=[],
        dst_kv_layer_ids=[],
        dst_state_layer_ids=[],
    )
    return NixlPeerLayout(**{**empty, **fields})


def nixl_registration(
    name, *, kv=(), aux=(), state=(), staging=0, gpu_id=0, layout=None
) -> KVArgsRegisterInfo:
    """The registration of decode agent `name` with buffers at the given base
    addresses. Aux buffers are host memory, the others sit on `gpu_id`; a zero
    state address is a tensor the decode left unregistered."""
    ptrs = (list(kv), list(aux), [list(s) for s in state])
    keys = BufferKeys.for_buffers(*ptrs)
    bases = dict(keys.pair(*ptrs))
    if staging:
        bases[PEER_STAGING_KEY] = staging
    return KVArgsRegisterInfo(
        name=name,
        keys=keys,
        export=NixlBufferExport(
            agent_name=name,
            metadata=name.encode("ascii"),
            bases=list(bases.values()),
            devices=[_device(key, gpu_id) for key in bases],
        ),
        has_staging=bool(staging),
        state_registered=tuple(
            tuple(ptr != 0 for ptr in tensors) for tensors in ptrs[2]
        ),
        layout=layout if layout is not None else nixl_peer_layout(),
    )


def nixl_peer(transport, registration, **fields) -> NixlPeer:
    """The NixlPeer of `registration`, imported by `transport` and not yet
    planned; with no transport it stays un-imported, as a rejected registration
    does. `fields` override NixlPeer fields."""
    return NixlPeer(
        **{
            "name": registration.name,
            "remote": (
                transport.import_buffers(
                    desc=registration.export, keys=registration.import_keys
                )
                if transport is not None
                else None
            ),
            "rejection": None,
            "layout": registration.layout,
            "dcp_token_item_lens": None,
            "keys": registration.keys,
            "has_staging": registration.has_staging,
            "state_registered": registration.state_registered,
            "needs_dcp_relayout": False,
            **fields,
        }
    )


def replace_peer_layout(manager, name, **fields) -> NixlPeer:
    """Replace `fields` of the layout of manager's peer `name`; returns the new
    peer."""
    peer = manager.decode_kv_args_table[name]
    peer = manager.decode_kv_args_table[name] = msgspec.structs.replace(
        peer, layout=msgspec.structs.replace(peer.layout, **fields)
    )
    return peer


def attach_nixl_transport(
    manager,
    agent,
    *,
    gpu_id=0,
    kv=(),
    aux=(),
    state=(),
    peers=(),
    peer_kv=(),
    peer_aux=(),
    peer_state=(),
    peer_gpu_id=0,
    peer_layout=None,
):
    """Give `manager` a real NixlTransport over `agent`: this side's buffers
    registered, and every agent name in `peers` a NixlPeer importing the peer's
    buffers. Aux buffers are host memory; the others sit on the given GPU."""
    transport = NixlTransport(agent=agent)
    local = (list(kv), list(aux), [list(s) for s in state])
    local_keys = BufferKeys.for_buffers(*local)
    transport.register_all(
        [
            Registration(key=key, ptr=ptr, length=1, device=_device(key, gpu_id))
            for key, ptr in local_keys.pair(*local)
        ]
    )
    manager.transport = transport
    manager._staging_keys = {}
    manager._local_keys = local_keys
    manager.decode_kv_args_table = {
        name: nixl_peer(
            transport,
            nixl_registration(
                name,
                kv=peer_kv,
                aux=peer_aux,
                state=peer_state,
                gpu_id=peer_gpu_id,
                layout=peer_layout,
            ),
        )
        for name in peers
    }
    return transport
