import msgspec

from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    BufferKind,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo,
    NixlPeer,
    NixlPeerLayout,
)
from sglang.srt.disaggregation.nixl.transport import NixlTransport, Registration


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
    addresses. Aux buffers are host memory and the others sit on `gpu_id`,
    unless `layout` gives the KV memory kinds; a zero state address is a tensor
    the decode left unregistered."""
    layout = layout if layout is not None else nixl_peer_layout()
    if not layout.dst_kv_mem_kinds:
        layout = msgspec.structs.replace(layout, dst_kv_mem_kinds=["VRAM"] * len(kv))
    return KVArgsRegisterInfo.from_bases(
        endpoint="127.0.0.1",
        dst_port=0,
        gpu_id=gpu_id,
        agent_name=name,
        agent_metadata=name.encode("ascii"),
        kv=kv,
        aux=aux,
        state=state,
        staging=staging,
        layout=layout,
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
            **fields,
        }
    )


def replace_peer_layout(manager, name, **fields) -> NixlPeer:
    """Replace `fields` of the layout of manager's peer `name`; returns the new
    peer."""
    peer = manager._peers[name]
    peer = manager._peers[name] = msgspec.structs.replace(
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
    manager._peers = {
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
