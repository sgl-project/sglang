"""Ascend DWDP physical memory, FABRIC exchange and stream-ordered peer reads."""

import socket

from sglang.srt.hardware_backend.npu.vmm import (
    FabricHandleAPI,
    VmmMappings,
    acl_call,
    allocation_properties,
    enable_peer_access,
    rank_identity,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import round_up

from .buffer import shard_layout, tensor_from_pointer

_DEVICE_TO_DEVICE = 3


class NpuWeightTransport:
    def __init__(self, device, rank):
        import acl

        self.rt = acl.rt
        self.device = device
        self.rank = rank
        self._fabric = FabricHandleAPI()
        self._local = VmmMappings(self.rt, fabric=True)
        self._imports = VmmMappings(self.rt, fabric=True)
        self.views = VmmMappings(self.rt, fabric=True)
        self.handles = {}
        self.exports = {}
        self._copies = {}
        self._prop, self.granularity = allocation_properties(self.rt, device)
        self.identity = rank_identity(
            self.rt, device, get_parallel().node_rank, socket.gethostname()
        )

    def allocate(self, size):
        return self._local.allocate(size, self._prop)

    def publish(self, key, tensor, peer_pids):
        """Publish the complete physical shard, preserving its storage layout."""
        nbytes, fmt = shard_layout(tensor)
        offset = self.rank * nbytes % self.granularity
        size = round_up(offset + nbytes, self.granularity)
        handle = self.allocate(size)
        ptr = self._local.map_shard(handle, size) + offset
        src = tensor.data_ptr()
        acl_call(self.rt.memcpy, ptr, size - offset, src, nbytes, _DEVICE_TO_DEVICE)
        share = self._fabric.export_handle(handle, peer_pids)
        signature = (nbytes, fmt, tuple(tensor.shape), tensor.dtype)
        self.exports[key] = (share, size, offset, signature)
        self.handles[key] = (handle, size, nbytes, fmt)
        return tensor_from_pointer(
            ptr, nbytes, tensor.shape, tensor.dtype, self.device, fmt
        )

    def import_peers(self, metadata, identities, layers):
        peers = [r for r in range(len(metadata)) if r != self.rank]
        for peer in peers:
            enable_peer_access(
                self.rt, identities[self.rank], identities[peer], check_access=True
            )

        # Virtual addresses are stable across forwards, including slot reuse.
        self._copies = {layer: [[] for _ in peers] for layer in layers}
        for (layer, name), (_, _, _, signature) in self.exports.items():
            nbytes = signature[0]
            dst = getattr(layers[layer], name).data_ptr()
            for i, peer in enumerate(peers):
                share, size, offset, peer_signature = metadata[peer][layer, name]
                if peer_signature != signature or not 0 <= offset <= size - nbytes:
                    raise ValueError(f"NPU DWDP: invalid {name} shard from rank {peer}")
                handle = self._imports.own(self._fabric.import_handle(share))
                src = self._imports.map_shard(handle, size) + offset
                self._copies[layer][i].append((dst + peer * nbytes, src, nbytes))

    def prefetch(self, layer, stream, peer_idx):
        copy = self.rt.memcpy_async
        for dst, src, size in self._copies[layer][peer_idx]:
            acl_call(copy, dst, size, src, size, _DEVICE_TO_DEVICE, stream)

    def close_imports(self):
        self._copies.clear()
        self.views.release()
        self._imports.release()

    def close(self):
        self._local.release()
