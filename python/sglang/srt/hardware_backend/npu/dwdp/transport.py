"""Ascend DWDP physical memory, FABRIC exchange and stream-ordered peer reads."""

import socket
from ctypes import (
    CDLL,
    POINTER,
    byref,
    c_int,
    c_int32,
    c_size_t,
    c_uint64,
    c_void_p,
    create_string_buffer,
)

from sglang.srt.utils import round_up

from .buffer import shard_layout, tensor_from_pointer

_FABRIC = 2
_HANDLE_BYTES = 128  # aclrtMemFabricHandle.data
_DEVICE_TO_DEVICE = 3


def _call(fn, *args):
    """Check both pyACL (value, status) and status-only ACL calls."""
    result = fn(*args)
    value, status = result if isinstance(result, tuple) else (None, result)
    if status:
        raise RuntimeError(f"NPU DWDP: {fn.__name__} failed with ACL error {status}")
    return value


class _FabricHandleAPI:
    """CANN V2 ABI, which is not exposed by all pyACL versions."""

    def __init__(self):
        lib = CDLL("libascendcl.so")
        self.export = lib.aclrtMemExportToShareableHandleV2
        self.export.argtypes = [c_void_p, c_uint64, c_int, c_void_p]
        self.authorize = lib.aclrtMemSetPidToShareableHandleV2
        self.authorize.argtypes = [c_void_p, c_int, POINTER(c_int32), c_size_t]
        self.import_ = lib.aclrtMemImportFromShareableHandleV2
        self.import_.argtypes = [c_void_p, c_int, c_uint64, POINTER(c_void_p)]

    def export_handle(self, handle, peer_pids):
        share = create_string_buffer(_HANDLE_BYTES)
        _call(self.export, handle, 0, _FABRIC, share)
        pids = (c_int32 * len(peer_pids))(*peer_pids)
        _call(self.authorize, share, _FABRIC, pids, len(pids))
        return share.raw

    def import_handle(self, share):
        if len(share) != _HANDLE_BYTES:
            raise ValueError("NPU DWDP: invalid FABRIC handle size")
        handle = c_void_p()
        _call(self.import_, share, _FABRIC, 0, byref(handle))
        return handle.value


class _Mappings:
    """Track each successful VMM operation until its inverse succeeds."""

    def __init__(self, rt):
        self.rt = rt
        self._cleanup = []

    def reserve(self, size):
        ptr = _call(self.rt.reserve_mem_address, size, 0, 0, 1)
        self._cleanup.append((self.rt.release_mem_address, ptr))
        return ptr

    def map(self, ptr, size, handle):
        _call(self.rt.map_mem, ptr, size, 0, handle, 0)
        self._cleanup.append((self.rt.unmap_mem, ptr))

    def own(self, handle):
        self._cleanup.append((self.rt.free_physical, handle))
        return handle

    def map_shard(self, handle, size):
        ptr = self.reserve(size)
        self.map(ptr, size, handle)
        return ptr

    def release(self):
        while self._cleanup:
            _call(*self._cleanup[-1])
            self._cleanup.pop()


class NpuWeightTransport:
    def __init__(self, device, rank):
        import acl

        self.rt = acl.rt
        self.device = device
        self.rank = rank
        self._fabric = _FabricHandleAPI()
        self._local = _Mappings(self.rt)
        self._imports = _Mappings(self.rt)
        self.views = _Mappings(self.rt)
        self.handles = {}
        self.exports = {}
        self._copies = {}
        self._prop = {
            "handleType": 0,
            "allocationType": 0,
            "memAttr": 4,  # ACL_HBM_MEM_HUGE
            "location": {"type": 1, "id": device.index},
            "reserve": 0,
        }
        self.granularity = _call(self.rt.mem_get_allocation_granularity, self._prop, 0)

    def identity(self):
        return (
            socket.gethostname(),
            self.device.index,
            _call(self.rt.device_get_bare_tgid),
        )

    def allocate(self, size):
        return self._local.own(_call(self.rt.malloc_physical, size, self._prop, 0))

    def publish(self, key, tensor, peer_pids):
        """Publish the complete physical shard, preserving its storage layout."""
        nbytes, fmt = shard_layout(tensor)
        offset = self.rank * nbytes % self.granularity
        size = round_up(offset + nbytes, self.granularity)
        handle = self.allocate(size)
        ptr = self._local.map_shard(handle, size) + offset
        _call(
            self.rt.memcpy,
            ptr,
            size - offset,
            tensor.data_ptr(),
            nbytes,
            _DEVICE_TO_DEVICE,
        )
        share = self._fabric.export_handle(handle, peer_pids)
        signature = (nbytes, fmt, tuple(tensor.shape), tensor.dtype)
        self.exports[key] = (share, size, offset, signature)
        self.handles[key] = (handle, size, nbytes, fmt)
        return tensor_from_pointer(
            ptr, nbytes, tensor.shape, tensor.dtype, self.device, fmt
        )

    def import_peers(self, metadata, identities, tensors):
        host, device, _ = identities[self.rank]
        peers = [r for r in range(len(metadata)) if r != self.rank]
        for peer in peers:
            peer_host, peer_device, _ = identities[peer]
            if peer_host == host and peer_device != device:
                if not _call(self.rt.device_can_access_peer, device, peer_device):
                    raise RuntimeError(
                        f"NPU DWDP: no peer access to device {peer_device}"
                    )
                _call(self.rt.device_enable_peer_access, peer_device, 0)

        # Virtual addresses are stable across forwards, including slot reuse.
        self._copies = {layer: [[] for _ in peers] for layer in tensors}
        for (layer, name), (_, _, _, signature) in self.exports.items():
            nbytes = signature[0]
            dst = tensors[layer][name].data_ptr()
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
            _call(copy, dst, size, src, size, _DEVICE_TO_DEVICE, stream)

    def close_imports(self):
        self._copies.clear()
        self.views.release()
        self._imports.release()

    def close(self):
        self._local.release()
