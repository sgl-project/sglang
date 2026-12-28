"""CANN VMM helpers shared by the MoE and KDA DWDP transports."""

import ctypes as ct
from contextlib import contextmanager

_FABRIC = 2
_HANDLE_BYTES = 128  # aclrtMemFabricHandle.data


def _check(ret: int, operation: str) -> None:
    if ret != 0:
        raise RuntimeError(f"NPU DWDP: {operation} failed with ACL error {ret}")


def acl_call(fn, *args):
    """Handle both pyACL (value, status) and status-only calls."""
    result = fn(*args)
    value, status = result if isinstance(result, tuple) else (None, result)
    if status:
        _check(status, getattr(fn, "__name__", type(fn).__name__))
    return value


@contextmanager
def setup_phase(exchange, operation):
    """Report local failures before any rank enters the next metadata exchange."""
    error = None
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - every rank must participate
        error = f"{type(exc).__name__}: {exc}"
    errors = [f"rank {i}: {msg}" for i, msg in enumerate(exchange(error)) if msg]
    if errors:
        raise RuntimeError(f"NPU DWDP {operation} failed: " + "; ".join(errors))


def rank_identity(rt, device, node_rank, hostname):
    # Containers on different nodes can have identical hostnames.
    return (node_rank, hostname), device.index, acl_call(rt.device_get_bare_tgid)


def peer_pids(identities, rank):
    return [pid for i, (_, _, pid) in enumerate(identities) if i != rank]


def enable_peer_access(rt, local, peer, *, check_access=False):
    host, device, _ = local
    peer_host, peer_device, _ = peer
    if peer_host != host or peer_device == device:
        return
    if check_access and not acl_call(rt.device_can_access_peer, device, peer_device):
        raise RuntimeError(f"NPU DWDP: no peer access to device {peer_device}")
    acl_call(rt.device_enable_peer_access, peer_device, 0)


def allocation_properties(rt, device):
    prop = {
        "handleType": 0,
        "allocationType": 0,
        "memAttr": 4,  # ACL_HBM_MEM_HUGE
        "location": {"type": 1, "id": device.index},
        "reserve": 0,
    }
    return prop, acl_call(rt.mem_get_allocation_granularity, prop, 0)


def mapped_tensor(pointer, storage_device, storage_bytes, **metadata):
    """Borrow a mapped allocation without inferring its size from the logical shape."""
    import torch_npu

    storage = torch_npu._C._construct_storage_from_data_pointer(
        pointer, storage_device, storage_bytes
    )
    metadata["storage_offset"] = 0
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        metadata, storage
    )


class VmmMappings:
    """Register each successful VMM operation with the caller's cleanup stack."""

    def __init__(self, rt, *, fabric: bool, resources=None):
        self.rt = rt
        self.fabric = fabric
        self._resources = resources
        self._cleanup = []

    def _track(self, fn, arg):
        if self._resources is not None:
            self._resources.callback(fn, arg)
        else:
            self._cleanup.append((fn, arg))

    def release(self):
        # Explicitly managed mappings must remain retryable after an ACL error.
        while self._cleanup:
            acl_call(*self._cleanup[-1])
            self._cleanup.pop()

    def own(self, handle):
        self._track(self.rt.free_physical, handle)
        return handle

    def allocate(self, size, prop):
        return self.own(acl_call(self.rt.malloc_physical, size, prop, 0))

    def reserve(self, size):
        ptr = acl_call(self.rt.reserve_mem_address, size, 0, 0, int(self.fabric))
        self._track(self.rt.release_mem_address, ptr)
        return ptr

    def map(self, ptr, size, handle):
        acl_call(self.rt.map_mem, ptr, size, 0, handle, 0)
        self._track(self.rt.unmap_mem, ptr)

    def map_shard(self, handle, size):
        ptr = self.reserve(size)
        self.map(ptr, size, handle)
        return ptr


class FabricHandleAPI:
    """CANN V2 ABI, which is not exposed by all pyACL versions."""

    def __init__(self):
        self.lib = ct.CDLL("libascendcl.so")
        ptr = ct.c_void_p
        for name, args in (
            ("aclrtMemExportToShareableHandleV2", [ptr, ct.c_uint64, ct.c_int, ptr]),
            (
                "aclrtMemSetPidToShareableHandleV2",
                [ptr, ct.c_int, ct.POINTER(ct.c_int32), ct.c_size_t],
            ),
            (
                "aclrtMemImportFromShareableHandleV2",
                [ptr, ct.c_int, ct.c_uint64, ct.POINTER(ptr)],
            ),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, ct.c_int

    def export_handle(self, handle: int, peer_pids: list[int]) -> bytes:
        share = ct.create_string_buffer(_HANDLE_BYTES)
        _check(
            self.lib.aclrtMemExportToShareableHandleV2(handle, 0, _FABRIC, share),
            "aclrtMemExportToShareableHandleV2(FABRIC)",
        )
        pids = (ct.c_int32 * len(peer_pids))(*peer_pids)
        _check(
            self.lib.aclrtMemSetPidToShareableHandleV2(share, _FABRIC, pids, len(pids)),
            "aclrtMemSetPidToShareableHandleV2(FABRIC)",
        )
        return share.raw

    def import_handle(self, share: bytes) -> int:
        if len(share) != _HANDLE_BYTES:
            raise ValueError("NPU DWDP: invalid FABRIC handle size")
        share = ct.create_string_buffer(share, _HANDLE_BYTES)
        handle = ct.c_void_p()
        _check(
            self.lib.aclrtMemImportFromShareableHandleV2(
                share, _FABRIC, 0, ct.byref(handle)
            ),
            "aclrtMemImportFromShareableHandleV2(FABRIC)",
        )
        return handle.value
