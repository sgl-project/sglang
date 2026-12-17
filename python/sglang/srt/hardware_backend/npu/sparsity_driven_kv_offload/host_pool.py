"""TP-shared, page-aligned MF storage for fused NPU sparse KV."""

from __future__ import annotations

import ctypes
import socket
from functools import lru_cache
from pathlib import Path

import torch


class _NodeLocalGroup:
    """The members of one attention TP group sharing a host memory system."""

    def __init__(self, ranks, global_rank, parent):
        self.ranks = ranks
        self.world_size = len(ranks)
        self.rank_in_group = ranks.index(global_rank)
        self.cpu_group = self.device_group = None
        if self.world_size > 1:
            self.cpu_group = torch.distributed.new_group(
                ranks=ranks, backend="gloo", use_local_synchronization=True
            )
            self.device_group = torch.distributed.new_group(
                ranks=ranks,
                backend=torch.distributed.get_backend(parent.device_group),
                use_local_synchronization=True,
            )

    def broadcast_object(self, obj, src=0):
        if self.world_size > 1:
            values = [obj]
            torch.distributed.broadcast_object_list(
                values, src=self.ranks[src], group=self.cpu_group
            )
            return values[0]
        return obj

    def barrier(self):
        if self.world_size > 1:
            torch.distributed.barrier(group=self.cpu_group)

    def broadcast(self, tensor, src=0):
        if self.world_size > 1:
            torch.distributed.broadcast(
                tensor, src=self.ranks[src], group=self.device_group
            )
        return tensor


def _host_group(parent):
    if parent.world_size == 1:
        return parent

    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    pending = set(range(parent.world_size))
    local_ranks = None
    while pending:
        source = min(pending)
        same_node = in_the_same_node_as(parent.cpu_group, source_rank=source)
        if not same_node[source]:
            raise RuntimeError("Failed to identify the local shared memory node")
        members = [i for i in sorted(pending) if same_node[i]]
        if len(members) == parent.world_size:
            return parent
        if parent.rank_in_group in members:
            local_ranks = [parent.ranks[i] for i in members]
        pending.difference_update(members)
    return _NodeLocalGroup(local_ranks, parent.ranks[parent.rank_in_group], parent)


@lru_cache(maxsize=1)
def _gva_to_va():
    import memfabric_hybrid

    lib = Path(memfabric_hybrid.__file__).parent / "lib" / "libmf_hybm_core.so"
    func = ctypes.CDLL(str(lib)).hybm_gva_to_va
    func.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    func.restype = ctypes.c_int32
    return func


def _local_host_address(gva):
    hva = ctypes.c_uint64()
    # HYBM_MEM_TYPE_HOST from hybm_def.h. Imported host VAs are rank-local.
    rc = _gva_to_va()(gva, 1 << 1, ctypes.byref(hva))
    if rc or not hva.value:
        raise RuntimeError(f"MF could not resolve the imported host address: {rc}")
    return hva.value


class HostKVPool:
    """Own the MF allocations; non-owner ranks wrap the imported host mappings.

    Layer buffers are 2 MiB aligned. Split host/device mappings share one slab.
    """

    alignment = 2 * 1024 * 1024

    def __init__(
        self, *, tokens, layers, page_size, head_num, widths, dtype, device, group
    ):
        from memfabric_hybrid import offload

        self.offload = offload
        self.group = _host_group(group)
        self.rank = self.group.rank_in_group
        self._allocations = []
        self._device_offsets = {}
        sizes = [tokens * head_num * width * dtype.itemsize for width in widths]
        strides = [
            (size + self.alignment - 1) // self.alignment * self.alignment
            for size in sizes
        ]
        # MF needs the capacity before its address mapping can be queried.
        reserved = layers * sum(stride + self.alignment for stride in strides)
        port = None
        if self.rank == 0:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        port = self.group.broadcast_object(port)
        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = reserved
        config.alloc_size = reserved if self.rank == 0 else 0
        config.world_size = self.group.world_size
        config.rank_id = self.rank
        config.scene = offload.Scene.SHARED
        config.store_url = f"tcp://127.0.0.1:{port}"
        result = offload.initialize(config)
        if result != 0:
            raise RuntimeError(f"Sparse KV MF initialization failed: {result}")
        self.group.barrier()
        self.pd_registration_region = None
        slab = None
        if self._has_split_mapping():
            slab = self._allocate_region(layers * sum(strides), mapped=True)
            self.pd_registration_region = (slab.data_ptr(), slab.numel())

        cursor = 0
        self.buffers = []
        for width, size, stride in zip(widths, sizes, strides):
            component = []
            for _ in range(layers):
                if slab is None:
                    region = self._allocate_region(stride)
                else:
                    region = slab[cursor : cursor + stride]
                    cursor += stride
                component.append(
                    region[:size].view(dtype).view(-1, page_size, head_num, width)
                )
            self.buffers.append(component)
        self._publish_fence = torch.zeros(1, dtype=torch.int32, device=device)

    def _has_split_mapping(self):
        # The mapping is a property of the MF pool. Probe before choosing the
        # size of the first KV allocation and release the probe immediately.
        addresses = None
        if self.rank == 0:
            host = self.offload.malloc(1)
            device = 0
            if host:
                try:
                    device = self.offload.get_dva(host)
                finally:
                    self.offload.free(host)
            addresses = (host, device)
        host, device = self.group.broadcast_object(addresses)
        if not device:
            raise RuntimeError("MF could not resolve the sparse KV pool mapping")
        return host != device

    def _allocate_region(self, size, *, mapped=False):
        capacity = size + self.alignment
        gva = None
        if self.rank == 0:
            raw = self.offload.empty([capacity], dtype=torch.int8, pin_memory=True)
            gva = raw.data_ptr()
            self._allocations.append(raw)
        gva = self.group.broadcast_object(gva)
        if self.rank != 0:
            address = _local_host_address(gva) if mapped else gva
            storage = (ctypes.c_uint8 * capacity).from_address(address)
            raw = torch.frombuffer(storage, dtype=torch.int8)
        if mapped:
            device = self.offload.get_dva(gva)
            if not device:
                raise RuntimeError(f"MF returned no device mapping on rank {self.rank}")
            self._device_offsets[raw.data_ptr()] = device - raw.data_ptr()
        offset = (-gva) % self.alignment
        return raw[offset : offset + size]

    def device_address(self, buffer):
        if not self._device_offsets:
            return buffer.data_ptr()
        return (
            buffer.data_ptr()
            + self._device_offsets[buffer.untyped_storage().data_ptr()]
        )

    def publish(self):
        # A device collective establishes stream ordering after TP0's D2H,
        # including graph replay. A CPU barrier would not order device writes.
        self.group.broadcast(self._publish_fence, src=0)

    def copy_rows(self, sources, destinations, source_rows, destination_rows, valid):
        """Enqueue byte-addressed MF sparse copies on the current NPU stream."""
        if source_rows.numel() == 0:
            return
        from sgl_kernel_npu.operators.mem_cache.copy_rows_metadata import (
            copy_rows_metadata,
        )

        src, dst, lengths, count = copy_rows_metadata(
            sources, destinations, source_rows, destination_rows, valid
        )
        if self._device_offsets:
            # Descriptors already include each row's byte offset.
            for buffers, pointers in ((sources, src), (destinations, dst)):
                for index, buffer in enumerate(buffers):
                    if buffer.is_cpu:
                        delta = self._device_offsets.get(
                            buffer.untyped_storage().data_ptr(), 0
                        )
                        if delta:
                            start = index * valid.numel()
                            pointers[start : start + valid.numel()].add_(delta)
        result = self.offload.sparse_copy(src, dst, lengths, count, source_rows.device)
        if result not in (None, 0):
            raise RuntimeError(f"Sparse KV MF sparse_copy failed: {result}")
