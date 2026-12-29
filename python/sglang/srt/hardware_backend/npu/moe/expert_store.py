"""Ascend host rows and per-layer page-in backends."""

from __future__ import annotations

import math
import struct

import torch
from typing_extensions import override

from sglang.kernels.ops.moe import paged_experts_npu as npu
from sglang.srt.layers.moe.paged_experts.formats import PostLoad
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.utils.device import is_pin_memory_available


class NpuPostLoad(PostLoad):
    """Post-load step that allocates host rows in the NPU MemFabric/ACL store."""

    def __init__(self, *args, pool, layout_key):
        super().__init__(*args)
        self.pool = pool
        self.layout_key = layout_key

    @override
    def create_store(self):
        return NpuExpertStore(
            self.rows_like,
            self.loads.num_experts,
            self.pool,
            layout_key=self.layout_key,
        )


class NpuExpertStore(HostExpertStore):
    supports_precopy = True

    def __init__(self, rows, num_experts, pool, layout_key=None):
        sizes = [
            num_experts * math.prod(shape) * dtype.itemsize
            for shape, dtype in rows.values()
        ]
        self.row_bytes_total = sum(
            math.prod(shape) * dtype.itemsize
            for shape, dtype in rows.values()
            if math.prod(shape) > 0
        )
        padded = [(size + 15) // 16 * 16 for size in sizes]
        allocation = (
            pool.allocate(sum(padded), layout_key=layout_key) if any(sizes) else None
        )
        self.host_dvas = {}
        host = {}
        if allocation is not None:
            # One slab per layer, with 16-byte aligned tables sharing its storage.
            offload, slab, dva = allocation
            offset = 0
            for (name, (shape, dtype)), size, span in zip(rows.items(), sizes, padded):
                table = (
                    slab[offset : offset + size].view(dtype).view(num_experts, *shape)
                )
                host[name] = table
                if size:
                    self.host_dvas[name] = dva + offset
                offset += span
            self.backend = MemFabricPageIn(offload)
        else:
            self.backend = TritonPageIn()
            from sglang.srt.mem_cache.pool_host.npu_host_memory import (
                AclHostMemoryBackend,
            )

            acl = AclHostMemoryBackend()
            for (name, (shape, dtype)), size in zip(rows.items(), sizes):
                dims = (num_experts, *shape)
                host[name] = (
                    acl.alloc(dims, dtype, "cpu", True, None)
                    if size
                    else torch.empty(dims, dtype=dtype, device="cpu")
                )
                if size:
                    self.host_dvas[name] = npu.npu_host_device_pointer(host[name])
        self.host = host

    def _flat_row_pointer(self, table, host):
        if (
            table.is_contiguous()
            and table.dtype == host.dtype
            and table.shape[1:] == host.shape[1:]
        ):
            return table.data_ptr()
        return None

    def bind_device_gather(self, layer):
        tables = []
        for name, host in self.host.items():
            if not host.numel():
                continue
            table = getattr(layer, name).data
            size = host[0].numel() * host.element_size()
            ptr = self._flat_row_pointer(table, host)
            if ptr is None or size % 2:
                raise RuntimeError(
                    f"Paged experts: Ascend gather needs contiguous physical rows of even size for {name}"
                )
            tables.append((self.host_dvas[name], ptr, size))
        name = next(iter(self.host))
        table = getattr(layer, name)
        self.backend.bind(
            tables, table.shape[0], self.host[name].shape[0], table.device
        )

    def decide_and_gather(
        self, residency, topk, weights, run_ids, run_w, host_ids: bool = False
    ):
        args = residency.decide_args(topk, weights, run_ids, run_w)
        extra = dict(
            slot_freq=getattr(residency, "slot_freq", None),
            use_freq=bool(getattr(residency, "use_freq", False)),
            stats=getattr(residency, "stats", None),
        )
        if self.backend.fused and not host_ids:
            self.backend.decide_and_gather(args, **extra)
        else:
            npu.paged_experts_decide(*args, host_ids=int(host_ids), **extra)
            if not host_ids:
                self.gather(src=residency.src, dst=residency.dst, count=residency.count)

    def gather(self, src, dst, count, blocks=48):
        self.backend.gather(src, dst, count, blocks=blocks)

    @override
    def page_in(self, layer, loads):
        """Eager host-planned page-in for ``EagerExecutor`` waves."""
        if not loads:
            return
        direct, staged, strided = [], [], []
        device = None
        for name, host in self.host.items():
            if not host.numel():
                continue
            table = getattr(layer, name).data
            device = table.device
            size = host[0].numel() * host.element_size()
            if size % self.backend.alignment:
                # Triton gather copies 2/4-byte words; fall back only for odd-byte auxiliary tables.
                for expert, slot in loads:
                    table.narrow(0, slot, 1).copy_(
                        host[expert : expert + 1], non_blocking=True
                    )
                continue
            source = self.host_dvas[name]
            dest = self._flat_row_pointer(table, host)
            if dest is not None:
                direct.append((source, dest, size))
            else:
                # MX scales can have transposed strides. Land the logical rows
                # contiguously, then scatter into the runner's original views.
                staging = torch.empty(
                    (len(loads), *host.shape[1:]), dtype=host.dtype, device=device
                )
                strided.append((table, staging))
                staged.append((source, staging.data_ptr(), size))

        if device is None or (not direct and not staged):
            return
        self.backend.eager_page_in(direct, staged, loads, device)
        for table, staging in strided:
            for index, (_, slot) in enumerate(loads):
                table[slot].copy_(staging[index])


def _gather_args(tables, device):
    """Device columns for host addresses, slot addresses and row lengths."""
    return tuple(
        torch.tensor(column, dtype=torch.int64, device=device)
        for column in zip(*tables)
    )


def _word_layout(tables):
    layout = []
    for host, slot, size in tables:
        word_bytes = 4 if (host | slot | size) % 4 == 0 else 2
        layout.append((size // word_bytes, word_bytes))
    return layout


class TritonPageIn:
    """Mapped ACL rows copied in 2- or 4-byte words with a persistent AIV grid."""

    alignment = 2
    fused = False

    def bind(self, tables, num_slots, num_experts, device):
        self.gather_args = _gather_args(tables, device)
        self.layout = _word_layout(tables)

    def gather(self, src, dst, count, blocks: int = 48):
        from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

        if self.layout:
            triton_page_in(
                *self.gather_args, src, dst, count, self.layout, blocks=blocks
            )

    def eager_page_in(self, direct, staged, loads, device):
        from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

        src = torch.tensor([e for e, _ in loads], dtype=torch.int32, device=device)
        count = torch.tensor([len(loads)], dtype=torch.int32, device=device)

        def _run(tables, dst):
            layout = _word_layout(tables)
            triton_page_in(
                *_gather_args(tables, device),
                src,
                dst,
                count,
                layout,
            )

        if direct:
            dst = torch.tensor([s for _, s in loads], dtype=torch.int32, device=device)
            _run(direct, dst)
        if staged:
            dst = torch.arange(len(loads), dtype=torch.int32, device=device)
            _run(staged, dst)


class MemFabricPageIn:
    """Own graph-stable descriptor buffers separately from eager staging."""

    alignment = 1

    def __init__(self, offload):
        self.offload = offload
        self.descriptors = None
        self.precopy_descriptors = None
        self._desc_host = None
        self._desc_device = None
        self._desc_event = None

    def _alloc_descriptors(self, entries: int, device):
        return (
            torch.empty(entries, dtype=torch.int64, device=device),
            torch.empty(entries, dtype=torch.int64, device=device),
            torch.empty(entries, dtype=torch.uint32, device=device),
            torch.empty(1, dtype=torch.uint32, device=device),
        )

    def bind(self, tables, num_slots, num_experts, device):
        if not tables:
            self.descriptors = None
            self.precopy_descriptors = None
            return
        if any(size >= 1 << 32 for _, _, size in tables):
            raise RuntimeError(
                "Paged experts: MemFabric sparse_copy requires each expert row to be < 4 GiB"
            )
        hosts, slots, sizes = _gather_args(tables, device)
        rows = torch.arange(
            max(num_experts, num_slots), dtype=torch.int64, device=device
        )
        offsets = rows[:, None] * sizes
        self.gather_args = (
            hosts + offsets[:num_experts],
            slots + offsets[:num_slots],
            sizes,
        )
        self.device = device
        entries = len(tables) * num_slots
        self.descriptors = self._alloc_descriptors(entries, device)
        self.precopy_descriptors = self._alloc_descriptors(entries, device)

    @property
    def fused(self):
        return self.descriptors is not None

    def decide_and_gather(self, args, **extra):
        npu.paged_experts_decide(
            *args, gather=self.gather_args, descriptors=self.descriptors, **extra
        )
        self._submit(*self.descriptors, self.device)

    def gather(self, src, dst, count, blocks: int = 48):
        del blocks
        desc = self.precopy_descriptors if self.precopy_descriptors is not None else self.descriptors
        if desc is None:
            return
        npu.prepare_gather_descriptors(self.gather_args, src, dst, count, desc)
        self._submit(*desc, src.device)

    def _submit(self, *args):
        status = self.offload.sparse_copy(*args)
        if status:
            raise RuntimeError(f"Offload.sparse_copy returned {status}")

    def eager_page_in(self, direct, staged, loads, device):
        entries = []
        for tables, slots in (
            (direct, [slot for _, slot in loads]),
            (staged, list(range(len(loads)))),
        ):
            for source, dest, size in tables:
                for (expert, _), slot in zip(loads, slots):
                    # The sparse-copy ABI stores each descriptor length in uint32.
                    for offset in range(0, size, 1 << 31):
                        entries.append(
                            (
                                source + expert * size + offset,
                                dest + slot * size + offset,
                                min(size - offset, 1 << 31),
                            )
                        )
        if not entries:
            return
        # Keep both host and device descriptor buffers alive until sparse_copy finishes
        # reading them, because Offload.sparse_copy enqueues raw pointers asynchronously.
        n = len(entries)
        nbytes = 20 * n + 4
        pin = is_pin_memory_available(device)
        dev_mod = torch.get_device_module(device)
        if self._desc_event is not None:
            self._desc_event.synchronize()
        if self._desc_host is None or self._desc_host.numel() < nbytes:
            self._desc_host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)
        if self._desc_device is None or self._desc_device.numel() < nbytes:
            self._desc_device = torch.empty(nbytes, dtype=torch.uint8, device=device)
        if self._desc_event is None:
            self._desc_event = dev_mod.Event()
        sources, destinations, sizes = zip(*entries)
        host = self._desc_host[:nbytes]
        struct.pack_into(
            f"={2 * n}Q{n + 1}I",
            memoryview(host.numpy()),
            0,
            *sources,
            *destinations,
            *sizes,
            n,
        )
        desc = self._desc_device[:nbytes]
        desc.copy_(host, non_blocking=pin)
        ptrs = desc[: 16 * n].view(torch.int64)
        lengths = desc[16 * n :].view(torch.uint32)
        self._submit(ptrs[:n], ptrs[n:], lengths[:n], lengths[n:], device)
        self._desc_event.record(dev_mod.current_stream(device))
