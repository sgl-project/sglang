"""MemFabric-owned host rows for Ascend paged experts."""

from __future__ import annotations

import functools
import logging
import math
import struct
import threading
import weakref

import torch
from typing_extensions import override

from sglang.kernels.ops.moe import paged_experts_npu as npu
from sglang.srt.layers.moe.paged_experts.formats import PostLoad
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)


_GIB = 1 << 30


def _layout_key(num_experts: int, rows) -> tuple:
    return (int(num_experts), tuple(rows.items()))


def _estimate_layout_bytes(layout_key: tuple) -> int:
    """Physical bytes for one layer of ND rows."""
    num_experts, rows = layout_key
    total = 0
    for _, (shape, dtype) in rows:
        size = num_experts * math.prod(shape) * dtype.itemsize
        total += ((size + 15) // 16) * 16
    return total


def _probe_sparse_copy(pool, device: torch.device) -> None:
    """Verify MTE sparse_copy is functional before committing the pool."""
    src = torch.zeros(1, dtype=torch.int64, device=device)
    dst = torch.zeros(1, dtype=torch.int64, device=device)
    length = torch.zeros(1, dtype=torch.int32, device=device)
    count = torch.ones(1, dtype=torch.int32, device=device)
    status = pool.sparse_copy(src, dst, length, count, device)
    if status:
        raise RuntimeError(f"Offload.sparse_copy probe returned {status}")
    torch.npu.current_stream(device).synchronize()


class ExpertPool:
    """Process-wide singleton LOCAL MemFabric pool shared by all paged layers."""

    def __init__(self):
        self.device = torch.device("npu", torch.npu.current_device())
        self._lock = threading.Lock()
        self.layout_counts: dict[tuple, int] = {}
        self.mf_offload = None
        self.available = True
        self.remaining = 0

    @classmethod
    @functools.lru_cache(maxsize=1)
    def instance(cls) -> ExpertPool:
        return cls()

    @classmethod
    def for_layer(cls, rows, num_experts) -> ExpertPool:
        pool = cls.instance()
        lkey = _layout_key(num_experts, rows)
        with pool._lock:
            pool.layout_counts[lkey] = pool.layout_counts.get(lkey, 0) + 1
        return pool

    def _total_pool_bytes(self, nbytes: int, layout_key: tuple | None) -> int:
        if not self.layout_counts:
            return nbytes
        total = 0
        matched = False
        for lk, count in self.layout_counts.items():
            if lk == layout_key:
                total += nbytes * count
                matched = True
            else:
                total += _estimate_layout_bytes(lk) * count
        if not matched:
            total += nbytes
        return total

    def _initialize(self, nbytes: int) -> None:
        from memfabric_hybrid import offload

        pool = offload.Offload()
        config = offload.OffloadConfig()
        config.device_id = self.device.index
        config.scene = offload.Scene.LOCAL
        config.executor = offload.Executor.MTE
        config.reserve_size = config.alloc_size = nbytes
        status = pool.initialize(config)
        if status:
            raise RuntimeError(f"Offload.initialize returned {status}")
        try:
            _probe_sparse_copy(pool, self.device)
        except Exception:
            pool.uninitialize()
            raise
        self.mf_offload = pool
        self.remaining = ((nbytes + _GIB - 1) // _GIB) * _GIB
        logger.info(
            "Paged experts on %s reserved %d bytes (aligned %d bytes) with MemFabric",
            self.device,
            nbytes,
            self.remaining,
        )

    def allocate(self, nbytes: int, layout_key: tuple | None = None):
        with self._lock:
            if not self.available:
                return None
            if self.mf_offload is None:
                total_bytes = self._total_pool_bytes(nbytes, layout_key)
                try:
                    self._initialize(total_bytes)
                except Exception as exc:
                    self.available = False
                    self.mf_offload = None
                    logger.warning(
                        "Paged experts on %s using ACL host memory: %s",
                        self.device,
                        exc,
                    )
                    return None
            # Once the pool is initialized, do not silently fall back to ACL on later layers.
            mf_offload = self.mf_offload
            slab = mf_offload.empty((nbytes,), dtype=torch.uint8)
            ptr = slab.data_ptr()
            try:
                dva = mf_offload.get_dva(ptr)
                if not dva:
                    raise RuntimeError("Offload.get_dva returned a null address")
            except Exception:
                mf_offload.free(ptr)
                raise
            self.remaining = max(0, self.remaining - nbytes)
            if layout_key in self.layout_counts:
                left = self.layout_counts[layout_key] - 1
                if left > 0:
                    self.layout_counts[layout_key] = left
                else:
                    del self.layout_counts[layout_key]
            weakref.finalize(
                slab.untyped_storage(), _release, mf_offload, ptr, self.device
            )
            return mf_offload, slab, dva


def _release(mf_offload, ptr, device):
    # sparse_copy receives raw addresses. Host views can outlive their layer while
    # the device stream can still be reading this slab.
    torch.npu.synchronize(device)
    mf_offload.free(ptr)


class NpuPostLoad(PostLoad):
    """Post-load step that allocates host rows in the NPU MemFabric/ACL store."""

    def __init__(self, *args, pool):
        super().__init__(*args)
        self.pool = pool

    @override
    def create_store(self):
        return NpuExpertStore(
            self.rows_like,
            self.loads.num_experts,
            self.pool,
            layout_key=_layout_key(self.loads.num_experts, self.loads.rows_like),
        )


class NpuExpertStore(HostExpertStore):
    def __init__(self, rows, num_experts, pool, layout_key=None):
        sizes = [
            num_experts * math.prod(shape) * dtype.itemsize
            for shape, dtype in rows.values()
        ]
        padded = [(size + 15) // 16 * 16 for size in sizes]
        allocation = (
            pool.allocate(sum(padded), layout_key=layout_key) if any(sizes) else None
        )
        self.mf_offload = None
        self.host_dvas = {}
        host = {}
        if allocation is not None:
            # One slab per MoE layer, carved from the single process-wide ExpertPool:
            #
            #   +-------------------------------------------------------------+
            #   | MemFabric Host DRAM Pool (1 Offload instance, 1GiB-aligned) |
            #   +-------------------------------------------------------------+
            #                                  |
            #                                  v  ExpertPool (process singleton)
            #   +------------------+------------------+-----+------------------+
            #   | Layer 0 slab     | Layer 1 slab     | ... | Layer L-1 slab   |
            #   +------------------+------------------+-----+------------------+
            #            |
            #            v  this layer's slab (16B-aligned tables, all E experts)
            #   +---------------+---------------+-------------+-------------+-----+
            #   | w13_weight[E] | w2_weight[E]  | w13_scale[E]| w2_scale[E] | ... |
            #   +---------------+---------------+-------------+-------------+-----+
            self.mf_offload, slab, dva = allocation
            offset = 0
            for (name, (shape, dtype)), size, span in zip(rows.items(), sizes, padded):
                table = (
                    slab[offset : offset + size].view(dtype).view(num_experts, *shape)
                )
                host[name] = table
                if size:
                    self.host_dvas[table.data_ptr()] = dva + offset
                offset += span
        else:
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
        self.host = host
        self._desc_host = None
        self._desc_device = None
        self._desc_event = None

    def _flat_row_pointer(self, table, host):
        if (
            table.is_contiguous()
            and table.dtype == host.dtype
            and table.shape[1:] == host.shape[1:]
        ):
            return table.data_ptr()
        return None

    def bind_device_gather(self, layer):
        hosts, slots, sizes = [], [], []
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
            hosts.append(self.host_device_pointer(host))
            slots.append(ptr)
            sizes.append(size)
        name = next(iter(self.host))
        table = getattr(layer, name)
        gather_args = [
            torch.tensor(v, dtype=torch.int64, device=table.device)
            for v in (hosts, slots, sizes)
        ]
        self._gather = npu.bind_gather(
            hosts,
            slots,
            sizes,
            gather_args,
            table.shape[0],
            table.device,
            num_experts=self.host[name].shape[0],
            sparse_copy=self._submit if self.mf_offload is not None else None,
        )

    def gather(self, src, dst, count, blocks=256):
        self._gather(src, dst, count, blocks=blocks)

    def host_device_pointer(self, host):
        if self.mf_offload is not None:
            return self.host_dvas[host.data_ptr()]
        return npu.npu_host_device_pointer(host)

    def _submit(self, *args):
        status = self.mf_offload.sparse_copy(*args)
        if status:
            raise RuntimeError(f"Offload.sparse_copy returned {status}")

    def page_in(self, layer, loads):
        if not loads:
            return
        use_mf = self.mf_offload is not None
        direct, staged, strided = [], [], []
        device = None
        for name, host in self.host.items():
            if not host.numel():
                continue
            table = getattr(layer, name).data
            device = table.device
            size = host[0].numel() * host.element_size()
            if not use_mf and size % 2:
                # Triton gather copies 2/4-byte words; fall back only for odd-byte auxiliary tables.
                for expert, slot in loads:
                    table.narrow(0, slot, 1).copy_(
                        host[expert : expert + 1], non_blocking=True
                    )
                continue
            source = self.host_device_pointer(host)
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
        if use_mf:
            self._submit_memfabric_wave(direct, staged, loads, device)
        else:
            self._submit_triton_wave(direct, staged, loads, device)
        for table, staging in strided:
            for index, (_, slot) in enumerate(loads):
                table[slot].copy_(staging[index])

    def _submit_triton_wave(self, direct, staged, loads, device):
        from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

        src = torch.tensor([e for e, _ in loads], dtype=torch.int32, device=device)
        count = torch.tensor([len(loads)], dtype=torch.int32, device=device)

        def _run(tables, dst):
            hosts, gpus, sizes = zip(*tables)
            layout = [
                (s // wb, wb)
                for h, g, s in tables
                for wb in (4 if (h | g | s) % 4 == 0 else 2,)
            ]
            triton_page_in(
                torch.tensor(hosts, dtype=torch.int64, device=device),
                torch.tensor(gpus, dtype=torch.int64, device=device),
                torch.tensor(sizes, dtype=torch.int64, device=device),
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

    def _submit_memfabric_wave(self, direct, staged, loads, device):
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
