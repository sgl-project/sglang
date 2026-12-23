# SPDX-License-Identifier: Apache-2.0
"""CUDA FABRIC allocation backend for the local KV pool.

Each region is sized once at startup and stays mapped until process exit.
"""

from math import prod

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_memory, get_parallel


def _plan_buffers(shapes, itemsize):
    slices = []
    end = 0
    for shape in shapes:
        nbytes = prod(shape) * itemsize
        if nbytes == 0:
            # Keep end unchanged for 0-row placeholders (skipped topk layers);
            # they are never dereferenced, and advancing end would waste padding.
            slices.append((end, 0))
            continue
        offset = (end + 255) // 256 * 256
        slices.append((offset, nbytes))
        end = offset + nbytes
    return slices, end


def validate_fabric_launch(
    speculative_enabled: bool,
    kv_sharded: bool,
    post_capture_active: bool,
) -> None:
    """Reject launch features that resize, shard, or hook FABRIC allocations."""
    parallel = get_parallel()
    memory = get_memory()
    exec_config = get_exec()
    unsupported = (
        (speculative_enabled, "speculative decoding"),
        (
            parallel.attn_cp_size != 1 or parallel.attn_dcp_size != 1,
            "context parallelism",
        ),
        (parallel.pp_size != 1, "pipeline parallelism"),
        (kv_sharded, "KV cache sharding"),
        (memory.enable_unified_memory, "unified memory"),
        (memory.enable_page_major_kv_layout, "the page-major KV layout"),
        (envs.SGLANG_USE_HND_KVCACHE.get(), "the HND KV layout"),
        (memory.enable_hisparse, "HiSparse"),
        (exec_config.features.enable_memory_saver, "the memory saver"),
        (
            exec_config.graph.cuda_graph_persistence is not None,
            "CUDA graph persistence",
        ),
        (post_capture_active, "post-capture KV sizing"),
    )
    found = [name for hit, name in unsupported if hit]
    if found:
        raise ValueError("FABRIC KV pool does not support " + ", ".join(found))


def validate_fabric_pool(pool) -> None:
    """Check that the selected pool actually uses the FABRIC backend."""
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MHATokenToKVPool

    if (
        type(pool) not in (DSATokenToKVPool, MHATokenToKVPool)
        or not pool.use_fabric_backend
    ):
        raise ValueError(
            "FABRIC KV pool supports only built-in DSA and plain NHD MHA pools, "
            f"got {type(pool).__name__}"
        )


def validate_mha_fabric_layout(
    pool_type: type,
    post_capture_active: bool,
    is_quantized_kv_cache: bool,
    enable_memory_saver: bool,
    enable_custom_mem_pool: bool,
    use_hnd: bool,
    kv_cache_layout: str,
) -> None:
    """Fail before allocating any tensor for unsupported MHA physical layouts."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    unsupported = (
        (
            pool_type is not MHATokenToKVPool,
            f"MHATokenToKVPool subclass {pool_type.__name__}",
        ),
        (post_capture_active, "post-capture KV sizing"),
        (is_quantized_kv_cache, "quantized KV cache"),
        (enable_memory_saver, "memory saver"),
        (enable_custom_mem_pool, "custom memory pool"),
        (use_hnd or kv_cache_layout != "nhd", f"{kv_cache_layout} layout"),
    )
    reasons = [desc for bad, desc in unsupported if bad]
    if reasons:
        raise ValueError("The FABRIC backend does not support " + ", ".join(reasons))


def validate_dsa_fabric_layout(
    size: int,
    page_size: int,
    layer_num: int,
    index_kpool: int,
    index_kpool_compress: bool,
    tail_extra_slots: int,
    skip_topk_layers,
    index_buf_size,
    dcp_replicated: bool,
    enable_memory_saver: bool,
    use_fp4_indexer: bool,
) -> None:
    """Fail before allocating any tensor for unsupported DSA physical layouts."""
    if (
        size <= 0
        or page_size <= 0
        or layer_num <= 0
        or index_kpool != 1
        or index_kpool_compress
        or tail_extra_slots
        or (
            skip_topk_layers is not None
            and (len(skip_topk_layers) != layer_num or all(skip_topk_layers))
        )
        or index_buf_size not in (None, size)
        or dcp_replicated
        or enable_memory_saver
        or use_fp4_indexer
    ):
        raise ValueError(
            "FABRIC DSA pool requires positive size/page_size/layer_num, "
            "at least one active index layer, and no index compression, "
            "multi-kpool, tail slots, FP4 indexer, DCP, or memory saver"
        )


class _FabricAllocation:
    def __init__(self, nbytes, device_id):
        from sglang.srt.utils import cuda_vmm_utils as vmm

        if nbytes <= 0:
            raise ValueError(f"FABRIC allocation requires nbytes > 0, got {nbytes}")
        self.device_id = device_id
        self.nbytes = nbytes
        with torch.cuda.device(device_id):
            drv = vmm._get_cuda_driver()
            fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            # Explicit: unlike the ordinary VMM allocator, never probe POSIX/NONE
            # and never omit RDMA registration capability for the existing P->D path.
            prop = vmm.make_device_allocation_prop(
                device_id=device_id, handle_types=fabric, gpu_direct_rdma=True
            )
            self.granularity = vmm.get_allocation_granularity(prop)
            self.size = vmm.align_up(nbytes, self.granularity)
            self.reservation = vmm.VmmReservation(
                self.size, prop, device_id, alignment=self.granularity
            )
            self.base = self.reservation.base
            try:
                handle = self.reservation.map(0, self.size, retain_handle=True)
                # Export once here so a device without FABRIC support fails at startup.
                vmm.check_drv(
                    drv.cuMemExportToShareableHandle(handle, fabric, 0),
                    "cuMemExportToShareableHandle(KV pool)",
                )
            except BaseException:
                self.reservation.close()
                raise
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (self.base, False),
            "version": 3,
            "strides": None,
        }


class FabricBufferOwner:
    """Carve 256-byte aligned buffers from one FABRIC allocation."""

    def __init__(self, device, dtype, shapes):
        device = torch.device(device)
        self.device_id = (
            torch.cuda.current_device() if device.index is None else device.index
        )
        self.dtype = dtype
        self.buffer_slices, total = _plan_buffers(shapes, dtype.itemsize)
        if total <= 0:
            raise ValueError("FabricBufferOwner requires at least one non-empty buffer")
        self.allocation = _FabricAllocation(total, self.device_id)
        root = torch.as_tensor(self.allocation, device=f"cuda:{self.device_id}")
        self.tensors = [
            root.narrow(0, offset, nbytes).view(dtype).reshape(shape).zero_()
            for shape, (offset, nbytes) in zip(shapes, self.buffer_slices, strict=True)
        ]


def alloc_fabric_buffers(holder, device, dtype, shapes) -> list[torch.Tensor]:
    """Allocate FABRIC buffers and attach their owner to ``holder``."""
    owner = FabricBufferOwner(device=device, dtype=dtype, shapes=shapes)
    holder._fabric_owner = owner
    return list(owner.tensors)
