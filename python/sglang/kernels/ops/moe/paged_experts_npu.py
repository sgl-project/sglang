"""NPU backend for paged-experts device-side kernels and pinned host memory.

Replaces the CUDA JIT kernels in ``paged_experts.cuh`` on Ascend:
- ``npu_paged_experts_decide`` runs as a single-program Triton-Ascend kernel on
  the NPU.
- Decode uses a compact device-side LRU plan and submits active transfers from all
  weight tensors in one MemFabric sparse_copy call. If MemFabric is unavailable,
  Triton gather_rows copies the same compact plan.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch


def _query_dva(ptr: int, pinned: Optional[torch.Tensor] = None) -> int:
    """Resolve the device-visible address (DVA) for a registered host pointer."""
    # Query the registration table without handing foreign pointers to a pool.
    if pinned is not None:
        try:
            from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
                lookup_host_dva,
            )

            dva = lookup_host_dva(pinned)
            if dva:
                return int(dva)
        except ImportError:
            pass

    # Try ACL runtime DVA lookup (valid for aclrtHostRegister-mapped memory).
    try:
        import acl

        ret = acl.rt.host_get_device_pointer(ptr, 0)
        if isinstance(ret, tuple):
            dev_ptr, rc = ret[0], ret[1]
            if rc == 0 and dev_ptr:
                return int(dev_ptr)
        elif ret:
            return int(ret)
    except Exception:
        pass

    return 0


def npu_host_device_pointer(pinned: torch.Tensor) -> int:
    """Return the device-visible address (DVA) of a pinned host tensor on NPU."""
    ptr = pinned.data_ptr()
    dva = _query_dva(ptr, pinned)
    if not dva:
        # Both MTE and gather_rows dereference this address on the NPU.
        from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
            register_acl_host_memory,
        )

        dva = int(register_acl_host_memory(pinned).device_ptr)
    return dva


def npu_paged_experts_decide(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
    host_ids: int = 0,
    *,
    gather=None,
    descriptors=None,
) -> None:
    if host_ids:
        raise NotImplementedError(
            "paged_experts_decide with host_ids (fused host copy) is not implemented for 'npu'"
        )
    import triton

    from sglang.kernels.ops.moe.paged_experts_npu_policy import (
        decide_and_prepare_kernel,
        decide_kernel,
    )

    t, e, k = topk.numel(), expert_slot.numel(), slot_expert.numel()
    if t > k:
        raise ValueError(
            f"paged_experts_decide needs at most {k} routed entries, got {t}"
        )
    if not 0 < k <= 65536:
        raise ValueError("Ascend LRU encodes slot indices in 16 bits")
    args = (
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        run_ids,
        run_w,
    )
    shape = dict(
        T=t,
        E=e,
        K=k,
        BLOCK_T=triton.next_power_of_2(max(1, t)),
        BLOCK_K=triton.next_power_of_2(k),
    )
    if gather is None:
        decide_kernel[(1,)](*args, **shape)
        return

    _, _, sizes = gather
    decide_and_prepare_kernel[(1,)](
        *args,
        *gather,
        *descriptors,
        **shape,
        P=sizes.numel(),
        BLOCK_P=triton.next_power_of_2(sizes.numel()),
    )


def prepare_gather_descriptors(gather, src, dst, count, descriptors):
    import triton

    from sglang.kernels.ops.moe.paged_experts_npu_policy import (
        _prepare_gather_descriptors_kernel,
    )

    _, slots, sizes = gather
    _prepare_gather_descriptors_kernel[(1,)](
        *gather,
        src,
        dst,
        count,
        *descriptors,
        P=sizes.numel(),
        K=min(src.numel(), dst.numel(), slots.shape[0]),
        BLOCK_P=triton.next_power_of_2(sizes.numel()),
    )


def npu_paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    del blocks
    # Raw callers provide addresses without an owning MemFabric pool.
    from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

    triton_page_in(hosts, gpus, row_bytes, src, dst, count)


def _not_implemented(op_name: str, /, *args, **kwargs) -> None:
    raise NotImplementedError(f"{op_name} is not implemented for 'npu'")


# Standard kernel-backend aliases matching ``sglang.kernels.ops.moe.paged_experts``.
paged_experts_decide = npu_paged_experts_decide
paged_experts_gather = npu_paged_experts_gather
paged_experts_host_device_pointer = npu_host_device_pointer

# The NPU backend does not yet support precopy planning or disk-tier offloading.
paged_experts_precopy_plan = partial(_not_implemented, "paged_experts_precopy_plan")
paged_experts_rows_to_slots = partial(_not_implemented, "paged_experts_rows_to_slots")
paged_experts_tiered_plan = partial(_not_implemented, "paged_experts_tiered_plan")
paged_experts_await_rows = partial(_not_implemented, "paged_experts_await_rows")
