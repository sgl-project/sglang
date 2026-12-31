"""NPU backend for paged-experts device-side kernels and pinned host memory.

Replaces the CUDA JIT kernels in ``paged_experts.cuh`` on Ascend:
- ``npu_paged_experts_decide`` runs as a single-program Triton-Ascend kernel on
  the NPU, supporting standard LRU as well as opt-in TinyLFU frequency protection
  and zero-sync device telemetry counters.
- ``npu_paged_experts_precopy_plan`` runs as a single-program Triton-Ascend kernel
  on the pre-copy side stream, matching the CUDA pre-copy plan semantics.
- Decode uses a compact device-side plan and submits active transfers from all
  weight tensors in one MemFabric sparse_copy call. If MemFabric is unavailable,
  persistent-grid Triton gather_rows copies the same compact plan.
"""

from __future__ import annotations

from functools import partial
from typing import Optional

import torch


def npu_host_device_pointer(pinned: torch.Tensor) -> int:
    """Resolve a host block already registered by the NPU memory backend."""
    from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
        resolve_host_dva,
    )

    return resolve_host_dva(pinned)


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
    slot_freq: Optional[torch.Tensor] = None,
    use_freq: bool = False,
    stats: Optional[torch.Tensor] = None,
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

    use_freq_flag = bool(use_freq and slot_freq is not None)
    track_stats_flag = stats is not None
    # Pass valid non-null dummy pointers when optional buffers are omitted.
    freq_ptr = slot_freq if use_freq_flag else slot_lastuse
    stats_ptr = stats if track_stats_flag else step

    args = (
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        freq_ptr,
        stats_ptr,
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
        USE_FREQ=use_freq_flag,
        TRACK_STATS=track_stats_flag,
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
    blocks: int = 48,
) -> None:
    # Raw callers provide addresses without an owning MemFabric pool.
    from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

    triton_page_in(hosts, gpus, row_bytes, src, dst, count, blocks=blocks)


def npu_paged_experts_precopy_plan(
    logits: torch.Tensor,
    top_k: int,
    margin: float,
    max_copies: int,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    last: torch.Tensor,
    last_stamp: torch.Tensor,
    counts: torch.Tensor,
    *,
    slot_freq: Optional[torch.Tensor] = None,
    use_freq: bool = False,
    scratch: Optional[tuple] = None,
) -> None:
    import triton

    from sglang.kernels.ops.moe.paged_experts_npu_policy import precopy_plan_kernel

    e = logits.numel()
    k = slot_expert.numel()
    if e > 1024:
        raise ValueError(f"paged_experts_precopy_plan supports E <= 1024, got {e}")
    if not 0 < k <= 65536:
        raise ValueError("Ascend precopy encodes slot indices in 16 bits")

    device = logits.device
    if scratch is not None:
        work_logits, pred_idx, pred_val, keep = scratch
    else:
        work_logits = torch.empty(e, dtype=torch.float32, device=device)
        pred_idx = torch.empty(top_k + 1, dtype=torch.int32, device=device)
        pred_val = torch.empty(top_k + 1, dtype=torch.float32, device=device)
        keep = torch.empty(k, dtype=torch.int32, device=device)

    use_freq_flag = bool(use_freq and slot_freq is not None)
    freq_ptr = slot_freq if use_freq_flag else slot_lastuse

    precopy_plan_kernel[(1,)](
        logits,
        float(margin),
        int(max_copies),
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        freq_ptr,
        src,
        dst,
        count,
        last,
        last_stamp,
        counts,
        work_logits,
        pred_idx,
        pred_val,
        keep,
        TOP_K=int(top_k),
        E=e,
        K=k,
        BLOCK_E=triton.next_power_of_2(e),
        BLOCK_K=triton.next_power_of_2(k),
        USE_FREQ=use_freq_flag,
    )


def _not_implemented(op_name: str, /, *args, **kwargs) -> None:
    raise NotImplementedError(f"{op_name} is not implemented for 'npu'")


# Standard kernel-backend aliases matching ``sglang.kernels.ops.moe.paged_experts``.
paged_experts_decide = npu_paged_experts_decide
paged_experts_gather = npu_paged_experts_gather
paged_experts_host_device_pointer = npu_host_device_pointer
paged_experts_precopy_plan = npu_paged_experts_precopy_plan

# The NPU backend does not yet support disk-tier offloading.
paged_experts_rows_to_slots = partial(_not_implemented, "paged_experts_rows_to_slots")
paged_experts_tiered_plan = partial(_not_implemented, "paged_experts_tiered_plan")
paged_experts_await_rows = partial(_not_implemented, "paged_experts_await_rows")
