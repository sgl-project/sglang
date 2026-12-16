"""DeepSeek-V4.1 DP decode: the MoE combine as a P2P scatter that the mHC post sums.

``moe_fused_mul_sum_p2p_scatter`` replaces ``moe_fused_mul_sum`` (with its shared
add) and the send half of the TP reduce-scatter: each rank stores its partial of
rank p's rows straight into rank p's slot, and returns once every rank's stores
are visible. The slot consumers replace the reduce half and the mHC post behind
it: they add the 8 slots in fp32 in slot order and round once, which is the pull
reduce-scatter's sum.

The slots, the counter and the semaphore belong to
``sglang.srt.layers.communication.dp_moe_scatter_mhc``.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

# The row sum's reduction order follows this pick, so the slot consumer takes the
# unfused kernel's.
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import _pick_config

if TYPE_CHECKING:
    from tvm_ffi import Module

HIDDEN = 5120
SLOTS = 8
# Default block size (legacy); overridable via SGLANG_OPT_DSV41_MOE_SCATTER_THREADS.
_SCATTER_THREADS = 256
_SCATTER_MAX_THREADS = 512
_SCATTER_MAX_BLOCKS_LIMIT = 1 << 20
# Whether moe_fused_mul_sum_kernel's ``acc += a * b`` is one fma is a property of the
# Triton build. True assumes NVPTX's default contraction; the bitwise test in
# test_decode_fused_moe_scatter_mhc.py is what pins it.
CONTRACT_MUL_ADD = True


def _validate_scatter_threads(threads: int) -> int:
    if threads <= 0 or threads > _SCATTER_MAX_THREADS or threads % 32 != 0:
        raise ValueError(
            f"SGLANG_OPT_DSV41_MOE_SCATTER_THREADS must be a multiple of 32 in "
            f"[32, {_SCATTER_MAX_THREADS}], got {threads}"
        )
    return threads


def _validate_scatter_max_blocks(max_blocks: int) -> int:
    if max_blocks < 0 or max_blocks > _SCATTER_MAX_BLOCKS_LIMIT:
        raise ValueError(
            f"SGLANG_OPT_DSV41_MOE_SCATTER_MAX_BLOCKS must be in "
            f"[0, {_SCATTER_MAX_BLOCKS_LIMIT}], got {max_blocks}"
        )
    return max_blocks


@functools.lru_cache(maxsize=1)
def _scatter_threads() -> int:
    raw = os.environ.get("SGLANG_OPT_DSV41_MOE_SCATTER_THREADS", "").strip()
    if not raw:
        return _SCATTER_THREADS
    return _validate_scatter_threads(int(raw))


@functools.lru_cache(maxsize=1)
def _scatter_max_blocks() -> int:
    raw = os.environ.get("SGLANG_OPT_DSV41_MOE_SCATTER_MAX_BLOCKS", "").strip()
    if not raw:
        return 0
    return _validate_scatter_max_blocks(int(raw))


@functools.lru_cache(maxsize=1)
def _scatter_prefetch_shared() -> bool:
    return os.environ.get(
        "SGLANG_OPT_DSV41_MOE_SCATTER_PREFETCH_SHARED", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


@cache_once
def _scatter_module(
    top_k: int, world: int, contract: bool, prefetch_shared: bool = False
) -> Module:
    if prefetch_shared:
        args = make_cpp_args(top_k, HIDDEN, world, contract, True)
    else:
        args = make_cpp_args(top_k, HIDDEN, world, contract)
    return load_jit(
        "moe_fused_mul_sum_p2p_scatter",
        *args,
        cuda_files=["deepseek_v4/moe_fused_mul_sum_p2p_scatter.cuh"],
        cuda_wrappers=[("run", f"MoeFusedMulSumP2pScatter<{args}>::run")],
    )


@cache_once
def _post_combine_norm_module(threads: int, split: int) -> Module:
    return load_jit(
        "mhc_post_combine_norm_decode_slots",
        str(threads),
        str(split),
        str(SLOTS),
        cuda_files=["deepseek_v4/mhc_post_combine_norm_decode.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"MhcPostCombineNormDecodeSlots<{threads}, {split}, {SLOTS}>::run",
            )
        ],
    )


@cache_once
def _slots8_module() -> Module:
    return load_jit(
        "mhc_slots8",
        cuda_files=["deepseek_v4/mhc_post_combine_norm_decode.cuh"],
        cuda_wrappers=[("post", "MhcSlots8::post"), ("sum", "MhcSlots8::sum")],
    )


def moe_fused_mul_sum_p2p_scatter(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    shared: Optional[torch.Tensor],
    *,
    outputs: Sequence[torch.Tensor],
    rank: int,
    counter: torch.Tensor,
    semaphore: torch.Tensor,
    semaphore_mc_ptr: int,
    routed_scaling_factor: Optional[float] = None,
    contract: bool = CONTRACT_MUL_ADD,
    threads: Optional[int] = None,
    max_blocks: Optional[int] = None,
    prefetch_shared: Optional[bool] = None,
) -> None:
    """Write ``moe_fused_mul_sum(inputs[p * rows:(p + 1) * rows], ..., shared=shared[
    p * rows:(p + 1) * rows])`` into ``outputs[p]`` for every ``p``, then barrier.

    ``inputs``: [W * rows, top_k, 5120] bf16; ``topk_weights``: [W * rows, top_k]
    fp32; ``topk_ids``: [W * rows, top_k] int32, a negative id dropping its term;
    ``shared``: [W * rows, 5120] bf16, or None for ``moe_fused_mul_sum(shared=None)``
    (a replicated shared expert the slot consumer adds as ``local_shared``);
    ``outputs``: W [rows, 5120] bf16 slots,
    entry p in rank p's memory. ``counter`` is a rank-local [1] int32 that is zero
    between launches; ``semaphore`` is this rank's 128 bytes of a symmetric
    semaphore no other kernel uses and ``semaphore_mc_ptr`` its multicast alias.

    Every rank of the group must launch it for the same shapes: the last CTA waits
    for all W ranks, so the kernel after it on the stream may read ``outputs``.
    ``semaphore_mc_ptr=0`` is for one device standing in for the group: the caller
    credits the semaphore's release count with the other W - 1 arrivals first.
    """
    num_tokens, top_k, hidden = inputs.shape
    world = len(outputs)
    assert hidden == HIDDEN and num_tokens > 0 and num_tokens % world == 0
    resolved_threads = (
        _scatter_threads() if threads is None else _validate_scatter_threads(int(threads))
    )
    resolved_max_blocks = (
        _scatter_max_blocks()
        if max_blocks is None
        else _validate_scatter_max_blocks(int(max_blocks))
    )
    resolved_prefetch = (
        _scatter_prefetch_shared() if prefetch_shared is None else bool(prefetch_shared)
    )
    _scatter_module(top_k, world, contract, resolved_prefetch).run(
        inputs,
        topk_weights,
        topk_ids,
        shared,
        list(outputs),
        counter,
        semaphore,
        semaphore_mc_ptr,
        rank,
        1.0 if routed_scaling_factor is None else float(routed_scaling_factor),
        resolved_threads,
        resolved_max_blocks,
    )


def sum_slots8(
    slots: torch.Tensor, local_shared: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``[8, rows, 5120]`` bf16 -> ``[rows, 5120]``: the fp32 sum of the slots in
    slot order, rounded once; bitwise the pull reduce-scatter of the 8 partials.
    ``local_shared`` ([rows, 5120] bf16, contiguous) is then added as the
    reduce-scatter's caller adds it, ``out = out + local_shared``."""
    assert slots.shape[0] == SLOTS and slots.shape[2] == HIDDEN
    out = torch.empty(slots.shape[1:], dtype=slots.dtype, device=slots.device)
    _slots8_module().sum(slots, out, local_shared)
    return out


def mhc_post_slots8(
    slots: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    local_shared: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``mhc_post_split_h(sum_slots8(slots, local_shared), residual, post, comb)`` in
    one launch, bit for bit: the post of a seam with no next collapse to fold in."""
    assert slots.shape[0] == SLOTS and slots.shape[2] == HIDDEN
    updated = torch.empty_like(residual)
    _slots8_module().post(slots, residual, post, comb, updated, local_shared)
    return updated


def mhc_post_combine_norm_decode_slots(
    slots: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    block32_quant: bool = False,
    local_shared: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``mhc_post_combine_norm_decode(sum_slots8(slots, local_shared), residual, post,
    comb, pre, weight, eps, block32_quant=block32_quant)`` in one launch, bit for bit.

    ``slots``: [8, rows, 5120] bf16, contiguous. Returns ``(updated_residual,
    normed_rows, q, sf)`` as that call does."""
    assert slots.shape[0] == SLOTS and slots.shape[2] == HIDDEN
    m = slots.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty((m, HIDDEN), dtype=slots.dtype, device=slots.device)
    if block32_quant:
        q = torch.empty((m, HIDDEN), dtype=torch.float8_e4m3fn, device=slots.device)
        # Hardware constraint: DeepGEMM's TMA reads 16-byte scale columns, 4 fp32 rows.
        sf = torch.empty(
            (160, (m + 3) // 4 * 4), dtype=torch.float32, device=slots.device
        )
    else:
        q = sf = slots.new_empty(0)
    threads, split = _pick_config(m, slots.device, False)
    _post_combine_norm_module(threads, split).run(
        slots,
        residual,
        post,
        comb,
        pre,
        weight,
        updated,
        normalized,
        q,
        sf,
        eps,
        block32_quant,
        local_shared,
    )
    if block32_quant:
        return updated, normalized, q, sf.transpose(0, 1)[:m]
    return updated, normalized, None, None
