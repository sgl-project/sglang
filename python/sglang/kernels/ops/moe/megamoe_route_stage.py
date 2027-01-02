"""MegaMoE decode front in one launch: sigmoid + bias top-k routing and NVFP4
staging of the hidden rows, written straight into DeepGEMM's MegaMoE buffer.

Replaces ``moe_route_warp`` + ``mask_topk_ids`` + ``deep_gemm.mega_moe_pre_dispatch``
(``mma_type="nvfp4xnvfp4"``) with the same bytes in ``buf.x``, ``buf.x_sf``,
``buf.x_scales``, ``buf.topk_idx`` and ``buf.topk_weights``: the routing is
``route_warp``'s device code, the quantizer reproduces the pre-dispatch kernel's
fast-math arithmetic. See ``moe/megamoe_route_stage.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


# The kernel's block: one quantization thread per 8 bf16 of the row (one 16 B
# load) plus the routing warp, within CUDA's 1024-thread block limit. These are
# kHiddenPerThread, kRouteThreads and kMaxBlockThreads in
# moe/megamoe_route_stage.cuh (its static_assert); the unit test checks the two
# stay equal.
HIDDEN_PER_THREAD = 8
ROUTE_THREADS = 32
MAX_BLOCK_THREADS = 1024


def block_threads(hidden: int) -> int:
    """Threads per token CTA for a hidden size: the kernel's kBlockThreads."""
    return hidden // HIDDEN_PER_THREAD + ROUTE_THREADS


def launch_blocks(num_tokens: int, pad_rows: int, top_k: int, hidden: int) -> int:
    """Total CTAs launched by :func:`route_and_stage_nvfp4` (tokens + tail-pad CTAs)."""
    threads = block_threads(hidden)
    pad_slots = max(pad_rows - num_tokens, 0) * top_k
    return num_tokens + (pad_slots + threads - 1) // threads


def _route_warp_lane_elems(num_experts: int) -> int:
    """Upper-bound fp32 vector width of ``route_warp::kVecSize<fp32_t, E / 32>``.

    Uses the 32-byte cap of CUDA 12.9+ SM100+ builds (superset of 16-byte builds)
    so Python coverage never admits a tensor rejected by C++ ``TensorMatcher``.
    """
    per_lane = num_experts // 32
    v = 1
    while per_lane % (v * 2) == 0 and v * 2 * 4 <= 32:
        v *= 2
    return v


@cache_once
def _jit_module(
    num_experts: int,
    top_k: int,
    hidden: int,
    aot_gate_numerics: bool = False,
) -> Module:
    args = make_cpp_args(
        num_experts,
        top_k,
        hidden,
        is_arch_support_pdl(),
        bool(aot_gate_numerics),
    )
    return load_jit(
        "megamoe_route_stage",
        *args,
        cuda_files=["moe/megamoe_route_stage.cuh"],
        cuda_wrappers=[
            ("run", f"moe::megamoe_stage::RouteStageKernel<{args}>::run"),
        ],
    )


def covered(
    logits: torch.Tensor,
    bias: torch.Tensor,
    hidden_states: torch.Tensor,
    top_k: int,
    *,
    aot_gate_numerics: bool = False,
) -> bool:
    """[T, E] fp32 logits (E in route_warp's range), fp32 bias, [T, H] bf16 rows
    with H a multiple of 256 whose block (H / 8 quantization threads plus the
    routing warp) fits in 1024 threads, i.e. 256 <= H <= 7936, on SM100."""
    if not current_arch().is_sm_at_least(10):
        return False
    if logits.ndim != 2 or hidden_states.ndim != 2 or bias.ndim != 1:
        return False
    num_tokens, num_experts = logits.shape
    hidden = hidden_states.shape[-1]
    if num_experts % 32 != 0 or not (128 <= num_experts <= 512):
        return False
    lane_elems = 1 if aot_gate_numerics else _route_warp_lane_elems(num_experts)
    lane_bytes = lane_elems * 4
    bias_align = 4 if aot_gate_numerics else max(16, lane_bytes)
    return (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % lane_elems == 0
        and logits.data_ptr() % lane_bytes == 0
        and 0 < top_k <= 32
        and bias.dtype == torch.float32
        and bias.shape[0] == num_experts
        and bias.is_contiguous()
        and bias.data_ptr() % bias_align == 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape[0] == num_tokens
        and hidden_states.stride(1) == 1
        and hidden_states.stride(0) % 8 == 0
        and hidden_states.data_ptr() % 16 == 0
        and hidden > 0
        and hidden % 256 == 0
        and block_threads(hidden) <= MAX_BLOCK_THREADS
    )


def route_and_stage_nvfp4(
    logits: torch.Tensor,
    bias: torch.Tensor,
    hidden_states: torch.Tensor,
    buf,
    top_k: int,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
    num_token_non_padded: Optional[torch.Tensor] = None,
    pad_rows: Optional[int] = None,
    aot_gate_numerics: bool = False,
) -> None:
    """Route ``logits`` and stage ``hidden_states`` into ``buf`` (a DeepGEMM
    nvfp4 MegaMoE ``SymmBuffer``). ``pad_rows`` (default: all of ``buf``'s
    rows) is where the (-1, 0) top-k fill past the tokens stops, as the
    pre-dispatch kernel's. Caller must have checked :func:`covered`."""
    num_tokens, num_experts = logits.shape
    hidden = hidden_states.shape[1]
    rows = buf.topk_idx.shape[0]
    _jit_module(
        num_experts,
        top_k,
        hidden,
        aot_gate_numerics=bool(aot_gate_numerics),
    ).run(
        logits,
        bias,
        hidden_states,
        buf.x.view(torch.uint8).view(rows, hidden // 2),
        buf.x_sf.view(torch.uint8).view(rows, hidden // 16),
        buf.x_scales.view(rows),
        buf.topk_idx,
        buf.topk_weights,
        num_token_non_padded,
        rows if pad_rows is None else int(pad_rows),
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_routed_scaling_factor_on_output),
    )
