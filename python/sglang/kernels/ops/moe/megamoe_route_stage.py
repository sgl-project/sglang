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
# load) plus the routing warp, within CUDA's 1024-thread block limit. Matches
# kHiddenPerThread, kRouteThreads and kMaxBlockThreads in
# moe/megamoe_route_stage.cuh.
HIDDEN_PER_THREAD = 8
ROUTE_THREADS = 32
MAX_BLOCK_THREADS = 1024


def block_threads(hidden: int) -> int:
    """Threads per token CTA for a hidden size: the kernel's kBlockThreads."""
    return hidden // HIDDEN_PER_THREAD + ROUTE_THREADS


def is_supported(num_experts: int, top_k: int, hidden: int) -> bool:
    """Whether this SM100+ router+stage kernel supports the static layer shape
    (fp32 logits/bias, bf16 hidden rows with H a multiple of 256 up to 7936)."""
    return (
        current_arch().is_sm_at_least(10)
        and num_experts % 32 == 0
        and 128 <= num_experts <= 512
        and 0 < top_k <= 32
        and hidden > 0
        and hidden % 256 == 0
        and block_threads(hidden) <= MAX_BLOCK_THREADS
    )


@cache_once
def _jit_module(num_experts: int, top_k: int, hidden: int) -> Module:
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError(
            f"megamoe_route_stage requires CUDA SM100+, got {current_arch()}"
        )
    args = make_cpp_args(num_experts, top_k, hidden, is_arch_support_pdl())
    return load_jit(
        "megamoe_route_stage",
        *args,
        cuda_files=["moe/megamoe_route_stage.cuh"],
        cuda_wrappers=[
            ("run", f"moe::megamoe_stage::RouteStageKernel<{args}>::run"),
        ],
    )


def route_and_stage_nvfp4(
    logits: torch.Tensor,
    bias: torch.Tensor,
    hidden_states: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_x_scales: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    top_k: int,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_routed_scaling_factor_on_output: bool,
    num_token_non_padded: Optional[torch.Tensor] = None,
    pad_rows: Optional[int] = None,
) -> None:
    """Route ``logits`` and stage ``hidden_states`` into the MegaMoE NVFP4
    buffer tensors (``buf_x``, ``buf_x_sf``, ``buf_x_scales``, ``buf_topk_idx``,
    ``buf_topk_weights``). ``pad_rows`` (default: all of ``buf_topk_idx``'s
    rows) is where the (-1, 0) top-k fill past the tokens stops."""
    num_experts = logits.shape[1]
    hidden = hidden_states.shape[1]
    rows = buf_topk_idx.shape[0]
    _jit_module(num_experts, top_k, hidden).run(
        logits,
        bias,
        hidden_states,
        buf_x.view(torch.uint8).view(rows, hidden // 2),
        buf_x_sf.view(torch.uint8).view(rows, hidden // 16),
        buf_x_scales.view(rows),
        buf_topk_idx,
        buf_topk_weights,
        num_token_non_padded,
        rows if pad_rows is None else pad_rows,
        routed_scaling_factor,
        renormalize,
        apply_routed_scaling_factor_on_output,
    )
