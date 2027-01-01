"""MXFP8 decode routed MoE on SM100/SM103.

Chains routing + token MXFP8 quant with a persistent FC1 + SwiGLU + FC2 kernel via PDL,
returning FlashInfer's deferred-finalize contract ``(gemm2_out, expanded_idx, weights)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 256  # kMaxM: tokens per call
_ROUTE_STATIC_SMEM_LIMIT = 48 * 1024
_FUSED_ROUTER_MAX_WORDS = MAX_TOKENS // 32
# Single-CTA fused sigmoid top-k routing serializes in CTA 0 above M=8.
FUSED_ROUTER_MAX_TOKENS = 8
# Packed (radix_key << 32 | act_bits) routing offloads sigmoid+bias to the gate
# GEMM; single-CTA route_packed_shared_amax_kernel supports and wins up to M=32.
PACKED_ROUTER_MAX_TOKENS = 32
FC1_PREFETCH, FC2_PREFETCH = 2, 6


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


def is_supported_shape(num_experts: int, top_k: int, hidden: int, inter: int) -> bool:
    """Mirrors the static_asserts of the kernel source."""
    return (
        32 <= num_experts <= 1024
        and num_experts % 4 == 0
        and num_experts * MAX_TOKENS // 32 * 6 + 128 <= 48 * 1024
        and 1 <= top_k <= 4096 // MAX_TOKENS
        and hidden % 256 == 0
        and hidden <= 8192
        and inter % 128 == 0
    )


def is_fused_shared_supported_shape(
    num_experts: int, top_k: int, hidden: int, inter: int
) -> bool:
    """Shapes covered by FP8BlockDecodeMoEFusedShared (+1 shared row per token)."""
    return (
        is_supported_shape(num_experts, top_k, hidden, inter)
        and (top_k + 1) * MAX_TOKENS <= 4096
    )


def fused_router_static_smem_bytes(
    num_experts: int, top_k: int, words: int = _FUSED_ROUTER_MAX_WORDS
) -> int:
    """Static shared-memory footprint (bytes) of the fused sigmoid router CTA."""
    return num_experts * words * 6 + MAX_TOKENS * top_k * 4 + 32 * 4


def is_fused_router_supported_shape(
    num_experts: int, top_k: int, hidden: int, inter: int
) -> bool:
    """Shapes covered by the fused biased-sigmoid router + route_amax kernel."""
    return (
        is_supported_shape(num_experts, top_k, hidden, inter)
        and num_experts % 32 == 0
        and top_k <= 32
        and fused_router_static_smem_bytes(num_experts, top_k)
        <= _ROUTE_STATIC_SMEM_LIMIT
    )


def is_packed_router_supported_shape(
    num_experts: int, top_k: int, hidden: int, inter: int
) -> bool:
    """Shapes covered by the packed64 precomputed-key/act fused-shared router."""
    return (
        is_fused_shared_supported_shape(num_experts, top_k, hidden, inter)
        and is_fused_router_supported_shape(num_experts, top_k, hidden, inter)
        and num_experts <= 256
        and top_k <= 8
    )


def cpp_activation(swiglu_limit: Optional[float]) -> tuple[str, str]:
    """The kernels' FC1 activation template argument and its JIT tag."""
    if swiglu_limit is None:
        return "silu_mul", "silu"
    limit = repr(float(swiglu_limit))
    return f"swiglu<{limit}f>", f"swiglu_{limit}".replace(".", "p")


def _alloc_decode_outputs(
    num_tokens: int,
    top_k: int,
    hidden: int,
    workspace_bytes: int,
    device: torch.device,
    *,
    shared: bool = False,
    weights_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    out_rows = num_tokens * (top_k + (1 if shared else 0))
    gemm2_out = torch.empty(out_rows, hidden, dtype=torch.bfloat16, device=device)
    expanded_idx = torch.empty(num_tokens * top_k, dtype=torch.int32, device=device)
    weights = (
        torch.empty(num_tokens, top_k, dtype=weights_dtype, device=device)
        if weights_dtype is not None
        else None
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
    return gemm2_out, expanded_idx, weights, workspace


@cache_once
def _jit_module(
    num_experts: int,
    top_k: int,
    hidden: int,
    inter: int,
    block_n: int,
    swiglu_limit: Optional[float] = None,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = FC2_PREFETCH,
    flashinfer_quant: bool = False,
) -> tuple[Module, int]:
    activation, tag = cpp_activation(swiglu_limit)
    args = make_cpp_args(
        num_experts, top_k, hidden, inter, block_n, fc1_prefetch, fc2_prefetch
    )
    cls = f"FP8BlockDecodeMoE<{args}, {activation}, {str(flashinfer_quant).lower()}>"
    cuda_wrappers = [("run", f"{cls}::run")]
    if is_fused_router_supported_shape(num_experts, top_k, hidden, inter):
        cuda_wrappers.append(("run_fused_router", f"{cls}::run_fused_router"))
    cuda_wrappers.append(("workspace_bytes", f"{cls}::workspace_bytes"))
    module = load_jit(
        "fp8_block_decode_moe",
        *args,
        tag,
        *(("fi_input",) if flashinfer_quant else ()),
        cuda_files=["moe/fp8_block_decode/moe_fp8_block.cuh"],
        cuda_wrappers=cuda_wrappers,
    )
    return module, int(module.workspace_bytes())


def fp8_block_decode_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    packed: bool = False,
    block_n: int = 16,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = FC2_PREFETCH,
    flashinfer_quant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Returns (gemm2_out [T * top-k, H] bf16, expanded_idx [T * top-k] int32, weights):
    out[t] = sum_k topk_weights[t, k] * gemm2_out[expanded_idx[t * top-k + k]], where expanded_idx is -1
    for ids outside the local experts [expert_offset, expert_offset + E). With `packed`, `weights` is
    the [T, top-k] bf16 half of the packed form, else None."""
    num_experts, top_k = w13.shape[0], topk_ids.shape[1]
    hidden, inter = x.shape[1], w13.shape[1] // 2
    module, workspace_bytes = _jit_module(
        num_experts,
        top_k,
        hidden,
        inter,
        block_n,
        swiglu_limit,
        fc1_prefetch,
        fc2_prefetch,
        flashinfer_quant,
    )
    gemm2_out, expanded_idx, weights, workspace = _alloc_decode_outputs(
        x.shape[0],
        top_k,
        hidden,
        workspace_bytes,
        x.device,
        weights_dtype=torch.bfloat16 if packed else None,
    )
    module.run(
        x,
        topk_ids,
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        expert_offset,
        workspace,
        gemm2_out,
        expanded_idx,
        weights,
    )
    return gemm2_out, expanded_idx, weights


def fp8_block_decode_moe_fused_router(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    block_n: int = 16,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = FC2_PREFETCH,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused AOT-numerics biased sigmoid top-k routing + MXFP8 quant + MoE kernel."""
    num_experts = w13.shape[0]
    hidden, inter = x.shape[1], w13.shape[1] // 2
    if not is_fused_router_supported_shape(num_experts, top_k, hidden, inter):
        raise ValueError(
            "fp8_block_decode_moe_fused_router does not support shape "
            f"(E={num_experts}, K={top_k}, H={hidden}, I={inter})"
        )
    module, workspace_bytes = _jit_module(
        num_experts,
        top_k,
        hidden,
        inter,
        block_n,
        swiglu_limit,
        fc1_prefetch,
        fc2_prefetch,
    )
    gemm2_out, expanded_idx, topk_weights, workspace = _alloc_decode_outputs(
        x.shape[0],
        top_k,
        hidden,
        workspace_bytes,
        x.device,
        weights_dtype=torch.float32,
    )
    assert topk_weights is not None
    module.run_fused_router(
        x,
        router_logits,
        correction_bias,
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        expert_offset,
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_scale),
        workspace,
        gemm2_out,
        expanded_idx,
        topk_weights,
    )
    return gemm2_out, expanded_idx, topk_weights


@cache_once
def _jit_fused_shared_module(
    num_experts: int,
    top_k: int,
    hidden: int,
    inter: int,
    block_n: int,
    swiglu_limit: Optional[float] = None,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = 4,
) -> tuple[Module, int]:
    activation, tag = cpp_activation(swiglu_limit)
    args = make_cpp_args(
        num_experts, top_k, hidden, inter, block_n, fc1_prefetch, fc2_prefetch
    )
    cls = f"FP8BlockDecodeMoEFusedShared<{args}, {activation}>"
    cuda_wrappers = [("run_shared", f"{cls}::run_shared")]
    if is_fused_router_supported_shape(num_experts, top_k, hidden, inter):
        cuda_wrappers.append(
            ("run_fused_router_shared", f"{cls}::run_fused_router_shared")
        )
    if is_packed_router_supported_shape(num_experts, top_k, hidden, inter):
        cuda_wrappers.append(
            ("run_packed_router_shared", f"{cls}::run_packed_router_shared")
        )
    cuda_wrappers.append(("workspace_bytes", f"{cls}::workspace_bytes"))
    module = load_jit(
        "fp8_block_decode_moe_fused_shared",
        *args,
        tag,
        cuda_files=["moe/fp8_block_decode/moe_fp8_block.cuh"],
        cuda_wrappers=cuda_wrappers,
    )
    return module, int(module.workspace_bytes())


def fp8_block_decode_moe_fused_shared(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sh_w13: torch.Tensor,
    sh_w13_scale: torch.Tensor,
    sh_w2: torch.Tensor,
    sh_w2_scale: torch.Tensor,
    *,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    packed: bool = False,
    block_n: int = 16,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """MXFP8 decode MoE with the single shared expert fused as virtual expert 0.

    Returns ``(gemm2_out, expanded_idx, packed_weights, shared_output)`` where
    ``shared_output`` is the contiguous ``gemm2_out[:T]`` view and routed rows
    sit at ``gemm2_out[T:]`` (with ``expanded_idx`` already offset by ``+T``).
    """
    num_experts, top_k = w13.shape[0], topk_ids.shape[1]
    num_tokens, hidden = x.shape
    inter = w13.shape[1] // 2
    module, workspace_bytes = _jit_fused_shared_module(
        num_experts,
        top_k,
        hidden,
        inter,
        block_n,
        swiglu_limit,
        fc1_prefetch,
        fc2_prefetch,
    )
    gemm2_out, expanded_idx, weights, workspace = _alloc_decode_outputs(
        num_tokens,
        top_k,
        hidden,
        workspace_bytes,
        x.device,
        shared=True,
        weights_dtype=torch.bfloat16 if packed else None,
    )
    module.run_shared(
        x,
        topk_ids,
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        sh_w13.view(torch.uint8),
        sh_w13_scale,
        sh_w2.view(torch.uint8),
        sh_w2_scale,
        expert_offset,
        workspace,
        gemm2_out,
        expanded_idx,
        weights,
    )
    return gemm2_out, expanded_idx, weights, gemm2_out[:num_tokens]


def _run_router_shared(
    entry: str,
    router_args: tuple[torch.Tensor, ...],
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sh_w13: torch.Tensor,
    sh_w13_scale: torch.Tensor,
    sh_w2: torch.Tensor,
    sh_w2_scale: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    swiglu_limit: Optional[float],
    expert_offset: int,
    block_n: int,
    fc1_prefetch: int,
    fc2_prefetch: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, hidden = x.shape
    module, workspace_bytes = _jit_fused_shared_module(
        w13.shape[0],
        top_k,
        hidden,
        w13.shape[1] // 2,
        block_n,
        swiglu_limit,
        fc1_prefetch,
        fc2_prefetch,
    )
    gemm2_out, expanded_idx, topk_weights, workspace = _alloc_decode_outputs(
        num_tokens,
        top_k,
        hidden,
        workspace_bytes,
        x.device,
        shared=True,
        weights_dtype=torch.float32,
    )
    assert topk_weights is not None
    getattr(module, entry)(
        x,
        *router_args,
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        sh_w13.view(torch.uint8),
        sh_w13_scale,
        sh_w2.view(torch.uint8),
        sh_w2_scale,
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_scale),
        expert_offset,
        workspace,
        gemm2_out,
        expanded_idx,
        topk_weights,
    )
    return gemm2_out, expanded_idx, topk_weights, gemm2_out[:num_tokens]


def fp8_block_decode_moe_fused_router_shared(
    x: torch.Tensor,
    router_logits: torch.Tensor,
    correction_bias: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sh_w13: torch.Tensor,
    sh_w13_scale: torch.Tensor,
    sh_w2: torch.Tensor,
    sh_w2_scale: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    block_n: int = 16,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused AOT-numerics biased sigmoid router + MXFP8 decode MoE + fused shared expert.

    Returns ``(gemm2_out, expanded_idx, topk_weights, shared_output)``.
    """
    num_experts, hidden, inter = w13.shape[0], x.shape[1], w13.shape[1] // 2
    if not (
        is_fused_shared_supported_shape(num_experts, top_k, hidden, inter)
        and is_fused_router_supported_shape(num_experts, top_k, hidden, inter)
    ):
        raise ValueError(
            "fp8_block_decode_moe_fused_router_shared does not support shape "
            f"(E={num_experts}, K={top_k}, H={hidden}, I={inter})"
        )
    return _run_router_shared(
        "run_fused_router_shared",
        (router_logits, correction_bias),
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        sh_w13,
        sh_w13_scale,
        sh_w2,
        sh_w2_scale,
        top_k=top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_scale=apply_scale,
        swiglu_limit=swiglu_limit,
        expert_offset=expert_offset,
        block_n=block_n,
        fc1_prefetch=fc1_prefetch,
        fc2_prefetch=fc2_prefetch,
    )


def fp8_block_decode_moe_packed_router_shared(
    x: torch.Tensor,
    packed_ka: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sh_w13: torch.Tensor,
    sh_w13_scale: torch.Tensor,
    sh_w2: torch.Tensor,
    sh_w2_scale: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    block_n: int = 16,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed64 precomputed-key/act router + MXFP8 decode MoE + fused shared expert.

    Consumes ``packed_ka`` (int64 ``[T, E]`` produced by
    ``tiny_gemm_sigmoid_bias_packed``) and returns
    ``(gemm2_out, expanded_idx, topk_weights, shared_output)``.
    """
    num_experts, hidden, inter = w13.shape[0], x.shape[1], w13.shape[1] // 2
    if not is_packed_router_supported_shape(num_experts, top_k, hidden, inter):
        raise ValueError(
            "fp8_block_decode_moe_packed_router_shared does not support shape "
            f"(E={num_experts}, K={top_k}, H={hidden}, I={inter})"
        )
    return _run_router_shared(
        "run_packed_router_shared",
        (packed_ka,),
        x,
        w13,
        w13_scale,
        w2,
        w2_scale,
        sh_w13,
        sh_w13_scale,
        sh_w2,
        sh_w2_scale,
        top_k=top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        apply_scale=apply_scale,
        swiglu_limit=swiglu_limit,
        expert_offset=expert_offset,
        block_n=block_n,
        fc1_prefetch=fc1_prefetch,
        fc2_prefetch=fc2_prefetch,
    )
