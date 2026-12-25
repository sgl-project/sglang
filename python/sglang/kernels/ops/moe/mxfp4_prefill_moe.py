"""Prefill routed MoE (full-expert TP=1/EP=1 or DWDP) with MXFP4 weights in the engine's
flashinfer_mxfp4 layout x MXFP8 activations on SM100 / SM103: 4-kernel routing + persistent 2-CTA
FC1 / FC2 kernels chained with PDL, launched by one call. The output is flashinfer's
deferred-finalize contract (permuted BF16 FC2 rows + expanded_idx).

Kernel source: ``kernels/jit/csrc/moe/mxfp4_interleaved/prefill.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN = 3584
INTER = 3072
MAX_TOKENS = 65536
ACTIVATIONS = {"situ": (4.0, 25.0)}


def is_supported_shape(num_experts: int, top_k: int, hidden: int, inter: int) -> bool:
    """Whether the kernels serve this full-expert shape (``inter`` after the 128 padding)."""
    return (
        num_experts == NUM_EXPERTS
        and top_k == TOP_K
        and hidden == HIDDEN
        and inter == INTER
    )


@cache_once
def _jit_module(
    activation: str,
    activation_constants: tuple[float, ...],
    enable_pdl: bool = True,
) -> Module:
    if (
        activation not in ACTIVATIONS
        or tuple(float(c) for c in activation_constants) != ACTIVATIONS[activation]
    ):
        raise ValueError(
            f"mxfp4_prefill_moe supports {ACTIVATIONS}, got {activation!r} with {activation_constants}"
        )
    args = make_cpp_args(enable_pdl)
    cls = f"MXFP4PrefillMoE<{args}>"
    return load_jit(
        "mxfp4_prefill_moe",
        *args,
        cuda_files=["moe/mxfp4_interleaved/prefill.cuh"],
        cuda_wrappers=[("run", f"{cls}::run")],
    )


def mxfp4_prefill_moe(
    x: torch.Tensor,  # [T, H] float8_e4m3fn
    x_sf: torch.Tensor,  # [T, H / 32] E8M0 bytes (linear)
    topk_ids: torch.Tensor,  # [T, top-k] int32 global ids, or packed (id << 16) | bf16(weight)
    w13: torch.Tensor,  # [E, 2 I, H / 2] uint8, flashinfer_mxfp4 layout
    w13_sf: torch.Tensor,  # [E, 2 I, H / 32] E8M0 bytes, 128x4 atoms
    w2: torch.Tensor,  # [E, H, I / 2] uint8
    w2_sf: torch.Tensor,  # [E, H, I / 32]
    *,
    activation: str = "situ",
    activation_constants: tuple[float, ...] = (4.0, 25.0),
    expert_offset: int = 0,
    packed: bool = False,
    enable_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Routing + FC1 + FC2. Returns ``(gemm2_out, expanded_idx, weights)`` matching
    ``mxfp4_decode_moe``'s deferred-finalize contract."""
    module = _jit_module(activation, tuple(activation_constants), enable_pdl)
    num_tokens, hidden = x.shape
    num_experts, top_k = w13.shape[0], topk_ids.shape[1]
    device = x.device
    gemm2_out = torch.empty(
        num_tokens * top_k + num_experts * 64,
        hidden,
        dtype=torch.bfloat16,
        device=device,
    )
    expanded_idx = torch.empty(num_tokens * top_k, dtype=torch.int32, device=device)
    weights = (
        torch.empty(num_tokens, top_k, dtype=torch.bfloat16, device=device)
        if packed
        else None
    )
    module.run(
        x.view(torch.uint8),
        x_sf.view(torch.uint8),
        topk_ids,
        w13.view(torch.uint8),
        w13_sf.view(torch.uint8),
        w2.view(torch.uint8),
        w2_sf.view(torch.uint8),
        expert_offset,
        gemm2_out,
        expanded_idx,
        weights,
    )
    return gemm2_out, expanded_idx, weights
