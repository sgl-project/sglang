"""DSA only. Indexer Q kernels (JIT)."""

from typing import Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.attention.dsv4.utils import make_name


# Indexer q is laid out [rope | nope] (V4 is [nope | rope]) -> kRopeFirst=true.
@cache_once
def _jit_main_q_indexer_rope_first_quant_module(
    dtype: torch.dtype, hadamard: bool, neox_style: bool
):
    args = make_cpp_args(dtype, is_arch_support_pdl(), True, hadamard, neox_style)
    return load_jit(
        make_name(
            "main_q_indexer_rope_first_quant"
            + ("_hadamard" if hadamard else "")
            + ("_neox" if neox_style else "")
        ),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedQIndexerRopeHadamardQuantKernel<{args}>::forward"),
        ],
    )


def fused_q_indexer_rope_first_quant(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    hadamard: bool = False,
    neox_style: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Indexer Q: RoPE on the leading dims (+ 128-pt Hadamard) + fp8 act-quant.
    CUDA only."""
    q_fp8 = torch.empty(q_input.shape, dtype=torch.float8_e4m3fn, device=q_input.device)
    weights_out = torch.empty(
        (*q_input.shape[:-1], 1), dtype=torch.float32, device=q_input.device
    )
    module = _jit_main_q_indexer_rope_first_quant_module(
        q_input.dtype, hadamard, neox_style
    )
    module.forward(
        q_input,
        q_fp8,
        weight,
        weights_out,
        float(weight_scale),
        cos_sin_cache,
        positions,
    )
    return q_fp8, weights_out

@cache_once
def _jit_main_q_indexer_rope_first_bf16_module(
    dtype: torch.dtype, hadamard: bool, neox_style: bool
):
    args = make_cpp_args(dtype, is_arch_support_pdl(), True, hadamard, neox_style)
    return load_jit(
        make_name(
            "main_q_indexer_rope_first_bf16"
            + ("_hadamard" if hadamard else "")
            + ("_neox" if neox_style else "")
        ),
        *args,
        cuda_files=["deepseek_v4/main_norm_rope.cuh"],
        cuda_wrappers=[
            ("forward", f"FusedQIndexerRopeHadamardBf16Kernel<{args}>::forward"),
        ],
    )


def fused_q_indexer_rope_first_bf16(
    q_input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: float,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    hadamard: bool = False,
    neox_style: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Indexer Q: RoPE on the leading dims (+ 128-pt Hadamard) -> bf16 and
    float32 head-gate weights. The FP4 indexer quantizes the returned query in
    its logits path. CUDA only."""
    q_out = torch.empty(q_input.shape, dtype=q_input.dtype, device=q_input.device)
    weights_out = torch.empty(
        (*q_input.shape[:-1], 1), dtype=torch.float32, device=q_input.device
    )
    module = _jit_main_q_indexer_rope_first_bf16_module(
        q_input.dtype, hadamard, neox_style
    )
    module.forward(
        q_input,
        q_out,
        weight,
        weights_out,
        float(weight_scale),
        cos_sin_cache,
        positions,
    )
    return q_out, weights_out
