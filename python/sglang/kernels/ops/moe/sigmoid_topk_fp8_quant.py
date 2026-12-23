"""Fused MoE-front prep: biased sigmoid top-k routing + fp8 group quant.

One launch replaces two small kernels on the decode critical path between the
router GEMM and the trtllm-gen DeepSeek-FP8 MoE: the Triton router
(moe_fused_gate with aot_gate_numerics) and per_token_group_quant (group 128,
fp32 column-major scales). Weights, ids, quantized activations and scales are
bit-identical to the unfused pair. Wired into serving through
sglang.srt.layers.moe.route_quant_handoff.

Coverage: CUDA; 256 experts, top-8, single group, fp32 bias, fp32/bf16 scores,
1..256 tokens, bf16 activations whose width is a multiple of 128. Today that is
GLM-5, the only config with router_aot_gate_numerics. Tested on sm_107a.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_NUM_EXPERTS = 256
_TOPK = 8
_GROUP_SIZE = 128
# ponytail: decode-only cap; larger batches keep the unfused pair (unmeasured there).
MAX_TOKENS = 256


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sigmoid_topk_fp8_quant",
        *args,
        cuda_files=["moe/sigmoid_topk_fp8_quant.cuh"],
        cuda_wrappers=[("run", f"SigmoidTopkFp8QuantKernel<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def available() -> bool:
    try:
        _jit_module()
        return True
    except Exception as e:  # pragma: no cover - toolchain dependent
        logging.getLogger(__name__).warning(
            f"Failed to load the JIT sigmoid top-k + fp8 quant kernel: {e}"
        )
        return False


def covered(
    scores: torch.Tensor, bias: torch.Tensor, topk: int, x: torch.Tensor
) -> bool:
    return (
        0 < scores.shape[0] <= MAX_TOKENS
        and topk == _TOPK
        and scores.ndim == 2
        and scores.shape[1] == _NUM_EXPERTS
        and scores.is_cuda
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.stride(1) == 1
        and bias.dtype == torch.float32
        and bias.ndim == 1
        and bias.stride(0) == 1
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] == scores.shape[0]
        and x.shape[1] % _GROUP_SIZE == 0
        and x.stride(1) == 1
        and x.data_ptr() % 32 == 0
        and (x.stride(0) * x.element_size()) % 32 == 0
    )


def sigmoid_topk_fp8_quant(
    scores: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    *,
    renormalize: bool,
    routed_scaling_factor: float,
    apply_scale: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (weights fp32 [M, 8], ids int32 [M, 8], x_q fp8 [M, H],
    x_s fp32 [M, H / 128] column-major), the outputs of
    moe_fused_gate(..., aot_gate_numerics=True) and
    per_token_group_quant_fp8(x, 128, column_major_scales=True)."""
    M, H = x.shape
    weights = torch.empty((M, _TOPK), dtype=torch.float32, device=x.device)
    ids = torch.empty((M, _TOPK), dtype=torch.int32, device=x.device)
    x_q = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=x.device)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=x.shape,
        device=x.device,
        group_size=_GROUP_SIZE,
        column_major_scales=True,
        scale_tma_aligned=False,
        scale_ue8m0=False,
    )
    _jit_module().run(
        scores,
        bias,
        weights,
        ids,
        x,
        x_q,
        x_s,
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_scale),
    )
    return weights, ids, x_q, x_s
