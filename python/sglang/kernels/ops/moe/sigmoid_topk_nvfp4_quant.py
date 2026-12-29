"""Fused biased sigmoid top-k routing and linear NVFP4 quantization on SM100+.

Matches ``moe_fused_gate(aot_gate_numerics=True)`` and ``flashinfer.fp4_quantize``
(linear layout, SF vec size 16, E4M3 scales) bit-for-bit for 256 experts, top-8.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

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

_NUM_EXPERTS = 256
_TOPK = 8
_SF_VEC_SIZE = 16
_BLOCK_SIZE = 256
_UINT32_MAX = (1 << 32) - 1
# Largest total_sf_blocks where (total_sf_blocks + kBlockSize - 1) fits in uint32_t
# so neither div_ceil nor q_block * kBlockSize + threadIdx.x can wrap.
_MAX_SF_BLOCKS = _UINT32_MAX - (_BLOCK_SIZE - 1)
MAX_TOKENS = 256


@cache_once
def _jit_module() -> Module:
    if not current_arch().is_sm_at_least(10):
        raise RuntimeError("sigmoid_topk_nvfp4_quant requires CUDA SM100+")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sigmoid_topk_nvfp4_quant",
        *args,
        cuda_files=["moe/sigmoid_topk_nvfp4_quant.cuh"],
        cuda_wrappers=[("run", f"SigmoidTopkNvfp4QuantKernel<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def _dimensions_in_range(m: int, h: int) -> bool:
    return (
        0 < m <= MAX_TOKENS
        and 0 < h <= _UINT32_MAX
        and h % _SF_VEC_SIZE == 0
        and m * (h // _SF_VEC_SIZE) <= _MAX_SF_BLOCKS
    )


def covered(
    scores: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    x: torch.Tensor,
    global_scale: torch.Tensor,
) -> bool:
    return (
        topk == _TOPK
        and scores.is_cuda
        and current_arch().is_sm_at_least(10)
        and scores.ndim == 2
        and x.ndim == 2
        and scores.shape == (x.shape[0], _NUM_EXPERTS)
        and _dimensions_in_range(scores.shape[0], x.shape[1])
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.stride(1) == 1
        and bias.device == scores.device
        and bias.dtype == torch.float32
        and bias.shape == (_NUM_EXPERTS,)
        and bias.stride(0) == 1
        and x.device == scores.device
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.data_ptr() % 16 == 0
        and (x.stride(0) * 2) % 16 == 0
        and global_scale.device == scores.device
        and global_scale.dtype == torch.float32
        and global_scale.numel() == 1
    )


def sigmoid_topk_nvfp4_quant(
    scores: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_scale: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = scores.shape[0], x.shape[1]
    dev = scores.device
    out_w = torch.empty((m, _TOPK), dtype=torch.float32, device=dev)
    out_i = torch.empty((m, _TOPK), dtype=torch.int32, device=dev)
    out_q = torch.empty((m, h // 2), dtype=torch.uint8, device=dev)
    out_s = torch.empty((m, h // _SF_VEC_SIZE), dtype=torch.uint8, device=dev)
    _jit_module().run(
        scores,
        bias,
        out_w,
        out_i,
        x,
        global_scale.reshape(1),
        out_q,
        out_s,
        float(routed_scaling_factor),
        bool(renormalize),
        bool(apply_scale),
    )
    return out_w, out_i, out_q, out_s.view(torch.float8_e4m3fn)
