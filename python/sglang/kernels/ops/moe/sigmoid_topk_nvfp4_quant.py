"""Fused MoE-front prep: biased sigmoid top-k routing + linear NVFP4 quant (SM100+).

One PDL launch replaces two small kernels on the decode critical path between the
router GEMM and the trtllm-gen NVFP4 MoE: the Triton router
(moe_fused_gate with aot_gate_numerics) and flashinfer.fp4_quantize (linear
layout, SF vec size 16, E4M3 scales). Weights, ids, quantized activations, and
scales are bit-identical to the unfused pair. Wired into serving through
sglang.srt.layers.moe.route_quant_handoff.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.arch import resolve_compile_arch
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least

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


def _compile_target_compatible(device: Optional[torch.device] = None) -> bool:
    if not is_cuda_sm_at_least(10, device):
        return False
    compile_arch = resolve_compile_arch("specific", "sigmoid_topk_nvfp4_quant")
    dev_major, dev_minor = torch.cuda.get_device_capability(device)
    if (compile_arch.major, compile_arch.minor) == (dev_major, dev_minor):
        return True
    return (
        compile_arch.suffix == "f"
        and compile_arch.major == dev_major
        and dev_minor >= compile_arch.minor
    )


@cache_once
def _jit_module() -> Module:
    if not is_cuda_sm_at_least(10):
        raise RuntimeError("sigmoid_topk_nvfp4_quant requires CUDA SM100+")
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "sigmoid_topk_nvfp4_quant",
        *args,
        cuda_files=["moe/sigmoid_topk_nvfp4_quant.cuh"],
        cuda_wrappers=[("run", f"SigmoidTopkNvfp4QuantKernel<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _jit_load_ok() -> bool:
    try:
        _jit_module()
        return True
    except Exception as e:  # pragma: no cover - toolchain dependent
        logging.getLogger(__name__).warning(
            f"Failed to load the JIT sigmoid top-k + nvfp4 quant kernel: {e}"
        )
        return False


def available(device: Optional[torch.device] = None) -> bool:
    if not _compile_target_compatible(device):
        return False
    return _jit_load_ok()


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
        scores.ndim == 2
        and x.ndim == 2
        and scores.shape[0] == x.shape[0]
        and _dimensions_in_range(scores.shape[0], x.shape[1])
        and topk == _TOPK
        and scores.shape[1] == _NUM_EXPERTS
        and scores.is_cuda
        and _compile_target_compatible(scores.device)
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.stride(1) == 1
        and bias.is_cuda
        and bias.device == scores.device
        and bias.dtype == torch.float32
        and bias.ndim == 1
        and bias.stride(0) == 1
        and x.is_cuda
        and x.device == scores.device
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and x.data_ptr() % 16 == 0
        and (x.stride(0) * x.element_size()) % 16 == 0
        and global_scale.is_cuda
        and global_scale.device == scores.device
        and global_scale.dtype == torch.float32
        and global_scale.numel() == 1
        and global_scale.is_contiguous()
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
    m = scores.shape[0]
    h = x.shape[1]
    if not _dimensions_in_range(m, h):
        raise ValueError(
            f"sigmoid_topk_nvfp4_quant dimensions out of range: M={m}, H={h}"
        )
    if not _compile_target_compatible(scores.device):
        raise RuntimeError(
            f"sigmoid_topk_nvfp4_quant compiled target is incompatible with {scores.device}"
        )
    out_w = torch.empty((m, _TOPK), dtype=torch.float32, device=scores.device)
    out_i = torch.empty((m, _TOPK), dtype=torch.int32, device=scores.device)
    out_q = torch.empty((m, h // 2), dtype=torch.uint8, device=x.device)
    out_s = torch.empty((m, h // _SF_VEC_SIZE), dtype=torch.uint8, device=x.device)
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
