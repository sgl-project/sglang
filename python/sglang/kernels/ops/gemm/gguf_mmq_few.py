"""Small-batch GGUF projections using INT8 tensor cores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as Q

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# llama.cpp ggml_cuda_mmq_few_min_ncols (tuned on RTX 5090).
_MIN_ROWS = {
    Q.Q8_0: 5,
    Q.Q3_K: 3,
    Q.Q4_K: 4,
    Q.Q5_K: 3,
    Q.Q6_K: 4,
    Q.IQ3_S: 5,
    Q.IQ4_NL: 4,
    Q.IQ4_XS: 6,
}
FORMATS = tuple(_MIN_ROWS)
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _min_rows(q, sm, dtype, n):
    if sm == (12, 1):  # DGX Spark
        return 8 if q in (Q.IQ4_NL, Q.IQ4_XS) else 2
    if sm == (9, 0) and dtype == torch.bfloat16 and n >= 1024:
        # H100 PCIe measurements against SGLang MMVQ and MMQ.
        return 3 if q == Q.IQ3_S else 2
    return _MIN_ROWS[q]


def _tiles(q, groups, n, num_sms):
    # Only smaller formats fit two 32-row CTAs per SM.
    return 2 if groups == 2 and q not in (Q.Q6_K, Q.Q8_0) and n >= 32 * num_sms else 1


def _whole_stages(q, m, n, k, num_sms):
    # Must match mmq_few_nunits_stage in the device code.
    groups = (m + 7) // 8
    single = q == Q.Q6_K or groups == 3 or _tiles(q, groups, n, num_sms) == 2
    return k % (256 if single else 512) == 0


def can_use_gguf_mmq_few(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int
) -> bool:
    """Apply the small-batch crossover and require safe packed-buffer reads."""
    if not (
        x.ndim == weight.ndim == 2
        and 2 <= x.shape[0] <= 24
        and x.dtype in _DTYPES
        and quant_type in FORMATS
        and 0 < weight.shape[0] <= 2**31 - 33
        and 2048 <= x.shape[1] <= 65535 * 512
        and weight.dtype == torch.uint8
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and not torch.compiler.is_compiling()
        and x.get_device() == torch.cuda.current_device()
    ):
        return False
    cuda = current_arch().cuda
    if cuda is None or not (8, 0) <= cuda.capability <= (12, 1):
        return False
    m, k = x.shape
    n = weight.shape[0]
    # cp.async rounds each end of a stage to a 16-byte boundary.
    block, size = GGML_QUANT_SIZES[quant_type]
    return (
        m >= _min_rows(quant_type, cuda.capability, x.dtype, n)
        and _whole_stages(quant_type, m, n, k, cuda.num_sms)
        and weight.shape[1] == k // block * size
        and weight.numel() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


@cache_once
def _jit_gguf_mmq_few_module(quant_type: int, dtype: torch.dtype) -> Module:
    if quant_type not in FORMATS:
        raise ValueError(f"Unsupported MMQ-Few quantization type: {quant_type}")
    if dtype not in _DTYPES:
        raise ValueError(f"Unsupported MMQ-Few activation dtype: {dtype}")
    args = make_cpp_args(dtype, quant_type)
    # Build all row counts together so new graph sizes reuse the same module.
    variants = [(1, 1), (2, 1), (3, 1)]
    if quant_type not in (Q.Q6_K, Q.Q8_0):
        variants.append((2, 2))
    return load_jit(
        "gguf_mmq_few",
        *args,
        cuda_files=["gemm/gguf_mmq_few.cuh"],
        cuda_wrappers=[
            (f"project_{g}_{t}", f"gguf_mmq_few<{args}, {g}, {t}>") for g, t in variants
        ],
        extra_cuda_cflags=["--use_fast_math"],
    )


@debug_kernel_api
def gguf_mmq_few(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int
) -> torch.Tensor:
    """Multiply 2–24 contiguous rows by packed uint8 GGUF weights."""
    cuda = current_arch().cuda
    if cuda is None or not (8, 0) <= cuda.capability <= (12, 1):
        raise RuntimeError("GGUF MMQ-Few requires NVIDIA Ampere through Blackwell")
    m, k = x.shape
    n = weight.shape[0]
    groups = (m + 7) // 8
    if not 2 <= m <= 24:
        raise ValueError(f"Expected 2 to 24 rows, got {m}")
    module = _jit_gguf_mmq_few_module(int(quant_type), x.dtype)
    tiles = _tiles(quant_type, groups, n, cuda.num_sms)
    project = getattr(module, f"project_{groups}_{tiles}")
    out = x.new_empty((m, n))
    # Per group of eight rows, each 256 values use 2048 code bytes and 256 scale bytes.
    scratch = x.new_empty((k // 256 * groups * 576,), dtype=torch.int32)
    project(x, weight, out, scratch)
    return out
