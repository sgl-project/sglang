# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 MXFP8 lm_head shard GEMM (N=50016, K=6144)."""
from .host import (
    mxfp8_gemm_n50016_k6144,
    pack_mxfp8_weight,
    preallocate_workspace,
    warmup_mxfp8_gemm_n50016_k6144,
)
from .quant import quantize_k6144
from .reference import K, N, reference_mxfp8_gemm_n50016_k6144

__all__ = [
    "K",
    "N",
    "mxfp8_gemm_n50016_k6144",
    "pack_mxfp8_weight",
    "preallocate_workspace",
    "quantize_k6144",
    "reference_mxfp8_gemm_n50016_k6144",
    "warmup_mxfp8_gemm_n50016_k6144",
]
