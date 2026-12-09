"""M=1 benchmark: SM120 FP8 block-128 GEMV vs the CUTLASS kernel it replaces."""

from __future__ import annotations

import sys

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.fp8_blockwise_gemm import fp8_blockwise_scaled_mm
from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import sm120_fp8_block128_gemv
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
    sglang_per_token_group_quant_fp8_row_padded,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

_BLOCK = 128

# Real FP8 block-128 layers, about 1.5x apart in weight size (10 MB to 262 MB).
SHAPES = [
    ("Qwen3.5-4B/linear-attn-out", 2560, 4096),
    ("Qwen3-8B/o", 4096, 4096),
    ("Qwen3-8B/qkv", 6144, 4096),
    ("Qwen3-14B/qkv", 7168, 5120),
    ("Qwen3-8B/down", 4096, 12288),
    ("Qwen3.8-27B/qkv", 14336, 5120),
    ("Qwen3-8B/gate-up", 24576, 4096),
    ("Qwen3-32B/down", 5120, 25600),
    ("Qwen3-14B/gate-up", 34816, 5120),
    ("Qwen3-32B/gate-up", 51200, 5120),
]
CI_SHAPES = [shape for shape in SHAPES if shape[0].startswith("Qwen3-8B/")]


def _cutlass(xq, xs, wq, ws):
    # Same call as the M=1 path of cutlass_w8a8_block_fp8_linear_with_fallback.
    return fp8_blockwise_scaled_mm(xq, wq.T, xs, ws.T, out_dtype=torch.bfloat16)[:1]


FN_MAP = {"gemv": sm120_fp8_block128_gemv, "cutlass": _cutlass}
# Each path gets the activation quantization it uses when serving.
QUANT_MAP = {
    "gemv": sglang_per_token_group_quant_fp8,
    "cutlass": sglang_per_token_group_quant_fp8_row_padded,
}


@marker.parametrize("layer,n,k", SHAPES, CI_SHAPES)
@marker.benchmark("provider", ["gemv", "cutlass"], gate=["gemv"])
def benchmark(layer: str, n: int, k: int, provider: str):
    del layer
    x = torch.randn((1, k), dtype=torch.bfloat16, device="cuda")
    wq = torch.randn((n, k), dtype=torch.bfloat16, device="cuda").to(
        torch.float8_e4m3fn
    )
    ws = torch.rand((n // _BLOCK, k // _BLOCK), dtype=torch.float32, device="cuda")
    xq, xs = QUANT_MAP[provider](x, _BLOCK)
    return marker.do_bench(
        FN_MAP[provider],
        input_args=(xq, xs, wq, ws),
        # Both lines count the bytes the operation needs (weight, scales, unpadded
        # fp8 activation and its scales, bf16 output), not CUTLASS's padded rows.
        memory_args=(wq, ws),
        extra_memory_footprint=k + (k // _BLOCK) * 4,
    )


if __name__ == "__main__":
    if not (
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    ):
        print("[skip] SM120 FP8 block-128 GEMV benchmark requires CUDA SM120")
        sys.exit(0)
    benchmark.run()
