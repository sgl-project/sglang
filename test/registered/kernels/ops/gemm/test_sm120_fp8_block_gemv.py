"""Correctness of the SM12x small-M W8A16 GEMV for 32x32 block-fp8 linears."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.sm120_fp8_block_gemv import (
    sm120_fp8_block_gemv,
    use_sm120_fp8_block_gemv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12):
    pytest.skip("sm120_fp8_block_gemv requires CUDA SM12x", allow_module_level=True)

# DeepSeek-V4.1 dense linears per rank at TP8: (N, K).
SHAPES = [
    pytest.param(1792, 5120, id="wq_a-wkv"),
    pytest.param(4096, 1280, id="wq_b"),
    pytest.param(5120, 1024, id="wo_b"),
    pytest.param(576, 5120, id="shared-w13"),
    # K=288 ends in a partial 64-wide step: lanes past K must still join the
    # warp-wide MMA, or the warp deadlocks.
    pytest.param(5120, 288, id="shared-w2"),
]


def _inputs(m: int, n: int, k: int):
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    ws = torch.pow(
        2.0, torch.randint(-9, -5, (n // 32, k // 32), device="cuda").float()
    )
    return x, w, ws


def _dequant(w: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    return w.float() * ws.repeat_interleave(32, 0).repeat_interleave(32, 1)


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("n, k", SHAPES)
@pytest.mark.parametrize("m", [1, 5, 6, 8])
@pytest.mark.parametrize("lane_bytes", [16, 32])
def test_bf16_input_matches_fp32_reference(m, n, k, lane_bytes):
    x, w, ws = _inputs(m, n, k)
    out = sm120_fp8_block_gemv(x=x, w=w, ws=ws, lane_bytes=lane_bytes)
    ref = x.float() @ _dequant(w, ws).t()
    # bf16 output rounding only: the weights dequantize exactly.
    assert _rel_err(out, ref) < 4e-3


@pytest.mark.parametrize("n, k", SHAPES)
def test_mxfp8_input_matches_mxfp8_gemm(n, k):
    from flashinfer import block_scale_interleave, mxfp8_quantize

    from sglang.srt.layers.quantization import fp8_utils

    x, w, ws = _inputs(6, n, k)
    xq, xsf = mxfp8_quantize(x, is_sf_swizzled_layout=True, alignment=32)
    out = sm120_fp8_block_gemv(x=xq, w=w, ws=ws, x_sf=xsf)
    scale = fp8_utils.block_fp8_scale_to_mxfp8_e8m0(ws, (n, k), [32, 32])
    ref = fp8_utils.flashinfer_mxfp8_blockscaled_linear(
        xq,
        w,
        block_scale_interleave(scale.contiguous()).contiguous(),
        input_scale=xsf,
        backend="b12x" if k % 128 == 0 else "cutlass",
    )
    # Same operands; only the fp32 accumulation order differs.
    assert _rel_err(out, ref.float()) < 1e-3


def test_dispatch_gate():
    assert use_sm120_fp8_block_gemv(8, 1792, 5120)
    assert not use_sm120_fp8_block_gemv(9, 1792, 5120)
    assert not use_sm120_fp8_block_gemv(6, 1792, 5136)
    assert not use_sm120_fp8_block_gemv(6, 1800, 5120)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
