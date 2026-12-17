"""Exercise the segmented row-bias loads on gfx950."""

import sys

import pytest
import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    _is_gfx95,
    _matmul_segmented_triton,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.skipif(not _is_gfx95, reason="requires gfx950")
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("stride", [2, 16384])
def test_matmul_segmented_triton_strided_bias(monkeypatch, split, stride):
    """_matmul_segmented_triton respects bias.stride(-1) in split and unsplit paths."""
    torch.manual_seed(0)
    M, K, N = 37, 512, 64
    dev = "cuda"
    dtype = torch.bfloat16

    a = torch.zeros((M, K), device=dev, dtype=dtype)
    b = torch.zeros((K, N), device=dev, dtype=dtype)

    backing = torch.full((N * stride,), 63.03125, device=dev, dtype=dtype)
    expected_vals = torch.linspace(-2.0, 2.0, N, device=dev, dtype=dtype)
    backing[::stride] = expected_vals
    bias = backing[::stride]
    assert bias.shape == (N,)
    assert bias.stride(-1) == stride

    launch = (32, 64, 4, 2 if split else 1, split)
    monkeypatch.setattr(
        batch_invariant_ops, "_segmented_matmul_launch", lambda _m, _n: launch
    )
    for bias_case in (bias, bias.unsqueeze(0), bias[:1], bias[:1].expand(N)):
        expected = bias_case.expand(M, N)
        out = _matmul_segmented_triton(a, b, out_dtype=dtype, bias=bias_case)
        assert torch.equal(out, expected), (
            f"_matmul_segmented_triton strided bias mismatch "
            f"(shape={tuple(bias_case.shape)}, split={split}, stride={stride}): "
            f"max_diff={(out.float() - expected.float()).abs().max().item()}"
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
