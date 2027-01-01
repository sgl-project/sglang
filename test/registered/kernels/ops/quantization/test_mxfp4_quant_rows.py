"""Regression tests for MXFP4 row quantization E8M0 block scale computation."""

import sys

import pytest
import torch
import triton

from sglang.kernels.ops.quantization.mxfp4_quant_rows import (
    _mxfp4_quant_rows,
    mxfp4_quant_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

AMAX_CASES = [
    (0.0, 0),
    (0.25, 123),
    (0.5, 124),
    (1.0, 125),
    (2.0, 126),
    (4.0, 127),
    (8.0, 128),
    (64.0, 131),
    (448.0, 134),
    (float("inf"), 254),
]


def _run_mxfp4_quant_rows_kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    scale_n = n // 32
    x_fp4 = torch.empty((m, n // 2), dtype=torch.uint8, device=x.device)
    bs = torch.empty((m, scale_n), dtype=torch.uint8, device=x.device)
    _mxfp4_quant_rows[(triton.cdiv(m, 128), scale_n)](
        x,
        x_fp4,
        bs,
        *x.stride(),
        *x_fp4.stride(),
        *bs.stride(),
        M=m,
        N=n,
        scaleN=scale_n,
        scaleM_pad=m,
        scaleN_pad=scale_n,
        BLOCK_SIZE=128,
        MXFP4_QUANT_BLOCK_SIZE=32,
        SCALING_MODE=0,
        SHUFFLE=False,
    )
    return x_fp4, bs


def test_e8m0_scale_amax_sweep():
    """Verify bs_e8m0 across amax = 0, amax < 4, and amax >= 4."""
    m = len(AMAX_CASES)
    x = torch.zeros((m, 32), dtype=torch.bfloat16, device="cuda")
    for row, (amax, _) in enumerate(AMAX_CASES):
        x[row, 0] = amax

    _, bs = _run_mxfp4_quant_rows_kernel(x)
    expected = torch.tensor(
        [[exp] for _, exp in AMAX_CASES], dtype=torch.uint8, device="cuda"
    )
    assert torch.equal(bs, expected), (
        f"Expected {expected.squeeze(-1).tolist()}, "
        f"got {bs.squeeze(-1).tolist()}"
    )


def test_e8m0_scale_nan_rows():
    """Mixed NaN+finite follows finite amax; all-NaN inherits upstream AITER."""
    x = torch.full((2, 32), float("nan"), dtype=torch.bfloat16, device="cuda")
    # Row 0: all-NaN block; Row 1: NaN mixed with finite 1.0 (tl.max ignores NaN).
    x[1, 0] = 1.0

    _, bs = _run_mxfp4_quant_rows_kernel(x)
    # Mixed NaN + finite follows the finite amax (1.0 -> 125).
    # Row 0 (all-NaN) is intentionally not pinned to a specific byte because
    # all-NaN handling is backend-dependent and inherited unchanged from
    # upstream AITER's _dynamic_mxfp4_quant_kernel_asm_layout (observed 0 on
    # CUDA/Triton); we only verify it does not crash or corrupt neighboring rows.
    assert bs[1, 0].item() == 125


def test_mxfp4_quant_rows_public_api():
    """End-to-end check through mxfp4_quant_rows when aiter is installed."""
    pytest.importorskip("aiter")
    m = len(AMAX_CASES)
    x = torch.zeros((m, 32), dtype=torch.bfloat16, device="cuda")
    for row, (amax, _) in enumerate(AMAX_CASES):
        x[row, 0] = amax

    _, bs = mxfp4_quant_rows(x)
    expected = torch.tensor(
        [[exp] for _, exp in AMAX_CASES], dtype=torch.uint8, device="cuda"
    )
    assert torch.equal(bs.view(torch.uint8), expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
