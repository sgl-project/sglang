"""Regression test for FP16 premature downcast overflow in FLA chunk_o kernels."""

import sys

import torch

from sglang.kernels.ops.attention.fla.chunk_o import (
    chunk_fwd_kernel_o,
    chunk_fwd_kernel_o_grouped_three_head,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def test_chunk_fwd_o_fp16_prescale_no_overflow():
    """Avoid FP16 Inf->NaN when unscaled |q @ k^T| > 65504 but scaled value fits."""
    b, t, h, k, v = 1, 64, 2, 64, 64
    scale = k**-0.5
    q = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    k_t = torch.full((b, t, h, k), 32.0, dtype=torch.float16, device="cuda")
    v_t = torch.ones((b, t, h, v), dtype=torch.float16, device="cuda") * 1e-3
    v_t[:, 0, :, :] = 0.0
    h_t = torch.zeros((b, 1, h, k, v), dtype=torch.float16, device="cuda")
    o = torch.empty((b, t, h, v), dtype=torch.float16, device="cuda")

    chunk_fwd_kernel_o[(1, 1, h)](
        q,
        k_t,
        v_t,
        h_t,
        None,
        o,
        None,
        None,
        scale,
        t,
        H=h,
        Hg=h,
        K=k,
        V=v,
        BT=64,
        BK=64,
        BV=64,
        USE_G=False,
        IS_VARLEN=False,
        HAS_OUTPUT_INDICES=False,
        output_indices=None,
    )
    assert torch.isfinite(o).all(), (
        f"chunk_fwd_kernel_o produced {(~torch.isfinite(o)).sum().item()} non-finite"
    )


def test_chunk_fwd_o_grouped_three_head_fp16_prescale_no_overflow():
    """Avoid FP16 Inf->NaN in chunk_fwd_kernel_o_grouped_three_head."""
    t = 64
    q = torch.full((t, 16, 128), 32.0, dtype=torch.float16, device="cuda")
    k_t = torch.full((t, 16, 128), 32.0, dtype=torch.float16, device="cuda")
    v_t = torch.ones((t, 48, 128), dtype=torch.float16, device="cuda") * 1e-3
    v_t[0, :, :] = 0.0
    h_t = torch.zeros((1, 48, 128, 128), dtype=torch.float16, device="cuda")
    g = torch.zeros((t, 48), dtype=torch.float32, device="cuda")
    o = torch.empty((t, 48, 128), dtype=torch.float16, device="cuda")
    cu = torch.tensor([0, t], dtype=torch.int32, device="cuda")
    ci = torch.tensor([[0, 0]], dtype=torch.int32, device="cuda")

    chunk_fwd_kernel_o_grouped_three_head[(2, 16, 1)](
        q,
        k_t,
        v_t,
        h_t,
        g,
        o,
        cu,
        ci,
        128**-0.5,
        t,
        BT=64,
        BK=64,
        BV=64,
    )
    assert torch.isfinite(o).all(), (
        "chunk_fwd_kernel_o_grouped_three_head produced "
        f"{(~torch.isfinite(o)).sum().item()} non-finite"
    )


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
