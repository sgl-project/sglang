"""The vectorized row-scale kernel must be BIT-identical to the triton
apply_log_scaling_tau kernel it replaces (same fp32 multiply + bf16 round),
including on the row-strided qkvr-slice layouts."""

import pytest
import torch

from sglang.kernels.ops.elementwise.row_scale import (
    _apply_log_scaling_tau_kernel,
    row_scale_bf16,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


def _triton_ref(x2d, tau):
    import triton

    rows, inner = x2d.shape
    out = torch.empty(rows, inner, dtype=x2d.dtype, device=x2d.device)
    total = rows * inner
    _apply_log_scaling_tau_kernel[(triton.cdiv(total, 1024),)](
        x2d, tau, out, x2d.stride(0), inner, total, BLOCK=1024
    )
    return out


@pytest.mark.parametrize("rows", [1, 3, 16, 200, 4096])
@pytest.mark.parametrize("inner", [8, 256, 2048, 16384])
@pytest.mark.parametrize("strided", [False, True])
def test_row_scale_bitexact(rows, inner, strided):
    torch.manual_seed(rows + inner)
    if strided:
        packed = torch.randn(rows, inner + 40, device="cuda", dtype=torch.bfloat16)
        x = packed[:, 8 : 8 + inner]
    else:
        x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16)
    tau = 1.0 + 0.1 * torch.rand(rows, device="cuda", dtype=torch.float32)

    out = row_scale_bf16(x, tau)
    ref = _triton_ref(x, tau)
    assert torch.equal(out, ref)


def test_dispatch_through_apply_log_scaling_tau():
    from sglang.kernels.ops.elementwise.row_scale import apply_log_scaling_tau

    torch.manual_seed(0)
    for shape, view in (((7, 16, 16), (-1, 1, 1)), ((7, 2048), (-1, 1))):
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        tau = 1.0 + 0.1 * torch.rand(7, device="cuda", dtype=torch.float32)
        out = apply_log_scaling_tau(x, tau.view(*view))
        ref = _triton_ref(x.view(7, -1), tau).view(x.shape)
        assert torch.equal(out, ref)


def test_apply_log_scaling_tau_4d_inner_noncontig():
    """Non-contiguous 4D inner dims in apply_log_scaling_tau do not misread
    memory via as_strided."""
    from sglang.kernels.ops.elementwise.row_scale import apply_log_scaling_tau

    torch.manual_seed(0)
    x4_base = torch.randn((4, 2, 3, 8), device="cuda", dtype=torch.bfloat16)
    x4 = x4_base[:, :, :2, :]  # stride (48, 24, 8, 1): non-contiguous dim 1
    tau4 = 1.0 + 0.1 * torch.rand((4, 1, 1, 1), device="cuda", dtype=torch.float32)
    expected = (x4.float() * tau4).to(torch.bfloat16)
    assert torch.equal(apply_log_scaling_tau(x4, tau4), expected)
    assert torch.equal(apply_log_scaling_tau(x4, tau4.reshape(4)), expected)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
