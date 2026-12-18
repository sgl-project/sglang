import sys

import pytest
import torch

from sglang.kernels.ops.activation.gelu_and_mul_triton import gelu_and_mul_triton
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_dual_residual_rmsnorm,
    fused_rmsnorm,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

EPS = 1e-6


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / rms * weight.float()).to(x.dtype)


def _ref_dual_residual_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    rms1 = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    mid = residual + (xf / rms1 * weight1.float()).to(residual.dtype)
    mf = mid.float()
    rms2 = torch.sqrt(mf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (mf / rms2 * weight2.float()).to(x.dtype)
    return out, mid


def _ref_gelu_and_mul(hidden_states: torch.Tensor) -> torch.Tensor:
    d = hidden_states.shape[-1] // 2
    x1 = hidden_states[:, :d].float()
    x3 = hidden_states[:, d:].float()
    gelu_x1 = 0.5 * (1.0 + torch.erf(x1 * 0.7071067811865475)) * x1
    return (x3 * gelu_x1.to(hidden_states.dtype).float()).to(hidden_states.dtype)


def _make_view(bs: int, dim: int, layout: str, dtype: torch.dtype) -> torch.Tensor:
    if layout == "contiguous":
        return torch.randn(bs, dim, device="cuda", dtype=dtype)
    if layout == "row_slice":
        buf = torch.randn(bs, dim + 192, device="cuda", dtype=dtype)
        return buf[:, :dim]
    if layout == "row_step":
        buf = torch.randn(max(bs * 2, 1), dim, device="cuda", dtype=dtype)
        return buf[::2][:bs]
    if layout == "transposed":
        buf = torch.randn(dim, bs, device="cuda", dtype=dtype)
        return buf.T
    if layout == "expanded":
        base = torch.randn(1, dim, device="cuda", dtype=dtype)
        return base.expand(bs, dim)
    raise ValueError(f"Unknown layout: {layout}")


def _tols(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 1e-2, 1e-2
    return 2e-2, 2e-2


@pytest.mark.parametrize(
    "layout", ["contiguous", "row_slice", "row_step", "transposed", "expanded"]
)
@pytest.mark.parametrize("hidden_dim", [512, 1536, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_rmsnorm_strided_views(layout, hidden_dim, dtype):
    torch.manual_seed(0)
    bs = 17
    x = _make_view(bs, hidden_dim, layout, dtype)
    w = torch.randn(hidden_dim * 2, device="cuda", dtype=dtype)[::2]

    out = fused_rmsnorm(x, w, EPS)
    ref = _ref_rmsnorm(x, w, EPS)

    atol, rtol = _tols(dtype)
    assert out.shape == x.shape
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def test_fused_rmsnorm_post_add_strided_weight():
    """Post-add respects the residual strides on the strided weight path."""
    torch.manual_seed(2)
    x = torch.randn(7, 513, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(7, 1026, device="cuda", dtype=x.dtype)[:, 1::2]
    weight = torch.randn(1026, device="cuda", dtype=x.dtype)[::2]
    expected = (_ref_rmsnorm(x, weight, EPS).float() + residual.float()).to(x.dtype)
    out = fused_rmsnorm(x, weight, EPS, inplace=True, post_add=residual)
    assert out.data_ptr() == x.data_ptr()
    atol, rtol = _tols(x.dtype)
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "layout", ["contiguous", "row_slice", "row_step", "transposed"]
)
def test_fused_rmsnorm_inplace_strided_and_preserves_siblings(layout):
    torch.manual_seed(1)
    bs, hidden_dim = 16, 1536
    dtype = torch.bfloat16
    w = torch.randn(hidden_dim, device="cuda", dtype=dtype)

    if layout == "row_slice":
        backing = torch.randn(bs, hidden_dim + 256, device="cuda", dtype=dtype)
        untouched_before = backing[:, hidden_dim:].clone()
        x = backing[:, :hidden_dim]
    elif layout == "row_step":
        backing = torch.randn(bs * 2, hidden_dim, device="cuda", dtype=dtype)
        untouched_before = backing[1::2].clone()
        x = backing[::2]
    elif layout == "transposed":
        backing = torch.randn(hidden_dim, bs, device="cuda", dtype=dtype)
        untouched_before = None
        x = backing.T
    else:
        backing = torch.randn(bs, hidden_dim, device="cuda", dtype=dtype)
        untouched_before = None
        x = backing

    ref = _ref_rmsnorm(x.clone(), w, EPS)
    out = fused_rmsnorm(x, w, EPS, inplace=True)

    assert out.data_ptr() == x.data_ptr()
    assert out.stride() == x.stride()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
    if layout == "row_slice":
        assert torch.equal(backing[:, hidden_dim:], untouched_before)
    elif layout == "row_step":
        assert torch.equal(backing[1::2], untouched_before)


def test_fused_rmsnorm_inplace_rejects_broadcast_view():
    x = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16).expand(8, 512)
    w = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="broadcast/zero-stride"):
        fused_rmsnorm(x, w, EPS, inplace=True)


@pytest.mark.parametrize(
    "x_layout,r_layout",
    [
        ("contiguous", "contiguous"),
        ("row_slice", "transposed"),
        ("transposed", "row_step"),
        ("expanded", "expanded"),
        ("expanded", "row_slice"),
    ],
)
@pytest.mark.parametrize("hidden_dim", [512, 1536, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_dual_residual_rmsnorm_strided_views(
    x_layout, r_layout, hidden_dim, dtype
):
    torch.manual_seed(2)
    bs = 19
    x = _make_view(bs, hidden_dim, x_layout, dtype)
    r = _make_view(bs, hidden_dim, r_layout, dtype)
    w1 = torch.randn(hidden_dim * 2, device="cuda", dtype=dtype)[::2]
    w2 = torch.randn(hidden_dim * 2, device="cuda", dtype=dtype)[1::2]

    out, mid = fused_dual_residual_rmsnorm(x, r, w1, w2, EPS)
    ref_out, ref_mid = _ref_dual_residual_rmsnorm(x, r, w1, w2, EPS)

    atol, rtol = _tols(dtype)
    assert out.shape == x.shape and mid.shape == x.shape
    assert out.is_contiguous() and mid.is_contiguous()
    torch.testing.assert_close(mid, ref_mid, atol=atol, rtol=rtol)
    torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "layout", ["contiguous", "row_slice", "row_step", "transposed", "expanded"]
)
@pytest.mark.parametrize("hidden_dim", [512, 1536, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gelu_and_mul_triton_strided_views(layout, hidden_dim, dtype):
    torch.manual_seed(3)
    bs = 17
    x = _make_view(bs, hidden_dim * 2, layout, dtype)

    out = gelu_and_mul_triton(x)
    ref = _ref_gelu_and_mul(x)

    atol, rtol = _tols(dtype)
    assert out.shape == (bs, hidden_dim)
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def test_zero_batch_inputs():
    dtype = torch.bfloat16
    x = torch.empty((0, 1024), device="cuda", dtype=dtype)
    r = torch.empty((0, 1024), device="cuda", dtype=dtype)
    w1 = torch.ones(1024, device="cuda", dtype=dtype)
    w2 = torch.ones(1024, device="cuda", dtype=dtype)
    xg = torch.empty((0, 2048), device="cuda", dtype=dtype)

    out1 = fused_rmsnorm(x, w1, EPS)
    out2, mid2 = fused_dual_residual_rmsnorm(x, r, w1, w2, EPS)
    out3 = gelu_and_mul_triton(xg)

    assert out1.shape == (0, 1024)
    assert out2.shape == (0, 1024) and mid2.shape == (0, 1024)
    assert out3.shape == (0, 1024)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
