# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.bf16_stream_gemv import (
    GemvEpilogue,
    bf16_stream_gemv,
    bf16_stream_gemv_residual_norm,
    bf16_stream_gemv_supported,
    residual_rmsnorm_stream_gemv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="the kernel targets SM90",
)

EPS = 1e-6


def _randn(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def _assert_close(out, ref):
    assert out.dtype == torch.bfloat16
    # Half a BF16 ulp, plus FP32 accumulation error relative to the largest output.
    atol = 1e-5 * float(ref.abs().max())
    torch.testing.assert_close(out.double(), ref, rtol=2**-8 + 1e-5, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("n,k", [(2560, 2304), (2561, 4608), (2560, 9216), (17, 256)])
def test_plain(n, k):
    torch.manual_seed(42)
    assert bf16_stream_gemv_supported(k)
    x = _randn(1, k, dtype=torch.bfloat16)
    w = _randn(n, k, dtype=torch.bfloat16, scale=0.02)
    ref = x.double() @ w.double().T
    _assert_close(bf16_stream_gemv(x, w), ref)
    out = bf16_stream_gemv(x, w, out_dtype=torch.float32)
    torch.testing.assert_close(out, ref.float(), rtol=1e-5, atol=1e-5)


@torch.inference_mode()
@pytest.mark.parametrize("has_delta", [True, False])
@pytest.mark.parametrize(
    "epilogue", [GemvEpilogue.NONE, GemvEpilogue.SWIGLU, GemvEpilogue.CONV1D_SILU]
)
def test_residual_rmsnorm(epilogue, has_delta):
    torch.manual_seed(42)
    n, k, conv_dim = 3088, 2560, 2048
    residual, norm = _randn(1, k, scale=5.0), _randn(k, scale=0.2)
    before = residual.clone()
    delta = _randn(1, k, dtype=torch.bfloat16) if has_delta else None
    w = _randn(n, k, dtype=torch.bfloat16, scale=0.02)
    tail, conv = _randn(conv_dim, 3, dtype=torch.bfloat16), _randn(conv_dim, 4)
    old_tail = tail.clone()
    updated, out = residual_rmsnorm_stream_gemv(
        residual,
        delta,
        norm,
        EPS,
        w,
        epilogue=epilogue,
        conv_tail=tail,
        conv_weight=conv,
    )

    assert torch.equal(residual, before)
    assert torch.equal(updated, before + delta.float() if has_delta else before)
    h = updated.double()
    x = h * (h.square().mean() + EPS).rsqrt() * (1 + norm.double())
    y = x @ w.double().T
    if epilogue is GemvEpilogue.SWIGLU:
        gate, up = y.chunk(2, dim=-1)
        y = F.silu(gate) * up
    elif epilogue is GemvEpilogue.CONV1D_SILU:
        _assert_close(tail[:, 2], y[0, :conv_dim])
        assert torch.equal(tail[:, :2], old_tail[:, 1:])
        window = torch.cat((old_tail.double(), y[0, :conv_dim, None]), dim=1)
        y[0, :conv_dim] = F.silu((window * conv.double()).sum(1))
    _assert_close(out, y)


@torch.inference_mode()
@pytest.mark.parametrize("k", [1024, 4096])
def test_scaled_heads(k):
    torch.manual_seed(42)
    x = _randn(1, k, dtype=torch.bfloat16)
    w = _randn(2560, k, dtype=torch.bfloat16, scale=0.02)
    squares = torch.rand(k // 128, 16, device="cuda")
    out = bf16_stream_gemv(x, w, squares=squares, eps=EPS)

    scale = (squares.double().sum(-1, keepdim=True) / 128 + EPS).rsqrt()
    ref = (x.double().view(-1, 128) * scale).view(1, k) @ w.double().T
    _assert_close(out, ref)


@torch.inference_mode()
@pytest.mark.parametrize("k", [2048, 3840, 4096, 9216])
def test_residual_norm_feeds_next_gemv(k):
    torch.manual_seed(42)
    n = 2560
    x, residual = _randn(1, k, dtype=torch.bfloat16), _randn(1, n, scale=5.0)
    before, norm = residual.double(), _randn(n, scale=0.2)
    w = _randn(n, k, dtype=torch.bfloat16, scale=0.02)
    w_next = _randn(4608, n, dtype=torch.bfloat16, scale=0.02)
    row, squares = bf16_stream_gemv_residual_norm(x, w, residual, norm)
    out = bf16_stream_gemv(row, w_next, squares=squares, eps=EPS)

    h = before + x.double() @ w.double().T
    torch.testing.assert_close(residual.double(), h, rtol=1e-5, atol=1e-5)
    _assert_close(row, h * (1 + norm.double()))
    scale = (h.square().mean() + EPS).rsqrt()
    _assert_close(out, row.double() * scale @ w_next.double().T)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
