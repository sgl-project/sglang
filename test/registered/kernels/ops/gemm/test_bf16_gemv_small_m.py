"""Unit tests for single-row SM100 BF16 GEMV (bf16_gemv_small_m)."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.bf16_gemv_small_m import (
    bf16_gemv_small_m,
    can_use_bf16_gemv_small_m,
    gemv_small_m_config,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def test_gemv_small_m_config_bounds():
    assert gemv_small_m_config(1, 19360, 6144) == (4, 2)
    assert gemv_small_m_config(1, 6144, 12288) == (8, 1)
    assert gemv_small_m_config(2, 19360, 6144) is None
    assert gemv_small_m_config(4, 6144, 12288) is None
    assert gemv_small_m_config(0, 19360, 6144) is None
    assert gemv_small_m_config(1, 19360, 6140) is None
    assert gemv_small_m_config(1, 512, 512) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm(10),
    reason="bf16_gemv_small_m requires SM100+",
)
@pytest.mark.parametrize(
    "n,k,out_dtype",
    [
        (19360, 6144, torch.bfloat16),
        (19360, 6144, torch.float32),
        (6144, 12288, torch.bfloat16),
        (4096, 4096, torch.bfloat16),
    ],
)
def test_bf16_gemv_small_m_matches_fp32_ref(n, k, out_dtype):
    gen = torch.Generator(device="cuda").manual_seed(n * 31 + k)
    x = torch.randn((1, k), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn((n, k), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.1
    assert can_use_bf16_gemv_small_m(x, w, out_dtype=out_dtype)

    out = bf16_gemv_small_m(x, w, out_dtype=out_dtype)
    ref = (x.float() @ w.float().T).to(out_dtype)
    assert out.dtype == out_dtype
    if out_dtype == torch.bfloat16:
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)
    else:
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-3)

    prealloc = torch.empty((1, n), dtype=out_dtype, device="cuda")
    assert can_use_bf16_gemv_small_m(x, w, out=prealloc)
    ret = bf16_gemv_small_m(x, w, out=prealloc)
    assert ret.data_ptr() == prealloc.data_ptr()
    torch.testing.assert_close(ret, out, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm(10),
    reason="bf16_gemv_small_m requires SM100+",
)
def test_bf16_gemv_small_m_rejects_m_gt_1_and_cuda_graph():
    gen = torch.Generator(device="cuda").manual_seed(7)
    x4 = torch.randn((4, 6144), generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.randn((19360, 6144), generator=gen, device="cuda", dtype=torch.bfloat16)
    assert not can_use_bf16_gemv_small_m(x4, w)

    x = torch.randn((1, 6144), generator=gen, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((1, 19360), device="cuda", dtype=torch.bfloat16)
    # Warm up JIT before capture.
    bf16_gemv_small_m(x, w, out=out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        bf16_gemv_small_m(x, w, out=out)
    x.copy_(torch.randn((1, 6144), generator=gen, device="cuda", dtype=torch.bfloat16))
    g.replay()
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
