"""Tests for few-row PDL BF16 batched GEMM."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
    bf16_bmm_small_m,
    bf16_bmm_small_m_mxfp8,
    can_use_bf16_bmm_small_m,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm_at_least(9),
    reason="bf16_bmm_small_m requires CUDA SM90+",
)
def test_bf16_bmm_small_m():
    from flashinfer import mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(42)
    m, h, k, n = 9, 8, 192, 512
    x = (torch.randn(m, h, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    w = (
        (torch.randn(h, n, k, device="cuda", generator=g) * 0.1)
        .to(torch.bfloat16)
        .transpose(1, 2)
    )
    assert can_use_bf16_bmm_small_m(x, w)
    unaligned_buf = torch.empty(h * (n * k + 1), dtype=torch.bfloat16, device="cuda")
    assert not can_use_bf16_bmm_small_m(
        x, torch.as_strided(unaligned_buf, (h, k, n), (n * k + 1, 1, k))
    )

    padded = torch.zeros(m, h, 576, dtype=torch.bfloat16, device="cuda")
    x_buf = x.clone()
    bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])
    x_buf.mul_(0.75)
    graph.replay()
    ref = torch.bmm(x_buf.transpose(0, 1), w).transpose(0, 1)
    torch.testing.assert_close(
        padded[:, :h, :n].float(), ref.float(), rtol=1e-2, atol=1e-2
    )
    assert not padded[:, :h, n:].any()

    if current_arch().is_sm(10):
        x2 = (torch.randn(4, 16, 512, device="cuda", generator=g) * 0.5).to(
            torch.bfloat16
        )
        w2 = (
            (torch.randn(16, 256, 512, device="cuda", generator=g) * 0.1)
            .to(torch.bfloat16)
            .transpose(1, 2)
        )
        bf16_ref = bf16_bmm_small_m(x2, w2, config=(8, 2, 2)).reshape(4, 4096)
        q_r, sf_r = mxfp8_quantize(bf16_ref, is_sf_swizzled_layout=True, alignment=32)
        q_g, sf_g = bf16_bmm_small_m_mxfp8(x2, w2)
        assert torch.equal(q_g.view(torch.uint8), q_r.view(torch.uint8))
        assert torch.equal(
            sf_g.view(torch.uint8).reshape(-1), sf_r.view(torch.uint8).reshape(-1)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
