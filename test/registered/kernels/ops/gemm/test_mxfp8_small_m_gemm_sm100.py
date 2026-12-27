from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_sm100 import (
    can_use_mxfp8_small_m_gemm_sm100,
    is_supported_arch,
    mxfp8_small_m_gemm_sm100,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_supported_arch(),
    reason="mxfp8_small_m_gemm_sm100 requires SM100 or SM103",
)


@_requires_sm100
@pytest.mark.parametrize("n,k", [(2624, 6144), (3072, 6144), (4096, 6144)])
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_mxfp8_small_m_gemm_sm100_parity(n, k, m):
    from flashinfer import mm_mxfp8, mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(100 + n + k + m)
    x_bf16 = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w_bf16 = (torch.randn(n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    x_q, x_sf = mxfp8_quantize(x_bf16, True, 32)
    w_q, w_sf = mxfp8_quantize(w_bf16, True, 32)
    x_sf_u8 = x_sf.view(torch.uint8).reshape(-1)
    w_sf_u8 = w_sf.view(torch.uint8).reshape(-1)

    cfg = can_use_mxfp8_small_m_gemm_sm100(x_q, x_sf_u8, w_q, w_sf_u8)
    assert cfg is not None
    tok, stages, split_k = cfg

    out = mxfp8_small_m_gemm_sm100(
        x_q, x_sf_u8, w_q, w_sf_u8, tok=tok, stages=stages, split_k=split_k
    )
    again = mxfp8_small_m_gemm_sm100(
        x_q, x_sf_u8, w_q, w_sf_u8, tok=tok, stages=stages, split_k=split_k
    )
    ref = mm_mxfp8(
        x_q, w_q.t(), x_sf_u8, w_sf_u8, out_dtype=torch.bfloat16, backend="cute-dsl"
    )
    assert torch.equal(out, again)
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos > 0.99999
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@_requires_sm100
def test_mxfp8_small_m_gemm_sm100_graph_replay_and_gating():
    from flashinfer import mm_mxfp8, mxfp8_quantize

    m, n, k = 4, 2624, 6144
    g = torch.Generator(device="cuda").manual_seed(42)
    x_bf16 = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    w_bf16 = (torch.randn(n, k, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    x_q, x_sf = mxfp8_quantize(x_bf16, True, 32)
    w_q, w_sf = mxfp8_quantize(w_bf16, True, 32)
    x_sf_u8 = x_sf.view(torch.uint8).reshape(-1)
    w_sf_u8 = w_sf.view(torch.uint8).reshape(-1)

    assert (
        can_use_mxfp8_small_m_gemm_sm100(
            torch.empty((32, k), dtype=torch.float8_e4m3fn, device="cuda"),
            x_sf_u8,
            w_q,
            w_sf_u8,
        )
        is None
    )

    tok, stages, split_k = can_use_mxfp8_small_m_gemm_sm100(x_q, x_sf_u8, w_q, w_sf_u8)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    mxfp8_small_m_gemm_sm100(
        x_q, x_sf_u8, w_q, w_sf_u8, out=out, tok=tok, stages=stages, split_k=split_k
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mxfp8_small_m_gemm_sm100(
            x_q, x_sf_u8, w_q, w_sf_u8, out=out, tok=tok, stages=stages, split_k=split_k
        )
    for _ in range(200):
        graph.replay()
    torch.cuda.synchronize()

    ref = mm_mxfp8(
        x_q, w_q.t(), x_sf_u8, w_sf_u8, out_dtype=torch.bfloat16, backend="cute-dsl"
    )
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
