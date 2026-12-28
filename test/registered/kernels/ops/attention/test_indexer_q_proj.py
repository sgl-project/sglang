# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""indexer_q_proj against the separate ops it fuses: the q path on a given query is bit-exact;
the in-kernel GEMVs differ only in fp32 accumulation order (bf16 query within 1 ulp;
2 at M > 12; the in-kernel norm path is bounded by its |terms| sum)."""

import sys

import pytest
import torch

from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="nightly", runner_config="4-gpu-b200")

H, D, K, HIDDEN = 32, 128, 1536, 4096
SOFTMAX_SCALE = D**-0.5


def _hadamard_bf16(query: torch.Tensor) -> torch.Tensor:
    # rotate_activation for 128: butterflies of strides 1..64 in fp32, scale, bf16 out.
    x = query.float().reshape(-1, D)
    stride = 1
    while stride < D:
        x = x.view(-1, D // (2 * stride), 2, stride)
        lo, hi = x[:, :, 0, :], x[:, :, 1, :]
        x = torch.stack((lo + hi, lo - hi), dim=2).reshape(-1, D)
        stride *= 2
    return (x * D**-0.5).bfloat16().float()


def _q_path_ref(query: torch.Tensor, hw: torch.Tensor):
    x = _hadamard_bf16(query)
    amax = x.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q_fp8 = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    m = query.shape[0]
    weights = (hw.reshape(-1, 1) * scale) * SOFTMAX_SCALE
    return q_fp8.view(m, H, D), weights.view(m, H, 1)


def _assert_weights_close(weights: torch.Tensor, ref: torch.Tensor) -> None:
    # The head-gate sum is fp32 in another order: compare against the largest weight.
    err = (weights - ref).abs().max() / ref.abs().max()
    assert err.item() < 1e-5, err.item()


def _bf16_ulps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()


@pytest.mark.skipif(
    not is_sm100_supported(), reason="cluster DSMEM kernel needs SM100 / SM103"
)
@pytest.mark.parametrize("m", [1, 6, 12, 16])
def test_indexer_q_proj(m):
    from sglang.kernels.ops.attention.dsa.indexer_q_proj import indexer_q_proj

    g = torch.Generator(device="cuda").manual_seed(m)
    wq_b = (torch.randn(H * D, K, device="cuda", generator=g) * 0.02).bfloat16()
    wg = torch.randn(H, HIDDEN, device="cuda", generator=g) * 0.02
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).bfloat16()
    q = torch.randn(m, K, device="cuda", generator=g).bfloat16()
    hw_ref = (x.float() @ wg.T) * H**-0.5

    # q path on a given query: bit-exact
    query = (q.float() @ wq_b.float().T).bfloat16()
    q_fp8, weights = indexer_q_proj(
        q, x, wq_b, wg, SOFTMAX_SCALE, "ue8m0", ext_query=query
    )
    ref_fp8, ref_weights = _q_path_ref(query, hw_ref)
    assert torch.equal(q_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    _assert_weights_close(weights, ref_weights)

    # full kernel: the bf16 query is the fp32 product rounded once, summed in another
    # order. Most elements are bit-equal; one whose fp32 sum lands near a bf16 rounding
    # boundary moves by 1 ulp. Where the sum cancels (a result small next to its terms)
    # the fp32 reorder error can exceed one ulp of the result: at M > 12 (16 x 4096
    # outputs) a 2-ulp element was seen on GB300, so the bound is 2 there. Either way
    # under 1% of the elements may move.
    query_out = torch.empty(m, H * D, device="cuda", dtype=torch.bfloat16)
    q_fp8, weights = indexer_q_proj(
        q, x, wq_b, wg, SOFTMAX_SCALE, "ue8m0", query_out=query_out
    )
    ulps = _bf16_ulps(query_out, query)
    assert int(ulps.max()) <= (1 if m <= 12 else 2)
    assert (ulps > 0).float().mean().item() < 0.01
    ref_fp8, ref_weights = _q_path_ref(query_out, hw_ref)
    assert torch.equal(q_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    _assert_weights_close(weights, ref_weights)

    # raw q_a in, RMSNorm in-kernel
    q_raw = (torch.randn(m, K, device="cuda", generator=g) * 3).bfloat16()
    norm_w = (torch.rand(K, device="cuda", generator=g) + 0.5).bfloat16()
    rstd = torch.rsqrt(q_raw.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    q_normed = ((q_raw.float() * rstd) * norm_w.float()).bfloat16()
    out_norm = torch.empty_like(query_out)
    indexer_q_proj(
        q_raw,
        x,
        wq_b,
        wg,
        SOFTMAX_SCALE,
        "ue8m0",
        q_norm_weight=norm_w,
        query_out=out_norm,
    )
    query_normed = (q_normed.float() @ wq_b.float().T).bfloat16()
    # rsqrt.approx (as the stock CUDA rmsnorm) may move a normed element by 1 ulp, and
    # the GEMV carries that 2^-8 relative step into every output scaled by |wq_b|. An
    # output whose sum cancels can then move several of its own ulps (4 seen at M = 16
    # on GB300), so an element beyond 2 ulps must be within 2^-8 of its |terms| sum.
    ulps = _bf16_ulps(out_norm, query_normed)
    diff = (out_norm.float() - query_normed.float()).abs()
    abs_terms = q_normed.float().abs() @ wq_b.float().abs().T
    assert bool(((ulps <= 2) | (diff <= 2**-8 * abs_terms)).all())
    assert (ulps > 0).float().mean().item() < 0.01


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
