# SPDX-License-Identifier: Apache-2.0
"""SM90 FP8 QSA attention over separate unscaled E4M3 K/V pools."""

import sys

import pytest
import torch

from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_decode_splitk_triton,
    sparse_gqa_paged_prefill_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)),
    reason="SM90 required",
)


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("topk", [67, 2051])
def test_fp8_sparse_attention(prefill, topk):
    torch.manual_seed(42)
    rows, heads, groups, dim = 7, 2, 12, 256
    width = 2304
    q = torch.randn(rows, heads * groups, dim, device="cuda", dtype=torch.bfloat16)
    q[1].zero_()
    k, v = [
        torch.randn(2 * width, heads, dim, device="cuda").to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    table = torch.randperm(2 * width, device="cuda", dtype=torch.int32).view(2, width)
    # Two zigzag entries per request, including an empty entry.
    cu = torch.tensor([0, 2, 2, 4, 7], device="cuda", dtype=torch.int32)
    requests = torch.tensor([0, 0, 0, 0, 1, 1, 1], device="cuda", dtype=torch.int32)
    lens = torch.full(
        (4 if prefill else rows,), width, device="cuda", dtype=torch.int32
    )
    indices = torch.randint(
        width - rows, (rows, topk), device="cuda", dtype=torch.int32
    )
    indices[:, ::17] = -1
    indices[0].fill_(-1)
    indices[2, :64] = -1
    if not prefill:
        indices[3, 1] = width

    def run():
        if prefill:
            return sparse_gqa_paged_prefill_triton(
                q, k, v, table, indices, cu, lens, 1 / 16, max_q=3, fp8=True
            )
        return sparse_gqa_decode_splitk_triton(
            q, k, v, table, requests, indices, lens, 1 / 16, fp8=True
        )

    def check(out):
        assert out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        assert out[0].count_nonzero() == 0
        valid = (indices >= 0) & (indices < width)
        slots = table[requests[:, None], indices.masked_fill(~valid, 0)]
        scores = (
            torch.einsum(
                "rhgd,rthd->rhgt",
                q.float().view(rows, heads, groups, dim),
                k.float()[slots],
            )
            / 16
        )
        probs = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
        ref = torch.einsum(
            "rhgt,rthd->rhgd", probs.nan_to_num(), v.float()[slots]
        ).reshape_as(q)
        # Quantizing Q and probabilities adds rounding beyond BF16.
        relative_error = (out.float() - ref).norm() / ref.norm()
        assert relative_error < 0.05
        torch.testing.assert_close(out.float(), ref, rtol=0.1, atol=0.07)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    graph.replay()
    check(out)
    table.copy_(table.flip(0))
    graph.replay()
    check(out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
