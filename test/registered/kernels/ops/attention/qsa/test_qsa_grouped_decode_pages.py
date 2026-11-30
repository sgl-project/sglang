"""The grouped verify-row scorer must reproduce the per-row scorer's logits.

#46631 widened the grouped path to page size 64 and SM120. Both kernels pack one
64-token GEMM tile, so a page-size change only moves how many pages a tile spans
(sub_pages = GROUP // page_size); this checks that the packing really is
page-size agnostic, and that the four verify rows of a request still score against
the same compressed keys they would read one row at a time.
"""

import pytest
import torch

from sglang.srt.layers.attention.qsa.mqa import (
    _tilelang_qsa_mqa_decode_grouped_kernel,
    _tilelang_qsa_mqa_decode_kernel,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HEADS = 8  # four indexer heads, zero padded for the MMA tile
QUERY_HEADS = 4
HEAD_DIM = 128
GROUP_ROWS = 4
REQUESTS = 16
BATCH = REQUESTS * GROUP_ROWS


def _capability_supported() -> bool:
    return torch.cuda.get_device_capability() in ((10, 7), (12, 0))


def _build(page_size: int, context: int, pages_per_request: int):
    torch.manual_seed(7)
    device = "cuda"
    q = torch.empty(BATCH, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    q.uniform_(-2, 2)
    # Padding heads must be zero: the per-row kernel sums all HEADS while the
    # grouped kernel scores QUERY_HEADS, so random padding would be a fixture bug.
    q[:, QUERY_HEADS:, :] = 0
    total_pages = REQUESTS * pages_per_request + 8
    k_cache = torch.empty(
        total_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    k_cache.uniform_(-2, 2)
    page_table = torch.zeros(BATCH, pages_per_request, dtype=torch.int32, device=device)
    context_lens = torch.zeros(BATCH, dtype=torch.int32, device=device)
    for request in range(REQUESTS):
        base = request * pages_per_request
        for row_in_group in range(GROUP_ROWS):
            row = request * GROUP_ROWS + row_in_group
            page_table[row] = torch.arange(
                base, base + pages_per_request, dtype=torch.int32, device=device
            )
            # Verify rows of one request share a page prefix and grow in length.
            context_lens[row] = context + row_in_group * 37
    return q, k_cache, page_table, context_lens


def _run(kernel, q, k_cache, page_table, context_lens, page_size, ctas_per_row):
    logits = torch.full(
        (BATCH, int(context_lens.max().item()) + page_size),
        -float("inf"),
        dtype=torch.float32,
        device="cuda",
    )
    kernel(
        heads=HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        ctas_per_row=ctas_per_row,
        min_scored_len=0,
        dtype="bfloat16",
    )(
        q.unsqueeze(1).contiguous(),
        k_cache.contiguous(),
        page_table.contiguous(),
        context_lens.contiguous(),
        logits,
        1.0,
    )
    torch.cuda.synchronize()
    return logits


@pytest.mark.skipif(
    not _capability_supported(), reason="grouped scorer is gated to SM107 and SM120"
)
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize(
    "context, pages_per_request", [(2048, 40), (8192, 140), (40000, 640)]
)
def test_grouped_decode_matches_per_row(page_size, context, pages_per_request):
    q, k_cache, page_table, context_lens = _build(page_size, context, pages_per_request)
    per_row = _run(
        _tilelang_qsa_mqa_decode_kernel,
        q,
        k_cache,
        page_table,
        context_lens,
        page_size,
        16,
    )
    grouped = _run(
        _tilelang_qsa_mqa_decode_grouped_kernel,
        q,
        k_cache,
        page_table,
        context_lens,
        page_size,
        32,
    )
    assert torch.equal(torch.isinf(per_row), torch.isinf(grouped))
    torch.testing.assert_close(grouped, per_row, rtol=0.0, atol=1e-5)
