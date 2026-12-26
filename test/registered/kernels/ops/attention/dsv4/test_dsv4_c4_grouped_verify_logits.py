"""C4 verify rows grouped by request score the same as one row per request.

Static verify hands DeepGEMM's paged MQA logits kernel each request's rows as
one request (``rows_per_request``) so its keys are read once. The scores must
match the one-row-per-request call bit for bit, for FP8 and FP4 index keys.
"""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.dsv4.metadata import (
    PagedIndexerMetadata,
    group_request_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEADS, DIM, BLOCK = 64, 128, 64


def _sm100_with_deep_gemm() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        import deep_gemm  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _sm100_with_deep_gemm(), reason="needs SM100 and DeepGEMM"
)


def _fp4(x: torch.Tensor):
    from deep_gemm.utils import per_token_cast_to_fp4

    return per_token_cast_to_fp4(
        x.bfloat16(), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )


def _cache(kind: str, pages: int, g: torch.Generator) -> torch.Tensor:
    k = torch.randn(pages * BLOCK, DIM, device="cuda", generator=g)
    if kind == "fp4":
        k_fp4, k_sf = _fp4(k)
        cache = torch.empty((pages, BLOCK * 68), dtype=torch.uint8, device="cuda")
        cache[:, : BLOCK * 64].copy_(k_fp4.view(torch.uint8).view(pages, -1))
        cache[:, BLOCK * 64 :].copy_(
            k_sf.contiguous().view(torch.uint8).view(pages, -1)
        )
        return cache.view(pages, BLOCK, 1, 68)
    scale = k.abs().amax(-1, keepdim=True) / 448.0
    cache = torch.empty((pages, BLOCK * (DIM + 4)), dtype=torch.uint8, device="cuda")
    cache[:, : BLOCK * DIM].copy_(
        (k / scale).to(torch.float8_e4m3fn).view(torch.uint8).view(pages, -1)
    )
    cache[:, BLOCK * DIM :].copy_(scale.view(torch.uint8).view(pages, -1))
    return cache.view(pages, BLOCK, 1, DIM + 4)


def _queries(kind: str, rows: int, g: torch.Generator):
    q = torch.randn(rows, HEADS, DIM, device="cuda", generator=g)
    if kind == "fp4":
        q_fp4, q_sf = _fp4(q.view(-1, DIM))
        return q_fp4.view(rows, 1, HEADS, DIM // 2), q_sf.view(rows, 1, HEADS)
    q = q / q.abs().amax(-1, keepdim=True) * 400
    return q.to(torch.float8_e4m3fn).unsqueeze(1)


def _scores(kind, cache, q, weights, lens, table, rows_per_request):
    import deep_gemm

    with patch.object(PagedIndexerMetadata, "_mqa_logits_budget", return_value=None):
        metadata = PagedIndexerMetadata(
            page_size=256,
            compressed_page_size=BLOCK,
            page_table=table,
            compressed_seq_lens=lens,
            use_topk_v2=False,
            rows_per_request=rows_per_request,
        )
    q, lens, table = group_request_rows(q, lens.unsqueeze(-1), table, rows_per_request)
    fn = (
        deep_gemm.fp8_fp4_paged_mqa_logits
        if kind == "fp4"
        else deep_gemm.fp8_paged_mqa_logits
    )
    return fn(
        q,
        cache,
        weights,
        lens,
        table,
        metadata.deep_gemm_metadata,
        metadata.max_compressed_seq_len,
        False,
    )


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize(
    "requests,rows_per_request,cols", [(1, 4, 16384), (32, 4, 5000), (16, 2, 9000)]
)
def test_grouped_rows_score_like_one_row_per_request(
    kind, requests, rows_per_request, cols
):
    g = torch.Generator(device="cuda").manual_seed(requests * 1000 + cols)
    pages_per_request = cols // BLOCK + 1
    pages = requests * pages_per_request
    cache = _cache(kind, pages, g)
    per_request = torch.randperm(pages, device="cuda", generator=g).int()
    table = per_request.view(requests, pages_per_request)
    table = table.repeat_interleave(rows_per_request, dim=0)
    # Verify row i sees raw tokens up to seq_len + i, so C4 lengths step at most once;
    # the first request's rows cross a 64-key page.
    seq_lens = torch.randint(
        2 * cols,
        4 * cols - 4 * BLOCK,
        (requests, 1),
        generator=torch.Generator().manual_seed(cols),
    )
    seq_lens[0] = 4 * BLOCK * (cols // (2 * BLOCK)) + 2
    raw = seq_lens + 1 + torch.arange(rows_per_request)
    lens = (raw // 4).view(-1).int().cuda()
    assert (lens[0] - 1) // BLOCK != (lens[rows_per_request - 1] - 1) // BLOCK
    rows = requests * rows_per_request
    q = _queries(kind, rows, g)
    weights = torch.rand(rows, HEADS, device="cuda", generator=g)

    per_row = _scores(kind, cache, q, weights, lens, table, 1)
    grouped = _scores(kind, cache, q, weights, lens, table, rows_per_request)

    assert grouped.shape == per_row.shape
    visible = torch.arange(per_row.shape[1], device="cuda")[None] < lens[:, None]
    a, b = per_row[visible], grouped[visible]
    assert a.isfinite().all() and a.std() > 0
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
