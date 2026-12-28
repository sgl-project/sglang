"""topk_transform_kpool_lens_v2 against topk_transform_kpool_v2 followed by
pad_trtllm_nope_sparse_page_table: same padded page table and lengths.

The non-trivial top-k paths stage the selected pools in a run-dependent order,
and with tied logits the set of selected pools is not unique either (the stock
top-k itself picks different pools from run to run). So the page table is the
column index (each entry names its token) and rows are compared as the sorted
multiset of what they select: a pool token by its pool's logit, any other entry
(tail token, -1 padding) by its value. Lengths and the columns past the top-k
output are compared exactly; untied ("rand") rows must also hold the same tokens.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.transform_index import (
    pad_trtllm_nope_sparse_page_table,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_kpool_lens_v2,
    topk_transform_kpool_v2,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

POOL = 4
TOPK = 512
OUT_COLS = TOPK * POOL + POOL - 1
PAD_COLS = (OUT_COLS + 3) // 4 * 4


def _inputs(pool_lens: list[int], tails: list[int], kind: str, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = len(pool_lens)
    width = max(4, (max(pool_lens) + 3) // 4 * 4)
    if kind == "rand":
        logits = torch.randn(rows, width, device="cuda", generator=g)
    elif kind == "tied":
        logits = torch.randint(0, 4, (rows, width), device="cuda", generator=g).float()
    else:
        logits = torch.zeros(rows, width, device="cuda")
    p = torch.tensor(pool_lens, dtype=torch.int32, device="cuda")
    seq_lens = p * POOL + torch.tensor(tails, dtype=torch.int32, device="cuda")
    cols = int(seq_lens.max().item()) + 8
    page_table = torch.arange(cols, dtype=torch.int32, device="cuda").repeat(rows, 1)
    return logits, p, seq_lens, page_table, plan_topk_v2(p)


def _selection_keys(
    table: torch.Tensor, logits: torch.Tensor, pool_lens: torch.Tensor
) -> torch.Tensor:
    # Entries are token indices (identity page table). Any valid tie-break among equal
    # logits gives the same sorted keys; logits are small, so 1e9 + t never collides.
    t = table.long()
    in_pool = (t >= 0) & (t < pool_lens.long()[:, None] * POOL)
    pool_logit = logits.double().gather(1, torch.where(in_pool, t // POOL, 0))
    return torch.where(in_pool, pool_logit, 1e9 + t.double()).sort(dim=1).values


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pools", [0, 1, 511, 512, 513, 8000, 25000, 150000])
@pytest.mark.parametrize("kind", ["rand", "tied", "equal"])
def test_lens_matches_topk_then_pad(pools: int, kind: str) -> None:
    pool_lens = [max(0, pools + d) for d in (0, 0, 1, 1, 1, 2)]
    tails = [3, 0, 1, 2, 3, 0] if pools else [0, 1, 2, 3, 0, 0]
    logits, p, seq_lens, page_table, plan = _inputs(pool_lens, tails, kind, pools)

    out = torch.empty(len(pool_lens), OUT_COLS, dtype=torch.int32, device="cuda")
    topk_transform_kpool_v2(
        scores=logits,
        pool_lens=p,
        out=out,
        pool_size=POOL,
        metadata=plan,
        token_seq_lens=seq_lens,
        page_table=page_table,
    )
    ref_table, ref_lens = pad_trtllm_nope_sparse_page_table(out, PAD_COLS)

    table = torch.full_like(ref_table, 12345)
    lens = torch.full_like(ref_lens, -7)
    topk_transform_kpool_lens_v2(
        scores=logits,
        pool_lens=p,
        out=table[:, :OUT_COLS],
        pool_size=POOL,
        metadata=plan,
        lens=lens,
        pad_cols=PAD_COLS,
        token_seq_lens=seq_lens,
        page_table=page_table,
    )

    assert torch.equal(lens, ref_lens)
    assert torch.equal(table[:, OUT_COLS:], ref_table[:, OUT_COLS:])
    assert torch.equal(
        _selection_keys(table, logits, p), _selection_keys(ref_table, logits, p)
    )
    if kind == "rand":
        assert torch.equal(table.sort(dim=1).values, ref_table.sort(dim=1).values)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
