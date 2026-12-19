"""gfx942 prefill index scoring must select exactly the blocks the generic kernel does."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.minimax_sparse.common.utils import get_cu_seqblocks
from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    flash_with_topk_idx as indexer,
)
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
BLOCK = 128
TOPK = 16
# (prefix, new tokens) per request. The second has the longer context,
# so scoring it with the first one's lengths or slots changes its top-k.
TWO_REQUESTS = [(3000, 700), (5000, 300)]

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942_supported()),
    reason="gfx942-only prefill paths",
)


def _topk(
    reqs: list[tuple[int, int]],
    k_dtype: torch.dtype,
    page_size: int = 1,
    forced: tuple[int, int] = (1, 2),
    num_heads: int = 1,
) -> torch.Tensor:
    init_blocks, local_blocks = forced
    q_lens = [q_len for _, q_len in reqs]
    seq_lens = [prefix + q_len for prefix, q_len in reqs]
    torch.manual_seed(0)
    # Each request owns a contiguous run of slots;
    # rows are stored in reverse order, so slot_ids is not the identity.
    rows = list(reversed(range(len(reqs))))
    req_to_token = torch.zeros(
        len(reqs), max(seq_lens), device=DEVICE, dtype=torch.int32
    )
    next_slot = 1
    for row, seq_len in zip(rows, seq_lens):
        req_to_token[row, :seq_len] = torch.arange(
            next_slot, next_slot + seq_len, device=DEVICE, dtype=torch.int32
        )
        next_slot += seq_len + BLOCK
    idx_k = (torch.randn(next_slot + BLOCK, num_heads, 128, device=DEVICE) * 0.5).to(
        k_dtype
    )
    idx_q = torch.randn(
        sum(q_lens), num_heads, 128, device=DEVICE, dtype=torch.bfloat16
    )
    cu = torch.tensor([0, *q_lens], device=DEVICE).cumsum(0).to(torch.int32)
    cu_b, max_b, all_b, *_ = get_cu_seqblocks(
        cu_seqlens=cu,
        max_seqlen=max(q_lens),
        block_size_q=1,
        block_size_k=BLOCK,
        seqlens_cpu=q_lens,
    )
    _, topk = indexer.flash_prefill_with_topk_index(
        q=idx_q,
        k_cache=idx_k,
        v_cache=None,
        sink=None,
        req_to_token=req_to_token,
        slot_ids=torch.tensor(rows, device=DEVICE, dtype=torch.int64),
        cu_seqlens=cu,
        seq_lens=torch.tensor(seq_lens, device=DEVICE, dtype=torch.int32),
        prefix_lens=torch.tensor(
            [prefix for prefix, _ in reqs], device=DEVICE, dtype=torch.int32
        ),
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(seq_lens),
        block_size_q=1,
        block_size_k=BLOCK,
        topk=TOPK,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        score_type="max",
        disable_index_value=True,
        cu_seqblocks_q=cu_b,
        max_seqblock_q=max_b,
        all_seqblock_q=all_b,
        q_scale=1.0,
        k_scale=1.0,
        page_size=page_size,
    )
    return topk


@pytest.mark.parametrize("k_dtype", [torch.bfloat16, torch.float8_e4m3fnuz])
@pytest.mark.parametrize(
    "reqs,num_heads,num_splits,forced",
    [
        ([(20000, 300)], 1, 19, (1, 2)),
        ([(128 * 40 + 7, 1500)], 1, 7, (1, 2)),  # splits of unequal block counts
        ([(3000, 1000)], 1, 64, (0, 0)),  # more splits than blocks
        ([(70000, 64)], 1, 257, (1, 2)),
        (TWO_REQUESTS, 2, 7, (1, 2)),
    ],
)
def test_split_context_scoring_selects_the_same_blocks(
    monkeypatch, k_dtype, reqs, num_heads, num_splits, forced
):
    """Splitting a query tile's context across programs must not change a top-k:
    each block is scored by exactly one program."""
    asked = []
    monkeypatch.setattr(
        indexer, "_score_only_splits", lambda **kw: asked.append(kw) or num_splits
    )
    split = _topk(reqs, k_dtype, forced=forced, num_heads=num_heads)
    monkeypatch.setattr(indexer, "_score_only_splits", lambda **kw: 1)
    unsplit = _topk(reqs, k_dtype, forced=forced, num_heads=num_heads)
    assert asked, "gfx942 did not dispatch to the score-only kernel"
    assert torch.equal(split, unsplit)


# page_size 128 takes the kernel's one-slot-load-per-page path, 1 the per-token one.
@pytest.mark.parametrize("page_size", [1, BLOCK])
@pytest.mark.parametrize("k_dtype", [torch.bfloat16, torch.float8_e4m3fnuz])
@pytest.mark.parametrize(
    "reqs,num_heads,forced",
    [
        ([(20000, 300)], 1, (1, 2)),
        ([(128 * 40 + 7, 1500)], 1, (1, 2)),
        ([(0, 4096)], 1, (1, 2)),
        ([(70000, 64)], 1, (1, 2)),
        # No forced blocks, so the causal mask on a query's own block decides its rank.
        ([(3000, 1000)], 1, (0, 0)),
        # A context shorter than the split heuristic's block floor.
        ([(0, 300)], 1, (0, 0)),
        (TWO_REQUESTS, 2, (0, 0)),
    ],
)
def test_score_only_indexer_matches_the_generic_kernel(
    monkeypatch, page_size, k_dtype, reqs, num_heads, forced
):
    """On gfx942 score-only layers run the score-only kernel,
    which must emit exactly the ids of the generic score kernel."""
    choose_splits = indexer._score_only_splits
    asked = []
    monkeypatch.setattr(
        indexer,
        "_score_only_splits",
        lambda **kw: asked.append(kw) or choose_splits(**kw),
    )
    shape = dict(page_size=page_size, forced=forced, num_heads=num_heads)
    score_only = _topk(reqs, k_dtype, **shape)
    monkeypatch.setattr(indexer, "is_gfx942_supported", lambda: False)
    generic = _topk(reqs, k_dtype, **shape)
    assert len(asked) == 1, "only the gfx942 arm may take the score-only kernel"
    assert torch.equal(score_only, generic)


def test_split_count_stays_one_when_query_tiles_exceed_the_program_target():
    """A split count of zero would launch no program and leave every score at -inf."""
    splits = indexer._score_only_splits(
        max_seqlen_q=32768,
        max_seqlen_k=400000,
        programs_per_tile=16,
        block_size_k=BLOCK,
    )
    assert splits == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
