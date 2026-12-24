"""Correctness tests for the MiniMax-M3 single-stage radix-select decode topk.

The kernel selects, per (head, batch) row, the indices of the ``topk`` largest
block scores among the row's first ``num_blocks = ceil(seq_len / block_size)``
entries, front-packing valid block ids and ``-1``-padding the tail. This mirrors
the consumer ``_gqa_share_sparse_decode_kernel`` contract.
"""

import pytest
import torch

from sglang.kernels.ops.attention.minimax_decode_topk import (
    _jit_module,
    minimax_decode_topk,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _ref(score, seq_lens, block_size, topk):
    H, B, S = score.shape
    out = torch.full((H, B, topk), -1, dtype=torch.int32, device=score.device)
    for h in range(H):
        for b in range(B):
            sl = int(seq_lens[b])
            nb = min((sl + block_size - 1) // block_size, S)
            if nb <= topk:
                for i in range(nb):
                    out[h, b, i] = i
                continue
            keff = min(topk, nb)
            _, idx = torch.topk(score[h, b, :nb], keff)
            out[h, b, :keff] = idx.to(torch.int32)
    return out


def _selected_scores_sorted(score, out):
    """Per-row sorted-desc multiset of the scores the kernel selected (tie-robust)."""
    H, B, _ = score.shape
    rows = []
    for h in range(H):
        for b in range(B):
            sel = out[h, b]
            sel = sel[sel >= 0].long()
            assert len(sel.unique()) == len(sel), f"duplicate idx h{h} b{b}: {sel}"
            rows.append(torch.sort(score[h, b, sel], descending=True).values)
    return rows


def _check_contract(out, seq_lens, block_size, topk, S):
    H, B, _ = out.shape
    for h in range(H):
        for b in range(B):
            o = out[h, b]
            nvalid = int((o >= 0).sum())
            # valid entries are front-packed, -1 after
            assert torch.all(o[:nvalid] >= 0) and torch.all(o[nvalid:] == -1), o
            nb = min((int(seq_lens[b]) + block_size - 1) // block_size, S)
            assert nvalid == min(topk, nb)
            assert torch.all(o[:nvalid] < nb)


@pytest.mark.parametrize("dtype_sl", [torch.int32, torch.int64])
@pytest.mark.parametrize("H", [2])
@pytest.mark.parametrize("B", [1, 32])
@pytest.mark.parametrize("topk", [16, 32, 64])
@pytest.mark.parametrize("max_ctx", [4096, 131072, 524288, 2097152])
def test_decode_topk_distinct(dtype_sl, H, B, topk, max_ctx):
    torch.manual_seed(1234)
    block_size = 128
    S = (max_ctx + block_size - 1) // block_size
    # distinct scores per row -> exact index-set match against torch.topk
    score = torch.empty(H, B, S, dtype=torch.float32, device="cuda")
    for h in range(H):
        for b in range(B):
            score[h, b] = torch.randperm(S, device="cuda").float() + torch.rand(
                1, device="cuda"
            )
    seq_lens = torch.randint(1, max_ctx + 1, (B,), device="cuda", dtype=dtype_sl)

    out = minimax_decode_topk(score, seq_lens, block_size, topk)
    ref = _ref(score, seq_lens, block_size, topk)
    _check_contract(out, seq_lens, block_size, topk, S)
    # exact index-set equality (distinct scores)
    for h in range(H):
        for b in range(B):
            assert set(out[h, b][out[h, b] >= 0].tolist()) == set(
                ref[h, b][ref[h, b] >= 0].tolist()
            )


@pytest.mark.parametrize("kind", ["ties", "negative", "neg_inf_padding", "all_equal"])
def test_decode_topk_adversarial(kind):
    torch.manual_seed(7)
    block_size = 128
    H, B, S, topk = 1, 6, 1024, 16
    if kind == "ties":
        score = torch.randint(0, 4, (H, B, S), device="cuda").float()
    elif kind == "negative":
        score = -torch.rand(H, B, S, device="cuda") * 1000 - 1.0
    elif kind == "neg_inf_padding":
        score = torch.randn(H, B, S, device="cuda")
        score[:, :, ::7] = float("-inf")  # scattered -inf in valid range
    else:  # all_equal
        score = torch.full((H, B, S), 3.14, dtype=torch.float32, device="cuda")
    seq_lens = torch.randint(1, S * block_size, (B,), device="cuda", dtype=torch.int32)

    out = minimax_decode_topk(score, seq_lens, block_size, topk)
    ref = _ref(score, seq_lens, block_size, topk)
    _check_contract(out, seq_lens, block_size, topk, S)
    # tie-robust: the multiset of selected scores must match torch.topk's
    for a, b in zip(
        _selected_scores_sorted(score, out), _selected_scores_sorted(score, ref)
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("early_release", [False, True])
@pytest.mark.parametrize("nb", [300, 512, 2000, 3000, 9000])
@pytest.mark.parametrize("levels", [2, 4, 1])
def test_decode_topk_ties_pick_lowest_ids(nb, levels, early_release):
    """Exactly equal scores are broken by block id (lower id wins), the same rule as
    the small-row path, so repeated calls select the same blocks: one-element-per-
    thread rows (nb <= 512) and register-bucket rows (nb > 512). The early-release
    instantiation (PDL trigger moved, same selection) must select identically."""
    torch.manual_seed(nb + levels)
    block_size = 128
    H, B, topk = 2, 3, 16
    score = torch.randint(0, levels, (H, B, nb), device="cuda").float()
    seq_lens = torch.full((B,), nb * block_size, device="cuda", dtype=torch.int32)
    # reference: order by (score desc, id asc), keep topk, emit ascending
    want = torch.sort(
        torch.argsort(-score, dim=-1, stable=True)[..., :topk], dim=-1
    ).values.to(torch.int32)
    kw = dict(early_release=early_release)
    first = minimax_decode_topk(score, seq_lens, block_size, topk, **kw)
    assert torch.equal(first, want), (first, want)
    for _ in range(20):
        assert torch.equal(
            minimax_decode_topk(score, seq_lens, block_size, topk, **kw), first
        )


@pytest.mark.parametrize("early_release", [False, True])
@pytest.mark.parametrize("seq_len", [1, 128, 129, 2048, 2049])
def test_decode_topk_small_num_blocks(seq_len, early_release):
    # num_blocks around / below topk -> naive identity path and boundary.
    block_size = 128
    H, B, S, topk = 1, 1, 64, 16
    score = torch.randn(H, B, S, dtype=torch.float32, device="cuda")
    seq_lens = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
    out = minimax_decode_topk(
        score, seq_lens, block_size, topk, early_release=early_release
    )
    _check_contract(out, seq_lens, block_size, topk, S)
    nb = min((seq_len + block_size - 1) // block_size, S)
    if nb <= topk:
        assert out[0, 0, :nb].tolist() == list(range(nb))


@pytest.mark.parametrize("S", [4096, 4097, 8192, 8193, 16384])
def test_decode_topk_register_buckets(S):
    """Cover both sides of every register-bucket boundary.

    On CUDA the radix path is instantiated per bucket (4096 / 8192 / 16384 rows),
    so a row one past a bucket selects the next instantiation. The other cases only
    reach the 4096 and 16384 buckets, and only at their exact capacities.
    """
    block_size, topk = 128, 16
    H, B = 1, 1
    torch.manual_seed(S)
    score = torch.randn(H, B, S, dtype=torch.float32, device="cuda")
    seq_lens = torch.tensor([S * block_size], device="cuda", dtype=torch.int32)

    out = minimax_decode_topk(score, seq_lens, block_size, topk)
    _check_contract(out, seq_lens, block_size, topk, S)
    # Tie-robust: compare the selected scores, not the indices.
    for got, want in zip(
        _selected_scores_sorted(score, out),
        _selected_scores_sorted(score, _ref(score, seq_lens, block_size, topk)),
    ):
        torch.testing.assert_close(got, want)
    sel = out[0, 0]
    sel = sel[sel >= 0]
    assert torch.equal(sel, torch.sort(sel).values), f"not ascending: {sel}"


@pytest.mark.skipif(torch.version.hip is None, reason="ROCm packed-key selection")
@pytest.mark.parametrize("topk", [1, 16, 64])
def test_decode_topk_wave_boundaries(topk):
    # Test two registers per lane, a partial last wave and a histogram
    # whose winning bucket straddles the staging capacity.
    lengths = [0, 1, 63, 64, 65, 127, 128, 129, 1025, 4096, 16384]
    ids = torch.arange(max(lengths), device="cuda")
    nonfinite = torch.where(ids % 3 == 1, torch.nan, -torch.inf)
    scores = torch.stack(
        (
            nonfinite,
            torch.where(ids % 5 == 0, torch.inf, -torch.inf),
            (ids % 17).float() - 10,
            torch.where(ids % 129 == 0, 1e20, 1e-30),
        )
    )
    scores = scores[:, None, :].expand(-1, len(lengths), -1).contiguous()
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int64) * 128
    actual = minimax_decode_topk(scores, lens, 128, topk)
    expected = torch.full_like(actual, -1)
    clean = scores.masked_fill(scores.isnan(), -torch.inf)
    for row, n in enumerate(lengths):
        keep = min(n, topk)
        ranked = clean[:, row, :n].argsort(dim=-1, descending=True, stable=True)
        expected[:, row, :keep] = ranked[:, :keep].sort(dim=-1).values.int()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_decode_topk_rejects_over_cap():
    """Above the largest bucket both the wrapper and the kernel must raise.

    The CUDA launcher sends every row past 8192 blocks to the 16384 bucket, so the
    kernel's own cap check is what keeps a direct caller from silently selecting
    from the first 16384 blocks; the wrapper asserts the same bound first.
    """
    block_size, topk = 128, 16
    S = 16385
    score = torch.randn(1, 1, S, dtype=torch.float32, device="cuda")
    seq_lens = torch.tensor([S * block_size], device="cuda", dtype=torch.int32)
    with pytest.raises(AssertionError, match="exceeds kMaxNumBlocks"):
        minimax_decode_topk(score, seq_lens, block_size, topk)
    out = torch.empty(1, 1, topk, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="exceeds kMaxNumBlocks"):
        _jit_module(seq_lens.dtype).minimax_decode_topk(
            score, seq_lens, out, block_size, topk
        )


def test_decode_topk_out_param():
    block_size = 128
    H, B, S, topk = 1, 4, 1024, 16
    score = torch.randn(H, B, S, dtype=torch.float32, device="cuda")
    seq_lens = torch.full((B,), 100000, device="cuda", dtype=torch.int32)
    out = torch.empty((H, B, topk), dtype=torch.int32, device="cuda")
    res = minimax_decode_topk(score, seq_lens, block_size, topk, out=out)
    assert res is out


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
