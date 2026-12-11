"""The SM90 MiniMax-M3.1 fp8 prefill selection must select what the generic path selects.

``_score_select`` (index scores, per-row top-16, per-tile unions) replaces the
generic indexer + top-k for one config (1 index head, 128-token pages, top-16,
local 1) with a float8_e4m3fn index-K cache at unit scale. Index tensors sit on an
integer grid (exact in e4m3), so every block score is exact in fp32 and the top-16
is unique except on exact boundary ties; tied rows are excluded, every other row
must match block for block. Each tile's union must be exactly the blocks its rows
selected, with each row's bit set.
"""

import math

import pytest
import torch

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    _union_tile_fp8_sm90_kernels as fp8_prefill_kernels,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    SCRATCH_DTYPES,
    UnionTileFp8Scratch,
    _score_select,
    union_tile_fp8_capacity,
    union_tile_fp8_plan,
    union_tile_fp8_precompile,
)
from sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse import (
    minimax_sparse_prefill,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

BLOCK, TOPK, HQ, D, G = 128, 16, 8, 128, 8
UCAP = G * TOPK
FP8 = torch.float8_e4m3fn

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the kernels are SM90-only",
)


def _pool(gen, lengths):
    """Shuffled 128-token pages per request; page 0 is reserved for graph padding."""
    pages = [math.ceil(n / BLOCK) for n in lengths]
    num_pages = sum(pages) + 1
    width = BLOCK * (max(pages) + 1)
    perm = torch.randperm(num_pages - 1, generator=gen, device="cuda") + 1
    r2t = torch.zeros((len(lengths) + 1, width), dtype=torch.int32, device="cuda")
    r2t[0, :BLOCK] = torch.arange(BLOCK, device="cuda", dtype=torch.int32)
    off = 0
    for b, n in enumerate(pages):
        tok = torch.arange(n * BLOCK, device="cuda")
        r2t[b + 1, : n * BLOCK] = (perm[off + tok // BLOCK] * BLOCK + tok % BLOCK).int()
        off += n
    S = num_pages * BLOCK
    k = torch.randn((S, 1, D), generator=gen, device="cuda").bfloat16()
    v = torch.randn((S, 1, D), generator=gen, device="cuda").bfloat16()
    idx_k = (
        torch.randint(-15, 16, (S, 1, D), generator=gen, device="cuda") * 0.25
    ).bfloat16()
    return r2t, k, v, idx_k


def _queries(gen, rows):
    std = torch.linspace(1.0, 3.5, HQ, device="cuda")[None, :, None]
    q = (torch.randn((rows, HQ, D), generator=gen, device="cuda") * std).bfloat16()
    idx_q = (
        torch.randint(-15, 16, (rows, 1, D), generator=gen, device="cuda") * 0.125
    ).bfloat16()
    return q, idx_q


def _block_scores(idx_q, idx_k_tokens, lens):
    """Exact non-local block scores per row (-inf for the local block and beyond)."""
    n = idx_k_tokens.shape[0]
    nblk = math.ceil(n / BLOCK)
    s = idx_q.double() @ idx_k_tokens.double().t()
    s.masked_fill_(torch.arange(n, device="cuda")[None, :] >= lens[:, None], -math.inf)
    s = torch.nn.functional.pad(s, (0, nblk * BLOCK - n), value=-math.inf)
    s = s.view(s.shape[0], nblk, BLOCK).amax(-1)
    # both kernels rank a NaN score at -1e30, below every finite score here
    s = torch.where(s.isnan(), -1.0e30, s)
    nb = (lens + BLOCK - 1) // BLOCK
    s.masked_fill_(
        torch.arange(nblk, device="cuda")[None, :] >= (nb - 1)[:, None], -math.inf
    )
    return s


def _boundary_ties(idx_q, idx_k_tokens, lens):
    """Rows whose 15th and 16th best non-local block scores are exactly equal."""
    s = _block_scores(idx_q, idx_k_tokens, lens)
    if s.shape[1] <= TOPK:
        return torch.zeros_like(lens, dtype=torch.bool)
    nb = (lens + BLOCK - 1) // BLOCK
    top = s.sort(dim=1, descending=True).values
    return (nb > TOPK) & (top[:, TOPK - 2] == top[:, TOPK - 1])


def _assert_top_scores(topk_rows, scores):
    """Each row (> 16 blocks) selects TOPK - 1 non-local blocks scoring at least as
    high as every non-local block it left out, whether or not the boundary ties."""
    for row, (sel, s) in enumerate(zip(topk_rows.tolist(), scores)):
        finite = s.isfinite()
        if int(finite.sum()) < TOPK:
            continue
        picked = torch.zeros_like(finite)
        picked[[b for b in sel if 0 <= b < s.numel() and finite[b]]] = True
        assert int(picked.sum()) == TOPK - 1, f"row {row}"
        assert s[picked].min() >= s[finite & ~picked].max(), f"row {row}"


def _to_fp8(t):
    """The production store: bf16 -> e4m3, round to nearest even, saturate to 448."""
    return t.float().clamp(-448.0, 448.0).to(FP8)


def _fp8_caches(meta):
    out = dict(meta)
    for key in ("k_cache", "v_cache", "idx_k_cache"):
        out[key] = _to_fp8(meta[key])
    return out


def _num_sms():
    return torch.cuda.get_device_properties(0).multi_processor_count


def _scratch(max_tokens, max_ctx):
    caps = union_tile_fp8_capacity(max_tokens=max_tokens, max_seqlen_k=max_ctx)
    # all-zero: the select bitmaps and counters must start zeroed
    return UnionTileFp8Scratch(
        *(
            torch.zeros(max(n, 1), dtype=t, device="cuda")
            for n, t in zip(caps, SCRATCH_DTYPES)
        ),
        caps=caps,
    )


def _prefill_case(extend, prefix, nan_block=None):
    gen = torch.Generator(device="cuda").manual_seed(sum(extend) * 7 + sum(prefix))
    lengths = [p + e for p, e in zip(prefix, extend)]
    r2t, k, v, idx_k = _pool(gen, lengths)
    if nan_block is not None:
        # A NaN index block ranks below every finite block, as in the bitonic top-k.
        b, blk = nan_block
        idx_k[r2t[b + 1, blk * BLOCK : (blk + 1) * BLOCK].long()] = float("nan")
    T = sum(extend)
    q, idx_q = _queries(gen, T)
    cu = torch.zeros(len(extend) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(extend, device="cuda").cumsum(0)
    meta = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        sink=None,
        idx_q=idx_q,
        idx_k_cache=idx_k,
        idx_v_cache=None,
        idx_sink=None,
        req_to_token=r2t,
        slot_ids=torch.arange(1, len(extend) + 1, device="cuda"),
        cu_seqlens=cu,
        seq_lens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        prefix_lens=torch.tensor(prefix, dtype=torch.int32, device="cuda"),
        max_seqlen_q=max(extend),
        max_seqlen_k=max(lengths),
        block_size_q=1,
        block_size_k=BLOCK,
        topk=TOPK,
        init_blocks=0,
        local_blocks=1,
        disable_index_value=True,
        return_topk_idx=True,
        page_size=BLOCK,
        seqlens_cpu=list(extend),
    )
    tied = []
    for b, (p, e) in enumerate(zip(prefix, extend)):
        n = p + e
        lens = torch.arange(p + 1, n + 1, device="cuda")
        rows = slice(int(cu[b]), int(cu[b + 1]))
        tied.append(
            _boundary_ties(idx_q[rows, 0], idx_k[r2t[b + 1, :n].long(), 0], lens)
        )
    return meta, torch.cat(tied)


def _select(meta, scratch):
    T = meta["idx_q"].shape[0]
    plan = union_tile_fp8_plan(
        num_tokens=T,
        batch=meta["cu_seqlens"].shape[0] - 1,
        max_seqlen_q=meta["max_seqlen_q"],
        max_seqlen_k=meta["max_seqlen_k"],
    )
    assert plan is not None
    assert all(n <= cap for n, cap in zip(plan.numels, scratch.caps))
    topk = torch.empty((1, T, TOPK), dtype=torch.int32, device="cuda")
    _score_select(
        plan=plan,
        idx_q=meta["idx_q"],
        idx_k_cache=meta["idx_k_cache"],
        r2t=meta["req_to_token"],
        cu=meta["cu_seqlens"],
        seq_lens=meta["seq_lens"],
        prefix_lens=meta["prefix_lens"],
        slot_ids=meta["slot_ids"],
        topk_idx=topk,
        scratch=scratch,
        max_seqlen_q=meta["max_seqlen_q"],
        num_sms=_num_sms(),
        pdl=is_arch_support_pdl(),
    )
    return topk


def _assert_unions(scratch, topk, cu):
    """Ragged tile t of request b holds G rows; its union is the ascending set of the
    blocks they selected, bit r of a block's mask set when row r selected it."""
    topk, cu = topk[0].tolist(), cu.tolist()
    uid, umem, ucnt = scratch.uid.tolist(), scratch.umem.tolist(), scratch.ucnt.tolist()
    tile = 0
    for b in range(len(cu) - 1):
        for t0 in range(cu[b], cu[b + 1], G):
            mem = {}
            for r in range(t0, min(t0 + G, cu[b + 1])):
                for blk in topk[r]:
                    if blk >= 0:
                        mem[blk] = mem.get(blk, 0) | (1 << (r - t0))
            n, base = ucnt[tile], tile * UCAP
            assert n == len(mem), f"tile {tile}"
            assert uid[base : base + n] == sorted(mem), f"tile {tile}"
            assert umem[base : base + n] == [mem[k] for k in sorted(mem)], (
                f"tile {tile}"
            )
            tile += 1


@requires_sm90
@pytest.mark.parametrize(
    "extend,prefix",
    [
        ([1500, 700, 900], [0, 2560, 512]),
        ([3000], [0]),
        # mixed batches: radix-hit follow-ups next to a long fresh chunk (ragged tiles)
        ([64] * 8 + [7168], [4096] * 8 + [0]),
        # 45 short requests (one ragged tile each)
        ([17] * 45, [4000] * 45),
        ([1100], [40000]),
        # >= 1024 blocks: the separate union pass
        ([1237], [140000 - 1237]),
    ],
)
def test_fp8_select_matches_generic_topk(extend, prefix):
    meta, tied = _prefill_case(extend, prefix)
    meta = _fp8_caches(meta)
    scratch = _scratch(8192, 140000)
    _, _, topk_generic = minimax_sparse_prefill(**meta)
    topk = _select(meta, scratch)
    ok = ~tied
    assert ok.float().mean() > 0.5, "too few tie-free rows to be meaningful"
    torch.testing.assert_close(topk[0][ok], topk_generic[0][ok], rtol=0, atol=0)
    _assert_unions(scratch, topk, meta["cu_seqlens"])
    # the select restores its all-zero bitmaps and counters
    assert not scratch.select_zero.any()


@requires_sm90
def test_fp8_select_nan_index_block_ranks_last():
    """A NaN index block ranks below every finite block, as in the bitonic top-k."""
    meta, tied = _prefill_case([1237], [4096], nan_block=(0, 5))
    meta = _fp8_caches(meta)
    _, _, topk_generic = minimax_sparse_prefill(**meta)
    topk = _select(meta, _scratch(8192, 8192))
    ok = ~tied
    torch.testing.assert_close(topk[0][ok], topk_generic[0][ok], rtol=0, atol=0)


@requires_sm90
def test_fp8_select_keeps_blocks_above_a_boundary_tie():
    """Blocks 0-14 tie and block 15 scores higher: block 15 is kept, and the
    remaining slots go to the lowest-index tied blocks."""
    meta, _ = _prefill_case([64], [2496])
    r2t, idx_k = meta["req_to_token"], meta["idx_k_cache"]
    tokens = r2t[1, :2560].long()
    idx_k[tokens] = 0
    unit = torch.zeros(D, device="cuda")
    unit[0] = 1.0
    for blk, scale in [
        *((b, 1.0) for b in range(15)),
        (15, 2.0),
        (16, 0.5),
        (17, 0.5),
        (18, 0.5),
    ]:
        idx_k[tokens[blk * BLOCK], 0] = (unit * scale).bfloat16()
    meta["idx_q"] = (unit * 0.125).expand(64, 1, D).bfloat16().contiguous()
    meta = _fp8_caches(meta)
    topk = _select(meta, _scratch(8192, 8192))
    expected = sorted([*range(14), 15, 19])
    for row in topk[0].tolist():
        assert sorted(b for b in row if b >= 0) == expected


@requires_sm90
def test_fp8_select_picks_top_scores_on_tied_rows():
    """Coarse index values make many boundary ties; tied rows still pick a top-15."""
    meta, tied = _prefill_case([1500], [2560])
    meta["idx_q"] = (meta["idx_q"] * 8).round().clamp(-2, 2).bfloat16() * 0.125
    k = meta["idx_k_cache"]
    meta["idx_k_cache"] = (k * 4).round().clamp(-1, 1).bfloat16() * 0.25
    lens = torch.arange(2561, 4061, device="cuda")
    tokens = meta["req_to_token"][1, :4060].long()
    scores = _block_scores(meta["idx_q"][:, 0], meta["idx_k_cache"][tokens, 0], lens)
    meta = _fp8_caches(meta)
    topk = _select(meta, _scratch(8192, 8192))
    top = scores.sort(dim=1, descending=True).values
    assert (top[:, TOPK - 2] == top[:, TOPK - 1]).float().mean() > 0.3
    _assert_top_scores(topk[0], scores)


@pytest.mark.parametrize(
    "extend,prefix", [([1000], [0]), ([300, 5, 700], [0, 100, 0]), ([8], [2040])]
)
def test_fp8_select_has_no_plan_without_a_selection(extend, prefix):
    """Every row with <= 16 blocks selects all of them: no selection to launch."""
    plan = union_tile_fp8_plan(
        num_tokens=sum(extend),
        batch=len(extend),
        max_seqlen_q=max(extend),
        max_seqlen_k=max(p + e for p, e in zip(prefix, extend)),
    )
    assert plan is None


def _no_compile_batches(max_tokens, max_ctx):
    """(extends, prefixes): every block bucket and tail (one 8-token row per context
    length in blocks, on and off page boundaries), the TMA idx_q load, mixed batches
    and the separate union pass."""
    yield [3000], [0]
    yield [8192], [0]
    yield [64] * 8 + [7168], [4096] * 8 + [0]
    yield [1237], [max_ctx - 1237]
    for nblk in range(TOPK + 1, -(-max_ctx // BLOCK) + 1):
        ctx = min(nblk * BLOCK - nblk % 7, max_ctx)
        yield [8], [ctx - 8]


@requires_sm90
def test_fp8_select_compiles_nothing_after_precompile():
    """``union_tile_fp8_precompile`` compiles every selection variant: calls across
    every block bucket afterwards compile nothing."""
    max_tokens, max_ctx = 8192, 140000
    gen = torch.Generator(device="cuda").manual_seed(5)
    scratch = _scratch(max_tokens, max_ctx)
    r2t = torch.arange(max_ctx, dtype=torch.int32, device="cuda").repeat(45, 1)
    assert union_tile_fp8_precompile(
        req_to_token=r2t, scratch=scratch, max_seqlen_k=max_ctx
    )
    jit = [
        getattr(fp8_prefill_kernels, n)
        for n in dir(fp8_prefill_kernels)
        if n.endswith("_kernel")
    ]

    def compiled():  # entries of Triton's per-device kernel caches
        return sum(len(c[0]) for k in jit for c in k.device_caches.values())

    before = compiled()
    idx_k = _to_fp8(torch.randn((max_ctx, 1, D), generator=gen, device="cuda"))
    _, idx_q = _queries(gen, max_tokens)
    for extend, prefix in _no_compile_batches(max_tokens, max_ctx):
        seq = [p + e for p, e in zip(prefix, extend)]
        meta = dict(
            idx_q=idx_q[: sum(extend)],
            idx_k_cache=idx_k,
            req_to_token=r2t,
            slot_ids=torch.arange(len(extend), device="cuda") % r2t.shape[0],
            cu_seqlens=torch.tensor([0] + extend, device="cuda").cumsum(0).int(),
            seq_lens=torch.tensor(seq, dtype=torch.int32, device="cuda"),
            prefix_lens=torch.tensor(prefix, dtype=torch.int32, device="cuda"),
            max_seqlen_q=max(extend),
            max_seqlen_k=max(seq),
        )
        _select(meta, scratch)
    torch.cuda.synchronize()
    assert compiled() == before


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
