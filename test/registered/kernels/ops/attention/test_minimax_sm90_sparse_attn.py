"""The SM90 MiniMax-M3.1 sparse kernels must select what the generic path selects.

The fused prefill and the grouped verify replace the generic indexer + top-k +
sparse attention for one config (attention TP8 or TP4: 8 or 16 Q heads, 1 KV head, 1 index head,
128-token pages, top-16, local 1) with float8_e4m3fn KV + index K at unit scales.
Index tensors sit on an integer grid (exact in e4m3), so every block score is
exact in fp32 and the top-16 is unique except on exact boundary ties; tied rows
are excluded, every other row must match block for block. Outputs are held to the
kernels' contract bound (atol 8e-3, rtol 1.6e-2) against an fp32 attention over
the generic path's selection.
"""

import math

import pytest
import torch

from sglang.kernels.ops.attention.minimax_sparse.decode import (
    grouped_verify_fp8_sm90 as fp8_verify_kernels,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
    flash_decode_with_topk_idx,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.grouped_verify_fp8_sm90 import (
    grouped_verify_sparse_decode_fp8_sm90,
)
from sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse import (
    flash_decode_with_gqa_share_sparse,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    _union_tile_fp8_sm90_kernels as fp8_prefill_kernels,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    flash_prefill_union_tile_fp8_sm90,
    union_tile_fp8_plan,
)
from sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse import (
    minimax_sparse_decode,
    minimax_sparse_prefill,
)
from sglang.srt.layers.attention.minimax_sparse_ops.sm90_sparse_attn import (
    Sm90Fp8PrefillWorkspace,
    Sm90VerifyWorkspace,
    resolve_sm90_sparse_attn,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=195, stage="base-b-kernel-unit", runner_config="1-gpu-large")

BLOCK, TOPK, HQ, D, NUM_DRAFT = 128, 16, 8, 128, 8
# Each kernel is within atol 8e-3 / rtol 1.6e-2 of an fp32 reference (the kernels'
# contract bound); two of them compared against each other can differ by the sum.
REF_ATOL, REF_RTOL = 8.0e-3, 1.6e-2
ATOL, RTOL = 2 * REF_ATOL, 2 * REF_RTOL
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


def _queries(gen, rows, hq=HQ):
    std = torch.linspace(1.0, 3.5, hq, device="cuda")[None, :, None]
    q = (torch.randn((rows, hq, D), generator=gen, device="cuda") * std).bfloat16()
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


def _sparse_attention_ref(q, k, v, r2t, slot_ids, row_lens, topk, sm_scale):
    """fp32 attention of each row over its selected blocks, causal to its length."""
    rows = q.shape[0]
    out = torch.empty((rows, q.shape[1], D), dtype=torch.float32, device="cuda")
    tok = torch.arange(BLOCK, device="cuda")
    for r0 in range(0, rows, 256):
        r = slice(r0, min(r0 + 256, rows))
        blk = topk[r].long()  # [n, 16], -1 tail
        pos = (blk.clamp(min=0)[:, :, None] * BLOCK + tok).reshape(blk.shape[0], -1)
        ok = (blk >= 0).repeat_interleave(BLOCK, dim=1) & (pos < row_lens[r, None])
        slots = r2t[slot_ids[r].long()[:, None], pos.clamp(max=r2t.shape[1] - 1)].long()
        kk = k[slots, 0].float()  # [n, 2048, 128]
        vv = v[slots, 0].float()
        s = torch.einsum("nhd,ntd->nht", q[r].float(), kk) * sm_scale
        s = s.masked_fill(~ok[:, None, :], float("-inf"))
        out[r] = torch.einsum("nht,ntd->nhd", torch.softmax(s, dim=-1), vv)
    return out


def _assert_fp8_match(o, topk, topk_generic, o_ref, tied):
    ok = ~tied
    assert ok.float().mean() > 0.5, "too few tie-free rows to be meaningful"
    torch.testing.assert_close(
        topk.reshape(-1, TOPK)[ok],
        topk_generic.reshape(-1, TOPK)[ok],
        rtol=0,
        atol=0,
    )
    assert torch.isfinite(o).all()
    torch.testing.assert_close(o[ok].float(), o_ref[ok], atol=REF_ATOL, rtol=REF_RTOL)


def _prefill_row_meta(meta):
    """Per-token (slot id, causal length) of a prefill batch."""
    cu = meta["cu_seqlens"].tolist()
    slot_rows, lens = [], []
    for b in range(len(cu) - 1):
        n = cu[b + 1] - cu[b]
        p = int(meta["prefix_lens"][b])
        slot_rows.append(meta["slot_ids"][b].repeat(n))
        lens.append(torch.arange(p + 1, p + n + 1, device="cuda"))
    return torch.cat(slot_rows), torch.cat(lens)


def _num_sms():
    return torch.cuda.get_device_properties(0).multi_processor_count


# ---------------------------------------------------------------- prefill


def _prefill_case(extend, prefix, nan_block=None, hq=HQ):
    gen = torch.Generator(device="cuda").manual_seed(sum(extend) * 7 + sum(prefix))
    lengths = [p + e for p, e in zip(prefix, extend)]
    r2t, k, v, idx_k = _pool(gen, lengths)
    if nan_block is not None:
        # A NaN index block ranks below every finite block, as in the bitonic top-k.
        b, blk = nan_block
        idx_k[r2t[b + 1, blk * BLOCK : (blk + 1) * BLOCK].long()] = float("nan")
    T = sum(extend)
    q, idx_q = _queries(gen, T, hq)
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


@requires_sm90
@pytest.mark.parametrize(
    "extend,prefix,path",
    [
        ([1000], [0], "trivial_dense"),
        ([17] * 45, [1900] * 45, "trivial_inreg"),
        ([100, 100, 100], [1500, 0, 0], "split"),
        ([600], [30000], "split"),
        ([1100], [40000], "inreg"),
        ([1500, 700, 900], [0, 2560, 512], "dense"),
        ([3000], [0], "dense"),
        ([4000], [4096], "dense"),  # one long request
        # 1088 blocks: past 1024 blocks the tile unions take a separate pass
        ([1237], [138000], "inreg"),
        # mixed batches: radix-hit follow-ups next to a long fresh chunk (ragged tiles)
        ([300, 5, 700], [0, 100, 0], "trivial_dense"),
        ([64] * 8 + [7168], [4096] * 8 + [0], "dense"),
        ([64] * 8 + [7168], [32000] * 8 + [0], "inreg"),  # 32k C=48 TP8 batch
        ([64, 64, 1000], [131000, 131000, 0], "inreg"),  # separate union pass
    ],
)
def test_fp8_prefill_matches_generic_path(extend, prefix, path):
    """Regression (mixed batches): the workspace held 4x the tiles of max_tokens
    counted as requests x tiles of the longest extend, so 8 short extends next to
    a 7168-token chunk (9 x 896 tiles) took the generic path."""
    _check_prefill(extend, prefix, path, HQ)


@requires_sm90
@pytest.mark.parametrize(
    "extend,prefix,path",
    [
        ([1000], [0], "trivial_dense"),
        ([17] * 45, [1900] * 45, "trivial_inreg"),
        ([100, 100, 100], [1500, 0, 0], "split"),
        ([1100], [40000], "inreg"),
        ([1500, 700, 900], [0, 2560, 512], "dense"),
        ([4000], [4096], "dense"),  # one long request
        ([64] * 8 + [7168], [32000] * 8 + [0], "inreg"),
    ],
)
def test_fp8_prefill_16_heads_matches_generic_path(extend, prefix, path):
    """Attention TP4 (16 query heads on the KV head): two groups of 8 heads."""
    _check_prefill(extend, prefix, path, 16)


def _check_prefill(extend, prefix, path, hq):
    meta, tied = _prefill_case(extend, prefix, hq=hq)
    meta = _fp8_caches(meta)
    plan = union_tile_fp8_plan(
        num_tokens=sum(extend),
        batch=len(extend),
        max_seqlen_q=max(extend),
        max_seqlen_k=meta["max_seqlen_k"],
        num_sms=_num_sms(),
    )
    assert plan.path == path
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=8192, max_context_tokens=140000, num_q_heads=hq, device="cuda"
    )
    # the call takes the fp8 kernels, not the per-call fallback
    assert workspace.plan(
        num_tokens=sum(extend),
        batch=len(extend),
        max_seqlen_q=max(extend),
        max_seqlen_k=meta["max_seqlen_k"],
    )
    _, o_generic, topk_generic = minimax_sparse_prefill(
        **meta, sm90_union_prefill=False
    )
    _, o, topk = minimax_sparse_prefill(
        **meta, sm90_union_prefill=True, sm90_prefill_workspace=workspace
    )
    assert topk.shape == (1, sum(extend), TOPK)
    slot_rows, lens = _prefill_row_meta(meta)
    o_ref = _sparse_attention_ref(
        meta["q"],
        meta["k_cache"],
        meta["v_cache"],
        meta["req_to_token"],
        slot_rows,
        lens,
        topk_generic[0],
        D**-0.5,
    )
    _assert_fp8_match(o, topk, topk_generic, o_ref, tied)
    torch.testing.assert_close(
        o[~tied].float(), o_generic[~tied].float(), atol=ATOL, rtol=RTOL
    )
    # every kernel restores the all-zero select bitmaps and counters
    assert not workspace.scratch.select_zero.any()


@requires_sm90
def test_fp8_prefill_nan_index_block_ranks_last():
    """A NaN index block ranks below every finite block, as in the bitonic top-k."""
    meta, tied = _prefill_case([1237], [4096], nan_block=(0, 5))
    meta = _fp8_caches(meta)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=8192, max_context_tokens=8192, num_q_heads=HQ, device="cuda"
    )
    _, _, topk_generic = minimax_sparse_prefill(**meta, sm90_union_prefill=False)
    _, o, topk = minimax_sparse_prefill(
        **meta, sm90_union_prefill=True, sm90_prefill_workspace=workspace
    )
    ok = ~tied
    torch.testing.assert_close(topk[0][ok], topk_generic[0][ok], rtol=0, atol=0)
    assert torch.isfinite(o).all()


@requires_sm90
def test_fp8_select_keeps_blocks_above_a_boundary_tie():
    """Blocks 0-14 tie and block 15 scores higher: rows that see blocks 0-18 keep
    block 15 and fill the remaining slots with the lowest-index tied blocks."""
    meta, _ = _prefill_case([2560], [0])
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
    meta["idx_q"] = (unit * 0.125).expand(2560, 1, D).bfloat16().contiguous()
    lens = torch.arange(1, 2561, device="cuda")
    scores = _block_scores(meta["idx_q"][:, 0], idx_k[tokens, 0], lens)
    meta = _fp8_caches(meta)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=8192, max_context_tokens=8192, device="cuda"
    )
    _, _, topk = minimax_sparse_prefill(
        **meta, sm90_union_prefill=True, sm90_prefill_workspace=workspace
    )
    expected = sorted([*range(14), 15, 19])
    for row in topk[0, 19 * BLOCK :].tolist():
        assert sorted(b for b in row if b >= 0) == expected
    _assert_top_scores(topk[0], scores)


@requires_sm90
def test_fp8_select_picks_top_scores_on_tied_rows():
    """Coarse index values make many boundary ties; tied rows still pick a top-15."""
    meta, _ = _prefill_case([1500], [2560])
    meta["idx_q"] = (meta["idx_q"] * 8).round().clamp(-2, 2).bfloat16() * 0.125
    k = meta["idx_k_cache"]
    meta["idx_k_cache"] = (k * 4).round().clamp(-1, 1).bfloat16() * 0.25
    lens = torch.arange(2561, 4061, device="cuda")
    tokens = meta["req_to_token"][1, :4060].long()
    scores = _block_scores(meta["idx_q"][:, 0], meta["idx_k_cache"][tokens, 0], lens)
    meta = _fp8_caches(meta)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=8192, max_context_tokens=8192, device="cuda"
    )
    _, _, topk = minimax_sparse_prefill(
        **meta, sm90_union_prefill=True, sm90_prefill_workspace=workspace
    )
    top = scores.sort(dim=1, descending=True).values
    assert (top[:, TOPK - 2] == top[:, TOPK - 1]).float().mean() > 0.3
    _assert_top_scores(topk[0], scores)


@pytest.mark.parametrize(
    "override",
    [
        {"k_scale": 2.0},  # the fp8 kernels read stored values as is
        {"workspace_tokens": 1024},  # extend larger than the reservation
        {"workspace_context": 2048},  # context longer than the reservation
    ],
)
def test_fp8_prefill_falls_back_outside_the_contract(override):
    meta, _ = _prefill_case([1500, 700, 900], [0, 2560, 512])
    meta = _fp8_caches(meta)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=override.get("workspace_tokens", 8192),
        max_context_tokens=override.get("workspace_context", 8192),
        num_q_heads=HQ,
        device="cuda",
    )
    scales = {"k_scale": override["k_scale"]} if "k_scale" in override else {}
    _, o_generic, topk_generic = minimax_sparse_prefill(
        **meta, **scales, sm90_union_prefill=False
    )
    _, o, topk = minimax_sparse_prefill(
        **meta, **scales, sm90_union_prefill=True, sm90_prefill_workspace=workspace
    )
    torch.testing.assert_close(o, o_generic, rtol=0, atol=0)
    torch.testing.assert_close(topk, topk_generic, rtol=0, atol=0)


def _no_compile_batches(max_tokens, max_ctx):
    """(extends, prefixes): every dispatch path, and at every context length in
    blocks the in-register, dense (< 8 extend tokens per block) and dense (>= 8)
    selections; contexts end on and off page boundaries."""
    yield [1000], [0]  # trivial_dense
    yield [17] * 45, [1900] * 45  # trivial_inreg
    yield [1100], [40000]  # inreg
    yield [1237], [max_ctx - 1237]  # inreg, separate union pass
    for extend in (1000, 2000, 4000, 8000):  # one long request per tile bucket: dense
        yield [extend], [4096]
    yield [64] * 8 + [7168], [32000] * 8 + [0]  # mixed: inreg
    yield [64] * 8 + [7168], [4096] * 8 + [0]  # mixed: dense
    wave_tokens = _num_sms() * 4  # half a wave of 8-token tiles
    for nblk in range(1, -(-max_ctx // BLOCK) + 1):
        ctx = min(nblk * BLOCK - nblk % 7, max_ctx)
        yield [8], [ctx - 8]
        for per_block in (4, 8):
            q = per_block * nblk
            n = -(-wave_tokens // q)
            if n * q <= max_tokens:
                yield [q] * n, [ctx - q] * n


@requires_sm90
@pytest.mark.parametrize("hq", [HQ, 16])
def test_fp8_prefill_compiles_nothing_after_precompile(hq):
    """The workspace's precompile compiles every fp8 prefill kernel variant: calls
    across every block bucket and dispatch path afterwards compile nothing.

    Regression: the kernels specialized on batch-dependent scalars (block count
    modulo 16, one tile, one query group) and each new block bucket compiled on
    first use while serving, stalling the first long prefills of a cold server.
    """
    max_tokens, max_ctx = 8192, 140000
    gen = torch.Generator(device="cuda").manual_seed(5)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=max_tokens, max_context_tokens=max_ctx, num_q_heads=hq, device="cuda"
    )
    r2t = torch.arange(max_ctx, dtype=torch.int32, device="cuda").repeat(45, 1)
    workspace.precompile(r2t)
    jit = [
        getattr(fp8_prefill_kernels, n)
        for n in dir(fp8_prefill_kernels)
        if n.endswith("_kernel")
    ]

    def compiled():  # entries of Triton's per-device kernel caches
        return sum(len(c[0]) for k in jit for c in k.device_caches.values())

    before = compiled()

    k, v, idx_k = (
        _to_fp8(torch.randn((max_ctx, 1, D), generator=gen, device="cuda"))
        for _ in range(3)
    )
    q, idx_q = _queries(gen, max_tokens, hq)
    paths = set()
    for extend, prefix in _no_compile_batches(max_tokens, max_ctx):
        seq = [p + e for p, e in zip(prefix, extend)]
        plan = workspace.plan(
            num_tokens=sum(extend),
            batch=len(extend),
            max_seqlen_q=max(extend),
            max_seqlen_k=max(seq),
        )
        assert plan is not None
        paths.add(plan.path)
        cu = torch.tensor([0] + extend, dtype=torch.int32, device="cuda").cumsum(0)
        flash_prefill_union_tile_fp8_sm90(
            q=q[: sum(extend)],
            idx_q=idx_q[: sum(extend)],
            k_cache=k,
            v_cache=v,
            idx_k_cache=idx_k,
            req_to_token=r2t,
            slot_ids=torch.arange(len(extend), device="cuda") % r2t.shape[0],
            cu_seqlens=cu.int(),
            seq_lens=torch.tensor(seq, dtype=torch.int32, device="cuda"),
            prefix_lens=torch.tensor(prefix, dtype=torch.int32, device="cuda"),
            max_seqlen_q=max(extend),
            max_seqlen_k=max(seq),
            sm_scale=D**-0.5,
            scratch=workspace.scratch,
            plan=plan,
        )
    torch.cuda.synchronize()
    assert paths == {
        "trivial_dense",
        "trivial_inreg",
        "split",
        "inreg",
        "dense",
    }
    assert compiled() == before


# ---------------------------------------------------------------- verify


def _verify_case(ctx, pad_requests=0, nan_tail=False, hq=HQ):
    gen = torch.Generator(device="cuda").manual_seed(sum(ctx) + pad_requests)
    lengths = [c + NUM_DRAFT for c in ctx]
    r2t, k, v, idx_k = _pool(gen, lengths)
    if nan_tail:
        # unwritten tail of each request's last page
        for b, n in enumerate(lengths):
            end = math.ceil(n / BLOCK) * BLOCK
            if end > n:
                slots = r2t[b + 1, n:end].long()
                k[slots] = v[slots] = idx_k[slots] = float("nan")
    reqs = len(ctx) + pad_requests
    rows = reqs * NUM_DRAFT
    q, idx_q = _queries(gen, rows, hq)
    offs = torch.arange(1, NUM_DRAFT + 1, device="cuda")
    req_lens = torch.tensor(ctx + [1] * pad_requests, device="cuda")
    seq_lens = (req_lens[:, None] + offs[None, :]).reshape(-1)
    req_slots = torch.tensor(
        list(range(1, len(ctx) + 1)) + [0] * pad_requests, device="cuda"
    )
    slot_ids = req_slots.repeat_interleave(NUM_DRAFT)
    tied = torch.zeros(rows, dtype=torch.bool, device="cuda")
    for b, n in enumerate(lengths):
        r = slice(b * NUM_DRAFT, (b + 1) * NUM_DRAFT)
        tied[r] = _boundary_ties(
            idx_q[r, 0], idx_k[r2t[b + 1, :n].long(), 0], seq_lens[r]
        )
    args = dict(
        q=q,
        idx_q=idx_q,
        k_cache=k,
        v_cache=v,
        idx_k_cache=idx_k,
        req_to_token=r2t,
        seq_lens=seq_lens,
        slot_ids=slot_ids,
        max_seqlen=r2t.shape[1],
    )
    return args, tied


def _generic_verify(args):
    _, topk, _ = flash_decode_with_topk_idx(
        q=args["idx_q"],
        sink=None,
        k_cache=args["idx_k_cache"],
        v_cache=None,
        req_to_token=args["req_to_token"],
        seq_lens=args["seq_lens"],
        max_seqlen=args["max_seqlen"],
        slot_ids=args["slot_ids"],
        block_size=BLOCK,
        topk=TOPK,
        init_blocks=0,
        local_blocks=1,
        score_type="max",
        disable_index_value=True,
        page_size=BLOCK,
    )
    o = flash_decode_with_gqa_share_sparse(
        q=args["q"],
        sink=None,
        k_cache=args["k_cache"],
        v_cache=args["v_cache"],
        req_to_token=args["req_to_token"],
        seq_lens=args["seq_lens"],
        slot_ids=args["slot_ids"],
        block_size=BLOCK,
        topk_idx=topk,
        page_size=BLOCK,
    )
    return o, topk


def _fp8_verify(args, workspace):
    return grouped_verify_sparse_decode_fp8_sm90(
        **args, sm_scale=D**-0.5, buffers=workspace.buffers(args["q"].shape[0])
    )


@requires_sm90
@pytest.mark.parametrize(
    "ctx,pad_requests",
    [
        # item attention (< 16 requests); rows straddle block / 16-block boundaries
        ([2044, 2040, 2041, 127, 5117], 0),
        # item attention, every request trivial (<= 16 blocks per row)
        ([1500, 300, 2039], 1),
        # union attention (>= 16 requests), long and trivial requests mixed, padding
        (
            [3100, 4500, 9000, 6100, 2500, 7777, 3333, 5555, 8191, 150]
            + [1000, 2047, 33000, 700, 12000, 64],
            4,
        ),
        # union attention, every request trivial (chat)
        ([100 + 120 * i for i in range(16)], 2),
    ],
)
def test_fp8_verify_matches_generic_path_and_replays_in_graph(ctx, pad_requests):
    _check_verify(ctx, pad_requests, HQ)


@requires_sm90
@pytest.mark.parametrize(
    "ctx,pad_requests",
    [
        ([2044, 2040, 2041, 127, 5117], 0),  # item attention
        ([1500, 300, 2039], 1),  # item attention, all trivial
        (
            [3100, 4500, 9000, 6100, 2500, 7777, 3333, 5555, 8191, 150]
            + [1000, 2047, 33000, 700, 12000, 64],
            4,
        ),  # union attention
        ([100 + 120 * i for i in range(16)], 2),  # union attention, all trivial
    ],
)
def test_fp8_verify_16_heads_matches_generic_path_and_replays_in_graph(
    ctx, pad_requests
):
    """Attention TP4 (16 query heads on the KV head): two groups of 8 heads."""
    _check_verify(ctx, pad_requests, 16)


def _check_verify(ctx, pad_requests, hq):
    args, tied = _verify_case(ctx, pad_requests, hq=hq)
    args = _fp8_caches(args)
    o_generic, topk_generic = _generic_verify(args)
    workspace = Sm90VerifyWorkspace(
        row_width=args["req_to_token"].shape[1],
        num_q_heads=args["q"].shape[1],
        device="cuda",
    )
    workspace.reserve(args["q"].shape[0])
    o, topk = _fp8_verify(args, workspace)
    o_ref = _sparse_attention_ref(
        args["q"],
        args["k_cache"],
        args["v_cache"],
        args["req_to_token"],
        args["slot_ids"],
        args["seq_lens"],
        topk_generic.reshape(-1, TOPK),
        D**-0.5,
    )
    _assert_fp8_match(o, topk, topk_generic, o_ref, tied)

    # Same buffers, no host sync, no value-dependent launch: replays reproduce eager.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _fp8_verify(args, workspace)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_graph, topk_graph = _fp8_verify(args, workspace)
    graph.replay()
    torch.testing.assert_close(o_graph, o, rtol=0, atol=0)
    torch.testing.assert_close(topk_graph, topk, rtol=0, atol=0)


@requires_sm90
@pytest.mark.parametrize("ctx", [[2044, 3001, 250, 4093], [2044, 3001] * 9])
def test_fp8_verify_ignores_unwritten_page_tail(ctx):
    """NaN (e4m3 0x7f) in the unwritten tail of a request's last page must not reach
    the output, on the item (< 16 requests) and the union attention."""
    clean, _ = _verify_case(ctx)
    dirty, _ = _verify_case(ctx, nan_tail=True)
    clean, dirty = _fp8_caches(clean), _fp8_caches(dirty)
    assert dirty["k_cache"].float().isnan().any()
    workspace = Sm90VerifyWorkspace(
        row_width=clean["req_to_token"].shape[1], num_q_heads=HQ, device="cuda"
    )
    o_clean, topk_clean = _fp8_verify(clean, workspace)
    o_clean, topk_clean = o_clean.clone(), topk_clean.clone()
    o_dirty, topk_dirty = _fp8_verify(dirty, workspace)
    assert torch.isfinite(o_dirty).all()
    torch.testing.assert_close(topk_dirty, topk_clean, rtol=0, atol=0)
    torch.testing.assert_close(o_dirty, o_clean, rtol=0, atol=0)


def _fp8_verify_nan_block_case(ctx, pad_requests, b=0, blk=5):
    args, _ = _verify_case(ctx, pad_requests)
    r2t, idx_k = args["req_to_token"], args["idx_k_cache"]
    idx_k[r2t[b + 1, blk * BLOCK : (blk + 1) * BLOCK].long()] = float("nan")
    tied = torch.zeros(args["q"].shape[0], dtype=torch.bool, device="cuda")
    for i, c in enumerate(ctx):
        r = slice(i * NUM_DRAFT, (i + 1) * NUM_DRAFT)
        tied[r] = _boundary_ties(
            args["idx_q"][r, 0],
            idx_k[r2t[i + 1, : c + NUM_DRAFT].long(), 0],
            args["seq_lens"][r],
        )
    return _fp8_caches(args), tied


@requires_sm90
@pytest.mark.parametrize(
    "ctx,pad_requests",
    [
        ([13312 + 97 * i for i in range(41)] + [300, 1000, 2000], 4),  # union, 48
        ([2044, 2040, 2041, 127, 5117], 0),  # item attention (< 16 requests)
    ],
)
def test_fp8_verify_nan_index_block_ranks_last(ctx, pad_requests):
    args, tied = _fp8_verify_nan_block_case(ctx, pad_requests)
    ws = Sm90VerifyWorkspace(
        row_width=args["req_to_token"].shape[1], num_q_heads=HQ, device="cuda"
    )
    ws.reserve(args["q"].shape[0])
    o, topk = _fp8_verify(args, ws)
    _, topk_generic = _generic_verify(args)
    o_ref = _sparse_attention_ref(
        args["q"],
        args["k_cache"],
        args["v_cache"],
        args["req_to_token"],
        args["slot_ids"],
        args["seq_lens"],
        topk_generic.reshape(-1, TOPK),
        D**-0.5,
    )
    _assert_fp8_match(o, topk, topk_generic, o_ref, tied)


@requires_sm90
def test_fp8_verify_compiles_nothing_after_capture_inputs():
    # CUDA graph capture calls each batch size once on one-token rows; serving
    # inputs (long contexts) must not compile another Triton variant.
    ws = Sm90VerifyWorkspace(row_width=150 * BLOCK, num_q_heads=HQ, device="cuda")
    ws.reserve(64 * NUM_DRAFT)
    jit = [
        getattr(fp8_verify_kernels, n)
        for n in dir(fp8_verify_kernels)
        if n.endswith("_kernel")
    ]

    def compiled():
        return sum(len(c[0]) for k in jit for c in k.device_caches.values())

    gen = torch.Generator(device="cuda").manual_seed(11)
    pool = 64 * 150 * BLOCK
    r2t = torch.arange(pool, dtype=torch.int32, device="cuda").view(64, -1)
    k, v, idx_k = (
        _to_fp8(torch.randn((pool, 1, D), generator=gen, device="cuda"))
        for _ in range(3)
    )
    offs = torch.arange(1, NUM_DRAFT + 1, device="cuda")

    def call(n, req_len):
        q, idx_q = _queries(gen, n * NUM_DRAFT)
        args = dict(
            q=q,
            idx_q=idx_q,
            k_cache=k,
            v_cache=v,
            idx_k_cache=idx_k,
            req_to_token=r2t,
            seq_lens=(req_len[:, None] + offs[None, :]).reshape(-1),
            slot_ids=torch.arange(n, device="cuda").repeat_interleave(NUM_DRAFT),
            max_seqlen=r2t.shape[1],
        )
        _fp8_verify(args, ws)

    sizes = (1, 4, 8, 9, 16, 33, 48, 64)
    for n in sizes:
        call(n, torch.ones(n, dtype=torch.int64, device="cuda"))
    torch.cuda.synchronize()
    before = compiled()
    assert before > 0
    for n in sizes:
        for blocks in (20, 140):
            call(n, torch.full((n,), blocks * BLOCK - NUM_DRAFT, device="cuda"))
    torch.cuda.synchronize()
    assert compiled() == before


@requires_sm90
def test_plain_decode_falls_back_to_generic_path():
    """Rows that are not grouped draft rows (plain decode) must keep the generic path."""
    args, _ = _verify_case([3000, 5000])
    args = _fp8_caches(args)
    common = dict(
        q=args["q"],
        sink=None,
        k_cache=args["k_cache"],
        v_cache=args["v_cache"],
        idx_q=args["idx_q"],
        idx_sink=None,
        idx_k_cache=args["idx_k_cache"],
        idx_v_cache=None,
        req_to_token=args["req_to_token"],
        slot_ids=args["slot_ids"],
        seq_lens=args["seq_lens"],
        max_seqlen=args["max_seqlen"],
        block_size_q=1,
        block_size_k=BLOCK,
        topk=TOPK,
        init_blocks=0,
        local_blocks=1,
        disable_index_value=True,
        page_size=BLOCK,
        packed_queries=1,
    )
    workspace = Sm90VerifyWorkspace(
        row_width=args["req_to_token"].shape[1],
        num_q_heads=args["q"].shape[1],
        device="cuda",
    )
    _, o_generic = minimax_sparse_decode(**common)
    _, o_gated = minimax_sparse_decode(**common, sm90_verify_workspace=workspace)
    torch.testing.assert_close(o_gated, o_generic, rtol=0, atol=0)


# ---------------------------------------------------------------- config gate


_TP8_FP8 = dict(
    enable_prefill=True,
    enable_verify=True,
    is_hip=False,
    device_capability=(9, 0),
    model_dtype=torch.bfloat16,
    # what --kv-cache-dtype auto gives the FP8 checkpoint on Hopper
    kv_dtype=FP8,
    index_k_dtype=FP8,
    fp8_attn_gemm=False,
    num_q_heads=8,
    num_kv_heads=1,
    num_idx_heads=1,
    head_dim=128,
    idx_head_dim=128,
    block_size_q=1,
    block_size_k=128,
    page_size=128,
    topk_blocks=16,
    init_blocks=0,
    local_blocks=1,
    score_type="max",
    all_sparse_layers_disable_value=True,
    hisparse=False,
    use_msa=False,
    msa_decode=False,
    dense_sparse_decode=False,
    indexer_cp=False,
    linear_verify=True,
    num_draft_tokens=8,
    two_batch_overlap=False,
)


@pytest.mark.parametrize(
    "override,prefill,verify",
    [
        ({}, True, True),
        # bf16 caches keep the generic path
        ({"kv_dtype": torch.bfloat16, "index_k_dtype": torch.bfloat16}, False, False),
        ({"index_k_dtype": torch.bfloat16}, False, False),  # bf16 index K, fp8 KV
        ({"kv_dtype": torch.float16, "index_k_dtype": torch.float16}, False, False),
        ({"is_hip": True}, False, False),  # gfx90a reports capability (9, 0)
        ({"device_capability": (10, 0)}, False, False),
        ({"num_q_heads": 16}, True, True),  # attention TP4: two groups of 8 heads
        ({"num_q_heads": 32}, False, False),  # attention TP2
        ({"num_q_heads": 4}, False, False),
        ({"num_q_heads": 16, "num_kv_heads": 2}, False, False),
        ({"hisparse": True}, False, False),
        ({"all_sparse_layers_disable_value": False}, False, False),
        ({"use_msa": True}, False, True),
        ({"num_draft_tokens": 4}, True, False),
        ({"indexer_cp": True}, True, False),
        ({"two_batch_overlap": True}, True, False),
    ],
)
def test_gate_admits_only_the_verified_config(override, prefill, verify):
    gate = resolve_sm90_sparse_attn(**{**_TP8_FP8, **override})
    assert (gate.prefill, gate.verify) == (prefill, verify)
    assert bool(gate.prefill_reason) != prefill and bool(gate.verify_reason) != verify


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
