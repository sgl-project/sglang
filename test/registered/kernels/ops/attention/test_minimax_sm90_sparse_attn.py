"""The SM90 MiniMax-M3.1 sparse kernels must select what the generic path selects.

The fused prefill and the grouped verify replace the generic indexer + top-k +
sparse attention for one config (TP8: 8 Q heads, 1 KV head, 1 index head,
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

from sglang.kernels.ops.attention.minimax_sparse.prefill import (
    _union_tile_fp8_sm90_kernels as fp8_prefill_kernels,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    flash_prefill_union_tile_fp8_sm90,
    union_tile_fp8_plan,
)
from sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse import (
    minimax_sparse_prefill,
)
from sglang.srt.layers.attention.minimax_sparse_ops.sm90_sparse_attn import (
    Sm90Fp8PrefillWorkspace,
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


def _sparse_attention_ref(q, k, v, r2t, slot_ids, row_lens, topk, sm_scale):
    """fp32 attention of each row over its selected blocks, causal to its length."""
    rows = q.shape[0]
    out = torch.empty((rows, HQ, D), dtype=torch.float32, device="cuda")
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


def _fused(workspace, meta):
    """What the backend passes for a batch: the workspace's plan (None keeps the
    generic path) and its scratch."""
    return dict(
        sm90_prefill_plan=workspace.plan(
            num_tokens=meta["q"].shape[0],
            batch=meta["cu_seqlens"].shape[0] - 1,
            max_seqlen_q=meta["max_seqlen_q"],
            max_seqlen_k=meta["max_seqlen_k"],
        ),
        sm90_prefill_scratch=workspace.scratch,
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


@requires_sm90
@pytest.mark.parametrize(
    "extend,prefix,path",
    [
        ([1000], [0], "trivial_dense"),
        ([17] * 45, [1900] * 45, "trivial_inreg"),
        ([17], [0], "trivial_inreg"),  # one block: nothing to split
        ([20], [300], "split"),  # 3 blocks: 3 splits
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
    meta, tied = _prefill_case(extend, prefix)
    meta = _fp8_caches(meta)
    plan = union_tile_fp8_plan(
        num_tokens=sum(extend),
        batch=len(extend),
        max_seqlen_q=max(extend),
        max_seqlen_k=meta["max_seqlen_k"],
        num_sms=_num_sms(),
    )
    assert plan.path == path
    assert plan.nsplit <= plan.nblk  # no split without a block
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=8192, max_context_tokens=140000, device="cuda"
    )
    fused = _fused(workspace, meta)
    # the call takes the fp8 kernels, not the per-call fallback
    assert fused["sm90_prefill_plan"] is not None
    _, o_generic, topk_generic = minimax_sparse_prefill(**meta)
    workspace.scratch.tile_map.fill_(-7)
    _, o, topk = minimax_sparse_prefill(**meta, **fused)
    # the attention reads the unions alone: leaving the top-k out changes nothing
    _, o_only = minimax_sparse_prefill(**{**meta, "return_topk_idx": False}, **fused)
    torch.testing.assert_close(o_only, o, rtol=0, atol=0)
    # one request needs no tile map: the kernels leave it alone
    if len(extend) == 1:
        assert (workspace.scratch.tile_map == -7).all()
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
        max_tokens=8192, max_context_tokens=8192, device="cuda"
    )
    _, _, topk_generic = minimax_sparse_prefill(**meta)
    _, o, topk = minimax_sparse_prefill(**meta, **_fused(workspace, meta))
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
    _, _, topk = minimax_sparse_prefill(**meta, **_fused(workspace, meta))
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
    _, _, topk = minimax_sparse_prefill(**meta, **_fused(workspace, meta))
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
        device="cuda",
    )
    scales = {"k_scale": override["k_scale"]} if "k_scale" in override else {}
    _, o_generic, topk_generic = minimax_sparse_prefill(**meta, **scales)
    _, o, topk = minimax_sparse_prefill(**meta, **scales, **_fused(workspace, meta))
    torch.testing.assert_close(o, o_generic, rtol=0, atol=0)
    torch.testing.assert_close(topk, topk_generic, rtol=0, atol=0)


@requires_sm90
@pytest.mark.parametrize(
    "extend,prefix",
    [
        ([16, 1000], [0, 0]),  # fused: generic alone, dense beside the 1k prompt
        ([200] * 8, [16384] * 8),  # fused: 8 softmax splits alone, 1 with the peers
    ],
)
def test_generic_prefill_ignores_batch_peers(extend, prefix):
    """Deterministic mode keeps the generic kernels because a request's output there
    is the same bits whatever it is batched with."""
    meta = _fp8_caches(_prefill_case(extend, prefix)[0])
    _, o_batch, topk_batch = minimax_sparse_prefill(**meta)
    n = extend[0]
    alone = {
        **meta,
        "q": meta["q"][:n],
        "idx_q": meta["idx_q"][:n],
        "slot_ids": meta["slot_ids"][:1],
        "cu_seqlens": meta["cu_seqlens"][:2],
        "seq_lens": meta["seq_lens"][:1],
        "prefix_lens": meta["prefix_lens"][:1],
        "max_seqlen_q": n,
        "max_seqlen_k": prefix[0] + n,
        "seqlens_cpu": [n],
    }
    _, o, topk = minimax_sparse_prefill(**alone)
    assert torch.equal(o, o_batch[:n])
    assert torch.equal(topk[0], topk_batch[0, :n])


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
def test_fp8_prefill_compiles_nothing_after_precompile():
    """The workspace's precompile compiles every fp8 prefill kernel variant: calls
    across every block bucket and dispatch path afterwards compile nothing.

    Regression: the kernels specialized on batch-dependent scalars (block count
    modulo 16, one tile, one query group) and each new block bucket compiled on
    first use while serving, stalling the first long prefills of a cold server.
    """
    max_tokens, max_ctx = 8192, 140000
    gen = torch.Generator(device="cuda").manual_seed(5)
    workspace = Sm90Fp8PrefillWorkspace(
        max_tokens=max_tokens, max_context_tokens=max_ctx, device="cuda"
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
    q, idx_q = _queries(gen, max_tokens)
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


# ---------------------------------------------------------------- config gate


_TP8_FP8 = dict(
    deterministic=False,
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
)


@pytest.mark.parametrize(
    "override,prefill",
    [
        ({}, True),
        # bf16 caches keep the generic path
        ({"kv_dtype": torch.bfloat16, "index_k_dtype": torch.bfloat16}, False),
        ({"index_k_dtype": torch.bfloat16}, False),  # bf16 index K, fp8 KV
        ({"kv_dtype": torch.float16, "index_k_dtype": torch.float16}, False),
        ({"is_hip": True}, False),  # gfx90a reports capability (9, 0)
        ({"device_capability": (10, 0)}, False),
        ({"num_q_heads": 16}, False),  # TP4
        ({"hisparse": True}, False),
        ({"all_sparse_layers_disable_value": False}, False),
        ({"use_msa": True}, False),
        ({"deterministic": True}, False),  # the kernel choice depends on the batch
    ],
)
def test_gate_admits_only_the_verified_config(override, prefill):
    gate = resolve_sm90_sparse_attn(**{**_TP8_FP8, **override})
    assert gate.prefill == prefill
    assert bool(gate.prefill_reason) != prefill


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
