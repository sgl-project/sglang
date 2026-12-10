"""GPU tests for the HiDraft Triton kernels against dense PyTorch references."""

from __future__ import annotations

import math

import pytest
import torch

from sglang.kernels.ops.speculative.hidraft import (
    PAGE_SIZE,
    PageSelection,
    ScanWorkspace,
    build_sparse_indices,
    hidraft_attend,
    keep_prefill_queries,
    keep_verify_queries,
    page_mass,
    rope_shift,
    rope_tables,
    select_pages,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# Matches HIDRAFT_MAX_PICKED_PAGES in sglang.srt.speculative.hidraft.config.
HIDRAFT_MAX_PICKED_PAGES = 24


def test_keep_short_context_zeros_cut():
    """Verify 512 < seq_len <= budget gets cut=0 and act=0 so page_mass skips it."""
    dev = "cuda"
    R, B, NQ, H, D = 4, 8, 8, 4, 64
    qb = torch.randn(3, B, H, D, dtype=torch.bfloat16, device=dev)
    qprev = torch.zeros(R, B, H, D, dtype=torch.bfloat16, device=dev)
    tq = torch.zeros(R, NQ, H, D, dtype=torch.bfloat16, device=dev)
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=dev)
    prev_n = torch.full((R,), -1, dtype=torch.int32, device=dev)
    rpi = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    # Request 0: 200 (<512), Request 1: 1500 (512 < len <= 2047!), Request 2: 4000 (>2047)
    base_pos = torch.tensor([199, 1499, 3999], dtype=torch.int32, device=dev)
    pos = (
        base_pos[:, None] + torch.arange(B, dtype=torch.int32, device=dev)[None, :]
    ).reshape(-1)
    nk = torch.zeros(3, dtype=torch.int32, device=dev)
    cut = torch.zeros(3, dtype=torch.int32, device=dev)
    act = torch.zeros(3, dtype=torch.int8, device=dev)

    keep_verify_queries(
        qb, qprev, tq, qpos, prev_n, rpi, pos, nk, cut, act, budget=2047, recent=512
    )
    assert nk.tolist() == [200, 1500, 4000]
    assert act.tolist() == [0, 0, 1]
    assert cut.tolist() == [0, 0, 3488]


def test_keep_prefill_queries_pure_gpu():
    dev = "cuda"
    R, NQ, H, D = 4, 8, 4, 64
    ext_lens = torch.tensor([3, 12], dtype=torch.int32, device=dev)
    pref_lens = torch.tensor([0, 100], dtype=torch.int32, device=dev)
    ext_start = torch.tensor([0, 3], dtype=torch.int32, device=dev)
    rpi = torch.tensor([1, 3], dtype=torch.int32, device=dev)
    q = torch.randn(15, H, D, dtype=torch.bfloat16, device=dev)
    tq = torch.zeros(R, NQ, H, D, dtype=torch.bfloat16, device=dev)
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=dev)

    keep_prefill_queries(q, tq, qpos, rpi, ext_start, ext_lens, pref_lens)
    # Req 0 (slot 1): positions 0, 1, 2
    for p in range(3):
        assert int(qpos[1, p % NQ]) == p
        assert torch.equal(tq[1, p % NQ], q[p])
    # Req 1 (slot 3): last 8 of 100..111 -> 104..111
    for j in range(4, 12):
        p = 100 + j
        assert int(qpos[3, p % NQ]) == p
        assert torch.equal(tq[3, p % NQ], q[3 + j])


@pytest.mark.parametrize("fp8_kv", [False, True])
def test_page_mass_and_select_matches_dense_reference(fp8_kv: bool):
    torch.manual_seed(0)
    dev = "cuda"
    R, CTX, NQ, HQ, KVH, D = 4, 4096, 8, 8, 2, 64
    scale = 1.0 / math.sqrt(D)
    tq = torch.randn(R, NQ, HQ, D, dtype=torch.bfloat16, device=dev)
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=dev)
    req_to_token = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
    k_bf16 = torch.randn(R * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.5
    if fp8_kv:
        k_scale = torch.tensor([0.25], dtype=torch.float32, device=dev)
        k_cache = (k_bf16.float() / k_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        k_ref = k_cache.float() * k_scale
    else:
        k_scale = None
        k_cache = k_bf16
        k_ref = k_bf16.float()

    rpi = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    n_keys = torch.tensor([1500, 3100], dtype=torch.int32, device=dev)
    cut = torch.tensor([0, 3100 - 512], dtype=torch.int32, device=dev)
    for j in range(NQ):
        qpos[0, j] = 1492 + j
        qpos[2, j] = 3092 + j

    mass = page_mass(tq, qpos, rpi, n_keys, cut, req_to_token, k_cache, scale, k_scale)
    # Req 0 has cut=0 -> all zero mass
    assert float(mass[0].abs().max()) == 0.0

    # Dense reference for req 1 (slot 2, n=3100, cut=2588)
    r, n, c = 2, 3100, 2588
    toks = req_to_token[r, :n].long()
    k_r = k_ref[toks]  # [n, KVH, D]
    group = HQ // KVH
    ref_mass = torch.zeros(CTX // PAGE_SIZE, dtype=torch.float32, device=dev)
    for qi in range(NQ):
        qp = int(qpos[r, qi])
        for h in range(HQ):
            kv_h = h // group
            scores = (tq[r, qi, h].float() @ k_r[: qp + 1, kv_h].T) * scale
            probs = torch.softmax(scores, dim=-1)
            for p in range((c + PAGE_SIZE - 1) // PAGE_SIZE):
                lo, hi = p * PAGE_SIZE, min((p + 1) * PAGE_SIZE, c)
                ref_mass[p] += probs[lo:hi].sum()
    err = (mass[1] - ref_mass).abs().max().item()
    assert err < 1e-3, f"page_mass max err {err}"

    # Verify select_pages ordering and budget fit
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    active = torch.tensor([0, 1], dtype=torch.int8, device=dev)
    far_n = torch.zeros(R, dtype=torch.int32, device=dev)
    far_tok = torch.zeros(R, dtype=torch.int32, device=dev)
    far_page = torch.full(
        (R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev
    )
    far_size = torch.zeros((R, HIDRAFT_MAX_PICKED_PAGES), dtype=torch.int32, device=dev)
    far_start = torch.zeros(
        (R, HIDRAFT_MAX_PICKED_PAGES), dtype=torch.int32, device=dev
    )
    select_pages(
        mass,
        cut,
        min_pos,
        rpi,
        active,
        far_n,
        far_tok,
        far_page,
        far_size,
        far_start,
        far=1535,
    )
    assert int(far_n[0]) == 0
    fn = int(far_n[2])
    assert 1 <= fn <= HIDRAFT_MAX_PICKED_PAGES
    assert int(far_tok[2]) <= 1535
    pages = far_page[2, :fn].tolist()
    assert pages == sorted(pages)


@pytest.mark.parametrize("ring_mode", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("compact_rope", [True, False])
def test_hidraft_attend_matches_dense_reference(
    ring_mode: bool, causal: bool, compact_rope: bool
):
    torch.manual_seed(42)
    dev = "cuda"
    R, CTX, B, HQ, KVH, D = 4, 4096, 4, 8, 2, 64
    scale = 1.0 / math.sqrt(D)
    window, recent = 2047, 512
    cos, sin = rope_tables(10000.0, D, CTX + 128, dev)

    bs = 2
    rpi = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    # Req 0: short (far_n=0, n=300); Req 1: long (far_n=2, n=3000)
    seq_lens = torch.tensor([300, 3000], dtype=torch.int32, device=dev)
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    far_n = torch.tensor([0, 0, 2, 0], dtype=torch.int32, device=dev)
    far_tok = torch.tensor([0, 0, 128, 0], dtype=torch.int32, device=dev)
    far_page = torch.full((R, 24), -1, dtype=torch.int32, device=dev)
    far_size = torch.zeros((R, 24), dtype=torch.int32, device=dev)
    far_start = torch.zeros((R, 24), dtype=torch.int32, device=dev)
    far_slot = torch.full((R, 24), -1, dtype=torch.int32, device=dev)
    far_page[2, :2] = torch.tensor([3, 15], dtype=torch.int32, device=dev)
    far_size[2, :2] = torch.tensor([64, 64], dtype=torch.int32, device=dev)
    far_start[2, :2] = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    far_slot[2, :2] = torch.tensor([2, 7], dtype=torch.int32, device=dev)

    q = torch.randn(bs * B, HQ * D, dtype=torch.bfloat16, device=dev)
    k_blk = torch.randn(bs * B, KVH * D, dtype=torch.bfloat16, device=dev)
    v_blk = torch.randn(bs * B, KVH * D, dtype=torch.bfloat16, device=dev)

    full_k = torch.randn(R, CTX, KVH, D, dtype=torch.bfloat16, device=dev)
    full_v = torch.randn(R, CTX, KVH, D, dtype=torch.bfloat16, device=dev)

    if ring_mode:
        rpr, sink = 2176, 64
        kv_k = torch.zeros(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)
        kv_v = torch.zeros(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)
        for b_idx, r in enumerate([0, 2]):
            n = int(seq_lens[b_idx])
            lo = max(0, n - rpr)
            pos = torch.arange(lo, n, device=dev)
            rows = sink + r * rpr + (pos % rpr)
            kv_k[rows] = full_k[r, pos]
            kv_v[rows] = full_v[r, pos]
        stage_k = torch.zeros(16, 64, KVH, D, dtype=torch.bfloat16, device=dev)
        stage_v = torch.zeros(16, 64, KVH, D, dtype=torch.bfloat16, device=dev)
        stage_k[2] = full_k[2, 3 * 64 : 4 * 64]
        stage_v[2] = full_v[2, 3 * 64 : 4 * 64]
        stage_k[7] = full_k[2, 15 * 64 : 16 * 64]
        stage_v[7] = full_v[2, 15 * 64 : 16 * 64]
        out = hidraft_attend(
            q,
            k_blk,
            v_blk,
            kv_k,
            kv_v,
            rpi,
            seq_lens,
            PageSelection(
                min_pos, far_n, far_tok, far_page, far_size, far_start, far_slot
            ),
            cos if compact_rope else None,
            sin if compact_rope else None,
            scale=scale,
            window=window,
            recent=recent,
            causal=causal,
            compact_rope=compact_rope,
            stage_k=stage_k,
            stage_v=stage_v,
            rpr=rpr,
            sink=sink,
        )
    else:
        r2t = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
        kv_k = full_k.reshape(R * CTX, KVH, D)
        kv_v = full_v.reshape(R * CTX, KVH, D)
        out = hidraft_attend(
            q,
            k_blk,
            v_blk,
            kv_k,
            kv_v,
            rpi,
            seq_lens,
            PageSelection(min_pos, far_n, far_tok, far_page, far_size, far_start, None),
            cos if compact_rope else None,
            sin if compact_rope else None,
            scale=scale,
            window=window,
            recent=recent,
            causal=causal,
            compact_rope=compact_rope,
            req_to_token=r2t,
        )

    # Dense PyTorch reference
    rep = HQ // KVH
    for b_idx, r in enumerate([0, 2]):
        n = int(seq_lens[b_idx])
        fn = int(far_n[r])
        run = recent if fn > 0 else min(n, window)
        ft = int(far_tok[r]) if fn > 0 else 0
        c0 = n - run - ft
        k_list, v_list, cpos_list = [], [], []
        if fn > 0:
            for i in range(fn):
                pg = int(far_page[r, i])
                sz = int(far_size[r, i])
                st = int(far_start[r, i])
                kf = full_k[r, pg * 64 : pg * 64 + sz].float()
                if compact_rope:
                    delta = torch.full(
                        (sz,), c0 + st - pg * 64, dtype=torch.int64, device=dev
                    )
                    kf = rope_shift(kf, delta, cos, sin)
                k_list.append(kf)
                v_list.append(full_v[r, pg * 64 : pg * 64 + sz].float())
                cpos_list.append(torch.arange(c0 + st, c0 + st + sz, device=dev))
        k_list.append(full_k[r, n - run : n].float())
        v_list.append(full_v[r, n - run : n].float())
        cpos_list.append(torch.arange(n - run, n, device=dev))
        kb = k_blk[b_idx * B : (b_idx + 1) * B].view(B, KVH, D).float()
        vb = v_blk[b_idx * B : (b_idx + 1) * B].view(B, KVH, D).float()
        K_all = torch.cat(k_list + [kb], dim=0)
        V_all = torch.cat(v_list + [vb], dim=0)
        cpos_all = torch.cat(cpos_list, dim=0)

        qb = q[b_idx * B : (b_idx + 1) * B].view(B, HQ, D).float()
        ref_o = torch.zeros_like(qb)
        for t in range(B):
            lim = n + t - window
            ctx_vis = cpos_all >= lim
            if fn > 0 and not compact_rope:
                ctx_vis[:ft] = True
            blk_vis = (
                torch.arange(B, device=dev) <= t
                if causal
                else torch.ones(B, dtype=torch.bool, device=dev)
            )
            vis = torch.cat([ctx_vis, blk_vis], dim=0)
            for h in range(HQ):
                g = h // rep
                sc = (qb[t, h] @ K_all[:, g].T) * scale
                sc = sc.masked_fill(~vis, float("-inf"))
                ref_o[t, h] = torch.softmax(sc, dim=-1) @ V_all[:, g]
        got = out[b_idx * B : (b_idx + 1) * B].view(B, HQ, D).float()
        err = (got - ref_o).abs().max().item()
        assert err < 2e-2, (
            f"ring={ring_mode} causal={causal} compact={compact_rope} b={b_idx} err={err}"
        )


def test_build_sparse_indices_and_cuda_graph_capture():
    dev = "cuda"
    R = 4
    far_n = torch.tensor([0, 2, 0, 0], dtype=torch.int32, device=dev)
    far_tok = torch.tensor([0, 128, 0, 0], dtype=torch.int32, device=dev)
    far_page = torch.full((R, 24), -1, dtype=torch.int32, device=dev)
    far_size = torch.zeros((R, 24), dtype=torch.int32, device=dev)
    far_start = torch.zeros((R, 24), dtype=torch.int32, device=dev)
    far_page[1, :2] = torch.tensor([1, 4], dtype=torch.int32, device=dev)
    far_size[1, :2] = torch.tensor([64, 64], dtype=torch.int32, device=dev)
    far_start[1, :2] = torch.tensor([0, 64], dtype=torch.int32, device=dev)

    lp = torch.tensor([100, 3000], dtype=torch.int32, device=dev)
    t2b = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    rpi = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    idx = build_sparse_indices(
        lp,
        t2b,
        rpi,
        rows=3,
        width=2048,
        window=2048,
        recent=512,
        sel=PageSelection(far_n, far_n, far_tok, far_page, far_size, far_start),
    )
    # Row 0 (short, no pick): 0..100 then -1
    assert idx[0, :101].tolist() == list(range(101))
    assert int(idx[0, 101]) == -1
    # Row 1 (picked pages 1 & 4 + recent 512): 64..127, 256..319, 2489..3000
    assert idx[1, :64].tolist() == list(range(64, 128))
    assert idx[1, 64:128].tolist() == list(range(256, 320))
    assert idx[1, 128:640].tolist() == list(range(3000 - 511, 3001))
    assert int(idx[1, 640]) == -1
    # Row 2 (padding): token 0 then -1
    assert int(idx[2, 0]) == 0 and int(idx[2, 1]) == -1

    # Verify full CUDA graph capture + replay of keep -> page_mass -> select_pages
    B, NQ, HQ, KVH, D, CTX = 8, 8, 8, 2, 64, 4096
    qb = torch.randn(2, B, HQ, D, dtype=torch.bfloat16, device=dev)
    qprev = torch.zeros(R, B, HQ, D, dtype=torch.bfloat16, device=dev)
    tq = torch.zeros(R, NQ, HQ, D, dtype=torch.bfloat16, device=dev)
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=dev)
    prev_n = torch.full((R,), -1, dtype=torch.int32, device=dev)
    pos = (
        torch.tensor([500, 3000], dtype=torch.int32, device=dev)[:, None]
        + torch.arange(B, dtype=torch.int32, device=dev)
    ).reshape(-1)
    nk = torch.zeros(2, dtype=torch.int32, device=dev)
    cut = torch.zeros(2, dtype=torch.int32, device=dev)
    act = torch.zeros(2, dtype=torch.int8, device=dev)
    r2t = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
    kc = torch.randn(R * CTX, KVH, D, dtype=torch.bfloat16, device=dev)
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    mass = torch.zeros(2, CTX // 64, dtype=torch.float32, device=dev)
    ws = ScanWorkspace(2, KVH, 32, CTX // 64, 2 * KVH * 64, dev)

    def step():
        keep_verify_queries(
            qb, qprev, tq, qpos, prev_n, rpi, pos, nk, cut, act, budget=2047, recent=512
        )
        page_mass(tq, qpos, rpi, nk, cut, r2t, kc, 1.0 / math.sqrt(D), out=mass, ws=ws)
        select_pages(
            mass,
            cut,
            min_pos,
            rpi,
            act,
            far_n,
            far_tok,
            far_page,
            far_size,
            far_start,
            far=1535,
        )

    step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    g.replay()
    torch.cuda.synchronize()
    assert int(far_n[0]) == 0 and int(far_n[1]) > 0


def test_mla_non_pow2_head_dim_page_mass():
    """Verify page_mass on MLA-style KV buffer (KVH=1, D=576 = kv_lora_rank 512 + rope 64)."""
    torch.manual_seed(11)
    dev = "cuda"
    R, NQ, HQ, KVH, D = 2, 4, 16, 1, 576
    CTX = 2048
    n_keys_v = 1024
    cut_v = 512
    scale = 1.0 / math.sqrt(D)

    tq = torch.randn(R, NQ, HQ, D, dtype=torch.bfloat16, device=dev) * 0.2
    qpos = torch.full((R, NQ), -1, dtype=torch.int32, device=dev)
    qpos[0] = torch.tensor([1020, 1021, 1022, 1023], dtype=torch.int32, device=dev)
    r2t = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
    kc = torch.randn(R * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.2

    rpi = torch.tensor([0], dtype=torch.int32, device=dev)
    nk = torch.tensor([n_keys_v], dtype=torch.int32, device=dev)
    cut = torch.tensor([cut_v], dtype=torch.int32, device=dev)
    mass = page_mass(tq, qpos, rpi, nk, cut, r2t, kc, scale)

    # Dense fp32 reference
    q_ref = tq[0].float()  # [NQ, HQ, D]
    k_ref = kc[r2t[0, :n_keys_v].long(), 0].float()  # [n_keys_v, D]
    logits = torch.einsum("qhd,kd->qhk", q_ref, k_ref) * scale
    pos_k = torch.arange(n_keys_v, device=dev)[None, None, :]
    logits = logits.masked_fill(pos_k > qpos[0, :, None, None], float("-inf"))
    probs = torch.softmax(logits, dim=-1)[..., :cut_v]
    ref_mass = probs.reshape(NQ, HQ, cut_v // 64, 64).sum(dim=(0, 1, 3))

    err = (mass[0, : cut_v // 64] - ref_mass).abs().max().item()
    assert err < 2e-2, f"MLA D=576 page_mass max abs err={err}"


def test_hidraft_attend_direct_out_single_split_matches_multi_split():
    """Verify DIRECT_OUT (splits=1) matches multi-split (splits=4) within bf16 tolerance."""
    torch.manual_seed(17)
    dev = "cuda"
    bs, B, HQ, KVH, D = 2, 8, 8, 2, 128
    CTX = 2048
    q = torch.randn(bs * B, HQ, D, dtype=torch.bfloat16, device=dev) * 0.3
    kb = torch.randn(bs * B, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    vb = torch.randn(bs * B, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    kv_k = torch.randn(bs * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    kv_v = torch.randn(bs * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    r2t = torch.arange(bs * CTX, dtype=torch.int32, device=dev).view(bs, CTX)
    rpi = torch.arange(bs, dtype=torch.int32, device=dev)
    seq = torch.tensor([1600, 1800], dtype=torch.int32, device=dev)
    minp = torch.zeros(bs, dtype=torch.int32, device=dev)
    far_n = torch.tensor([2, 0], dtype=torch.int32, device=dev)
    far_tok = torch.tensor([128, 0], dtype=torch.int32, device=dev)
    far_page = torch.full((bs, 16), -1, dtype=torch.int32, device=dev)
    far_size = torch.zeros((bs, 16), dtype=torch.int32, device=dev)
    far_start = torch.zeros((bs, 16), dtype=torch.int32, device=dev)
    far_page[0, :2] = torch.tensor([2, 7], dtype=torch.int32, device=dev)
    far_size[0, :2] = torch.tensor([64, 64], dtype=torch.int32, device=dev)
    far_start[0, :2] = torch.tensor([0, 64], dtype=torch.int32, device=dev)
    cos, sin = rope_tables(1e6, D, CTX + 128, dev)

    out1 = hidraft_attend(
        q,
        kb,
        vb,
        kv_k,
        kv_v,
        rpi,
        seq,
        PageSelection(minp, far_n, far_tok, far_page, far_size, far_start, None),
        cos,
        sin,
        scale=1.0 / math.sqrt(D),
        window=2047,
        recent=512,
        causal=True,
        compact_rope=True,
        req_to_token=r2t,
        splits=1,
    )
    out4 = hidraft_attend(
        q,
        kb,
        vb,
        kv_k,
        kv_v,
        rpi,
        seq,
        PageSelection(minp, far_n, far_tok, far_page, far_size, far_start, None),
        cos,
        sin,
        scale=1.0 / math.sqrt(D),
        window=2047,
        recent=512,
        causal=True,
        compact_rope=True,
        req_to_token=r2t,
        splits=4,
    )
    err = (out1.float() - out4.float()).abs().max().item()
    assert err < 1e-2, f"splits=1 vs splits=4 max abs err={err}"


def test_hidraft_attend_fp8_kv_scales():
    """FP8 cached KV with k/v scales matches the same call on the dequantized cache."""
    torch.manual_seed(19)
    dev = "cuda"
    bs, B, HQ, KVH, D, CTX = 2, 8, 8, 2, 128, 2048
    k_scale, v_scale = 0.02, 0.03
    q = torch.randn(bs * B, HQ, D, dtype=torch.bfloat16, device=dev) * 0.3
    kb = torch.randn(bs * B, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    vb = torch.randn(bs * B, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    k8 = (torch.randn(bs * CTX, KVH, D, device=dev) * 0.3 / k_scale).to(
        torch.float8_e4m3fn
    )
    v8 = (torch.randn(bs * CTX, KVH, D, device=dev) * 0.3 / v_scale).to(
        torch.float8_e4m3fn
    )
    r2t = torch.arange(bs * CTX, dtype=torch.int32, device=dev).view(bs, CTX)
    rpi = torch.arange(bs, dtype=torch.int32, device=dev)
    seq = torch.tensor([1600, 1800], dtype=torch.int32, device=dev)
    zeros = torch.zeros((bs, 16), dtype=torch.int32, device=dev)
    sel = PageSelection(rpi * 0, rpi * 0, rpi * 0, zeros - 1, zeros, zeros, None)
    common = dict(
        scale=1.0 / math.sqrt(D),
        window=2047,
        recent=512,
        causal=False,
        compact_rope=False,
        req_to_token=r2t,
    )
    out8 = hidraft_attend(
        q,
        kb,
        vb,
        k8.view(torch.uint8),
        v8.view(torch.uint8),
        rpi,
        seq,
        sel,
        None,
        None,
        k_scale=k_scale,
        v_scale=v_scale,
        **common,
    )
    kd = (k8.float() * k_scale).to(torch.bfloat16)
    vd = (v8.float() * v_scale).to(torch.bfloat16)
    ref = hidraft_attend(q, kb, vb, kd, vd, rpi, seq, sel, None, None, **common)
    err = (out8.float() - ref.float()).abs().max().item()
    assert err < 2e-2, f"fp8 scaled vs dequantized max abs err={err}"
