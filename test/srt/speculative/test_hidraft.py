"""Unit and GPU kernel tests for HiDraft."""

from __future__ import annotations

import math

import pytest
import torch

from sglang.kernels.ops.speculative.hidraft import (
    PAGE_SIZE,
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
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HiDraftConfig,
    parse_hidraft_config,
)
from sglang.srt.speculative.hidraft.tier import DraftPageTier

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_config_parsing_and_validation():
    cfg = parse_hidraft_config(None)
    assert cfg.budget == 0 and cfg.recent == 512 and cfg.offload is True

    cfg2 = parse_hidraft_config('{"budget": 2047, "recent": 512, "host_memory_gb": 2.0, "compact_rope": false}')
    assert cfg2.budget == 2047 and cfg2.host_memory_gb == 2.0 and cfg2.compact_rope is False

    with pytest.raises(ValueError, match="Unknown keys"):
        parse_hidraft_config('{"bogus": 1}')
    with pytest.raises(ValueError, match="must be > recent"):
        parse_hidraft_config('{"budget": 512, "recent": 512}')
    with pytest.raises(ValueError, match="exceeds max"):
        parse_hidraft_config('{"budget": 4096, "recent": 512}')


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
    pos = (base_pos[:, None] + torch.arange(B, dtype=torch.int32, device=dev)[None, :]).reshape(-1)
    nk = torch.zeros(3, dtype=torch.int32, device=dev)
    cut = torch.zeros(3, dtype=torch.int32, device=dev)
    act = torch.zeros(3, dtype=torch.int8, device=dev)

    keep_verify_queries(qb, qprev, tq, qpos, prev_n, rpi, pos, nk, cut, act, budget=2047, recent=512)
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
    far_page = torch.full((R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev)
    far_size = torch.zeros((R, HIDRAFT_MAX_PICKED_PAGES), dtype=torch.int32, device=dev)
    far_start = torch.zeros((R, HIDRAFT_MAX_PICKED_PAGES), dtype=torch.int32, device=dev)
    select_pages(mass, cut, min_pos, rpi, active, far_n, far_tok, far_page, far_size, far_start, far=1535)
    assert int(far_n[0]) == 0
    fn = int(far_n[2])
    assert 1 <= fn <= HIDRAFT_MAX_PICKED_PAGES
    assert int(far_tok[2]) <= 1535
    pages = far_page[2, :fn].tolist()
    assert pages == sorted(pages)


def test_pooled_tier_lazy_spill_and_graceful_fallback():
    torch.manual_seed(1)
    dev = torch.device("cuda")
    R, CTX, L, KVH, D = 8, 4096, 2, 2, 64
    rpr, sink = 2176, 64
    ring_k = [torch.randn(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    ring_v = [torch.randn(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)

    # Small stage pool (only 2 groups) to also test graceful pool saturation!
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.25, stage_slots=48, stage_memory_mb=1)
    tier = DraftPageTier(
        cfg=cfg,
        max_reqs=R,
        max_ctx=CTX,
        num_layers=L,
        num_kv_heads=KVH,
        head_dim=D,
        dtype=torch.bfloat16,
        device=dev,
        budget=2047,
        ring_k=ring_k,
        ring_v=ring_v,
        rpr=rpr,
        sink=sink,
        min_pos=min_pos,
    )

    # Short request (1000 tokens): zero host pages, zero GPU stage groups!
    tier.ensure_pages_for_prefill([0], [0], [1000])
    st = tier.stats()
    assert st["host_pages_used"] == 0 and st["stage_groups_used"] == 0

    # Short request grows past spill_threshold (2047 - 128 = 1919) during decode -> lazy spill!
    tier.ensure_pages_for_decode([0], [1984])
    st = tier.stats()
    assert st["host_pages_used"] > 0 and st["stage_groups_used"] == 1

    # Verify spilled pages in host match ring bit-for-bit!
    torch.cuda.synchronize()
    for p in range(0, 30):
        hp = int(tier.host_page_table[0, p])
        assert hp >= 0
        for li in range(L):
            pos = torch.arange(p * 64, (p + 1) * 64, device=dev)
            rows = sink + 0 * rpr + (pos % rpr)
            assert torch.equal(tier.host_dev[hp, li, 0], ring_k[li][rows])
            assert torch.equal(tier.host_dev[hp, li, 1], ring_v[li][rows])

    # Plan + gather picked pages into GPU stage and verify bit-for-bit equality
    far_n = torch.zeros(R, dtype=torch.int32, device=dev)
    far_tok = torch.zeros(R, dtype=torch.int32, device=dev)
    far_page = torch.full((R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev)
    far_slot = torch.full((R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev)
    far_n[0] = 3
    far_tok[0] = 192
    far_page[0, :3] = torch.tensor([0, 5, 12], dtype=torch.int32, device=dev)
    rpi = torch.tensor([0], dtype=torch.int32, device=dev)
    act = torch.tensor([1], dtype=torch.int8, device=dev)
    tier.fetch(rpi, far_n, far_tok, far_page, far_slot, active=act)
    torch.cuda.synchronize()
    for i, pg in enumerate([0, 5, 12]):
        sl = int(far_slot[0, i])
        hp = int(tier.host_page_table[0, pg])
        assert sl >= 0
        assert torch.equal(tier.cache.stage[sl], tier.host_dev[hp])

    # Release slot -> returns all host pages and stage group cleanly
    tier.release_slot(0)
    st = tier.stats()
    assert st["host_pages_used"] == 0 and st["stage_groups_used"] == 0


@pytest.mark.parametrize("ring_mode", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("compact_rope", [True, False])
def test_hidraft_attend_matches_dense_reference(ring_mode: bool, causal: bool, compact_rope: bool):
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
            q, k_blk, v_blk, kv_k, kv_v, rpi, seq_lens, min_pos,
            far_n, far_tok, far_page, far_size, far_start,
            cos if compact_rope else None, sin if compact_rope else None,
            scale=scale, window=window, recent=recent, causal=causal,
            compact_rope=compact_rope, stage_k=stage_k, stage_v=stage_v,
            far_slot=far_slot, rpr=rpr, sink=sink,
        )
    else:
        r2t = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
        kv_k = full_k.reshape(R * CTX, KVH, D)
        kv_v = full_v.reshape(R * CTX, KVH, D)
        out = hidraft_attend(
            q, k_blk, v_blk, kv_k, kv_v, rpi, seq_lens, min_pos,
            far_n, far_tok, far_page, far_size, far_start,
            cos if compact_rope else None, sin if compact_rope else None,
            scale=scale, window=window, recent=recent, causal=causal,
            compact_rope=compact_rope, req_to_token=r2t,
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
                    delta = torch.full((sz,), c0 + st - pg * 64, dtype=torch.int64, device=dev)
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
            blk_vis = torch.arange(B, device=dev) <= t if causal else torch.ones(B, dtype=torch.bool, device=dev)
            vis = torch.cat([ctx_vis, blk_vis], dim=0)
            for h in range(HQ):
                g = h // rep
                sc = (qb[t, h] @ K_all[:, g].T) * scale
                sc = sc.masked_fill(~vis, float("-inf"))
                ref_o[t, h] = torch.softmax(sc, dim=-1) @ V_all[:, g]
        got = out[b_idx * B : (b_idx + 1) * B].view(B, HQ, D).float()
        err = (got - ref_o).abs().max().item()
        assert err < 2e-2, f"ring={ring_mode} causal={causal} compact={compact_rope} b={b_idx} err={err}"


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
        lp, t2b, rpi, rows=3, width=2048, window=2048, recent=512,
        far=(far_n, far_tok, far_page, far_size, far_start),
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
    pos = (torch.tensor([500, 3000], dtype=torch.int32, device=dev)[:, None] + torch.arange(B, dtype=torch.int32, device=dev)).reshape(-1)
    nk = torch.zeros(2, dtype=torch.int32, device=dev)
    cut = torch.zeros(2, dtype=torch.int32, device=dev)
    act = torch.zeros(2, dtype=torch.int8, device=dev)
    r2t = torch.arange(R * CTX, dtype=torch.int32, device=dev).view(R, CTX)
    kc = torch.randn(R * CTX, KVH, D, dtype=torch.bfloat16, device=dev)
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    mass = torch.zeros(2, CTX // 64, dtype=torch.float32, device=dev)
    ws = ScanWorkspace(2, KVH, 32, CTX // 64, 2 * KVH * 64, dev)

    def step():
        keep_verify_queries(qb, qprev, tq, qpos, prev_n, rpi, pos, nk, cut, act, budget=2047, recent=512)
        page_mass(tq, qpos, rpi, nk, cut, r2t, kc, 1.0 / math.sqrt(D), out=mass, ws=ws)
        select_pages(mass, cut, min_pos, rpi, act, far_n, far_tok, far_page, far_size, far_start, far=1535)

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
        q, kb, vb, kv_k, kv_v, rpi, seq, minp,
        far_n, far_tok, far_page, far_size, far_start, cos, sin,
        scale=1.0 / math.sqrt(D), window=2047, recent=512,
        causal=True, compact_rope=True, req_to_token=r2t, splits=1,
    )
    out4 = hidraft_attend(
        q, kb, vb, kv_k, kv_v, rpi, seq, minp,
        far_n, far_tok, far_page, far_size, far_start, cos, sin,
        scale=1.0 / math.sqrt(D), window=2047, recent=512,
        causal=True, compact_rope=True, req_to_token=r2t, splits=4,
    )
    err = (out1.float() - out4.float()).abs().max().item()
    assert err < 1e-2, f"splits=1 vs splits=4 max abs err={err}"


@pytest.mark.parametrize("page_size", [1, 16])
def test_eagle_tree_branch_mode_matches_dense_reference(page_size: int):
    """Verify EAGLE topk > 1 tree decode (BRANCH_MODE=True) matches exact branch reference."""
    torch.manual_seed(23)
    dev = "cuda"
    bs, topk, num_steps, step = 2, 4, 4, 2
    HQ, KVH, D = 8, 2, 128
    CTX = 2048
    scale = 1.0 / math.sqrt(D)
    base_lens = [900, 1400]

    q = torch.randn(bs * topk, HQ, D, dtype=torch.bfloat16, device=dev) * 0.3
    kb = torch.randn(bs * topk, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    vb = torch.randn(bs * topk, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    kv_k = torch.randn(bs * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    kv_v = torch.randn(bs * CTX, KVH, D, dtype=torch.bfloat16, device=dev) * 0.3
    r2t = torch.arange(bs * CTX, dtype=torch.int32, device=dev).view(bs, CTX)
    rpi = torch.arange(bs, dtype=torch.int32, device=dev)
    seq = torch.tensor(base_lens, dtype=torch.int32, device=dev)
    bpos = seq + step
    minp = torch.zeros(bs, dtype=torch.int32, device=dev)
    far_n = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    far_tok = torch.tensor([64, 128], dtype=torch.int32, device=dev)
    far_page = torch.full((bs, 16), -1, dtype=torch.int32, device=dev)
    far_size = torch.zeros((bs, 16), dtype=torch.int32, device=dev)
    far_start = torch.zeros((bs, 16), dtype=torch.int32, device=dev)
    far_page[0, :1] = torch.tensor([1], dtype=torch.int32, device=dev)
    far_size[0, :1] = torch.tensor([64], dtype=torch.int32, device=dev)
    far_start[0, :1] = torch.tensor([0], dtype=torch.int32, device=dev)
    far_page[1, :2] = torch.tensor([0, 5], dtype=torch.int32, device=dev)
    far_size[1, :2] = torch.tensor([64, 64], dtype=torch.int32, device=dev)
    far_start[1, :2] = torch.tensor([0, 64], dtype=torch.int32, device=dev)

    out = hidraft_attend(
        q, kb, vb, kv_k, kv_v, rpi, seq, minp,
        far_n, far_tok, far_page, far_size, far_start, None, None,
        scale=scale, window=2047, recent=512,
        causal=False, compact_rope=False, req_to_token=r2t,
        branch_positions=bpos, branch_page_size=page_size, branch_max_steps=num_steps,
    )

    # Exact dense reference per (request, branch)
    rep = HQ // KVH
    for b in range(bs):
        n = base_lens[b]
        last_page = n % page_size
        prefix_base = n - last_page
        num_new_pages = (last_page + num_steps + page_size - 1) // page_size
        # Shared far + recent indices
        shared_pos = []
        for fi in range(int(far_n[b])):
            pg = int(far_page[b, fi])
            shared_pos.extend(range(pg * 64, pg * 64 + 64))
        shared_pos.extend(range(n - 512, n))
        shared_tok = r2t[b, shared_pos].long()
        k_shared = kv_k[shared_tok].float()  # [S, KVH, D]
        v_shared = kv_v[shared_tok].float()
        for t in range(topk):
            row = b * topk + t
            bcol0 = prefix_base + t * num_new_pages * page_size + last_page
            btoks = r2t[b, bcol0 : bcol0 + step].long()
            kt = torch.cat([k_shared, kv_k[btoks].float(), kb[row : row + 1].float()], dim=0)
            vt = torch.cat([v_shared, kv_v[btoks].float(), vb[row : row + 1].float()], dim=0)
            kt_exp = kt.repeat_interleave(rep, dim=1)  # [K, HQ, D]
            vt_exp = vt.repeat_interleave(rep, dim=1)
            sc = torch.einsum("hd,khd->hk", q[row].float(), kt_exp) * scale
            w = torch.softmax(sc, dim=-1)
            ref = torch.einsum("hk,khd->hd", w, vt_exp)
            err = (out[row].float() - ref).abs().max().item()
            assert err < 2e-2, f"tree topk>1 (page_size={page_size}, b={b}, t={t}) err={err}"


def test_radix_prefix_hit_min_pos_tier_and_attend():
    """Verify DraftPageTier with non-zero RadixCache prefix floor (min_pos > 0)."""
    torch.manual_seed(31)
    dev = "cuda"
    L, KVH, D = 2, 2, 64
    R, CTX, RPR, SINK = 2, 4096, 2064, 1
    ring_k = [torch.zeros(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    ring_v = [torch.zeros_like(ring_k[0]) for _ in range(L)]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.05)
    tier = DraftPageTier(
        cfg=cfg, max_reqs=R, max_ctx=CTX, num_layers=L, num_kv_heads=KVH, head_dim=D,
        dtype=torch.bfloat16, device=dev, budget=2047, ring_k=ring_k, ring_v=ring_v,
        rpr=RPR, sink=SINK, min_pos=min_pos,
    )
    # Request 0 has a 1024-token RadixCache prefix hit; extending by 1500 tokens (end=2524):
    # end - min_pos = 1500 <= spill_threshold (1919), so ZERO host pages should be allocated!
    min_pos[0] = 1024
    tier.set_min_pos(0, 1024)
    tier.ensure_pages_for_prefill([0], [1024], [1500])
    assert tier.stats()["host_pages_used"] == 0

    # Extending past min_pos + spill_threshold (end=3200, end - min_pos = 2176 > 1919):
    # should allocate ONLY pages [1024//64 .. ceil(3200/64)) = pages 16..49 (34 pages), NOT 0..15!
    tier.ensure_pages_for_prefill([0], [1024], [2176])
    assert tier.stats()["host_pages_used"] == (3200 // 64 - 1024 // 64)
    assert (tier.host_page_table[0, :16] == -1).all()
    assert (tier.host_page_table[0, 16:50] >= 0).all()
    tier.release_slot(0)
    assert tier.stats()["host_pages_used"] == 0


def test_pooled_host_copy_from_ring_with_commit_lens():
    """Verify DraftPageTier.copy_from_ring mirrors committed rows and skips rejected/short rows."""
    torch.manual_seed(41)
    dev = "cuda"
    L, KVH, D = 2, 4, 64
    R, CTX, RPR, SINK = 2, 4096, 2064, 1
    ring_k = [torch.randn(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    ring_v = [torch.randn(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.05)
    tier = DraftPageTier(
        cfg=cfg, max_reqs=R, max_ctx=CTX, num_layers=L, num_kv_heads=KVH, head_dim=D,
        dtype=torch.bfloat16, device=dev, budget=2047, ring_k=ring_k, ring_v=ring_v,
        rpr=RPR, sink=SINK, min_pos=min_pos,
    )
    # Slot 0 is long (allocated host pages); slot 1 is short (hp == -1 -> must be skipped).
    tier.ensure_pages_for_prefill([0], [0], [2100])
    stride = 4
    pos = torch.tensor([64, 65, 66, 67, 10, 11, 12, 13], dtype=torch.int64, device=dev)
    slots = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64, device=dev)
    locs = SINK + slots * RPR + (pos % RPR)
    # Zero host first, then commit only first 2 tokens of slot 0 (pos 64, 65; NOT 66, 67).
    tier.host.zero_()
    commit_lens = torch.tensor([2, 4], dtype=torch.int32, device=dev)
    tier.copy_from_ring(locs, pos, commit_lens=commit_lens, row_width=stride)
    torch.cuda.synchronize()
    hp0 = int(tier.host_page_table[0, 1].item())
    assert hp0 >= 0
    for li in range(L):
        for j in range(2):
            assert torch.equal(tier.host[hp0, li, 0, j], ring_k[li][int(locs[j])].cpu())
            assert torch.equal(tier.host[hp0, li, 1, j], ring_v[li][int(locs[j])].cpu())
        # Rejected tokens j=2,3 must remain zero
        assert (tier.host[hp0, li, 0, 2:4] == 0).all()
        assert (tier.host[hp0, li, 1, 2:4] == 0).all()
    assert tier.stats()["host_pages_used"] > 0
    tier.release_slot(0)
    assert tier.stats()["host_pages_used"] == 0
