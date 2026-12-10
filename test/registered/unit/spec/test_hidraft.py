"""Unit tests for the HiDraft runtime."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.speculative.hidraft import PageSelection
from sglang.srt.speculative.hidraft.config import (
    HIDRAFT_MAX_PICKED_PAGES,
    HiDraftConfig,
    parse_hidraft_config,
)
from sglang.srt.speculative.hidraft.tier import DraftPageTier
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_config_parsing_and_validation():
    cfg = parse_hidraft_config(None)
    assert cfg.budget == 0 and cfg.recent == 512 and cfg.offload is True

    cfg2 = parse_hidraft_config(
        '{"budget": 2047, "recent": 512, "host_memory_gb": 2.0, "compact_rope": false}'
    )
    assert (
        cfg2.budget == 2047
        and cfg2.host_memory_gb == 2.0
        and cfg2.compact_rope is False
    )

    with pytest.raises(ValueError, match="Unknown keys"):
        parse_hidraft_config('{"bogus": 1}')
    with pytest.raises(ValueError, match="must be > recent"):
        parse_hidraft_config('{"budget": 512, "recent": 512}')
    with pytest.raises(ValueError, match="exceeds max"):
        parse_hidraft_config('{"budget": 4096, "recent": 512}')


@pytest.mark.parametrize(
    "user_backend,target_backend,sm100,mla,expect",
    [
        (None, "triton", True, False, "fa4"),  # B200 hybrid target: pick fa4
        (None, "triton", False, False, "fa3"),  # Hopper: pick fa3
        (None, "fa3", False, False, None),  # already ring capable
        ("triton", "triton", True, False, None),  # user choice wins
        (None, "triton", True, True, None),  # MLA drafts keep their backend
    ],
)
def test_dspark_ring_backend_autoselect(
    monkeypatch, user_backend, target_backend, sm100, mla, expect
):
    """HiDraft DSpark picks a ring-capable draft backend when none was chosen."""
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_draft_attention_backend=user_backend,
    )
    declared = {}
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "resolved_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attention_backends_of", lambda _: (target_backend, None))
    monkeypatch.setattr(
        hook, "get_platform", lambda: SimpleNamespace(is_sm100=sm100, is_sm90=not sm100)
    )
    monkeypatch.setattr(
        hook, "declare_resolution", lambda _sa, _src, **kw: declared.update(kw)
    )
    hook._pick_hidraft_dspark_ring_backend(None, SimpleNamespace(is_mla=mla))
    assert declared.get("speculative_draft_attention_backend") == expect


def test_auto_stage_groups_sizing():
    """Default staging pool: up to 64 groups in 25% of free GPU memory, never < 32."""
    from sglang.srt.speculative.hidraft.tier import auto_stage_groups

    gib, group = 1 << 30, 60 << 20  # ~60 MiB per group (Qwen3.8-27B DFlash2/DSpark)
    assert auto_stage_groups(group, 15 * gib) == 64  # B200 headroom: full 64
    assert auto_stage_groups(group, 10 * gib) == 42  # partial: 2.5 GiB / 60 MiB
    assert auto_stage_groups(group, 2 * gib) == 32  # tight: keep the old floor
    assert auto_stage_groups(group, 0) == 32


def test_default_host_pages_follows_hicache():
    """The draft prefix cache follows the target cache: capped at the live pages
    without HiCache, sized to HiCache's host pool with it."""
    from sglang.srt.speculative.hidraft.tier import default_host_pages

    mib, gib = 1 << 20, 1 << 30  # 1.25 MiB pages: 5 layers x 8 heads x 128 dim, bf16
    kw = dict(live_pages=5778, page_bytes=5 * mib // 4, ram_bytes=2048 * gib)
    gpu = default_host_pages(cache_tokens=129408, **kw)
    assert gpu == 2528  # 1.25 x 129,408 tokens / 64
    assert default_host_pages(cache_tokens=4 * 129408, **kw) == 5778  # live cap
    assert default_host_pages(cache_tokens=4 * 129408, hicache=True, **kw) == 10110
    # Host RAM still caps it (a quarter per TP rank), and explicit GiB wins.
    small = dict(kw, ram_bytes=16 * gib)
    assert default_host_pages(cache_tokens=4 * 129408, hicache=True, **small) == 3276
    assert default_host_pages(cache_tokens=1, host_memory_gb=12, **kw) == 5778
    assert (
        default_host_pages(cache_tokens=1, host_memory_gb=12, hicache=True, **kw)
        == 9830
    )


def test_pooled_tier_lazy_spill_and_graceful_fallback():
    torch.manual_seed(1)
    dev = torch.device("cuda")
    R, CTX, L, KVH, D = 8, 4096, 2, 2, 64
    rpr, sink = 2176, 64
    ring_k = [
        torch.randn(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    ring_v = [
        torch.randn(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)

    # Small stage pool (only 2 groups) to also test graceful pool saturation!
    cfg = HiDraftConfig(
        budget=2047, recent=512, host_memory_gb=0.25, stage_slots=48, stage_memory_mb=1
    )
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
    far_page = torch.full(
        (R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev
    )
    far_slot = torch.full(
        (R, HIDRAFT_MAX_PICKED_PAGES), -1, dtype=torch.int32, device=dev
    )
    far_n[0] = 3
    far_tok[0] = 192
    far_page[0, :3] = torch.tensor([0, 5, 12], dtype=torch.int32, device=dev)
    rpi = torch.tensor([0], dtype=torch.int32, device=dev)
    act = torch.tensor([1], dtype=torch.int8, device=dev)
    zeros = torch.zeros_like(far_page)
    sel = PageSelection(min_pos, far_n, far_tok, far_page, zeros, zeros, far_slot)
    tier.fetch(rpi, sel, active=act)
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


def test_config_types_and_file_path(tmp_path):
    with pytest.raises(ValueError, match="Invalid --hidraft-config"):
        parse_hidraft_config('{"budget": "abc"}')
    path = tmp_path / "hidraft.json"
    path.write_text('{"budget": 1535, "recent": 256}')
    cfg = parse_hidraft_config(str(path))
    assert cfg.budget == 1535 and cfg.recent == 256


def test_ring_fallback_warns_with_backend_hint(monkeypatch, caplog):
    """A draft backend without a ring path silently kept the full draft KV pool."""
    import logging
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_draft_attention_backend="triton",
        speculative_algorithm="DSPARK",
        attention_backend="triton",
        disaggregation_mode="null",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_host_receive_threshold=1.0,
        enable_unified_memory=False,
        dcp_size=1,
        attn_cp_size=1,
        enable_cp_tp_group_sharing=False,
        speculative_draft_window_size=None,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    with caplog.at_level(logging.WARNING, logger=hook.logger.name):
        hook._resolve_dflash_draft_kv_ring(None)
    msg = " ".join(
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    )
    assert "frees no draft KV memory" in msg and "fa4" in msg


def test_tier_incremental_alloc_and_reclaim():
    """Decode grows a contiguous page range in O(new pages); finished slots are reclaimed."""
    dev = "cuda"
    R, CTX, L, KVH, D, rpr, sink = 4, 8192, 1, 2, 64, 2176, 64
    ring = [torch.zeros(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)]
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.05, stage_memory_mb=1)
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
        ring_k=ring,
        ring_v=ring,
        rpr=rpr,
        sink=sink,
        min_pos=torch.zeros(R, dtype=torch.int32, device=dev),
    )
    tier.ensure_pages_for_prefill([1], [0], [3000])
    used = tier.stats()["host_pages_used"]
    assert used == -(-3000 // 64)
    for ulen in range(3000, 4000, 16):
        tier.ensure_pages_for_decode([1], [ulen])
    hi = -(-3984 // 64) + 1
    assert tier.stats()["host_pages_used"] == hi
    assert (tier.host_page_table[1, :hi] >= 0).all() and (
        tier.host_page_table[1, hi:] == -1
    ).all()
    assert tier.stats()["stage_groups_used"] == 1
    tier.release_slot(1)
    st = tier.stats()
    assert st["host_pages_used"] == 0 and st["stage_groups_used"] == 0
    assert (tier.host_page_table[1] == -1).all()


def test_tier_prefix_cache_retire_and_restore():
    """A finished request's draft pages are cached by token prefix; a prefix hit
    maps them back (copying the partial last page) and refills the ring."""
    torch.manual_seed(5)
    dev = "cuda"
    R, CTX, L, KVH, D, rpr, sink = 4, 8192, 2, 2, 64, 2176, 64
    ring_k = [
        torch.randn(sink + R * rpr, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    ring_v = [torch.randn_like(ring_k[0]) for _ in range(L)]
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.01)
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
        min_pos=torch.zeros(R, dtype=torch.int32, device=dev),
    )
    tokens = list(range(1000))
    # Short request in slot 1 (draft KV only in its ring) finishes.
    tier.set_min_pos(1, 0)
    tier.retire(1, tokens, 999)
    tier.release_slot(1)
    assert tier.stats()["host_pages_cached"] == 16

    # Prefix hit of 900 tokens in slot 2: 14 shared pages + a private copy of page 14.
    assert tier.restore(2, tokens[:900], 900) == 0
    cached = [int(tier.host_page_table[2, j]) for j in range(15)]
    assert all(tier._ref[hp] == 2 for hp in cached[:14])
    assert tier._ref[cached[14]] == 1 and cached[14] not in tier._cached
    torch.cuda.synchronize()
    pos = torch.arange(900, device=dev)
    for li in range(L):
        assert torch.equal(
            ring_k[li][sink + 2 * rpr + pos], ring_k[li][sink + rpr + pos]
        )
        assert torch.equal(
            ring_v[li][sink + 2 * rpr + pos], ring_v[li][sink + rpr + pos]
        )

    # A different prefix misses; a sub-page prefix restores from a partial match.
    assert tier.restore(3, tokens[:500] + [-1] * 400, 900) == 900
    assert tier.restore(3, tokens[:40], 40) == 0
    tier.release_slot(3)

    # Releasing slot 2 keeps the cache; pool pressure evicts idle cached pages.
    tier.release_slot(2)
    assert tier.stats()["host_pages_cached"] == 16
    assert tier._take(tier.host_cap) is not None
    assert tier.stats()["host_pages_cached"] == 0


@pytest.mark.parametrize("topk", [None, 1, 4])
def test_eagle_tree_drafting_is_rejected(monkeypatch, topk):
    """HiDraft supports chain drafting only; topk > 1 must fail at launch."""
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_algorithm="EAGLE3",
        speculative_eagle_topk=topk,
        device="cuda",
        pp_size=1,
        disaggregation_mode="null",
        dcp_size=1,
        attn_cp_size=1,
        enable_hisparse=False,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    if topk == 4:
        with pytest.raises(ValueError, match="speculative-eagle-topk"):
            hook._resolve_hidraft(None)
    else:
        hook._resolve_hidraft(None)


def test_hisparse_is_rejected(monkeypatch):
    """HiSparse keeps most target KV on host; HiDraft's scorer needs it on GPU."""
    from types import SimpleNamespace

    import sglang.srt.arg_groups.speculative_hook as hook

    cfg = SimpleNamespace(
        enable_hidraft=True,
        hidraft_config=None,
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        device="cuda",
        pp_size=1,
        disaggregation_mode="null",
        dcp_size=1,
        attn_cp_size=1,
        enable_hisparse=True,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    with pytest.raises(ValueError, match="HiSparse"):
        hook._resolve_hidraft(None)


def test_radix_prefix_hit_min_pos_tier_and_attend():
    """Verify DraftPageTier with non-zero RadixCache prefix floor (min_pos > 0)."""
    torch.manual_seed(31)
    dev = "cuda"
    L, KVH, D = 2, 2, 64
    R, CTX, RPR, SINK = 2, 4096, 2064, 1
    ring_k = [
        torch.zeros(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    ring_v = [torch.zeros_like(ring_k[0]) for _ in range(L)]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.05)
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
        rpr=RPR,
        sink=SINK,
        min_pos=min_pos,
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
    ring_k = [
        torch.randn(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    ring_v = [
        torch.randn(SINK + R * RPR, KVH, D, dtype=torch.bfloat16, device=dev)
        for _ in range(L)
    ]
    min_pos = torch.zeros(R, dtype=torch.int32, device=dev)
    cfg = HiDraftConfig(budget=2047, recent=512, host_memory_gb=0.05)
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
        rpr=RPR,
        sink=SINK,
        min_pos=min_pos,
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


def test_mtp_draft_detection_keeps_absolute_rope():
    """NEXTN aliases to EAGLE; bundled MTP heads must not get compact RoPE."""
    from types import SimpleNamespace

    from sglang.srt.speculative.hidraft.controller import _is_mtp_draft

    class Qwen3_5ForCausalLMMTP(torch.nn.Module):
        pass

    class LlamaForCausalLMEagle3(torch.nn.Module):
        pass

    def runner(model, path):
        return SimpleNamespace(
            model=model, model_config=SimpleNamespace(model_path=path)
        )

    target = runner(torch.nn.Module(), "org/target")
    # MTP class name, separate path.
    assert _is_mtp_draft(target, runner(Qwen3_5ForCausalLMMTP(), "org/mtp"))
    # Bundled head: same checkpoint as the target.
    assert _is_mtp_draft(target, runner(torch.nn.Module(), "org/target"))
    # EAGLE-3 drafter keeps the short-window default.
    assert not _is_mtp_draft(target, runner(LlamaForCausalLMEagle3(), "org/eagle3"))
