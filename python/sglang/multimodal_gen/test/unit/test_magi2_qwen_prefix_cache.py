# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MAGI-2 Qwen3.5 hybrid KV + GatedDeltaNet radix prefix cache."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from transformers import Qwen3_5Config, Qwen3_5Model

from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.cache.qwen_prefix import (
    QwenPrefixCache,
    compute_aligned_slot_boundaries,
    prefix_cache_policy,
    run_qwen_lm_with_prefix_cache,
)


def _tiny_qwen_model() -> tuple[SimpleNamespace, SimpleNamespace]:
    torch.manual_seed(11)
    cfg = Qwen3_5Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 8,
            "vocab_size": 128,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "attn_output_gate": True,
            "attention_bias": False,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
        },
        image_token_id=10,
        video_token_id=11,
    )
    cfg.text_config._attn_implementation = "sdpa"
    model = Qwen3_5Model(cfg).to(torch.float32).eval().requires_grad_(False)
    model.language_model.norm = nn.Identity()
    proc = SimpleNamespace(
        image_processor=SimpleNamespace(
            size={"shortest_edge": 56 * 56, "longest_edge": 2048 * 2048},
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
        )
    )
    return SimpleNamespace(model=model), proc


def _make_image_sequence(
    encoder, *, n_images: int, toks_per_image: int, prompt_ids: list[int]
):
    ids = [1, 2]
    for _ in range(n_images):
        ids.extend([3, 4])
        ids.extend([10] * toks_per_image)
        ids.extend([5, 6])
    start = len(ids)
    ids.extend(prompt_ids)
    input_ids = torch.tensor([ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        embeds = encoder.model.language_model.embed_tokens(input_ids)
    pos = torch.arange(input_ids.shape[1]).view(1, 1, -1).expand(4, 1, -1)
    return input_ids, embeds, pos, attention_mask, start


def _assert_no_pinned_tensors(cache: QwenPrefixCache) -> None:
    for entry in cache._entries.values():
        assert not entry.prefix_token_ids.is_pinned()
        for k_segs, v_segs in entry.kv_by_layer.values():
            for seg_t, _ in k_segs:
                assert not seg_t.is_pinned()
            for seg_t, _ in v_segs:
                assert not seg_t.is_pinned()
        for layers in entry.gdn_by_boundary.values():
            for rec, conv in layers.values():
                assert not rec.is_pinned()
                assert not conv.is_pinned()


def test_canonical_hit_equals_miss_bit_exact(tmp_path):
    """Canonical 2-segment split guarantees prompt-edit hit matches cold miss bit-exactly."""
    encoder, proc = _tiny_qwen_model()
    imgs = []
    for i in range(3):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (16, 16), (i * 40, 20, 60)).save(p)
        imgs.append({"image_path": str(p)})

    cache = QwenPrefixCache(max_bytes=64 * 1024 * 1024)
    ids_a, emb_a, pos_a, mask_a, start_a = _make_image_sequence(
        encoder, n_images=3, toks_per_image=30, prompt_ids=[20, 21, 22, 23, 24]
    )
    ids_b, emb_b, pos_b, mask_b, start_b = _make_image_sequence(
        encoder, n_images=3, toks_per_image=30, prompt_ids=[40, 41, 42, 43, 44, 45]
    )

    with torch.no_grad():
        out_cold = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=imgs,
            start=start_a,
            device=torch.device("cpu"),
            policy="canonical",
        )
        assert cache.misses == 1
        assert cache.hits == 0

        out_hit_a = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=imgs,
            start=start_a,
            device=torch.device("cpu"),
            policy="canonical",
        )
        assert cache.hits == 1
        assert torch.equal(out_cold, out_hit_a)

        out_hit_b = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_b,
            positions=pos_b,
            attention_mask=mask_b,
            input_ids=ids_b,
            groups=imgs,
            start=start_b,
            device=torch.device("cpu"),
            policy="canonical",
        )
        assert cache.hits == 2

        ref_b = (
            encoder.model.language_model(
                inputs_embeds=emb_b,
                position_ids=pos_b,
                attention_mask=mask_b,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start_b:]
            .to(torch.bfloat16)
        )
        cos = torch.nn.functional.cosine_similarity(
            out_hit_b.float().reshape(1, -1), ref_b.float().reshape(1, -1)
        ).item()
        assert cos > 0.99999
    _assert_no_pinned_tensors(cache)


def test_aligned_capture_partial_resume_suffix_extension_and_cost_gate(tmp_path):
    """Aligned single-pass capture stays bit-exact on cold, resumes on tail/middle edits,
    extends cached suffixes for follow-up prompt edits, and gates tiny prefixes."""
    encoder, proc = _tiny_qwen_model()
    imgs = []
    for i in range(5):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (16, 16), (i * 40, 30, 80)).save(p)
        imgs.append({"image_path": str(p)})

    base_groups = imgs[:4]
    tail_changed = imgs[:3] + [imgs[4]]
    early_changed = [imgs[4]] + imgs[1:4]

    cache = QwenPrefixCache(max_bytes=64 * 1024 * 1024)
    ids_a, emb_a, pos_a, mask_a, start_a = _make_image_sequence(
        encoder, n_images=4, toks_per_image=64, prompt_ids=[30, 31, 32, 33, 34, 35]
    )
    ids_b, emb_b, pos_b, mask_b, start_b = _make_image_sequence(
        encoder, n_images=4, toks_per_image=64, prompt_ids=[60, 61, 62, 63, 64]
    )

    with torch.no_grad():
        ref_a = (
            encoder.model.language_model(
                inputs_embeds=emb_a,
                position_ids=pos_a,
                attention_mask=mask_a,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start_a:]
            .to(torch.bfloat16)
        )
        out_cold = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=base_groups,
            start=start_a,
            device=torch.device("cpu"),
            policy="aligned",
        )
        assert torch.equal(out_cold, ref_a)
        assert cache.misses == 1
        assert cache.last_mode == "cold_aligned"

        # Tail image changed -> partial hit at image 3 boundary AND extends cache for tail_changed.
        emb_tail = emb_a.clone()
        emb_tail[:, 210:start_a] = emb_tail[:, 210:start_a] * 0.5 + 0.1
        ref_tail = (
            encoder.model.language_model(
                inputs_embeds=emb_tail,
                position_ids=pos_a,
                attention_mask=mask_a,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start_a:]
            .to(torch.bfloat16)
        )
        out_tail = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_tail,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=tail_changed,
            start=start_a,
            device=torch.device("cpu"),
            policy="aligned",
        )
        assert cache.hits == 1
        assert cache.last_mode == "hit_extend"
        assert cache.last_hit_tokens == 192
        assert (out_tail.float() - ref_tail.float()).abs().max().item() < 1e-2

        # Follow-up prompt edit on tail_changed now hits all 4 images (256 tokens), not just 3 (192)!
        emb_tail_b = emb_b.clone()
        emb_tail_b[:, :start_b] = emb_tail[:, :start_b]
        ref_tail_b = (
            encoder.model.language_model(
                inputs_embeds=emb_tail_b,
                position_ids=pos_b,
                attention_mask=mask_b,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start_b:]
            .to(torch.bfloat16)
        )
        out_tail_b = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_tail_b,
            positions=pos_b,
            attention_mask=mask_b,
            input_ids=ids_b,
            groups=tail_changed,
            start=start_b,
            device=torch.device("cpu"),
            policy="aligned",
        )
        assert cache.hits == 2
        assert cache.last_mode == "hit"
        assert cache.last_hit_tokens == 256
        assert (out_tail_b.float() - ref_tail_b.float()).abs().max().item() < 1e-2

        # Early image #0 changed -> 0 matched slots -> miss & fresh cold capture.
        _ = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=early_changed,
            start=start_a,
            device=torch.device("cpu"),
            policy="aligned",
            min_reuse_ratio=0.4,
        )
        assert cache.misses == 2
        assert cache.last_mode == "cold_aligned"
    _assert_no_pinned_tensors(cache)


def test_multimodal_video_and_image_slot_boundaries_and_resume():
    """Mixed [video, video, image, image] sequences with interleaved video timestamps compute
    exact per-slot aligned boundaries and resume cleanly on image edit + prompt edit."""
    encoder, proc = _tiny_qwen_model()
    # Two videos (each 2 temporal frames separated by timestamp token 99, 32 video_pad tokens/frame
    # -> 64 video_pad tokens per video -> grid [2, 8, 16] with merge_area=4 => 256/4=64 tokens),
    # followed by two images (each 64 image_pad tokens -> grid [1, 16, 16] => 64 tokens).
    ids = [1, 2]
    # Video 1
    ids.extend([3, 4, 99] + [11] * 32 + [5, 99, 4] + [11] * 32 + [5, 6])
    # Video 2
    ids.extend([3, 4, 99] + [11] * 32 + [5, 99, 4] + [11] * 32 + [5, 6])
    # Image 1
    ids.extend([3, 4] + [10] * 64 + [5, 6])
    # Image 2
    ids.extend([3, 4] + [10] * 64 + [5, 6])
    start = len(ids)
    ids_a = torch.tensor([ids + [20, 21, 22, 23]], dtype=torch.long)
    ids_b = torch.tensor([ids + [50, 51, 52, 53, 54]], dtype=torch.long)
    video_grids = [
        torch.tensor([[2, 8, 16]], dtype=torch.long),
        torch.tensor([[2, 8, 16]], dtype=torch.long),
    ]
    image_grids = [
        torch.tensor([[1, 16, 16]], dtype=torch.long),
        torch.tensor([[1, 16, 16]], dtype=torch.long),
    ]
    slot_specs = [
        ("video", "v0.mp4", "dig_v0"),
        ("video", "v1.mp4", "dig_v1"),
        ("image", "i0.jpg", "dig_i0"),
        ("image", "i1.jpg", "dig_i1"),
    ]

    bounds, slot_map = compute_aligned_slot_boundaries(
        ids_a,
        slot_kinds=tuple(k for k, _, _ in slot_specs),
        image_token_id=10,
        video_token_id=11,
        start=start,
        image_grids=image_grids,
        video_grids=video_grids,
        merge_area=4,
        align=64,
    )
    assert len(bounds) == 4
    assert all(b % 64 == 0 for b in bounds)
    assert [slot_map[b] for b in bounds] == [1, 2, 3, 4]

    cache = QwenPrefixCache(max_bytes=64 * 1024 * 1024)
    mask_a = torch.ones_like(ids_a)
    mask_b = torch.ones_like(ids_b)
    with torch.no_grad():
        emb_a = encoder.model.language_model.embed_tokens(ids_a)
        emb_b = encoder.model.language_model.embed_tokens(ids_b)
        pos_a = torch.arange(ids_a.shape[1]).view(1, 1, -1).expand(4, 1, -1)
        pos_b = torch.arange(ids_b.shape[1]).view(1, 1, -1).expand(4, 1, -1)

        _ = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            slot_specs=slot_specs,
            image_grids=image_grids,
            video_grids=video_grids,
            start=start,
            device=torch.device("cpu"),
            policy="aligned",
        )
        # Swap second image (slot 4) -> hits after slot 3 (2 videos + 1 image).
        slot_specs_chg = slot_specs[:3] + [("image", "i2.jpg", "dig_i2")]
        emb_chg = emb_a.clone()
        emb_chg[:, bounds[2] : start] = emb_chg[:, bounds[2] : start] * 0.7
        ref_chg = (
            encoder.model.language_model(
                inputs_embeds=emb_chg,
                position_ids=pos_a,
                attention_mask=mask_a,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start:]
            .to(torch.bfloat16)
        )
        out_chg = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_chg,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            slot_specs=slot_specs_chg,
            image_grids=image_grids,
            video_grids=video_grids,
            start=start,
            device=torch.device("cpu"),
            policy="aligned",
        )
        assert cache.hits == 1
        assert cache.last_hit_tokens == bounds[2]
        assert (out_chg.float() - ref_chg.float()).abs().max().item() < 1e-2

        # Follow-up prompt edit on slot_specs_chg hits deepest boundary (all 4 slots).
        emb_chg_b = emb_b.clone()
        emb_chg_b[:, :start] = emb_chg[:, :start]
        out_chg_b = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_chg_b,
            positions=pos_b,
            attention_mask=mask_b,
            input_ids=ids_b,
            slot_specs=slot_specs_chg,
            image_grids=image_grids,
            video_grids=video_grids,
            start=start,
            device=torch.device("cpu"),
            policy="aligned",
        )
        ref_chg_b = (
            encoder.model.language_model(
                inputs_embeds=emb_chg_b,
                position_ids=pos_b,
                attention_mask=mask_b,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start:]
            .to(torch.bfloat16)
        )
        assert cache.hits == 2
        assert cache.last_hit_tokens == bounds[3]
        assert (out_chg_b.float() - ref_chg_b.float()).abs().max().item() < 1e-2


def test_prefix_cache_thinning_eviction_epoch_and_kernel_isolation():
    """Tight host budget thins internal GDN boundaries before evicting whole entries,
    weight epoch invalidation clears all entries, and kernel namespaces stay isolated."""
    kv1 = {3: (torch.zeros(1, 2, 128, 16), torch.zeros(1, 2, 128, 16))}
    kv2 = {3: (torch.zeros(1, 2, 128, 16), torch.zeros(1, 2, 128, 16))}
    gdn_b = lambda: {0: (torch.zeros(1, 4, 8, 8), torch.zeros(1, 16, 4))}
    toks1 = torch.arange(128, dtype=torch.int32)
    toks2 = torch.arange(128, dtype=torch.int32)
    ids = toks1.unsqueeze(0)

    # Size of 1 path with 3 boundaries: KV (32768 B) + toks (512 B) + 3 * (1024+256) = 37120 B.
    cache = QwenPrefixCache(max_bytes=72000)
    assert cache.put_path_cpu(
        namespace_key=("sig", 0, "fla", "aligned", "bf16"),
        slot_digests=(("image", "a"), ("image", "b"), ("image", "c")),
        prefix_token_ids=toks1,
        kv_by_layer_cpu=kv1,
        gdn_by_boundary_cpu={64: gdn_b(), 96: gdn_b(), 128: gdn_b()},
        boundary_slots={64: 1, 96: 2, 128: 3},
    )
    # Inserting a second 37120 B path forces thinning of path 1's internal boundaries first.
    assert cache.put_path_cpu(
        namespace_key=("sig", 0, "fla", "aligned", "bf16"),
        slot_digests=(("image", "x"), ("image", "y"), ("image", "z")),
        prefix_token_ids=toks2,
        kv_by_layer_cpu=kv2,
        gdn_by_boundary_cpu={64: gdn_b(), 96: gdn_b(), 128: gdn_b()},
        boundary_slots={64: 1, 96: 2, 128: 3},
    )
    assert cache.thinned_boundaries >= 1
    assert cache.evictions == 0
    assert cache.bytes_used() <= 72000
    # Deepest boundary (128) on path 1 is preserved.
    hit = cache.lookup(
        ("sig", 0, "fla", "aligned", "bf16"),
        (("image", "a"), ("image", "b"), ("image", "c")),
        ids,
        max_boundary_tokens=128,
    )
    assert hit is not None and hit[1] == 128
    # Different kernel identity ("torch") must not hit "fla" entry.
    assert (
        cache.lookup(
            ("sig", 0, "torch", "aligned", "bf16"),
            (("image", "a"), ("image", "b"), ("image", "c")),
            ids,
            max_boundary_tokens=128,
        )
        is None
    )
    # Weight epoch bump clears all entries.
    invalidate_conditioning_caches()
    cache.sync_epoch()
    assert cache.bytes_used() == 0
    assert cache.stats()["entries"] == 0


def test_prefix_cache_budget_policy_oversize_and_shared_budget(monkeypatch, caplog):
    """Explicit env caps, disabled conditioning cache, oversize paths, invalid policy,
    and shared CacheBudget accounting enforce configured limits cleanly."""
    monkeypatch.setenv("SGLANG_MAGI2_QWEN_PREFIX_POLICY", "invalid")
    with pytest.raises(ValueError, match="SGLANG_MAGI2_QWEN_PREFIX_POLICY"):
        prefix_cache_policy()
    monkeypatch.setenv("SGLANG_MAGI2_QWEN_PREFIX_POLICY", "aligned")
    assert prefix_cache_policy() == "aligned"

    cache = QwenPrefixCache()
    disabled_args = SimpleNamespace(
        disable_conditioning_cache=True, conditioning_cache_max_size_mb=4096.0
    )
    assert cache.resolve_budget_bytes(disabled_args) == 0

    zero_args = SimpleNamespace(
        disable_conditioning_cache=False, conditioning_cache_max_size_mb=0.0
    )
    assert cache.resolve_budget_bytes(zero_args) == 0

    monkeypatch.setenv("SGLANG_MAGI2_QWEN_PREFIX_CACHE_MAX_MB", "1")
    enabled_args = SimpleNamespace(
        disable_conditioning_cache=False, conditioning_cache_max_size_mb=512.0
    )
    assert cache.resolve_budget_bytes(enabled_args) == 1024 * 1024

    # Oversize path logs warning once and returns False without raising.
    big_kv = {0: (torch.zeros(1, 2, 16384, 32), torch.zeros(1, 2, 16384, 32))}
    gdn = {64: {0: (torch.zeros(1, 4, 8, 8), torch.zeros(1, 16, 4))}}
    with caplog.at_level("WARNING"):
        stored = cache.put_path_cpu(
            namespace_key=("sig",),
            slot_digests=(("image", "big"),),
            prefix_token_ids=torch.arange(64, dtype=torch.int32),
            kv_by_layer_cpu=big_kv,
            gdn_by_boundary_cpu=gdn,
            boundary_slots={64: 1},
        )
    assert not stored
    assert "exceeds the configured" in caplog.text

    # Shared CacheBudget protocol integration.
    class _OtherStore:
        name = "other"
        floor_bytes = 0

        def __init__(self, used: int) -> None:
            self._used = used

        def bytes_used(self) -> int:
            return self._used

        def evictable_bytes(self) -> int:
            return self._used

        def lowest_evictable_priority(self) -> float | None:
            return 1.0 if self._used > 0 else None

        def evict_one(self) -> int:
            freed = self._used
            self._used = 0
            return freed

    class _MiniBudget:
        def __init__(self, max_bytes: int) -> None:
            self.max_bytes = max_bytes
            self.clock = 0.0
            self._stores: dict[str, object] = {}

        def register(self, store) -> None:
            self._stores[store.name] = store

        def unregister(self, name: str) -> None:
            self._stores.pop(name, None)

        def note_usage(self) -> None:
            pass

        def make_room(self, _requestor: str | None, needed: int) -> bool:
            while (
                sum(s.bytes_used() for s in self._stores.values()) + needed
                > self.max_bytes
            ):
                candidates = [
                    (s.lowest_evictable_priority(), s)
                    for s in self._stores.values()
                    if s.evictable_bytes() > 0
                ]
                if not candidates:
                    return False
                _, victim = min(candidates, key=lambda pair: pair[0])
                if victim.evict_one() == 0:
                    return False
            return True

    budget = _MiniBudget(max_bytes=50_000)
    other = _OtherStore(used=30_000)
    budget.register(other)
    pcache = QwenPrefixCache(budget=budget)
    small_kv = {3: (torch.zeros(1, 2, 128, 16), torch.zeros(1, 2, 128, 16))}
    assert pcache.put_path_cpu(
        namespace_key=("sig",),
        slot_digests=(("image", "a"),),
        prefix_token_ids=torch.arange(64, dtype=torch.int32),
        kv_by_layer_cpu=small_kv,
        gdn_by_boundary_cpu=gdn,
        boundary_slots={64: 1},
    )
    assert other.bytes_used() == 0
    assert pcache.bytes_used() <= budget.max_bytes


def test_padded_causal_full_attention_matches_uncached_and_refcount_shares_prefix(
    tmp_path, monkeypatch
):
    """Padded-query causal SDPA matches uncached full-attention output, and radix
    suffix extensions share immutable prefix KV/GDN tensors without double-counting RAM."""
    from sglang.multimodal_gen.runtime.cache import qwen_prefix as qp

    monkeypatch.setattr(qp, "_PADDED_CAUSAL_MIN_SUFFIX", 16)
    encoder, proc = _tiny_qwen_model()
    imgs = []
    for i in range(5):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (16, 16), (i * 35, 45, 70)).save(p)
        imgs.append({"image_path": str(p)})

    cache = QwenPrefixCache(max_bytes=64 * 1024 * 1024)
    ids_a, emb_a, pos_a, mask_a, start_a = _make_image_sequence(
        encoder, n_images=4, toks_per_image=64, prompt_ids=[30, 31, 32, 33, 34]
    )
    with torch.no_grad():
        _ = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_a,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=imgs[:4],
            start=start_a,
            device=torch.device("cpu"),
            policy="aligned",
        )
        bytes_after_cold = cache.bytes_used()

        # Change image #3 of 4 -> 50% reuse (< 0.80) and suffix >= 16 triggers padded causal SDPA.
        mid_groups = imgs[:2] + [imgs[4], imgs[3]]
        emb_mid = emb_a.clone()
        emb_mid[:, 140:start_a] = emb_mid[:, 140:start_a] * 0.6 - 0.1
        ref_mid = (
            encoder.model.language_model(
                inputs_embeds=emb_mid,
                position_ids=pos_a,
                attention_mask=mask_a,
                use_cache=False,
                return_dict=True,
            )
            .last_hidden_state[0, start_a:]
            .to(torch.bfloat16)
        )
        out_mid = run_qwen_lm_with_prefix_cache(
            encoder=encoder,
            processor=proc,
            prefix_cache=cache,
            embeds=emb_mid,
            positions=pos_a,
            attention_mask=mask_a,
            input_ids=ids_a,
            groups=mid_groups,
            start=start_a,
            device=torch.device("cpu"),
            policy="aligned",
        )
        assert cache.hits == 1
        assert cache.last_mode == "hit_extend"
        assert (out_mid.float() - ref_mid.float()).abs().max().item() < 1e-2
        # Shared prefix KV and GDN boundaries mean 2 entries consume < 2x of 1 entry!
        assert cache.stats()["entries"] == 2
        assert cache.bytes_used() < bytes_after_cold * 2
    _assert_no_pinned_tensors(cache)
