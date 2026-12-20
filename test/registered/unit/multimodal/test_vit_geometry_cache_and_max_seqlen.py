"""CPU unit tests for bounded ViT geometry caching, host max_seqlen, and RoPE fallback."""

from __future__ import annotations

import dataclasses
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.srt.layers.attention.vision import (
    apply_rotary_pos_emb_vision,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VisionRotaryEmbedding,
    Qwen2_5_VisionTransformer,
    _resolve_qwen2_5_vision_geometry,
)
from sglang.srt.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeVisionModel,
    _resolve_qwen3_vision_geometry,
)
from sglang.srt.multimodal.vision_geometry_cache import (
    BoundedVisionGeometryCache,
    estimate_tensor_bytes,
    tensor_version_token,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@dataclasses.dataclass(frozen=True)
class _DummyEntry:
    primary: torch.Tensor
    secondary: torch.Tensor
    meta: tuple[int, ...]


def test_geometry_cache_lru_eviction_and_entry_cap():
    cache = BoundedVisionGeometryCache(
        max_bytes=1024 * 1024,
        max_entries=2,
        max_entry_bytes=512 * 1024,
    )
    a = torch.zeros(16, dtype=torch.float32)
    b = torch.ones(16, dtype=torch.float32)
    c = torch.full((16,), 2.0, dtype=torch.float32)

    assert cache.put("a", a)
    assert cache.put("b", b)
    # refresh "a" so "b" becomes least recently used
    assert cache.get("a") is a
    assert cache.put("c", c)

    assert len(cache) == 2
    assert "a" in cache
    assert "b" not in cache
    assert "c" in cache
    assert cache.total_bytes == a.nbytes + c.nbytes


def test_geometry_cache_byte_cap_and_oversized_entry_rejection():
    # 1024 B total cap, 512 B single-entry cap
    cache = BoundedVisionGeometryCache(
        max_bytes=1024,
        max_entries=16,
        max_entry_bytes=512,
    )
    t1 = torch.zeros(128, dtype=torch.float32)  # 512 B
    t2 = torch.ones(128, dtype=torch.float32)  # 512 B
    t3 = torch.full((64,), 2.0, dtype=torch.float32)  # 256 B
    oversized = torch.zeros(256, dtype=torch.float32)  # 1024 B > 512 B entry cap

    assert cache.put("t1", t1)
    assert cache.put("t2", t2)
    assert cache.total_bytes == 1024

    # oversized one-off grid must be rejected without evicting resident hot entries
    assert not cache.put("oversized", oversized)
    assert "oversized" not in cache
    assert "t1" in cache and "t2" in cache
    assert cache.total_bytes == 1024

    # inserting 256 B evicts LRU "t1" (512 B) so total bytes stay <= 1024
    assert cache.put("t3", t3)
    assert "t1" not in cache
    assert "t2" in cache and "t3" in cache
    assert cache.total_bytes == 768 <= cache.max_bytes


def test_geometry_cache_shared_storage_and_dataclass_byte_accounting():
    backing = torch.zeros(256, dtype=torch.float32)  # 1024 B
    view_a = backing[:32]
    view_b = backing[32:64]
    other = torch.zeros(64, dtype=torch.int32)  # 256 B

    # shared backing storage is counted once at its full retained size
    entry = _DummyEntry(primary=view_a, secondary=view_b, meta=(0, 32, 64))
    assert estimate_tensor_bytes(entry) == 1024
    assert estimate_tensor_bytes((entry, other)) == 1280


def test_geometry_cache_generation_invalidation_and_tensor_version_token():
    cache = BoundedVisionGeometryCache(max_bytes=4096, max_entries=8)
    weight = nn.Parameter(torch.randn(8, 8), requires_grad=False)
    tok0 = tensor_version_token(weight)
    val = torch.randn(4, 8)
    assert cache.put("k", val, generation_token=tok0)
    assert cache.get("k", generation_token=tok0) is val

    # in-place copy_ bumps _version and invalidates the entire cache
    with torch.no_grad():
        weight.copy_(torch.randn(8, 8))
    tok1 = tensor_version_token(weight)
    assert tok1 != tok0
    assert cache.get("k", generation_token=tok1) is None
    assert len(cache) == 0 and cache.total_bytes == 0

    # storage replacement changes data_ptr and invalidates again
    assert cache.put("k", val, generation_token=tok1)
    weight.data = torch.randn(8, 8)
    tok2 = tensor_version_token(weight)
    assert tok2 != tok1
    assert cache.get("k", generation_token=tok2) is None

    # inference_mode tensors have no _version counter and must not raise
    with torch.inference_mode():
        inf_tensor = torch.randn(4, 4)
    inf_tok = tensor_version_token(inf_tensor)
    assert inf_tok[1] is None


def test_qwen3_vl_geometry_cache_parity_reuse_and_invalidation():
    side, hidden, half_head_dim = 48, 32, 36
    pos_embed = nn.Embedding(side * side, hidden)
    torch.nn.init.normal_(pos_embed.weight, std=0.05)

    cos_sin_cache = torch.randn(128, half_head_dim * 2, dtype=torch.float32)

    class _RotaryStub:
        def __init__(self, cache_tensor: torch.Tensor):
            self.cos_sin_cache = cache_tensor

        def get_cos_sin(self, seqlen: int):
            return self.cos_sin_cache[:seqlen].chunk(2, dim=-1)

    calls = {"pos": 0, "rot": 0}
    stub = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        align_corners=True,
        num_grid_per_side=side,
        spatial_merge_size=2,
        pos_embed=pos_embed,
        rotary_pos_emb=_RotaryStub(cos_sin_cache),
        _geometry_cache=BoundedVisionGeometryCache(),
        _pos_embed_load_version=0,
    )
    stub.clear_geometry_cache = MethodType(
        Qwen3VLMoeVisionModel.clear_geometry_cache, stub
    )
    stub._use_vectorized_pos_embed = lambda num_images: False

    orig_pos = MethodType(
        Qwen3VLMoeVisionModel.fast_pos_embed_interpolate_from_list, stub
    )
    orig_rot = MethodType(Qwen3VLMoeVisionModel.rot_pos_emb, stub)

    def counted_pos(grid_thw):
        calls["pos"] += 1
        return orig_pos(grid_thw)

    def counted_rot(grid_thw):
        calls["rot"] += 1
        return orig_rot(grid_thw)

    stub.fast_pos_embed_interpolate_from_list = counted_pos
    stub.rot_pos_emb = counted_rot

    grid = [[1, 34, 60], [1, 22, 40], [1, 22, 40]]
    with torch.no_grad():
        g1 = _resolve_qwen3_vision_geometry(stub, grid, for_graph=False)
        g2 = _resolve_qwen3_vision_geometry(stub, grid, for_graph=False)

    assert calls == {"pos": 1, "rot": 1}
    assert g2 is g1
    assert g1.max_seqlen == 34 * 60
    assert g1.cu_seqlens_tuple == (0, 2040, 2920, 3800)
    assert torch.equal(
        g1.cu_seqlens, torch.tensor([0, 2040, 2920, 3800], dtype=torch.int32)
    )

    # verify exact bit-identical parity against fresh uncached computation
    with torch.no_grad():
        ref_pos = orig_pos(grid)
        ref_cos, ref_sin = orig_rot(grid)
    assert torch.equal(g1.pos_embeds, ref_pos)
    assert torch.equal(g1.rotary_pos_emb_cos, ref_cos)
    assert torch.equal(g1.rotary_pos_emb_sin, ref_sin)

    # weight mutation must invalidate cached pos_embeds
    with torch.no_grad():
        pos_embed.weight.add_(1.0)
        g3 = _resolve_qwen3_vision_geometry(stub, grid, for_graph=False)
    assert calls == {"pos": 2, "rot": 2}
    assert not torch.equal(g3.pos_embeds, g1.pos_embeds)
    assert torch.equal(g3.pos_embeds, orig_pos(grid))

    # post_load_weights / _refresh_after_direct_weight_update must invalidate too
    parent = SimpleNamespace(visual=stub)
    Qwen3VLForConditionalGeneration._refresh_after_direct_weight_update(parent)
    assert len(stub._geometry_cache) == 0
    with torch.no_grad():
        pos_embed.weight.data.add_(2.0)
        g4 = _resolve_qwen3_vision_geometry(stub, grid, for_graph=False)
    assert calls == {"pos": 3, "rot": 3}
    assert not torch.equal(g4.pos_embeds, g3.pos_embeds)

    # grad-enabled calls must bypass the cache
    with torch.enable_grad():
        _resolve_qwen3_vision_geometry(stub, grid, for_graph=False)
    assert calls == {"pos": 4, "rot": 4}


def test_qwen2_5_vl_geometry_cache_and_host_max_seqlen():
    calls = {"rot": 0}
    stub = SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        spatial_merge_size=2,
        spatial_merge_unit=4,
        window_size=112,
        patch_size=14,
        rotary_pos_emb=Qwen2_5_VisionRotaryEmbedding(20),
        _geometry_cache=BoundedVisionGeometryCache(),
    )
    orig_rot = MethodType(Qwen2_5_VisionTransformer.rot_pos_emb, stub)

    def counted_rot(grid_thw):
        calls["rot"] += 1
        return orig_rot(grid_thw)

    stub.rot_pos_emb = counted_rot
    grid_thw = torch.tensor([[1, 16, 24], [2, 12, 16]], dtype=torch.int32)
    seq_len = 16 * 24 + 2 * 12 * 16

    with torch.no_grad():
        g1 = _resolve_qwen2_5_vision_geometry(
            stub, grid_thw, seq_len, torch.device("cpu"), torch.float32
        )
        g2 = _resolve_qwen2_5_vision_geometry(
            stub, grid_thw, seq_len, torch.device("cpu"), torch.float32
        )

    assert calls["rot"] == 1
    assert g2 is g1
    assert g1.max_full_seqlen == 16 * 24
    expected_window_max = int(
        (g1.cu_window_seqlens[1:] - g1.cu_window_seqlens[:-1]).max().item()
    )
    assert g1.max_window_seqlen == expected_window_max
    assert g1.full_layout == (0, 0, 384, 576, 768)


def test_prepare_vision_attention_metadata_skips_item_when_max_seqlen_given(
    monkeypatch,
):
    cu = torch.tensor([0, 2040, 2920, 3800], dtype=torch.int32)

    def fail_item(self):
        raise AssertionError(".item() must not be called when max_seqlen is provided")

    monkeypatch.setattr(torch.Tensor, "item", fail_item)
    meta = prepare_vision_attention_metadata(
        cu,
        device=torch.device("cpu"),
        max_seqlen=2040,
    )
    assert meta.max_seqlen == 2040
    assert torch.equal(meta.seq_lens, torch.tensor([2040, 880, 880], dtype=torch.int32))


def test_prepare_vision_attention_metadata_computes_max_seqlen_before_device_transfer(
    monkeypatch,
):
    events: list[str] = []
    orig_item = torch.Tensor.item
    orig_to = torch.Tensor.to

    def traced_item(self):
        events.append("item")
        return orig_item(self)

    def traced_to(self, *args, **kwargs):
        events.append("to")
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", traced_item)
    monkeypatch.setattr(torch.Tensor, "to", traced_to)

    cu = torch.tensor([0, 128, 640, 1024], dtype=torch.int32)
    meta = prepare_vision_attention_metadata(cu, device=torch.device("cpu"))
    assert meta.max_seqlen == 512
    assert events == ["item", "to"]


def test_apply_rotary_pos_emb_vision_cpu_fallback_parity():
    torch.manual_seed(0)
    for head_dim, half_cos in ((72, True), (72, False), (64, True), (128, False)):
        q = torch.randn(19, 8, head_dim, dtype=torch.bfloat16)
        k = torch.randn(19, 4, head_dim, dtype=torch.bfloat16)
        angles = torch.randn(19, head_dim // 2)
        cos_half, sin_half = angles.cos(), angles.sin()
        cos_full = torch.cat([cos_half, cos_half], dim=-1)
        sin_full = torch.cat([sin_half, sin_half], dim=-1)

        cos_in, sin_in = (cos_half, sin_half) if half_cos else (cos_full, sin_full)
        expected_q, expected_k = apply_rotary_pos_emb_native_eager(
            q, k, cos_full, sin_full
        )
        actual_q, actual_k = apply_rotary_pos_emb_vision(
            q, k, cos_in, sin_in, use_eager=True
        )
        assert torch.equal(actual_q, expected_q)
        assert torch.equal(actual_k, expected_k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
