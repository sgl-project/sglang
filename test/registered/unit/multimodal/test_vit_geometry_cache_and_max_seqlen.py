"""CPU unit tests for bounded ViT geometry caching, host max_seqlen, and RoPE fallback."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import sys
import types
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.srt.layers.attention.vision import (
    apply_rotary_pos_emb_vision,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.model_loader.loader import post_load_weights
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VisionRotaryEmbedding,
    Qwen2_5_VisionTransformer,
    _resolve_qwen2_5_vision_geometry,
)
from sglang.srt.models.qwen3_vl import (
    Qwen3VLMoeVisionModel,
    _resolve_qwen3_vision_geometry,
    _wrap_param_weight_loader,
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

    # clear_geometry_cache / _refresh_after_direct_weight_update must invalidate too
    Qwen3VLMoeVisionModel._refresh_after_direct_weight_update(stub)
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


class _Qwen3VisionStub(nn.Module):
    clear_geometry_cache = Qwen3VLMoeVisionModel.clear_geometry_cache
    _refresh_after_direct_weight_update = (
        Qwen3VLMoeVisionModel._refresh_after_direct_weight_update
    )
    rot_pos_emb = Qwen3VLMoeVisionModel.rot_pos_emb
    fast_pos_embed_interpolate_from_list = (
        Qwen3VLMoeVisionModel.fast_pos_embed_interpolate_from_list
    )
    fast_pos_embed_interpolate = Qwen3VLMoeVisionModel.fast_pos_embed_interpolate
    _get_interpolation_indices = Qwen3VLMoeVisionModel._get_interpolation_indices
    _calculate_indices_and_weights = (
        Qwen3VLMoeVisionModel._calculate_indices_and_weights
    )
    _get_position_embedding = Qwen3VLMoeVisionModel._get_position_embedding
    forward_with_npu_graph = Qwen3VLMoeVisionModel.forward_with_npu_graph
    dtype = Qwen3VLMoeVisionModel.dtype
    device = Qwen3VLMoeVisionModel.device

    def __init__(
        self, *, side: int = 16, hidden: int = 16, half_head_dim: int = 8
    ) -> None:
        super().__init__()
        self.align_corners = True
        self.num_grid_per_side = side
        self.spatial_merge_size = 2
        self._pos_embed_load_version = 0
        self._geometry_cache = BoundedVisionGeometryCache()

        self.pos_embed = nn.Embedding(side * side, hidden)
        torch.nn.init.normal_(self.pos_embed.weight, std=0.05)

        patch_embed = nn.Module()
        patch_embed.proj = nn.Linear(hidden, hidden, bias=False)
        torch.nn.init.eye_(patch_embed.proj.weight)
        patch_embed.forward = lambda x: patch_embed.proj(x)
        self.patch_embed = patch_embed

        class _RotaryStub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer(
                    "cos_sin_cache",
                    torch.randn(128, half_head_dim * 2, dtype=torch.float32),
                )

            def get_cos_sin(self, seqlen: int):
                return self.cos_sin_cache[:seqlen].chunk(2, dim=-1)

        self.rotary_pos_emb = _RotaryStub()
        self.blocks = [
            SimpleNamespace(
                forward=lambda x, *, output_ws=None: x,
                attn=SimpleNamespace(
                    num_attention_heads_per_partition=2,
                    head_size=8,
                    qkv_backend_name="ascend_attn",
                ),
            )
        ]

    def _use_vectorized_pos_embed(self, num_images: int) -> bool:
        return False


class _Qwen25VisionStub(nn.Module):
    clear_geometry_cache = Qwen2_5_VisionTransformer.clear_geometry_cache
    _refresh_after_direct_weight_update = (
        Qwen2_5_VisionTransformer._refresh_after_direct_weight_update
    )
    rot_pos_emb = Qwen2_5_VisionTransformer.rot_pos_emb
    dtype = Qwen2_5_VisionTransformer.dtype
    device = Qwen2_5_VisionTransformer.device

    def __init__(self) -> None:
        super().__init__()
        self.spatial_merge_size = 2
        self.spatial_merge_unit = 4
        self.window_size = 112
        self.patch_size = 14
        self.patch_embed = SimpleNamespace(proj=nn.Linear(4, 4, bias=False))
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(20)
        self._geometry_cache = BoundedVisionGeometryCache()
        self.dummy = nn.Parameter(torch.zeros(4), requires_grad=False)


@pytest.mark.parametrize("backend", ["sdpa", "auto"])
def test_qwen2_5_vl_passes_host_offsets_to_attention(monkeypatch, backend):
    monkeypatch.setattr(
        "sglang.srt.models.qwen2_5_vl.get_mm",
        lambda: SimpleNamespace(mm_attention_backend=backend),
    )
    stub = _Qwen25VisionStub()
    stub.enable_cg = False
    stub.patch_embed = nn.Identity()
    stub.patch_embed.proj = nn.Linear(4, 4, bias=False)
    stub.merger = nn.Identity()
    stub.fullatt_block_indexes = [1]
    seen = []

    def record_offsets(x, *, cu_seqlens, position_embeddings, forward_metadata):
        assert forward_metadata.cu_seqlens is cu_seqlens
        seen.append(forward_metadata.actual_seq_lengths_cpu)
        assert seen[-1] == cu_seqlens[1:].tolist()
        return x

    stub.blocks = [record_offsets, record_offsets]
    grid_thw = torch.tensor([[1, 16, 24], [2, 12, 16]], dtype=torch.int32)
    Qwen2_5_VisionTransformer.forward(stub, torch.zeros(768, 4), grid_thw)
    assert seen[0] != seen[1] == [0, 384, 576, 768]


def test_npu_graph_runner_aba_replay_preserves_cached_cos_sin(monkeypatch):
    stub_modules = (
        {"torch_npu": types.ModuleType("torch_npu")}
        if importlib.util.find_spec("torch_npu") is None
        else {}
    )
    with patch.dict(sys.modules, stub_modules):
        npu_runner_mod = importlib.import_module(
            "sglang.srt.hardware_backend.npu.graph_runner.vit_npu_graph_runner"
        )
    ViTNpuGraphRunner = npu_runner_mod.ViTNpuGraphRunner

    torch.manual_seed(0)
    hidden = 16
    vision = _Qwen3VisionStub(side=24, hidden=hidden, half_head_dim=8)
    runner = ViTNpuGraphRunner(vision)

    monkeypatch.setattr(ViTNpuGraphRunner, "_graph_memory_pool", 1)
    monkeypatch.setattr(npu_runner_mod, "set_graph_pool_id", lambda _pool: None)

    def fake_create_graph(*, graph_key):
        runner.block_output[graph_key] = torch.empty_like(runner.block_input[graph_key])

        class _FakeGraph:
            def replay(self_graph):
                cos, sin = runner.sin_cos_ws[graph_key]
                runner.block_output[graph_key].copy_(
                    runner.block_input[graph_key]
                    + cos.unsqueeze(1)
                    + 2.0 * sin.unsqueeze(1)
                )

        runner.block_graphs[graph_key] = _FakeGraph()

    runner._create_graph = fake_create_graph
    vision.graph_runners = runner

    # A ([1, 16, 24]) and B ([1, 24, 16]) both have 384 tokens and share a graph key
    grid_a = torch.tensor([[1, 16, 24]], dtype=torch.int32)
    grid_b = torch.tensor([[1, 24, 16]], dtype=torch.int32)
    x_a = torch.randn(384, hidden, dtype=torch.float32)
    x_b = torch.randn(384, hidden, dtype=torch.float32)

    with torch.no_grad():
        out_a1 = vision.forward_with_npu_graph(x_a, grid_a)
        geom_a = _resolve_qwen3_vision_geometry(vision, grid_a, for_graph=True)
        cos_a_ref = geom_a.rotary_pos_emb_cos.clone()
        sin_a_ref = geom_a.rotary_pos_emb_sin.clone()

        out_b = vision.forward_with_npu_graph(x_b, grid_b)
        assert len(runner.block_graphs) == 1
        assert torch.equal(geom_a.rotary_pos_emb_cos, cos_a_ref)
        assert torch.equal(geom_a.rotary_pos_emb_sin, sin_a_ref)

        out_a2 = vision.forward_with_npu_graph(x_a, grid_a)

    assert torch.equal(out_a2, out_a1)
    assert not torch.equal(out_a2, out_b)


def test_direct_weight_update_and_post_load_invalidate_composed_vision_caches():
    torch.manual_seed(0)
    vision = _Qwen3VisionStub(side=8, hidden=16, half_head_dim=8)
    # composed outer wrapper mirroring Qwen3OmniMoeForConditionalGeneration (thinker.visual)
    outer = nn.Module()
    outer.thinker = nn.Module()
    outer.thinker.visual = vision

    grid = [[1, 4, 4]]
    with torch.no_grad():
        g_before = _resolve_qwen3_vision_geometry(vision, grid, for_graph=False)
    assert len(vision._geometry_cache) == 1

    updated_weight = vision.pos_embed.weight.detach() + 3.5
    _model_load_weights_direct(
        outer,
        [("thinker.visual.pos_embed.weight", updated_weight)],
    )
    assert len(vision._geometry_cache) == 0

    with torch.no_grad():
        g_after = _resolve_qwen3_vision_geometry(vision, grid, for_graph=False)
    assert not torch.equal(g_after.pos_embeds, g_before.pos_embeds)
    assert len(vision._geometry_cache) == 1

    # post_load_weights must also clear composed vision caches without an outer hook
    post_load_weights(outer)
    assert len(vision._geometry_cache) == 0

    # Qwen2.5-VL composed wrapper must invalidate on direct weight updates too
    q25_vision = _Qwen25VisionStub()
    q25_outer = nn.Module()
    q25_outer.vision = q25_vision

    grid_25 = torch.tensor([[1, 8, 8]], dtype=torch.int32)
    with torch.no_grad():
        _resolve_qwen2_5_vision_geometry(
            q25_vision, grid_25, 64, torch.device("cpu"), torch.float32
        )
    assert len(q25_vision._geometry_cache) == 1
    _model_load_weights_direct(q25_outer, [("vision.dummy", torch.ones(4))])
    assert len(q25_vision._geometry_cache) == 0


def test_wrap_param_weight_loader_handles_model_weight_parameter():
    # mirrors ModelOptNvFp4EmbeddingMethod: ModelWeightParameter has a read-only
    # weight_loader property backed by _weight_loader, alongside plain Parameter
    loader_calls: list[tuple[str, tuple[int, ...]]] = []
    invalidations = 0

    def custom_loader(param, loaded_weight):
        loader_calls.append((type(param).__name__, tuple(loaded_weight.shape)))
        param.data.copy_(loaded_weight)

    def scale2_loader(param, loaded_weight):
        loader_calls.append(("scale2", tuple(loaded_weight.shape)))
        param.data.copy_(loaded_weight.reshape(param.shape))

    def on_loaded() -> None:
        nonlocal invalidations
        invalidations += 1

    weight = ModelWeightParameter(
        data=torch.zeros(4, 8, dtype=torch.uint8),
        input_dim=1,
        output_dim=0,
        weight_loader=custom_loader,
    )
    weight_scale = ModelWeightParameter(
        data=torch.zeros(4, 1, dtype=torch.float32),
        input_dim=1,
        output_dim=0,
        weight_loader=custom_loader,
    )
    weight_scale_2 = nn.Parameter(
        torch.ones(1, dtype=torch.float32), requires_grad=False
    )
    weight_scale_2.weight_loader = scale2_loader
    plain_default = nn.Parameter(torch.zeros(2, 2), requires_grad=False)

    for p in (weight, weight_scale, weight_scale_2, plain_default):
        _wrap_param_weight_loader(p, on_loaded)

    new_w = torch.full((4, 8), 7, dtype=torch.uint8)
    new_s = torch.full((4, 1), 2.5, dtype=torch.float32)
    new_s2 = torch.tensor([0.5], dtype=torch.float32)
    new_plain = torch.full((2, 2), 9.0)

    weight.weight_loader(weight, new_w)
    weight_scale.weight_loader(weight_scale, new_s)
    weight_scale_2.weight_loader(weight_scale_2, new_s2)
    plain_default.weight_loader(plain_default, new_plain)

    assert invalidations == 4
    assert loader_calls == [
        ("ModelWeightParameter", (4, 8)),
        ("ModelWeightParameter", (4, 1)),
        ("scale2", (1,)),
    ]
    assert torch.equal(weight.data, new_w)
    assert torch.equal(weight_scale.data, new_s)
    assert torch.equal(weight_scale_2.data, new_s2)
    assert torch.equal(plain_default.data, new_plain)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
