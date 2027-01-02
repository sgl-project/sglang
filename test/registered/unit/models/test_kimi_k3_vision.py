from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import vision, vision_auto
from sglang.srt.layers.attention.vision import (
    VisionSdpaAttention,
    prepare_flashinfer_cudnn_vision_attention_metadata,
)
from sglang.srt.models import kimi_k3_vl
from sglang.srt.models.kimi_k3_vl import (
    KimiK3VisionTower,
    sdpa_varlen_attention,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _make_tower_config(*, num_layers: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        patch_size=2,
        init_pos_emb_height=2,
        init_pos_emb_width=2,
        init_pos_emb_time=1,
        pos_emb_type="divided_fixed",
        pos_emb_interpolation_mode="bilinear",
        patch_embed_proj_bias=False,
        merge_kernel_size=(1, 1),
        merge_type="sd2_tpool",
        vt_hidden_size=8,
        vt_num_attention_heads=1,
        vt_num_hidden_layers=num_layers,
        num_hidden_layers=num_layers,
        vt_intermediate_size=16,
        qkv_hidden_size=8,
        norm_type="rmsnorm",
        activation_func="gelu_pytorch_tanh",
        attn_bias=False,
        linear_bias=False,
    )


@pytest.mark.parametrize("rank, encoder_only", [(0, False), (1, False), (1, True)])
def test_pipeline_stage_vision_weights(monkeypatch, rank, encoder_only):
    """Only the input stage and standalone encoders own the tower and projector."""
    from sglang.srt.model_loader.loader import _skipped_vision_weight_prefixes
    from sglang.srt.models import kimi_k3
    from sglang.srt.runtime_context import get_context, get_parallel

    vision = _make_tower_config()
    vision.text_hidden_size = 8
    vision.projector_ln_eps = 1e-5
    config = SimpleNamespace(
        language_only=False,
        encoder_only=encoder_only,
        text_config=SimpleNamespace(),
        vision_config=vision,
    )
    monkeypatch.setattr(kimi_k3, "KimiK3LinearForCausalLM", torch.nn.Identity)
    pp = SimpleNamespace(world_size=2, is_first_rank=rank == 0)
    with (
        get_context().override_server_args(pp_size=2),
        get_parallel().override(pp_size=2, pp_group=pp, pp_rank=rank),
    ):
        model = kimi_k3.KimiK3ForConditionalGeneration(config)
        state = model.state_dict()
        skipped = _skipped_vision_weight_prefixes(
            model, SimpleNamespace(is_lm_only=False), state
        )
    owns_vision = rank == 0 or encoder_only
    for prefix in ("vision_tower.", "mm_projector."):
        assert any(key.startswith(prefix) for key in state) == owns_vision
    assert skipped == (() if owns_vision else model.vision_weight_prefixes)


def test_kimi_k3_sdpa_reuses_prepared_segment_bounds():
    class SeqlensThatMustNotSync:
        def tolist(self):
            raise AssertionError("prepared segment bounds must avoid tensor.tolist()")

    q = torch.randn(4, 1, 8)
    k = torch.randn(4, 1, 8)
    v = torch.randn(4, 1, 8)
    bounds = ((0, 2), (2, 4))
    expected = sdpa_varlen_attention(q, k, v, torch.tensor([0, 2, 4]))
    actual = sdpa_varlen_attention(
        q,
        k,
        v,
        SeqlensThatMustNotSync(),
        segment_bounds=bounds,
    )

    assert torch.equal(actual, expected)


def test_kimi_k3_vision_tower_reuses_prepared_forward_metadata(monkeypatch):
    config = _make_tower_config(num_layers=0)
    tower = KimiK3VisionTower(config).eval()
    pixel_values = torch.randn(4, 3, 2, 2)
    grid_thws = torch.tensor([[1, 2, 2]])
    grid_thw_list = ((1, 2, 2),)
    reference = tower(pixel_values, grid_thws)
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=grid_thw_list,
        total_tokens=pixel_values.shape[0],
        dtype=pixel_values.dtype,
    )
    assert metadata.position_embeddings is not None

    def fail_reprepare(**_):
        raise AssertionError("forward metadata must be reused")

    def fail_position_recompute(*_args, **_kwargs):
        raise AssertionError("prepared position embeddings must be reused")

    monkeypatch.setattr(tower.encoder, "prepare_forward_metadata", fail_reprepare)
    monkeypatch.setattr(
        tower.patch_embed.pos_emb,
        "position_embeddings",
        fail_position_recompute,
    )
    actual = tower(
        pixel_values,
        grid_thws,
        grid_thw_list=grid_thw_list,
        forward_metadata=metadata,
    )

    assert len(actual) == len(reference) == 1
    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0, equal_nan=True)


def test_flashinfer_cudnn_metadata_uses_bucketed_element_indptrs():
    metadata = prepare_flashinfer_cudnn_vision_attention_metadata(
        torch.tensor([0, 480, 1200], dtype=torch.int32),
        device=torch.device("cpu"),
        elem_per_token=1536,
    )

    expected_indptr = torch.tensor(
        [0, 480 * 1536, 1200 * 1536] + [1200 * 1536] * 6,
        dtype=torch.int32,
    )
    assert torch.equal(metadata.packed_indptrs, expected_indptr.repeat(3))
    assert metadata.sequence_lengths.flatten().tolist() == [480, 720] + [0] * 6
    assert metadata.flashinfer_max_seqlen == 4096


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 0), ("triton_attn", None, False)),
        ((9, 0), ("fa3", None, False)),
        ((10, 0), ("fa4", None, False)),
        ((10, 3), ("fa4", None, True)),
        ((12, 0), ("fa4", None, False)),
    ],
)
def test_kimi_k3_default_backend_follows_shared_cuda_policy(
    monkeypatch, capability, expected
):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: capability)
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: capability)
    monkeypatch.setattr(kimi_k3_vl, "_is_fa3_available", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: True)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda _ns: False),
    )

    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == expected


def test_kimi_k3_hopper_without_fa3_falls_back_to_sdpa(monkeypatch):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(kimi_k3_vl, "_is_fa3_available", lambda: False)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda _ns: False),
    )

    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == ("sdpa", None, False)
    assert kimi_k3_vl._resolve_attention_backend(head_dim=128) == ("sdpa", None, False)

    # auto incumbent must also avoid FA3 when FA3 kernels are unavailable (e.g. ARM64 GH200)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_mm",
        lambda: SimpleNamespace(mm_attention_backend="auto"),
    )
    monkeypatch.setattr(kimi_k3_vl, "can_measure_vision_backends", lambda **_: True)
    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == ("auto", "sdpa", False)


def test_kimi_k3_is_fa3_available_verifies_community_kernel_load(monkeypatch):
    import sglang.kernels.ops.attention.flash_attention_v3 as fa3_mod

    monkeypatch.setattr(kimi_k3_vl.importlib.util, "find_spec", lambda _name: None)
    with envs.SGLANG_USE_SGL_FA3_KERNEL.override(True):
        assert kimi_k3_vl._is_fa3_available() is False

    def fail_load():
        raise RuntimeError("offline cache miss")

    monkeypatch.setattr(fa3_mod, "_load_fa3_kernels", fail_load)
    with envs.SGLANG_USE_SGL_FA3_KERNEL.override(False):
        assert kimi_k3_vl._is_fa3_available() is False

    monkeypatch.setattr(fa3_mod, "_load_fa3_kernels", lambda: {"ok": True})
    with envs.SGLANG_USE_SGL_FA3_KERNEL.override(False):
        assert kimi_k3_vl._is_fa3_available() is True


def test_kimi_k3_auto_backend_wires_and_runs_multilayer_vision_auto_attention(
    monkeypatch,
):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: True)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    monkeypatch.setattr(
        vision,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    mm = SimpleNamespace(mm_attention_backend="auto", mm_enable_dp_encoder=False)
    monkeypatch.setattr(kimi_k3_vl, "get_mm", lambda: mm)
    monkeypatch.setattr(vision, "get_mm", lambda: mm)
    monkeypatch.setattr(
        vision,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1, num_dp_ranks=1),
    )
    monkeypatch.setattr(
        vision_auto, "candidate_backends", lambda **_kwargs: ["sdpa", "triton_attn"]
    )
    # Use VisionSdpaAttention as the runnable stand-in for CUDA-only backends on CPU.
    monkeypatch.setitem(vision_auto.QKV_BACKEND_IMPL, "fa4", VisionSdpaAttention)
    monkeypatch.setitem(vision_auto._IMPL, "triton_attn", VisionSdpaAttention)

    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
        config = _make_tower_config(num_layers=2)
        tower = KimiK3VisionTower(config).eval()

    encoder = tower.encoder
    assert encoder.attention_backend == "auto"
    assert len(encoder.blocks) == 2
    for block in encoder.blocks:
        assert isinstance(block.qkv_backend, vision_auto.VisionAutoAttention)
        assert block.qkv_backend._incumbent == "fa4"
        assert set(block.qkv_backend._backends) == {"fa4", "sdpa", "triton_attn"}
        assert block._small_qkv_backend is None

    # Exercise a real 2-layer packed forward through VisionAutoAttention and verify
    # layer 1 reuses the backend selected by layer 0 via decided_for (so _select
    # runs once instead of once per layer).
    shared_shape = ("test_kimi_k3_layer_shape",)
    for block in encoder.blocks:
        block.qkv_backend._layer_shape = shared_shape
    monkeypatch.setattr(vision_auto, "_last_choice", (None, None, None, None))

    select_calls = []

    def fake_select(self, call):
        select_calls.append(self._layer_id)
        vision_auto._last_choice = (
            call["forward_metadata"],
            call["cu_seqlens"],
            self._layer_shape,
            "sdpa",
        )
        return self._backends["sdpa"]

    decided_hits = []
    orig_decided_for = vision_auto.VisionAutoAttention.decided_for

    def spy_decided_for(self, *args, **kwargs):
        chosen = orig_decided_for(self, *args, **kwargs)
        if chosen is not None:
            decided_hits.append(chosen)
        return chosen

    monkeypatch.setattr(vision_auto.VisionAutoAttention, "decided_for", spy_decided_for)
    monkeypatch.setattr(vision_auto.VisionAutoAttention, "_select", fake_select)
    pixel_values = torch.randn(10, 3, 2, 2)
    grid_thws = torch.tensor([[1, 2, 2], [1, 2, 3]])
    with torch.no_grad():
        outputs = tower(pixel_values, grid_thws)

    assert len(outputs) == 2
    assert [tuple(out.shape) for out in outputs] == [(4, 1, 8), (6, 1, 8)]
    assert len(select_calls) == 1
    assert decided_hits == [encoder.blocks[1].qkv_backend._backends["sdpa"]]


@pytest.mark.parametrize(
    ("capability", "parallel_cfg", "expected"),
    [
        ((9, 0), SimpleNamespace(attn_tp_size=8, num_dp_ranks=1), ("fa3", None, False)),
        ((9, 0), SimpleNamespace(attn_tp_size=1, num_dp_ranks=8), ("fa3", None, False)),
        ((10, 3), SimpleNamespace(attn_tp_size=8, num_dp_ranks=1), ("fa4", None, True)),
        ((10, 3), SimpleNamespace(attn_tp_size=1, num_dp_ranks=8), ("fa4", None, True)),
    ],
)
def test_kimi_k3_auto_backend_gates_on_tp_and_dp_and_keeps_sm103_triton(
    monkeypatch, capability, parallel_cfg, expected
):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: capability)
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: capability)
    monkeypatch.setattr(kimi_k3_vl, "_is_fa3_available", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: True)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    monkeypatch.setattr(
        vision,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    # Even with mm_enable_dp_encoder=False, K3 always shards across attn_tp_size > 1,
    # and multi-DP deployments (num_dp_ranks > 1) only HTTP-warm one replica.
    mm = SimpleNamespace(mm_attention_backend="auto", mm_enable_dp_encoder=False)
    monkeypatch.setattr(kimi_k3_vl, "get_mm", lambda: mm)
    monkeypatch.setattr(vision, "get_mm", lambda: mm)
    monkeypatch.setattr(vision, "get_parallel", lambda: parallel_cfg)

    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
        assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == expected


def test_kimi_k3_sm103_small_backend_runs_eager_and_uses_fa4_during_graph_capture(
    monkeypatch,
):
    calls = []
    capture_queries = 0
    capturing = False

    class RecordingBackend(torch.nn.Module):
        def __init__(self, label: str):
            super().__init__()
            self.label = label

        def forward(self, q, _k, _v, **_kwargs):
            calls.append(self.label)
            return q

    def spy_capturing(_x):
        nonlocal capture_queries
        capture_queries += 1
        return capturing

    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "_is_cuda_graph_capturing", spy_capturing)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda _ns: False),
    )
    monkeypatch.setitem(
        kimi_k3_vl.QKV_BACKEND_IMPL,
        "fa4",
        lambda **_kw: RecordingBackend("fa4"),
    )
    monkeypatch.setitem(
        kimi_k3_vl.QKV_BACKEND_IMPL,
        "triton_attn",
        lambda **_kw: RecordingBackend("triton_attn"),
    )

    config = _make_tower_config(num_layers=2)
    tower = KimiK3VisionTower(config).eval()
    assert all(b._small_qkv_backend is not None for b in tower.encoder.blocks)

    x = torch.randn(4, 8)
    grid_thws = torch.tensor([[1, 2, 2]])
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=((1, 2, 2),),
        total_tokens=4,
        dtype=x.dtype,
    )

    # With ViT graphs disabled, eager small forward uses Triton with 0 capture queries.
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
        tower.encoder(x, grid_thws, forward_metadata=metadata)
    assert calls == ["triton_attn", "triton_attn"]
    assert capture_queries == 0

    # With ViT graphs enabled, eager small miss queries capture ONCE per encoder forward.
    calls.clear()
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
        tower.encoder(x, grid_thws, forward_metadata=metadata)
        assert calls == ["triton_attn", "triton_attn"]
        assert capture_queries == 1

        # During CUDA graph capture, switches all layers to FA4 with 1 capture query.
        calls.clear()
        capturing = True
        tower.encoder(x, grid_thws, forward_metadata=metadata)
        assert calls == ["fa4", "fa4"]
        assert capture_queries == 2


def test_kimi_k3_deterministic_and_unavailable_fa4_and_explicit_override(monkeypatch):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "is_cuda", lambda: True)
    monkeypatch.setattr(kimi_k3_vl, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: False)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda _ns: False),
    )

    # Unavailable FA4 on SM103 falls back to SDPA for large shapes but keeps Triton for small eager images.
    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == ("sdpa", None, True)

    # Deterministic / RL-on-policy inference must pin a single backend (no Triton/FA4 split).
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", lambda: True)
    det_exec = SimpleNamespace(
        deterministic=SimpleNamespace(
            enable_deterministic_inference=True, rl_on_policy_target=None
        )
    )
    monkeypatch.setattr(kimi_k3_vl, "get_exec", lambda: det_exec)
    monkeypatch.setattr(vision, "get_exec", lambda: det_exec)
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(
            is_config_namespace_published=lambda ns: ns in ("mm", "exec")
        ),
    )
    monkeypatch.setattr(
        vision,
        "get_context",
        lambda: SimpleNamespace(
            is_config_namespace_published=lambda ns: ns in ("mm", "exec")
        ),
    )
    monkeypatch.setattr(
        kimi_k3_vl, "get_mm", lambda: SimpleNamespace(mm_attention_backend=None)
    )
    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == ("fa4", None, False)

    mm_auto = SimpleNamespace(mm_attention_backend="auto", mm_enable_dp_encoder=False)
    monkeypatch.setattr(kimi_k3_vl, "get_mm", lambda: mm_auto)
    monkeypatch.setattr(vision, "get_mm", lambda: mm_auto)
    monkeypatch.setattr(
        vision, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1, num_dp_ranks=1)
    )
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
        assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == (
            "fa4",
            None,
            False,
        )

    # Non-always-sharded towers (e.g. Qwen3-VL with DP=2) are NOT blocked by K3's replica guard.
    non_det_exec = SimpleNamespace(
        deterministic=SimpleNamespace(
            enable_deterministic_inference=False, rl_on_policy_target=None
        )
    )
    monkeypatch.setattr(vision, "get_exec", lambda: non_det_exec)
    monkeypatch.setattr(
        vision, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1, num_dp_ranks=2)
    )
    with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
        assert (
            vision.can_measure_vision_backends(
                dp_warms_all_ranks=False, always_dp_sharded=False
            )
            is True
        )
        assert (
            vision.can_measure_vision_backends(
                dp_warms_all_ranks=False, always_dp_sharded=True
            )
            is False
        )

    # Explicit backend returns before probing default FA3/FA4 availability.
    def fail_probe():
        raise AssertionError("explicit override must not probe default FA3/FA4")

    monkeypatch.setattr(vision, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(kimi_k3_vl, "_is_fa3_available", fail_probe)
    monkeypatch.setattr(kimi_k3_vl, "_is_fa4_available", fail_probe)
    monkeypatch.setattr(
        kimi_k3_vl, "get_mm", lambda: SimpleNamespace(mm_attention_backend="sdpa")
    )
    assert kimi_k3_vl._resolve_attention_backend(head_dim=72) == ("sdpa", None, False)


def test_kimi_k3_rejects_fa3_on_blackwell_with_real_context_and_unknown_backend(
    monkeypatch,
):
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_mm",
        lambda: SimpleNamespace(mm_attention_backend="fa3"),
    )
    # Use the real PlatformContext override (platform is never a published config bag).
    with override_platform(is_blackwell=True):
        with pytest.raises(ValueError, match="not supported on Blackwell"):
            kimi_k3_vl._resolve_attention_backend(head_dim=72)

    monkeypatch.setattr(
        kimi_k3_vl,
        "get_mm",
        lambda: SimpleNamespace(mm_attention_backend="bogus_backend"),
    )
    with pytest.raises(
        ValueError, match="Unsupported Kimi-K3 vision attention backend"
    ):
        kimi_k3_vl._resolve_attention_backend(head_dim=72)


def test_kimi_k3_multilayer_sdpa_forward_matches_varlen_and_skips_v_copy(monkeypatch):
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda ns: ns == "mm"),
    )
    monkeypatch.setattr(
        kimi_k3_vl,
        "get_mm",
        lambda: SimpleNamespace(mm_attention_backend="sdpa"),
    )
    torch.manual_seed(0)
    config = _make_tower_config(num_layers=2)
    tower = KimiK3VisionTower(config).eval()
    assert tower.encoder.attention_backend == "sdpa"
    assert isinstance(tower.encoder.blocks[0].qkv_backend, VisionSdpaAttention)
    assert tower.encoder.blocks[0].qkv_backend.flatten_batch is True
    assert tower.encoder.blocks[0]._accepts_strided_qkv is True

    def fail_mask(*_args, **_kwargs):
        raise AssertionError("maskless SDPA path must not materialize patch mask")

    monkeypatch.setattr(VisionSdpaAttention, "generate_patch_attention_mask", fail_mask)

    seen_v_contiguous = []
    orig_sdpa_forward = VisionSdpaAttention.forward

    def record_v_stride(self, q, k, v, *args, **kwargs):
        seen_v_contiguous.append(v.is_contiguous())
        return orig_sdpa_forward(self, q, k, v, *args, **kwargs)

    monkeypatch.setattr(VisionSdpaAttention, "forward", record_v_stride)

    pixel_values = torch.randn(10, 3, 2, 2)
    grid_thws = torch.tensor([[1, 2, 2], [1, 2, 3]])
    grid_thw_list = ((1, 2, 2), (1, 2, 3))
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=grid_thw_list,
        total_tokens=pixel_values.shape[0],
        dtype=pixel_values.dtype,
    )
    assert metadata.attention.actual_seq_lengths_cpu == [4, 10]

    with torch.no_grad():
        outputs = tower(
            pixel_values,
            grid_thws,
            grid_thw_list=grid_thw_list,
            forward_metadata=metadata,
        )
        # compare first block attention output against sdpa_varlen_attention directly
        block = tower.encoder.blocks[0]
        x = torch.randn(10, 8)
        xqkv = block.wqkv(x).view(10, 3, block.num_heads, 8)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)
        xq_r, xk_r = kimi_k3_vl.apply_rope(xq, xk, metadata.rope_freqs_cis)
        expected = block.wo(
            sdpa_varlen_attention(
                xq_r,
                xk_r,
                xv,
                metadata.attention.cu_seqlens,
                segment_bounds=((0, 4), (4, 10)),
            )
        )
        actual = block._attention(
            x,
            metadata.attention.cu_seqlens,
            metadata.rope_freqs_cis,
            metadata.attention,
            use_fused_rope=False,
        )

    assert len(outputs) == 2
    assert [tuple(out.shape) for out in outputs] == [(4, 1, 8), (6, 1, 8)]
    assert seen_v_contiguous and not any(seen_v_contiguous)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
