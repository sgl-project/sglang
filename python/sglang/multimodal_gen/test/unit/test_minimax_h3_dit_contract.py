# SPDX-License-Identifier: Apache-2.0
"""Mixed-precision weight and TP/Ulysses numerical contracts for H3 DiT."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionRequirements,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn import (
    CubeSparseAttentionBackend,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    DynamicCudnnSDPAImpl,
    SDPAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    component_attn_backend_context_manager,
)
from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.mxfp8 import MXFP8Config
from sglang.multimodal_gen.runtime.layers.usp import _usp_input_all_to_all_packed_qkv
from sglang.multimodal_gen.runtime.loader.transformer_load_utils import (
    _needs_device_weight_postprocess,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MINIMAX_H3_FP32_BUFFER_NAMES,
    MINIMAX_H3_FP32_PARAM_NAMES,
    MiniMaxH3Attention,
    MiniMaxH3DiTBlock,
    MiniMaxH3DiTModel,
    _apply_qk_norm,
    _copy_grouped_qkv_tp_shard,
    _diffusers_h3_checkpoint,
    _minimax_h3_attention_core_bcg,
    _minimax_h3_group_attend,
    _modulate_gate,
    _norm,
    _qkv_scale_block_rows,
    _reorder_grouped_qkv_to_qkv,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.srt.utils import get_device

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


@torch.no_grad()
def test_qk_norm_uses_shared_rmsnorm_epsilon():
    device = current_platform.device_type
    q = torch.randn(4, 2, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn_like(q)
    q_norm = _norm(128, eps=1e-4).to(device)
    k_norm = _norm(128, eps=3e-3).to(device)
    q_norm.weight.uniform_(0.5, 1.5)
    k_norm.weight.uniform_(0.5, 1.5)

    def reference(x, weight, eps):
        x = x.float()
        return (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()
        ).to(weight.dtype)

    expected_q = reference(q, q_norm.weight, 1e-4)
    expected_k = reference(k, k_norm.weight, 3e-3)
    actual_q, actual_k = _apply_qk_norm(q, k, q_norm, k_norm, 128)
    torch.testing.assert_close(actual_q, expected_q, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(actual_k, expected_k, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@torch.no_grad()
def test_embedding_pool_outputs_match_eager_across_replays():
    state = SimpleNamespace(
        hidden_size=4,
        arch=SimpleNamespace(time_embed_dim=2),
        video_patch_proj=lambda x: (x * 2, None),
        audio_patch_proj=lambda x: (x * 3, None),
        _time_embedding=lambda t: torch.stack((t, t + 1), dim=-1),
    )

    class Embedding(torch.nn.Module):
        def forward(self, **kwargs):
            return MiniMaxH3DiTModel._embed(state, **kwargs)

    device = torch.device("cuda:0")
    kwargs = dict(
        x=torch.randn(4, 4, device=device),
        audio_x=torch.randn(5, 4, device=device),
        text_embeddings_selected=torch.randn(2, 4, device=device, dtype=torch.bfloat16),
        unique_timesteps=torch.tensor([0.5], device=device),
        img_pos=torch.tensor([2, 3], device=device),
        audio_pos=torch.tensor([4], device=device),
        text_pos=torch.tensor([0, 1], device=device),
        refiner_cu_seqlens=torch.tensor([0, 2, 2], device=device),
        refiner_max_seqlen=2,
        row_start=0,
        row_stop=6,
        device=device,
        refined_prompt_embeds_length=2,
    )
    model = Embedding()
    runner = BaseBreakableCudaGraphRunner(model, device)
    try:
        assert runner.capture(**kwargs)
        assert next(iter(runner.entries.values())).num_segments == 2
        for value in (0.25, 0.75):
            kwargs["unique_timesteps"].fill_(value)
            kwargs["x"].normal_()
            kwargs["audio_x"].normal_()
            kwargs["text_embeddings_selected"].normal_()
            expected = model(**kwargs)
            actual = runner(**kwargs)
            for result, reference in zip(actual, expected):
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
    finally:
        runner.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@torch.no_grad()
def test_attention_replay_uses_current_h3_branch_boundaries():
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
        H3PackedPrompt,
        live_packed_prompt,
    )

    impl = SDPAImpl(num_heads=2, head_size=32, causal=False, softmax_scale=32**-0.5)
    attn = SimpleNamespace(
        _attention_impl=impl, _attention_backend_enum=AttentionBackendEnum.TORCH_SDPA
    )

    class Attention(torch.nn.Module):
        def forward(self, qkv, cu):
            q, k, v = qkv.unbind(0)
            return (
                _minimax_h3_attention_core_bcg(
                    attn,
                    q,
                    k,
                    v,
                    cu_seqlens=cu,
                    cu_seqlens_host=(),
                    max_seqlen=64,
                    ulysses_active=False,
                )
                + 1
            )

    device = torch.device("cuda")
    qkv = torch.randn(3, 64, 2, 32, device=device, dtype=torch.bfloat16)
    runner = BaseBreakableCudaGraphRunner(Attention(), device)
    try:
        for i, used in enumerate((25, 53, 25)):
            bounds = (0, used, 64)
            cu = torch.tensor(bounds, device=device, dtype=torch.int32)
            token = live_packed_prompt.set(H3PackedPrompt(bounds, used))
            try:
                if i == 0:
                    assert runner.capture(qkv=qkv, cu=cu)
                ref = (
                    impl.forward_varlen(
                        *qkv.unbind(0),
                        cu_seqlens=cu,
                        cu_seqlens_host=bounds,
                        max_seqlen=used,
                    )
                    + 1
                )
                with patch.object(runner, "replay", wraps=runner.replay) as replay:
                    got = runner(qkv=qkv, cu=cu)
                    replay.assert_called_once()
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
            finally:
                live_packed_prompt.reset(token)
    finally:
        runner.reset()


def test_bcg_live_bounds_keep_ring_and_ulysses_lengths_separate(monkeypatch):
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
        H3PackedPrompt,
        live_packed_prompt,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

    q = torch.zeros(64, 2, 32)
    packed = torch.tensor([0, 9, 64], dtype=torch.int32)
    attn = SimpleNamespace(
        _attention_impl=Mock(),
        _attention_backend_enum=AttentionBackendEnum.FA,
        head_dim=32,
        q_norm=Mock(),
        k_norm=Mock(),
    )
    token = live_packed_prompt.set(H3PackedPrompt((0, 9, 64), 9))
    try:
        args = dict(cu_seqlens=packed, cu_seqlens_host=(), max_seqlen=64)
        h3._minimax_h3_attention_core_impl(attn, q, q, q, **args, ulysses_active=False)
        assert attn._attention_impl.forward_varlen.call_args.kwargs["max_seqlen"] == 55
        ring = Mock(return_value=q)
        monkeypatch.setattr(h3, "get_ring_ctx", lambda: (2, 0))
        monkeypatch.setattr(h3, "_ring_attention_varlen", ring)
        h3._minimax_h3_attention_core_impl(
            attn, q, q, q, **args, ulysses_active=False, ring_active=True
        )
        assert ring.call_args.kwargs["real_seq_len"] == 9
        pipeline = Mock(return_value=q)
        monkeypatch.setattr(h3, "_minimax_h3_pipelined_attention", pipeline)
        monkeypatch.setenv("SGLANG_DIFFUSION_FLASHINFER_ULYSSES", "false")
        monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "2")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        assert (
            h3._minimax_h3_qknorm_rope_pipelined_attention(
                attn, q, q, q, (q, q), **args
            )
            is q
        )
        assert pipeline.call_args.kwargs["cu_seqlens_host"] == (0, 9, 64)
        assert pipeline.call_args.kwargs["max_seqlen"] == 55
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert (
            h3._minimax_h3_qknorm_rope_pipelined_attention(
                attn, q, q, q, (q, q), **args
            )
            is None
        )
        pipeline.assert_called_once()
    finally:
        live_packed_prompt.reset(token)


@torch.no_grad()
def test_request_refiner_uses_host_length_without_scalar_read():
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarRead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    device = current_platform.device_type
    x = torch.randn(7, 4, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 5, 5], device=device, dtype=torch.int32)
    refiner = Mock(side_effect=lambda data, **kw: data)
    state = SimpleNamespace(
        materialize_mps_non_layer_weights=lambda *a: None,
        release_mps_non_layer_weights=lambda *a: None,
        condition_proj=lambda data: (data, None),
        token_refiner=refiner,
    )
    with NoScalarRead():
        result = MiniMaxH3DiTModel.refine_prompt_embeds(
            state, x, cu, device=device, text_len=5
        )
    assert result.shape == (5, 4)
    assert refiner.call_args.kwargs["cu_seqlens"] is cu
    assert refiner.call_args.kwargs["cu_seqlens_host"] == (0, 5, 5)


def test_device_varlen_capability_preserves_host_plans(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        flash_attn,
        skip_softmax,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_fa2 import (
        FlashInferFA2Impl,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _supports_device_varlen_graph,
    )

    impl = flash_attn.FlashAttentionImpl(
        2, 128, False, 128**-0.5, packed_trailing_padding=True
    )
    monkeypatch.setattr(skip_softmax, "get_request_skip_softmax_params", lambda: None)
    monkeypatch.setattr(flash_attn, "fa_ver", 4)
    assert _supports_device_varlen_graph(impl)
    monkeypatch.setattr(flash_attn, "fa_ver", 3)
    assert not _supports_device_varlen_graph(impl)
    impl.packed_trailing_padding = False
    assert _supports_device_varlen_graph(impl)
    monkeypatch.setattr(
        skip_softmax, "get_request_skip_softmax_params", lambda: object()
    )
    assert not _supports_device_varlen_graph(impl)
    assert not _supports_device_varlen_graph(
        FlashInferFA2Impl.__new__(FlashInferFA2Impl)
    )


def test_supports_graph_device_varlen_resolves_backend_override(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        flash_attn,
        skip_softmax,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import MiniMaxH3Attention

    monkeypatch.setattr(skip_softmax, "get_request_skip_softmax_params", lambda: None)
    monkeypatch.setattr(flash_attn, "fa_ver", 4)

    attn = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    attn.to_gate_compress = None
    attn._attention_impl = None

    resolved = []

    def resolve_override():
        resolved.append(True)
        attn._attention_impl = SDPAImpl(
            num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5
        )

    model = SimpleNamespace(
        blocks=[SimpleNamespace(attn=attn)],
        _resolve_attention_backend_once=resolve_override,
    )
    assert not MiniMaxH3DiTModel.supports_graph_device_varlen(model)
    assert resolved == [True]

    attn._attention_impl = None

    def resolve_fa4():
        attn._attention_impl = flash_attn.FlashAttentionImpl(
            2, 128, False, 128**-0.5, packed_trailing_padding=True
        )

    model._resolve_attention_backend_once = resolve_fa4
    assert MiniMaxH3DiTModel.supports_graph_device_varlen(model)


def test_unbucketed_varlen_attention_keeps_bcg_break(monkeypatch):
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
        H3PackedPrompt,
        live_packed_prompt,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

    x = torch.zeros(16, 64, dtype=torch.bfloat16)
    q = torch.zeros(16, 2, 32, dtype=torch.bfloat16)
    cu = torch.tensor([0, 9, 16], dtype=torch.int32)
    bcg_out = torch.ones_like(q)
    direct_out = torch.full_like(q, 2.0)

    attn = h3.MiniMaxH3Attention.__new__(h3.MiniMaxH3Attention)
    attn.num_heads = 2
    attn.head_dim = 32
    attn.q_norm = None
    attn.k_norm = None
    attn.bcg_breakpoint = True
    attn._attention_backend_enum = AttentionBackendEnum.FA
    attn.to_gate_compress = None
    attn._attention_impl = SimpleNamespace(forward_varlen=Mock(return_value=direct_out))

    bcg_core = Mock(return_value=bcg_out)
    monkeypatch.setattr(h3, "_apply_qk_norm", lambda q, k, *a, **kw: (q, k))
    monkeypatch.setattr(h3, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(h3, "_minimax_h3_attention_core_bcg", bcg_core)

    token = live_packed_prompt.set(H3PackedPrompt((0, 9, 16), 9, capture_varlen=True))
    try:
        unbucketed = attn._attend(
            x,
            q,
            q,
            q,
            rope_cache=None,
            cu_seqlens=cu,
            cu_seqlens_host=(0, 9, 16),
            max_seqlen=9,
            subblock_sparse_query_block_mask=None,
            ulysses_active=False,
            ring_active=False,
        )
        assert bcg_core.call_count == 1
        assert attn._attention_impl.forward_varlen.call_count == 0
        torch.testing.assert_close(unbucketed, bcg_out.reshape(16, 64))

        bucketed = attn._attend(
            x,
            q,
            q,
            q,
            rope_cache=None,
            cu_seqlens=cu,
            cu_seqlens_host=(),
            max_seqlen=16,
            subblock_sparse_query_block_mask=None,
            ulysses_active=False,
            ring_active=False,
        )
        assert bcg_core.call_count == 1
        assert attn._attention_impl.forward_varlen.call_count == 1
        torch.testing.assert_close(bucketed, direct_out.reshape(16, 64))
    finally:
        live_packed_prompt.reset(token)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
@torch.no_grad()
def test_capture_reads_updated_device_boundaries(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("This parity test exercises the Blackwell CuTe FA4 build")
    monkeypatch.setattr(flash_attn, "fa_ver", 4)
    attn = flash_attn.FlashAttentionImpl(
        2, 128, False, 128**-0.5, packed_trailing_padding=True
    )
    total = 512
    q, k, v = torch.randn(
        (3, total, 2, 128), device="cuda", dtype=torch.bfloat16
    ).unbind(0)
    cu = torch.tensor([0, total, total], dtype=torch.int32, device="cuda")

    def device_fwd():
        return attn.forward_varlen(q, k, v, cu_seqlens=cu, max_seqlen=total)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        device_fwd()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = device_fwd()
    for used in (total, total - 1, total // 2 - 1, 1):
        bounds = (0, used, total)
        cu.copy_(torch.tensor(bounds, dtype=torch.int32, device="cuda"))
        graph.replay()
        expected = attn.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=cu,
            max_seqlen=max(used, total - used),
            cu_seqlens_host=bounds,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_pruned_adaln_lora_projection_preserves_affine_term():
    model = SimpleNamespace(
        arch=SimpleNamespace(adaln_affine_input_dim=3, time_embed_dim=2),
        adaln_basis=torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]),
        adaln_mean=torch.tensor([1.0, 2.0, 3.0]),
        _adaln_precomputed=False,
    )
    prefix = "blocks.0.adaln_proj.linear."
    a = torch.tensor([[2.0, 3.0, 4.0]])
    b = torch.tensor([[5.0], [6.0]])
    actual = MiniMaxH3DiTModel.prepare_lora_adapter(
        model, {prefix + "lora_A": a, prefix + "lora_B": b}
    )
    torch.testing.assert_close(actual[prefix + "lora_A"], a @ model.adaln_basis.T)
    torch.testing.assert_close(
        actual[prefix + "lora_output_offset"], b @ (a @ model.adaln_mean)
    )


def test_pruned_adaln_lora_projection_keeps_the_adapter_dtype():
    model = SimpleNamespace(
        arch=SimpleNamespace(adaln_affine_input_dim=3, time_embed_dim=2),
        adaln_basis=torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]]),
        adaln_mean=torch.tensor([1.0, 2.0, 3.0]),
        _adaln_precomputed=False,
    )
    prefix = "blocks.0.adaln_proj.linear."
    a = torch.tensor([[2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    b = torch.tensor([[5.0], [6.0]], dtype=torch.bfloat16)
    actual = MiniMaxH3DiTModel.prepare_lora_adapter(
        model, {prefix + "lora_A": a, prefix + "lora_B": b}
    )
    # The folded linear multiplies by the raw activation dtype, so a float32
    # projection aborts the AdaLN LoRA delta on a BF16 adapter.
    assert actual[prefix + "lora_A"].dtype == torch.bfloat16
    assert actual[prefix + "lora_output_offset"].dtype == torch.bfloat16


def test_native_weight_names_and_grouped_qkv_reorder():
    arch = MiniMaxH3DiTArchConfig()
    assert arch.reverse_param_names_mapping == {}
    mapping = get_param_names_mapping(arch.param_names_mapping)
    for key in (
        "video_patch_proj.weight",
        "token_refiner.blocks.0.attn.qkv_proj.weight",
        "blocks.49.attn.qkv_proj.weight",
        "final_layer.audio_out.weight",
    ):
        assert mapping(key) == (key, None, None)

    assert mapping(
        "base_model.model.transformer.transformer_blocks.7.attn.to_k.lora_A.default"
    ) == ("blocks.7.attn.qkv_proj.lora_A", 1, 3)
    assert mapping("token_refiner.refiner_blocks.1.ff.net.0.proj.lora_B") == (
        "token_refiner.blocks.1.mlp.fc1.lora_B",
        None,
        None,
    )
    assert mapping("transformer.transformer_blocks.3.adaln_proj.linear.lora_A") == (
        "blocks.3.adaln_proj.linear.lora_A",
        None,
        None,
    )
    assert mapping("transformer.audio_proj_out.lora_B") == (
        "final_layer.audio_out.lora_B",
        None,
        None,
    )
    assert mapping("blocks.3.attn.out_proj.lora_A") == (
        "blocks.3.attn.out_proj.lora_A",
        None,
        None,
    )
    assert mapping("transformer.blocks.0.attn.qkv_proj.weight") == (
        "transformer.blocks.0.attn.qkv_proj.weight",
        None,
        None,
    )

    assert mapping("transformer_blocks.7.attn.to_k.qweight") == (
        "blocks.7.attn.qkv_proj.qweight",
        1,
        3,
    )
    assert mapping("time_embedder.table") == ("adaln_t_table", None, None)
    assert mapping("transformer_blocks.7.adaln_proj.folded_bias") == (
        "blocks.7.adaln_proj.linear.bias",
        None,
        None,
    )

    diffusers_weights = [
        ("transformer_blocks.0.attn.to_q.qweight", torch.full((2, 3), 1)),
        ("transformer_blocks.0.attn.to_k.qweight", torch.full((2, 3), 2)),
        ("transformer_blocks.0.attn.to_v.qweight", torch.full((2, 3), 3)),
        (
            "transformer_blocks.0.ff.net.0.proj.weight",
            torch.arange(8).reshape(4, 2),
        ),
    ]
    converted = dict(_diffusers_h3_checkpoint(diffusers_weights))
    assert torch.equal(
        converted["blocks.0.attn.qkv_proj.qweight"],
        torch.cat([tensor for _, tensor in diffusers_weights[:3]], dim=1),
    )
    assert torch.equal(
        converted["blocks.0.mlp.fc1.weight"],
        torch.tensor([[4, 5], [6, 7], [0, 1], [2, 3]]),
    )

    pruned_config = MiniMaxH3DiTConfig()
    pruned_config.update_model_arch(
        {
            "_class_name": "MiniMaxH3PrunedTransformer3DModel",
            "adaln_rank": 8,
            "time_embed_dim": 2688,
            "time_table_size": 1025,
        }
    )
    assert pruned_config.arch_config.time_embed_dim == 8
    assert pruned_config.arch_config.adaln_curve_grid == 1025
    assert pruned_config.arch_config.adaln_affine_input_dim == 2688

    weight = torch.arange(12, dtype=torch.float32).reshape(12, 1)
    actual = _reorder_grouped_qkv_to_qkv(
        weight,
        num_query_groups=2,
        heads_per_group=1,
        head_dim=2,
    )
    expected = torch.tensor(
        [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11],
        dtype=torch.float32,
    ).reshape(12, 1)
    torch.testing.assert_close(actual, expected)

    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        grouped = torch.arange(48, dtype=torch.float32).reshape(24, 2).to(dtype)
        reordered = _reorder_grouped_qkv_to_qkv(
            grouped,
            num_query_groups=4,
            heads_per_group=1,
            head_dim=2,
        )
        for tp_size in (1, 2, 4):
            local_rows = 8 // tp_size
            for tp_rank in range(tp_size):
                start = tp_rank * local_rows
                param = torch.nn.Parameter(
                    torch.empty(3 * local_rows, 2, dtype=dtype),
                    requires_grad=False,
                )
                param.output_dim = 0
                assert _copy_grouped_qkv_tp_shard(
                    param,
                    grouped,
                    num_query_groups=4,
                    head_dim=2,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                )
                expected_shard = reordered.view(3, 8, 2)[
                    :, start : start + local_rows
                ].reshape(-1, 2)
                assert torch.equal(param, expected_shard)


def test_pruned_adaln_curve_interpolates_without_timestep_mlp():
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.time_embedder = None
    model.adaln_t_table = torch.nn.Parameter(
        torch.tensor([[0.0, 2.0], [2.0, 4.0], [4.0, 6.0]]),
        requires_grad=False,
    )

    result = model._time_embedding(torch.tensor([0.0, 0.25, 1.0]))

    torch.testing.assert_close(
        result,
        torch.tensor([[0.0, 2.0], [1.0, 3.0], [4.0, 6.0]]),
        rtol=0,
        atol=0,
    )


class _KwargIdentity(torch.nn.Module):
    def forward(self, x, **_kwargs):
        return x


def test_cache_dit_preservation_only_makes_first_gate_out_of_place():
    block = MiniMaxH3DiTBlock.__new__(MiniMaxH3DiTBlock)
    torch.nn.Module.__init__(block)
    block.norm1 = torch.nn.Identity()
    block.norm2 = torch.nn.Identity()
    block.attn = _KwargIdentity()
    block.attn.qkv_proj = SimpleNamespace(quant_method=UnquantizedLinearMethod())
    block.mlp = torch.nn.Identity()
    block.mlp.fc1 = SimpleNamespace(quant_method=UnquantizedLinearMethod())
    gate_modes = []

    def fake_gate(residual, _gate, _other, _indices, *, dtype, allow_inplace=True):
        gate_modes.append(allow_inplace)
        return residual.to(dtype)

    def run(preserve):
        block.preserve_input_for_cache_dit = preserve
        gate_modes.clear()
        block(
            torch.zeros(2, 4),
            adaln_input=torch.zeros(1, 4),
            combined_indices=torch.zeros(2, dtype=torch.long),
            rope_cache=None,
            cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
            max_seqlen=2,
            adaln_params=tuple(torch.zeros(1, 4) for _ in range(6)),
        )
        return list(gate_modes)

    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_rmsnorm_scale_shift",
            side_effect=lambda value, *_args, **_kwargs: value,
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_gate",
            side_effect=fake_gate,
        ),
    ):
        assert run(preserve=False) == [True, True]
        # Only the first gated residual can alias the block input Cache-DiT
        # holds by reference, so only it goes out-of-place. The second works on
        # a block-local buffer and keeps the fused in-place kernel.
        assert run(preserve=True) == [False, True]


def test_cache_dit_input_preservation_toggles_every_block():
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(5)])
    model.arch = MiniMaxH3DiTArchConfig()

    model.set_cache_dit_input_preservation(True)
    assert all(block.preserve_input_for_cache_dit for block in model.blocks)

    model.set_cache_dit_input_preservation(False)
    assert not any(block.preserve_input_for_cache_dit for block in model.blocks)


@pytest.mark.parametrize(
    ("global_backend", "expected_backend"),
    [
        (None, AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN),
        (AttentionBackendEnum.FA, AttentionBackendEnum.FA),
    ],
)
def test_lazy_attention_resolution_preserves_backend_precedence(
    global_backend, expected_backend
):
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.arch = SimpleNamespace(attention_head_dim=128)
    model._component_attention_backend_override = (
        AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
    )
    model._required_component_attention_backend = None
    model._resolved_attention_backend = None
    backend = Mock()
    backend.get_enum.return_value = expected_backend

    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
            "get_global_forced_attn_backend",
            return_value=global_backend,
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3.get_attn_backend",
            return_value=backend,
        ) as get_attn_backend,
    ):
        model._resolve_attention_backend_once()

    get_attn_backend.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=expected_backend,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )
    assert model._resolved_attention_backend is expected_backend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cache_dit_out_of_place_gate_preserves_cuda_input():
    x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    gate = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
    other = torch.randn_like(x)
    indices = torch.tensor([0, 1, 0, 1], device="cuda", dtype=torch.long)
    expected = _modulate_gate(
        x.clone(),
        gate,
        other,
        indices,
        dtype=torch.bfloat16,
        allow_inplace=True,
    )

    output = _modulate_gate(
        x,
        gate,
        other,
        indices,
        dtype=torch.bfloat16,
        allow_inplace=False,
    )

    assert output.data_ptr() != x.data_ptr()
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


# DynamicCudnnSDPAImpl is a CUDA-platform backend; on ROCm its FlashAttention
# fallback needs the flash_attn package, which the ROCm images do not ship.
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires CUDA (DynamicCudnnSDPAImpl is not selected on ROCm)",
)
def test_group_attend_skips_only_the_trailing_alignment_rows():
    """The pipelined Ulysses group attention gives the real rows the bytes of
    forward_varlen and leaves the packing's alignment rows zero."""
    used, total = 16400, 16448  # long enough for FA4 on sm_103
    impl = DynamicCudnnSDPAImpl(
        num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    torch.manual_seed(0)
    q, k, v = (
        torch.randn(total, 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    bounds = (0, used, total)
    kwargs = dict(
        cu_seqlens=torch.tensor(bounds, device="cuda", dtype=torch.int32),
        cu_seqlens_host=bounds,
        max_seqlen=used,
    )
    ref = impl.forward_varlen(q, k, v, **kwargs)
    got = _minimax_h3_group_attend(impl, **kwargs)(q, k, v)
    assert torch.equal(got[:used], ref[:used])
    assert not got[used:].any()


def test_tp_and_ulysses_admission_uses_tp_local_shapes():
    arch = MiniMaxH3DiTArchConfig()
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    model._validate_tp_config(arch=arch, tp_size=2)
    model._validate_tp_config(arch=arch, tp_size=8)
    MiniMaxH3DiTModel._validate_sequence_parallel_config(
        arch=arch,
        tp_size=2,
        ulysses_size=4,
        ring_size=1,
    )

    with pytest.raises(ValueError):
        model._validate_tp_config(arch=arch, tp_size=3)
    with pytest.raises(ValueError):
        MiniMaxH3DiTModel._validate_sequence_parallel_config(
            arch=arch,
            tp_size=4,
            ulysses_size=4,
            ring_size=1,
        )
    # ring is implemented now: it splits rows, not heads, so it carries no
    # head-divisibility constraint of its own
    MiniMaxH3DiTModel._validate_sequence_parallel_config(
        arch=arch,
        tp_size=1,
        ulysses_size=1,
        ring_size=2,
    )
    MiniMaxH3DiTModel._validate_sequence_parallel_config(
        arch=arch,
        tp_size=1,
        ulysses_size=8,
        ring_size=2,
    )
    # what ring does constrain is the packed-sequence alignment, which has to
    # divide by the *combined* degree because ring adds an outer row split on
    # top of Ulysses's inner one
    with pytest.raises(ValueError):
        MiniMaxH3DiTModel._validate_sequence_parallel_config(
            arch=arch,
            tp_size=1,
            ulysses_size=8,
            ring_size=3,
        )
    with pytest.raises(ValueError):
        MiniMaxH3DiTModel._validate_sequence_parallel_config(
            arch=arch,
            tp_size=1,
            ulysses_size=1,
            ring_size=0,
        )


def test_cube_backend_advertises_packed_varlen_capability():
    assert CubeSparseAttentionBackend.supports_packed_varlen()


def test_attention_retains_transformer_scoped_backend():
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
            "get_component_forced_attn_backend",
            return_value=AttentionBackendEnum.CUBE_SPARSE_ATTN,
        ),
        torch.device("meta"),
    ):
        attention = MiniMaxH3Attention(
            MiniMaxH3DiTArchConfig(), None, prefix="blocks.0.attn"
        )

    assert (
        attention._selected_attention_backend is AttentionBackendEnum.CUBE_SPARSE_ATTN
    )


def test_model_lazy_resolver_keeps_transformer_scoped_backend():
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
            "get_component_forced_attn_backend",
            return_value=AttentionBackendEnum.CUBE_SPARSE_ATTN,
        ),
        torch.device("meta"),
    ):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(), hf_config={}, quant_config=None
        )

    class FakeBackend:
        @staticmethod
        def get_enum():
            return AttentionBackendEnum.CUBE_SPARSE_ATTN

    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.minimax_h3.get_attn_backend",
            return_value=FakeBackend,
        ) as resolve,
        patch.object(MiniMaxH3Attention, "_set_attention_backend") as install,
    ):
        model._resolve_attention_backend_once()

    resolve.assert_called_once_with(
        model.arch.attention_head_dim,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.CUBE_SPARSE_ATTN,
        attention_requirements=AttentionRequirements(packed_varlen=True),
    )
    attention_count = sum(
        isinstance(module, MiniMaxH3Attention) for module in model.modules()
    )
    assert install.call_count == attention_count
    assert model._resolved_attention_backend is AttentionBackendEnum.CUBE_SPARSE_ATTN


def test_token_refiner_routes_cube_selection_to_exact_fa():
    class FakeImpl:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeBackend:
        def __init__(self, enum):
            self.enum = enum

        def get_enum(self):
            return self.enum

        def get_impl_cls(self):
            return FakeImpl

    cube = FakeBackend(AttentionBackendEnum.CUBE_SPARSE_ATTN)
    fa = FakeBackend(AttentionBackendEnum.FA)
    attention = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    torch.nn.Module.__init__(attention)
    attention.head_dim = 128
    attention.num_heads = 8
    attention.softmax_scale = 128**-0.5
    attention.prefix = "test.attn"
    attention._cube_sparse_capable = False
    attention._quant_config = object()

    with patch(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3.get_attn_backend",
        return_value=fa,
    ) as resolve:
        attention._set_attention_backend(cube)

    assert attention._attention_backend_enum is AttentionBackendEnum.FA
    assert attention._attention_impl.kwargs["quant_config"] is attention._quant_config
    resolve.assert_called_once_with(
        128,
        torch.bfloat16,
        selected_attention_backend=AttentionBackendEnum.FA,
    )


@pytest.mark.parametrize(
    "prefix,precision,expected",
    [
        ("blocks.0.attn", "mxfp4", None),
        ("token_refiner.blocks.0.attn", "mxfp4", "bf16"),
        ("token_refiner.blocks.0.attn", None, None),
    ],
)
def test_ascend_fa_scopes_quantization_to_dit_blocks(prefix, precision, expected):
    from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
        AscendFAMetadata,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3

    impl = Mock()
    attention = SimpleNamespace(
        prefix=prefix,
        _attention_backend_enum=AttentionBackendEnum.FA,
        _attention_impl=impl,
    )
    q = torch.zeros(2, 1, 8)
    with (
        patch.object(minimax_h3.current_platform, "is_npu", return_value=True),
        set_forward_context(0, AscendFAMetadata(precision=precision)),
    ):
        minimax_h3._minimax_h3_attention_core_impl(
            attention,
            q,
            q,
            q,
            cu_seqlens=torch.tensor([0, 2]),
            cu_seqlens_host=(0, 2),
            max_seqlen=2,
            ulysses_active=False,
        )
    override = impl.forward_varlen.call_args.kwargs.get("attn_metadata")
    assert override == (AscendFAMetadata(precision=expected) if expected else None)


def test_npu_falls_back_from_pipelined_attention(monkeypatch):
    from sglang.multimodal_gen.runtime import platforms
    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.distributed.device_communicators import (
        ipc_a2a_multi,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _minimax_h3_pipelined_attention,
    )
    from sglang.multimodal_gen.runtime.platforms.npu import NPUPlatformBase

    monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "2")
    # The public name is resolved by module __getattr__. Patching it would
    # leave a concrete attribute behind when monkeypatch restores its value.
    monkeypatch.setattr(platforms, "_current_platform", NPUPlatformBase())
    monkeypatch.setattr(
        parallel_state, "get_sp_group", lambda: SimpleNamespace(ulysses_group=object())
    )
    monkeypatch.setattr(
        ipc_a2a_multi, "IPC_A2A_MULTI", ipc_a2a_multi.IpcA2AMultiState()
    )
    attention = SimpleNamespace(
        _attention_backend_enum=AttentionBackendEnum.FA,
        _attention_impl=SimpleNamespace(),
    )
    q = torch.zeros(2, 1, 8)
    with patch.object(
        torch.cuda,
        "is_current_stream_capturing",
        side_effect=AssertionError("NPU queried CUDA"),
    ):
        assert (
            _minimax_h3_pipelined_attention(
                attention,
                q,
                q,
                q,
                cu_seqlens=torch.tensor([0, 2]),
                cu_seqlens_host=(0, 2),
                max_seqlen=2,
                sequential=lambda: pytest.fail("NPU ran the pipeline reference"),
            )
            is None
        )


@pytest.mark.parametrize("supported", [None, False, True])
def test_optional_mxfp8_linear_input_hook(supported):
    from sglang.multimodal_gen.runtime.layers.linear import LinearBase, LinearMethodBase
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _accepts_mxfp8_input,
    )

    linear = Mock(spec=LinearBase)
    linear.quant_method = SimpleNamespace()
    if supported is not None:
        linear.quant_method = Mock(spec=LinearMethodBase)
        linear.quant_method.accepts_mxfp8_input.return_value = supported
    assert _accepts_mxfp8_input(linear) is (supported is True)
    if supported is not None:
        linear.quant_method.accepts_mxfp8_input.assert_called_once_with(linear)


def test_meta_model_captures_component_attention_override():
    with (
        component_attn_backend_context_manager(
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
            component_name="transformer",
        ),
        torch.device("meta"),
    ):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(),
            hf_config={},
            quant_config=None,
        )

    assert (
        model._component_attention_backend_override
        is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN
    )


def test_meta_model_enforces_mixed_precision_weight_contract():
    expected_fp32 = set(MINIMAX_H3_FP32_PARAM_NAMES) | set(MINIMAX_H3_FP32_BUFFER_NAMES)
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(),
            hf_config={},
            quant_config=None,
        )

    assert model._fsdp_mixed_dtype_params
    qkv_weight = model.blocks[0].attn.qkv_proj.weight
    assert callable(qkv_weight.rank_local_weight_transform)
    for name, tensor in model.state_dict().items():
        if name in expected_fp32:
            assert tensor.dtype == torch.float32, name
        elif tensor.is_floating_point():
            assert tensor.dtype == torch.bfloat16, name


def test_pruned_meta_model_preserves_curve_adaln_fp32_island():
    config = MiniMaxH3DiTConfig(
        arch_config=MiniMaxH3DiTArchConfig(
            adaln_curve_grid=1025,
            time_embed_dim=8,
        )
    )
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=config,
            hf_config={},
            quant_config=None,
        )

    assert model.time_embedder is None
    assert model.adaln_t_table.dtype == torch.float32
    assert model.blocks[0].adaln_proj.linear.weight.dtype == torch.float32
    assert model.final_layer.adaln_proj.linear.weight.dtype == torch.float32


def test_online_fp8_keeps_fp32_boundaries_and_ignored_layers_unquantized():
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(),
            hf_config={},
            quant_config=Fp8Config(ignored_layers=["blocks.0.attn.out_proj"]),
        )

    assert isinstance(model.blocks[0].attn.qkv_proj.quant_method, Fp8LinearMethod)
    assert isinstance(
        model.blocks[0].attn.out_proj.quant_method, UnquantizedLinearMethod
    )
    for layer in (
        model.video_patch_proj,
        model.audio_patch_proj,
        model.time_embedder.proj_in,
        model.time_embedder.proj_out,
        model.final_layer.video_out,
        model.final_layer.audio_out,
    ):
        assert isinstance(layer.quant_method, UnquantizedLinearMethod)


@pytest.mark.parametrize("quant_config_cls", [Fp8Config, MXFP8Config])
def test_online_fp8_adaln_uses_native_checkpoint_projections(quant_config_cls):
    with torch.device("meta"):
        model = MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(),
            hf_config={},
            quant_config=quant_config_cls(),
            adaln_weight_files=["native-bf16.safetensors"],
        )
    assert model.adaln_cache.weight_files == ["native-bf16.safetensors"]
    assert model.blocks[0].adaln_proj is None
    assert model.final_layer.adaln_proj is None
    assert isinstance(model.blocks[0].attn.qkv_proj.quant_method, Fp8LinearMethod)
    assert isinstance(model.time_embedder.proj_in.quant_method, UnquantizedLinearMethod)
    assert isinstance(model.final_layer.video_out.quant_method, UnquantizedLinearMethod)


@pytest.mark.parametrize("quant_config_cls", [Fp8Config, MXFP8Config])
def test_adaln_rebuild_rejects_serialized_quantized_weights(quant_config_cls):
    with pytest.raises(ValueError, match="native checkpoint weights"):
        MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(),
            hf_config={},
            quant_config=quant_config_cls(is_checkpoint_fp8_serialized=True),
            adaln_weight_files=["quantized.safetensors"],
        )


def _block_fp8_quant_config(block: int = 128, **kwargs) -> Fp8Config:
    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[block, block],
        **kwargs,
    )


def _meta_h3(quant_config) -> MiniMaxH3DiTModel:
    with torch.device("meta"):
        return MiniMaxH3DiTModel(
            config=MiniMaxH3DiTConfig(), hf_config={}, quant_config=quant_config
        )


def test_offline_block_fp8_checkpoint_layout_and_cpu_load():
    quant_config = _block_fp8_quant_config(
        ignored_layers=[
            "video_patch_proj",
            "audio_patch_proj",
            "time_embedder.proj_in",
            "time_embedder.proj_out",
            "final_layer.video_out",
            "final_layer.audio_out",
        ],
    )
    model = _meta_h3(quant_config)

    params = dict(model.named_parameters())
    fp8_weights = {name for name, p in params.items() if p.dtype == torch.float8_e4m3fn}
    scales = {name for name in params if name.endswith("weight_scale_inv")}
    assert len(fp8_weights) == 260, len(fp8_weights)
    assert {f"{n[: -len('weight')]}weight_scale_inv" for n in fp8_weights} == scales

    for scale_name in scales:
        weight = params[f"{scale_name[: -len('weight_scale_inv')]}weight"]
        n, k = weight.shape
        assert params[scale_name].dtype == torch.float32, scale_name
        assert tuple(params[scale_name].shape) == (
            -(-n // 128),
            -(-k // 128),
        ), scale_name

    for layer in (
        model.video_patch_proj,
        model.audio_patch_proj,
        model.time_embedder.proj_in,
        model.time_embedder.proj_out,
        model.final_layer.video_out,
        model.final_layer.audio_out,
    ):
        assert isinstance(layer.quant_method, UnquantizedLinearMethod)
        assert layer.weight.dtype != torch.float8_e4m3fn

    # False keeps the DiT off the GPU during load, which is the point of
    # loading a pre-quantized checkpoint.
    assert _needs_device_weight_postprocess(quant_config) is False
    assert _needs_device_weight_postprocess(Fp8Config()) is True


def test_block_fp8_qkv_scale_follows_its_weight_through_the_grouped_reorder():
    """A block scale is row-indexed in blocks, so it moves with the qkv rows.

    The checkpoint is quantized in the grouped per-head [q, k, v] layout, and
    the DiT permutes those rows into [q_all, k_all, v_all] as it loads. Leaving
    the scale behind leaves every 128x128 tile scaling rows it no longer covers:
    the model loads without error and renders noise.
    """
    heads, head_dim, block = 8, 128, 128
    rows, cols = heads * 3 * head_dim, 256
    torch.manual_seed(0)
    weight = torch.randn(rows, cols)

    reordered = _reorder_grouped_qkv_to_qkv(
        weight, num_query_groups=heads, heads_per_group=1, head_dim=head_dim
    )
    # A quantizer sees the grouped layout, so its scales are computed there.
    tiles = weight.view(rows // block, block, cols // block, block)
    scale = tiles.abs().amax(dim=(1, 3)) / 448.0
    reordered_scale = _reorder_grouped_qkv_to_qkv(
        scale, num_query_groups=heads, heads_per_group=1, head_dim=head_dim // block
    )

    def tile_max(w: torch.Tensor) -> torch.Tensor:
        return w.view(rows // block, block, cols // block, block).abs().amax(dim=(1, 3))

    assert torch.equal(tile_max(reordered) / 448.0, reordered_scale)
    assert not torch.equal(tile_max(reordered) / 448.0, scale)


def test_qkv_block_scale_param_is_reordered_in_blocks():
    model = _meta_h3(_block_fp8_quant_config())
    arch = model.arch
    qkv = model.blocks[0].attn.qkv_proj
    block = 128
    scale_rows = 3 * arch.num_attention_heads * arch.attention_head_dim // block
    assert qkv.weight_scale_inv.shape[0] == scale_rows

    # The installed transform is what rank-local FSDP applies and what the
    # wrapped weight_loader runs before handing off, so it is the contract.
    loaded = torch.arange(scale_rows * 4, dtype=torch.float32).reshape(scale_rows, 4)
    expected = _reorder_grouped_qkv_to_qkv(
        loaded,
        num_query_groups=arch.num_attention_heads,
        heads_per_group=1,
        head_dim=arch.attention_head_dim // block,
    )
    got = qkv.weight_scale_inv.rank_local_weight_transform(loaded)
    assert torch.equal(got, expected)
    assert not torch.equal(got, loaded)

    # The weight itself keeps the per-row permutation.
    unblocked = torch.zeros(scale_rows * block, 4)
    assert qkv.weight.rank_local_weight_transform(unblocked).shape == unblocked.shape


def test_unquantized_and_per_tensor_qkv_keep_their_loaders():
    for quant_config in (None, Fp8Config(is_checkpoint_fp8_serialized=True)):
        qkv = _meta_h3(quant_config).blocks[0].attn.qkv_proj
        assert not hasattr(qkv, "weight_scale_inv")
        assert _qkv_scale_block_rows(qkv, 128) == 1


def test_block_that_straddles_heads_is_rejected():
    # head_dim is 128, so a 256-row block covers two heads' rows at once and no
    # row permutation can repair it.
    with pytest.raises(ValueError, match="divides the head dim"):
        _meta_h3(_block_fp8_quant_config(block=256))


def test_sdpa_varlen_fallback_matches_naive_packed_reference():
    torch.manual_seed(0)
    heads, dim = 2, 8
    bounds = (0, 5, 6, 13)
    cu = torch.tensor(bounds, dtype=torch.int32)
    q = torch.randn(bounds[-1], heads, dim)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    scale = dim**-0.5

    attention = SDPAImpl(
        num_heads=heads,
        head_size=dim,
        causal=False,
        softmax_scale=scale,
    )
    out = attention.forward_varlen(
        q,
        k,
        v,
        cu_seqlens=cu,
        cu_seqlens_host=bounds,
        max_seqlen=7,
    )
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        seg_q = q[start:stop].transpose(0, 1)
        seg_k = k[start:stop].transpose(0, 1)
        seg_v = v[start:stop].transpose(0, 1)
        expected = (
            torch.softmax(seg_q @ seg_k.transpose(-1, -2) * scale, dim=-1) @ seg_v
        ).transpose(0, 1)
        torch.testing.assert_close(out[start:stop], expected, atol=1e-6, rtol=1e-6)


@patch(
    "sglang.multimodal_gen.runtime.layers.usp.get_ulysses_parallel_world_size",
    return_value=2,
)
def test_packed_qkv_exchange_preserves_rank_and_head_order(_):
    seq, heads, dim = 3, 4, 2
    q_ranks = [
        torch.arange(seq * heads * dim).reshape(seq, heads, dim) + rank * 1000
        for rank in range(2)
    ]
    k_ranks = [q + 100 for q in q_ranks]
    v_ranks = [q + 200 for q in q_ranks]
    target_rank = 1

    def packet(q, k, v, destination):
        head_slice = slice(destination * 2, (destination + 1) * 2)
        return torch.cat((q[:, head_slice], k[:, head_slice], v[:, head_slice]), dim=-1)

    def fake_all_to_all(actual, role=None):
        expected_input = torch.stack(
            [
                packet(q_ranks[0], k_ranks[0], v_ranks[0], destination)
                for destination in range(2)
            ]
        )
        torch.testing.assert_close(actual, expected_input)
        return torch.stack(
            [
                packet(q, k, v, target_rank)
                for q, k, v in zip(q_ranks, k_ranks, v_ranks, strict=True)
            ]
        )

    with patch(
        "sglang.multimodal_gen.runtime.layers.usp._usp_all_to_all_single",
        side_effect=fake_all_to_all,
    ):
        actual = _usp_input_all_to_all_packed_qkv(q_ranks[0], k_ranks[0], v_ranks[0])

    for index, tensors in enumerate((q_ranks, k_ranks, v_ranks)):
        expected = torch.cat(
            [tensor[:, target_rank * 2 : (target_rank + 1) * 2] for tensor in tensors]
        )
        torch.testing.assert_close(actual[index], expected)


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    reason="requires CUDA or XPU",
)
def test_ulysses_qkv_pack_is_bit_exact():
    from sglang.kernels.ops.diffusion import pack_qkv_destination_major

    device = get_device()
    torch.manual_seed(23)
    rows, world_size, heads, head_size = 65, 8, 56, 128
    qkv = torch.randn(
        rows,
        3 * heads * head_size,
        device=device,
        dtype=torch.bfloat16,
    )
    q, k, v = (
        tensor.reshape(rows, heads, head_size)
        for tensor in qkv.split(heads * head_size, dim=-1)
    )
    local_heads = heads // world_size
    expected = torch.empty(
        world_size,
        rows,
        local_heads,
        3 * head_size,
        device=device,
        dtype=torch.bfloat16,
    )
    for index, tensor in enumerate((q, k, v)):
        shards = tensor.view(rows, world_size, local_heads, head_size).permute(
            1, 0, 2, 3
        )
        expected[..., index * head_size : (index + 1) * head_size].copy_(shards)

    actual = pack_qkv_destination_major(q.contiguous(), k.contiguous(), v, world_size)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("compiling", [False, True])
def test_compiled_attention_runs_its_fused_section_eager(compiling):
    arch = MiniMaxH3DiTArchConfig()
    with torch.device("meta"):
        attention = MiniMaxH3Attention(arch, None, prefix="blocks.0.attn")
    tokens = 4
    out = torch.empty(tokens, attention.local_inner_dim, device="meta")

    with (
        patch.object(torch.compiler, "is_compiling", return_value=compiling),
        patch.object(MiniMaxH3Attention, "_attend", return_value=out) as attend,
        patch.object(
            MiniMaxH3Attention, "_attend_eager", return_value=out
        ) as attend_eager,
    ):
        result = attention(
            torch.empty(tokens, arch.hidden_size, device="meta"),
            rope_cache=None,
            cu_seqlens=torch.empty(2, dtype=torch.int32, device="meta"),
            max_seqlen=tokens,
        )

    assert result.shape == (tokens, arch.hidden_size)
    assert (attend_eager if compiling else attend).call_count == 1
    assert (attend if compiling else attend_eager).call_count == 0


def test_eager_attention_section_is_hidden_from_dynamo():
    assert MiniMaxH3Attention._attend_eager._torchdynamo_disable


@pytest.mark.parametrize("name", ["video_out", "audio_out"])
def test_pdd_graph_replay_uses_live_step_and_input(name):
    """Replaying a graph must select the current PDD head, not the captured one."""
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
        BaseBreakableCudaGraphRunner,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        MiniMaxH3FinalLayer,
    )

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            scales = torch.arange(1, 4, device="cuda", dtype=torch.float32)
            self.register_buffer("weight", scales[:, None, None].expand(3, 2, 4))
            self.register_buffer("bias", scales[:, None].expand(3, 2))
            self._pdd_heads = {f"{name}.weight": self.weight, f"{name}.bias": self.bias}
            self._pdd_device_heads = {}

        def forward(self, h):
            return MiniMaxH3FinalLayer._pdd_project(self, h, name)

    runner = BaseBreakableCudaGraphRunner(Projection().eval(), torch.device("cuda"))
    try:
        with torch.inference_mode(), set_forward_context(0, None):
            assert runner.capture(h=torch.ones(2, 4, device="cuda"))
        for step, value in ((1, 2.0), (2, 3.0), (0, 4.0)):
            with torch.inference_mode(), set_forward_context(step, None):
                actual = runner(h=torch.full((2, 4), value, device="cuda"))
            expected = torch.full_like(actual, (4 * value + 1) * (step + 1))
            assert torch.equal(actual, expected)
    finally:
        runner.reset()


@pytest.mark.parametrize("num_timesteps", [1, 2])
def test_adaln_graph_replay_uses_live_plan_slot(num_timesteps):
    """A device plan index must capture without a host sync and stay live on replay."""
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
    )
    from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
        BaseBreakableCudaGraphRunner,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
        MiniMaxH3AdalnCache,
    )

    class Plans(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = MiniMaxH3AdalnCache(
                MiniMaxH3DiTArchConfig(num_layers=2, hidden_size=4, time_embed_dim=3),
                weight_files=["unused"],
                max_plans=3,
                max_plan_width=2,
            )
            self.cache.load(torch.device("cuda"))
            for slab in (self.cache.block_params, self.cache.final_params):
                slab.copy_(
                    torch.arange(slab.numel(), device="cuda").reshape(slab.shape)
                )

        def forward(self, slot):
            blocks = self.cache.block_all(
                cache_plan_index=slot, num_timesteps=num_timesteps
            )
            final = self.cache.final(slot, num_timesteps)
            return tuple(param for layer in blocks for param in layer) + final

    model = Plans().eval()
    runner = BaseBreakableCudaGraphRunner(model, torch.device("cuda"))
    try:
        with torch.inference_mode():
            assert runner.capture(slot=torch.tensor(0, device="cuda"))
            for slot in (1, 2, 0):
                expected = model(slot=torch.tensor(slot, device="cuda"))
                actual = runner(slot=torch.tensor(slot, device="cuda"))
                assert all(
                    torch.equal(got, want) for got, want in zip(actual, expected)
                )
    finally:
        runner.reset()


def test_fuses_gate_norm2_disabled_on_npu_without_eps(monkeypatch):
    monkeypatch.setattr(current_platform, "is_npu", lambda: True)
    block = SimpleNamespace(
        preserve_input_for_cache_dit=False,
        mlp=SimpleNamespace(fc1=SimpleNamespace()),
        norm2=SimpleNamespace(weight=torch.ones(4), variance_epsilon=1e-5),
    )
    dummy = torch.zeros(2, 4)
    assert (
        MiniMaxH3DiTBlock._fuses_gate_norm2(
            block, dummy, dummy, dummy, dummy, dummy, dummy
        )
        is False
    )


def test_npu_adaln_runs_and_modulation_parity():
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _modulate_gate,
        _modulate_scale_shift,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        _contiguous_index_runs,
    )

    assert _contiguous_index_runs(torch.tensor([1, 1, 0, 0, 0, 3, 3])) == (
        (0, 2, 1),
        (2, 5, 0),
        (5, 7, 3),
    )
    assert _contiguous_index_runs(torch.tensor([4, 4, 4])) == ((0, 3, 4),)
    assert _contiguous_index_runs(torch.arange(10), max_runs=4) is None

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return

    device = torch.device("npu")
    torch.manual_seed(7)
    seq, hidden = 128, 64
    x = torch.randn(seq, hidden, device=device, dtype=torch.bfloat16)
    other = torch.randn(seq, hidden, device=device, dtype=torch.bfloat16)
    shift = torch.randn(6, hidden, device=device, dtype=torch.bfloat16) * 0.1
    scale = torch.randn(6, hidden, device=device, dtype=torch.bfloat16) * 0.1
    gate = torch.randn(6, hidden, device=device, dtype=torch.bfloat16) * 0.1
    indices_cpu = torch.zeros(seq, dtype=torch.long)
    indices_cpu[:16] = 1
    indices_cpu[16:48] = 3
    runs = _contiguous_index_runs(indices_cpu)
    assert runs == ((0, 16, 1), (16, 48, 3), (48, 128, 0))
    indices = indices_cpu.to(device)

    with torch.inference_mode():
        ref_ss = (
            x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
        ).to(torch.bfloat16)
        got_ss_runs = _modulate_scale_shift(
            x.clone(), shift, scale, indices, dtype=torch.bfloat16, runs=runs
        )
        got_ss_idx = _modulate_scale_shift(
            x.clone(), shift, scale, indices, dtype=torch.bfloat16, runs=None
        )
        torch.testing.assert_close(got_ss_runs, ref_ss, rtol=0, atol=0)
        torch.testing.assert_close(got_ss_idx, ref_ss, rtol=0, atol=0)

        ref_gate = (x + gate.index_select(0, indices) * other).to(torch.bfloat16)
        got_gate_inplace = _modulate_gate(
            x.clone(),
            gate,
            other.clone(),
            indices,
            dtype=torch.bfloat16,
            allow_inplace=True,
            runs=runs,
        )
        x_preserved = x.clone()
        got_gate_preserve = _modulate_gate(
            x_preserved,
            gate,
            other.clone(),
            indices,
            dtype=torch.bfloat16,
            allow_inplace=False,
            runs=runs,
        )
        torch.testing.assert_close(got_gate_inplace, ref_gate, rtol=0, atol=0)
        torch.testing.assert_close(got_gate_preserve, ref_gate, rtol=0, atol=0)
        torch.testing.assert_close(x_preserved, x, rtol=0, atol=0)


def test_npu_qkv_pack_and_no_add_rms_norm_fallback(monkeypatch):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend NPU")

    device = torch.device("npu")
    torch.manual_seed(11)
    s_loc, h_glob, d, ws = 64, 8, 128, 2
    h_loc = h_glob // ws
    q = torch.randn(s_loc, h_glob, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(s_loc, h_glob, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(s_loc, h_glob, d, device=device, dtype=torch.bfloat16)
    ref_pack = torch.empty(
        (ws, s_loc, h_loc, 3 * d), device=device, dtype=torch.bfloat16
    )
    for idx, t in enumerate((q, k, v)):
        ref_pack[..., idx * d : (idx + 1) * d].copy_(
            t.view(s_loc, ws, h_loc, d).permute(1, 0, 2, 3)
        )
    fast_pack = (
        torch.cat((q, k, v), dim=-1)
        .view(s_loc, ws, h_loc, 3 * d)
        .permute(1, 0, 2, 3)
        .contiguous()
    )
    torch.testing.assert_close(fast_pack, ref_pack, rtol=0, atol=0)

    # Without MindIE-SD indexed_gate_rms_norm_scale_shift, the NPU gated-residual
    # + norm2 predicate must return False so execution stays on the unfused BF16
    # path (never CANN add_rms_norm).
    from sglang.kernels.ops.diffusion import MINIMAX_H3_NORM_MODULATE
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3_mod

    monkeypatch.setattr(
        h3_mod,
        "_can_use_mindiesd_indexed_gate_rms_norm_scale_shift",
        lambda *args, **kwargs: False,
    )
    block = h3_mod.MiniMaxH3DiTBlock.__new__(h3_mod.MiniMaxH3DiTBlock)
    torch.nn.Module.__init__(block)
    block.preserve_input_for_cache_dit = False
    block.mlp = SimpleNamespace(fc1=torch.nn.Linear(256, 256))
    block.norm2 = RMSNorm(256, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    MINIMAX_H3_NORM_MODULATE.mark(block)
    setattr(block, MINIMAX_H3_NORM_MODULATE.enabled_attr, True)
    x = torch.randn(s_loc, 256, device=device, dtype=torch.bfloat16)
    mod = torch.randn(3, 256, device=device, dtype=torch.bfloat16)
    indices = torch.zeros(s_loc, device=device, dtype=torch.long)
    with torch.inference_mode():
        assert not block._uses_npu_fused_gate_norm2(x, mod, x, mod, mod, indices)


def test_mindiesd_modulation_dispatch_and_runtime_fallback(monkeypatch):
    import sys
    from types import ModuleType

    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3_mod

    fake_dev = SimpleNamespace(type="npu")

    def _fake_tensor(shape, dtype=torch.bfloat16):
        return SimpleNamespace(
            device=fake_dev,
            ndim=len(shape),
            shape=shape,
            dtype=dtype,
            stride=lambda dim: 1,
        )

    res = _fake_tensor((8, 64))
    branch = _fake_tensor((8, 64))
    gate = _fake_tensor((3, 64))
    weight = _fake_tensor((64,))
    shift = _fake_tensor((3, 64))
    scale = _fake_tensor((3, 64))
    indices = _fake_tensor((8,), dtype=torch.int64)

    # 1. Older MindIE-SD lacking modulation ops returns None cleanly.
    monkeypatch.setattr(h3_mod, "_MINDIESD_MODULATE_OPS", {})
    monkeypatch.setattr(h3_mod, "_MINDIESD_MODULATE_DISABLED", set())
    monkeypatch.setitem(sys.modules, "mindiesd", ModuleType("mindiesd"))
    assert (
        h3_mod._try_mindiesd_rms_norm_indexed_scale_shift(
            res, weight, shift, scale, indices, 1e-5
        )
        is None
    )
    assert (
        h3_mod._try_mindiesd_indexed_gate_rms_norm_scale_shift(
            res, gate, branch, weight, shift, scale, indices, 1e-5
        )
        is None
    )

    # 2. Verify exact MindIE-SD argument order (gate 2nd, branch 3rd) and
    #    one-shot RuntimeError fallback (e.g. EZ1009 on unpatched A3).
    captured: dict[str, tuple] = {}
    calls = {"gate": 0}
    warnings: list[tuple] = []
    monkeypatch.setattr(
        h3_mod.logger, "warning_once", lambda *a, **kw: warnings.append(a)
    )

    def _fake_rms_norm(*args):
        captured["rms"] = args
        return "rms_out"

    def _fake_indexed_gate(*args):
        calls["gate"] += 1
        captured["gate"] = args
        if calls["gate"] == 1:
            return ("res_out", "mod_out")
        raise RuntimeError("EZ1009: unsupported soc")

    fake_mindiesd = ModuleType("mindiesd")
    fake_mindiesd.rms_norm_indexed_scale_shift = _fake_rms_norm
    fake_mindiesd.indexed_gate_rms_norm_scale_shift = _fake_indexed_gate
    monkeypatch.setattr(h3_mod, "_MINDIESD_MODULATE_OPS", {})
    monkeypatch.setattr(h3_mod, "_MINDIESD_MODULATE_DISABLED", set())
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)

    assert (
        h3_mod._try_mindiesd_rms_norm_indexed_scale_shift(
            res, weight, shift, scale, indices, 1e-5
        )
        == "rms_out"
    )
    assert captured["rms"] == (res, weight, shift, scale, indices, 1e-5)

    assert h3_mod._try_mindiesd_indexed_gate_rms_norm_scale_shift(
        res, gate, branch, weight, shift, scale, indices, 1e-5
    ) == ("res_out", "mod_out")
    assert captured["gate"] == (res, gate, branch, weight, shift, scale, indices, 1e-5)

    # RuntimeError disables the op cleanly and avoids retrying on subsequent calls.
    assert (
        h3_mod._try_mindiesd_indexed_gate_rms_norm_scale_shift(
            res, gate, branch, weight, shift, scale, indices, 1e-5
        )
        is None
    )
    assert len(warnings) == 1
    assert (
        h3_mod._try_mindiesd_indexed_gate_rms_norm_scale_shift(
            res, gate, branch, weight, shift, scale, indices, 1e-5
        )
        is None
    )
    assert calls["gate"] == 2


def test_npu_triton_fused_kernels_parity():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend NPU")
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_triton import (
        can_use_npu_triton,
        npu_triton_split_qkv_norm_rope_pack,
    )

    device = torch.device("npu")
    if not can_use_npu_triton(device):
        pytest.skip("requires triton-ascend")

    torch.manual_seed(17)
    with torch.inference_mode():
        # Split QKV + Q/K RMSNorm + partial NeoX RoPE + Ulysses pack
        t, nh, d, ws, groups = 64, 24, 128, 2, 2
        qkv = torch.randn(t, 3 * nh * d, device=device, dtype=torch.bfloat16)
        qw = torch.randn(d, device=device, dtype=torch.bfloat16)
        kw = torch.randn(d, device=device, dtype=torch.bfloat16)
        cos_sin = torch.randn(t, 96, device=device, dtype=torch.bfloat16)
        positions = torch.arange(t, device=device, dtype=torch.long)
        got_pack = npu_triton_split_qkv_norm_rope_pack(
            qkv,
            qw,
            kw,
            cos_sin,
            positions,
            num_heads=nh,
            head_dim=d,
            rope_dim=96,
            world_size=ws,
            groups=groups,
            eps=1e-5,
        )
        q_raw, k_raw, v_raw = [x.view(t, nh, d) for x in qkv.split(nh * d, dim=-1)]
        cos_h, sin_h = (
            cos_sin[:, :48].float().unsqueeze(1),
            cos_sin[:, 48:].float().unsqueeze(1),
        )

        def _ref_nr(x, w):
            xf = x.float()
            xn = (
                xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()
            ).to(torch.bfloat16)
            x1, x2, xt = xn[..., :48].float(), xn[..., 48:96].float(), xn[..., 96:]
            r1 = (x1 * cos_h - x2 * sin_h).to(torch.bfloat16)
            r2 = (x2 * cos_h + x1 * sin_h).to(torch.bfloat16)
            return torch.cat((r1, r2, xt), dim=-1)

        ref_pack = (
            torch.cat((_ref_nr(q_raw, qw), _ref_nr(k_raw, kw), v_raw), dim=-1)
            .view(t, ws, groups, nh // (ws * groups), 3 * d)
            .permute(2, 1, 0, 3, 4)
            .contiguous()
        )
        torch.testing.assert_close(got_pack, ref_pack, rtol=2e-2, atol=2e-2)


def test_npu_mindiesd_modulation_parity():
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend NPU")
    from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3_mod

    if h3_mod._get_mindiesd_modulate_op("rms_norm_indexed_scale_shift") is None:
        pytest.skip("requires MindIE-SD rms_norm_indexed_scale_shift")

    device = torch.device("npu")
    torch.manual_seed(17)
    with torch.inference_mode():
        rows, hidden = 128, 5376
        res = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        branch = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        adaln = torch.randn(3, 6 * hidden, device=device, dtype=torch.bfloat16) * 0.1
        shift, scale, gate = adaln.chunk(6, dim=-1)[:3]
        weight = (1.0 + 0.1 * torch.randn(hidden, device=device)).to(torch.bfloat16)
        indices = torch.zeros(rows, device=device, dtype=torch.long)
        indices[:16] = 1
        indices[16:32] = 2

        eager_norm = RMSNorm(hidden, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        eager_norm.weight.copy_(weight)

        def _eager_bf16_norm_mod(x_in: torch.Tensor) -> torch.Tensor:
            normed_bf16 = eager_norm(x_in)
            scale_p1_bf16 = (1.0 + scale.index_select(0, indices)).to(torch.bfloat16)
            scaled_bf16 = (normed_bf16 * scale_p1_bf16).to(torch.bfloat16)
            return (scaled_bf16 + shift.index_select(0, indices)).to(torch.bfloat16)

        got_norm = h3_mod._try_mindiesd_rms_norm_indexed_scale_shift(
            res, weight, shift, scale, indices, 1e-5
        )
        assert got_norm is not None
        torch.testing.assert_close(
            got_norm.float(), _eager_bf16_norm_mod(res).float(), rtol=2**-6, atol=2**-6
        )

        got_fused = h3_mod._try_mindiesd_indexed_gate_rms_norm_scale_shift(
            res, gate, branch, weight, shift, scale, indices, 1e-5
        )
        if got_fused is not None:
            got_res, got_mod = got_fused
            ref_res_bf16 = (
                res + (gate.index_select(0, indices) * branch).to(torch.bfloat16)
            ).to(torch.bfloat16)
            torch.testing.assert_close(
                got_res.float(), ref_res_bf16.float(), rtol=2**-6, atol=2**-6
            )
            torch.testing.assert_close(
                got_mod.float(),
                _eager_bf16_norm_mod(ref_res_bf16).float(),
                rtol=2**-6,
                atol=2**-6,
            )


def test_npu_triton_vectorcore_query_does_not_cache_failure_and_warns(monkeypatch):
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3_npu_triton

    warnings: list[tuple] = []
    monkeypatch.setattr(
        minimax_h3_npu_triton.logger,
        "warning_once",
        lambda *args, **kwargs: warnings.append(args),
    )
    monkeypatch.setattr(minimax_h3_npu_triton, "_VECTORCORE_CACHE", {})

    # Missing Triton on an available NPU warns instead of silently falling back.
    monkeypatch.setattr(minimax_h3_npu_triton, "_HAS_TRITON", False)
    fake_npu = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    assert not minimax_h3_npu_triton.can_use_npu_triton(
        SimpleNamespace(type="npu", index=0)
    )
    assert len(warnings) == 1

    # A transient driver failure must not cache 0 permanently.
    calls = {"n": 0}

    def flaky_props(idx: int):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("driver not ready")
        return {"num_vectorcore": 48}

    fake_driver = SimpleNamespace(
        active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=flaky_props))
    )
    monkeypatch.setattr(minimax_h3_npu_triton, "_HAS_TRITON", True)
    monkeypatch.setattr(minimax_h3_npu_triton, "_triton_driver", fake_driver)
    assert minimax_h3_npu_triton._get_num_vectorcores(0) == 0
    assert 0 not in minimax_h3_npu_triton._VECTORCORE_CACHE
    assert len(warnings) == 2
    assert minimax_h3_npu_triton._get_num_vectorcores(0) == 48
    assert minimax_h3_npu_triton._VECTORCORE_CACHE[0] == 48
    # Subsequent queries hit the cache without re-invoking the driver.
    assert minimax_h3_npu_triton._get_num_vectorcores(0) == 48
    assert calls["n"] == 2


def test_npu_usp_prepacked_qkv_rejects_non_npu(monkeypatch):
    from sglang.multimodal_gen.runtime.layers import usp

    monkeypatch.setattr(
        usp, "get_sp_group", lambda: SimpleNamespace(ulysses_group=None)
    )
    monkeypatch.setattr(usp, "get_ulysses_parallel_world_size", lambda: 2)
    packed_cpu = torch.zeros(2, 2, 4, 2, 12, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="only supported on NPU"):
        usp.ulysses_head_group_pipelined_attention(
            None, None, None, lambda q, k, v: q, groups=2, prepacked_qkv=packed_cpu
        )
