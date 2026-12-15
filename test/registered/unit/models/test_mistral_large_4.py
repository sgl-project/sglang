"""CPU unit tests for Mistral Large 4: SSMax sharding, the scoping of ML4-only
MoE/MLP paths, and KV-sharing-aware pipeline stages."""

import contextlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

import sglang.srt.layers.attention.dsa.dsa_indexer as dsa_indexer_mod
import sglang.srt.layers.linear as linear_mod
import sglang.srt.layers.moe.moe_runner.flashinfer_trtllm as fi_trtllm_mod
import sglang.srt.model_executor.forward_batch_info as forward_batch_info_mod
import sglang.srt.model_loader.weight_utils as weight_utils_mod
import sglang.srt.models.deepseek_v2 as deepseek_v2_mod
import sglang.srt.models.mistral_large_4 as ml4_mod
from sglang.srt.configs.model_config import is_mistral_large_4
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.distributed.utils import (
    get_pp_indices,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.moe import topk as topk_mod
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import Nvfp4RoutedInputPreQuant
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2Model, DeepseekV2MoE
from sglang.srt.models.mistral_large_4 import (
    IdentityRotaryEmbedding,
    MistralLarge4AttentionMLA,
    MistralLarge4Model,
)
from sglang.srt.runtime_context import get_context, get_model, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestMistralLarge4DPAttention(CustomTestCase):
    def test_sharded_head_param_uses_attn_tp_group(self):
        full_weights = torch.arange(32, dtype=torch.float32)
        cases = [
            # Full DP attention (TP4, DP4 -> attn_tp_size=1, attn_tp_rank=0)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    tp_size=4,
                    tp_rank=2,
                ),
                32,
                full_weights,
            ),
            # Hybrid DP+TP (TP4, DP2 -> attn_tp_size=2, attn_tp_rank=1)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=2,
                    attn_tp_rank=1,
                    tp_size=4,
                    tp_rank=3,
                ),
                16,
                full_weights[16:32],
            ),
        ]
        for parallel, num_local_heads, expected in cases:
            for on_cpu in (False, True):
                with (
                    self.subTest(
                        attn_tp_size=parallel.attn_tp_size,
                        attn_tp_rank=parallel.attn_tp_rank,
                        is_cpu=on_cpu,
                    ),
                    patch.object(linear_mod, "get_parallel", return_value=parallel),
                    patch.object(weight_utils_mod, "is_cpu", return_value=on_cpu),
                ):
                    attn = SimpleNamespace(num_local_heads=num_local_heads)
                    param = MistralLarge4AttentionMLA._sharded_head_param(attn)
                    param.weight_loader(param, full_weights)
                    self.assertTrue(torch.equal(param.data, expected))


class _FakeFp8Weight:
    ndim = 2
    dtype = torch.float8_e4m3fn
    is_cuda = True

    def __init__(self, n: int, k: int) -> None:
        self.shape = (n, k)

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return 16


def _make_mlp(*, n: int = 64, k: int = 512):
    mlp = object.__new__(DeepseekV2MLP)
    nn.Module.__init__(mlp)
    mlp.is_replicated = False
    mlp.swiglu_limit = None
    mlp.allow_fused_down = False
    mlp.use_fused_clamp_act_mul = False
    mlp._fused_clamp_fp8_checked = False
    mlp._fused_clamp_use_fp8 = False
    mlp._enable_silu_fp8_down_fusion = True

    qm = object.__new__(Fp8LinearMethod)
    qm.block_quant = True
    qm.use_mxfp8 = False
    qm.use_marlin = False
    qm.block_fp8_as_mxfp8 = False
    qm.weight_block_size = [128, 128]
    qm.quant_config = SimpleNamespace(scale_fmt=None)
    qm.w8a8_block_fp8_linear = deepgemm_w8a8_block_fp8_linear_with_fallback

    gate_up = torch.randn(4, 2 * k, dtype=torch.bfloat16)
    mlp.gate_up_proj = lambda x: (gate_up, None)
    act_mock = MagicMock(return_value=torch.zeros(4, k, dtype=torch.bfloat16))
    mlp.act_fn = act_mock

    down_calls = []

    def _down_proj(inp, forward_batch=None):
        down_calls.append(inp)
        return torch.zeros(4, n, dtype=torch.bfloat16), None

    down = SimpleNamespace(
        quant_method=qm,
        input_is_parallel=True,
        weight=_FakeFp8Weight(n, k),
        bias=None,
    )
    mlp.down_proj = MagicMock(side_effect=_down_proj)
    mlp.down_proj.quant_method = down.quant_method
    mlp.down_proj.input_is_parallel = down.input_is_parallel
    mlp.down_proj.weight = down.weight
    mlp.down_proj.bias = down.bias
    return mlp, act_mock, down_calls


_ML4_TEXT = {
    "architectures": ["MistralLarge4ForCausalLM"],
    "model_type": "mistral_large_4",
}
_ML3_TEXT = {"architectures": ["MistralLarge3ForCausalLM"], "model_type": "deepseek_v3"}
_ML4_SCOPING_CASES = {
    "Mistral Large 4": (_ML4_TEXT, True),
    "Pixtral Mistral Large 4": (
        {
            "architectures": ["PixtralForConditionalGeneration"],
            "text_config": _ML4_TEXT,
        },
        True,
    ),
    "Mistral Large 3": (_ML3_TEXT, False),
    "Pixtral Mistral Large 3": (
        {
            "architectures": ["PixtralForConditionalGeneration"],
            "text_config": _ML3_TEXT,
        },
        False,
    ),
    "DeepSeek V3": (
        {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"},
        False,
    ),
    "DeepSeek V3.2": (
        {"architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32"},
        False,
    ),
    "DeepSeek V2 Lite": (
        {"architectures": ["DeepseekV2ForCausalLM"], "model_type": "deepseek_v2"},
        False,
    ),
    "GLM-5": (
        {"architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa"},
        False,
    ),
    "Kimi K2": (
        {"architectures": ["DeepseekV3ForCausalLM"], "model_type": "kimi_k2"},
        False,
    ),
    "Kimi K3.1": (
        {"architectures": ["KimiK31ForConditionalGeneration"], "model_type": "kimi_k3"},
        False,
    ),
}


def _build_single_group_moe(arch_fields: dict, *, topk=None, is_sm100: bool = True):
    """A DeepseekV2MoE with ML4's routing shape: one group, no bias, no fused shared."""
    config = SimpleNamespace(
        routed_scaling_factor=1.0,
        n_shared_experts=None,
        n_routed_experts=16,
        num_experts_per_tok=2,
        hidden_act="silu",
        hidden_size=8,
        moe_intermediate_size=8,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        num_hash_layers=0,
        vocab_size=4,
        **arch_fields,
    )
    experts_kwargs = {}
    experts = SimpleNamespace(
        should_fuse_routed_scaling_factor_in_topk=False,
        runner_backend=None,
        routing_method_type=None,
    )

    def _experts_cls(**kwargs):
        experts_kwargs.update(kwargs)
        return experts

    exec_config = SimpleNamespace(
        moe=SimpleNamespace(enable_waterfill=False, ep_num_redundant_experts=0)
    )
    with (
        get_context().override_server_args(),
        override_platform(is_sm100=is_sm100),
        envs.SGLANG_ENABLE_MOE_DEFERRED_FINALIZE.override(True),
        patch.object(
            deepseek_v2_mod,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=1, moe_ep_size=1),
        ),
        patch.object(deepseek_v2_mod, "get_exec", return_value=exec_config),
        patch.object(topk_mod, "get_exec", return_value=exec_config),
        get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
        ),
        patch.object(
            deepseek_v2_mod,
            "MoEGate",
            return_value=SimpleNamespace(e_score_correction_bias=None),
        ),
        patch.object(deepseek_v2_mod, "get_moe_impl_class", return_value=_experts_cls),
        (
            patch.object(deepseek_v2_mod, "TopK", return_value=topk)
            if topk is not None
            else contextlib.nullcontext()
        ),
        patch.object(
            deepseek_v2_mod,
            "SboFlags",
            SimpleNamespace(fuse_shared_experts_inside_sbo=lambda: False),
        ),
    ):
        moe = DeepseekV2MoE(config=config, layer_id=0)
    return moe, experts_kwargs


class TestMistralLarge4MoEScoping(CustomTestCase):
    def test_ml4_only_moe_behaviors_stay_off_for_other_deepseek_family_models(self):
        for name, (fields, is_ml4) in _ML4_SCOPING_CASES.items():
            with self.subTest(model=name):
                self.assertEqual(is_mistral_large_4(fields), is_ml4)
                if "text_config" in fields:
                    continue
                moe, experts_kwargs = _build_single_group_moe(fields)
                # Plain top-k and block-FP8 deferred finalize are ML4-only.
                self.assertEqual(moe.topk.topk_config.use_grouped_topk, not is_ml4)
                self.assertEqual(
                    experts_kwargs["enable_qwen35_fp8_deferred_finalize"], is_ml4
                )

    def test_silu_fp8_down_fusion_enforces_kernel_bounds(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        fused_mock = MagicMock()
        scale_mock = MagicMock(return_value=torch.ones(4, 4, dtype=torch.float32))

        with (
            get_context().override_server_args(),
            patch.object(deepseek_v2_mod, "_is_cuda", True),
            patch.object(deepseek_v2_mod, "silu_and_mul_contig_post_quant", fused_mock),
            patch.object(
                deepseek_v2_mod,
                "create_per_token_group_quant_fp8_output_scale",
                scale_mock,
            ),
            patch.object(
                deepseek_v2_mod.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True
            ),
        ):
            # A valid k=512 takes fused silu+FP8 -> down_proj.
            mlp_ml4, act_ml4, down_ml4 = _make_mlp(k=512)
            mlp_ml4.forward(x)
            fused_mock.assert_called_once()
            act_ml4.assert_not_called()
            self.assertIsInstance(down_ml4[0], tuple)

            # Kernel bounds: k > 8192 or UE8M0 k % 512 != 0 falls back to unfused.
            for bad_k in (8448, 256):
                with self.subTest(bad_k=bad_k):
                    fused_mock.reset_mock()
                    mlp_bad, act_bad, _ = _make_mlp(k=bad_k)
                    mlp_bad.forward(x)
                    fused_mock.assert_not_called()
                    act_bad.assert_called_once()

    def test_routed_nvfp4_prequant_scoped_to_ml4(self):
        for is_ml4 in (False, True):
            with self.subTest(is_ml4=is_ml4):
                moe, _ = _build_single_group_moe(
                    _ML4_TEXT if is_ml4 else _ML3_TEXT,
                    topk=MagicMock(
                        return_value=SimpleNamespace(
                            format=deepseek_v2_mod.TopKOutputFormat.STANDARD
                        )
                    ),
                )
                moe.gate = lambda h, alloc: torch.zeros(h.shape[0], 2)
                moe._forward_shared_experts = lambda h, *args, **kwargs: h * 2.0

                alt_stream = SimpleNamespace(wait_stream=MagicMock())
                ready_event = object()
                routed_quant_stream = SimpleNamespace(
                    wait_stream=MagicMock(),
                    record_event=MagicMock(return_value=ready_event),
                )
                main_stream = SimpleNamespace(wait_stream=MagicMock())
                moe.alt_stream = alt_stream
                moe.routed_quant_stream = routed_quant_stream

                backend = SimpleNamespace(
                    is_flashinfer_mxfp4=lambda: False,
                    is_flashinfer_trtllm=lambda: True,
                )
                qm = object.__new__(ModelOptNvFp4FusedMoEMethod)
                qm._moe_runner_backend = backend
                qm.quant_config = SimpleNamespace(use_per_token_activation=False)

                experts = object.__new__(FusedMoE)
                nn.Module.__init__(experts)
                experts.quant_method = qm
                experts.trtllm_padded_hidden_size = None
                experts._mega_moe_nvfp4 = False
                experts.w13_input_scale_quant = torch.ones(1)
                experts.dispatcher = object.__new__(StandardDispatcher)
                experts.supports_deferred_finalize = False
                experts.supports_routed_deferred_finalize = False

                seen_pre_quant = []

                def _experts_forward(h, topk_out, pre_quant_input=None):
                    seen_pre_quant.append(pre_quant_input)
                    return h + 1.0

                experts.forward = _experts_forward
                moe.experts = experts
                moe.moe_runner_backend = backend

                cur_stream = [main_stream]
                quant_streams = []

                @contextlib.contextmanager
                def _fake_stream_ctx(s):
                    prev = cur_stream[0]
                    cur_stream[0] = s
                    try:
                        yield
                    finally:
                        cur_stream[0] = prev

                def _fake_quant_fp4(h, scale, *, enable_pdl=None):
                    quant_streams.append(cur_stream[0])
                    return (
                        torch.zeros(h.shape[0], h.shape[1] // 2, dtype=torch.uint8),
                        torch.ones(h.shape[0], 1, dtype=torch.uint8),
                    )

                with (
                    get_context().override_server_args(),
                    patch.object(deepseek_v2_mod, "_is_cuda", True),
                    patch.object(deepseek_v2_mod, "_is_hip", False),
                    patch.object(
                        deepseek_v2_mod, "get_moe_runner_backend", return_value=backend
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "should_use_flashinfer_cutlass_moe_fp4_allgather",
                        return_value=False,
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=False,
                    ),
                    patch.object(
                        fi_trtllm_mod, "quantize_hidden_states_fp4", _fake_quant_fp4
                    ),
                    patch.object(
                        torch.cuda, "current_stream", return_value=main_stream
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    ),
                    patch.object(torch.cuda, "stream", _fake_stream_ctx),
                ):
                    moe.forward_normal_dual_stream(
                        torch.ones(4, 8, dtype=torch.bfloat16), return_moe_output=True
                    )

                if is_ml4:
                    self.assertEqual(quant_streams, [routed_quant_stream])
                    routed_quant_stream.wait_stream.assert_called_once_with(main_stream)
                    self.assertIsInstance(seen_pre_quant[0], Nvfp4RoutedInputPreQuant)
                    self.assertIs(seen_pre_quant[0].ready, ready_event)
                else:
                    self.assertEqual(quant_streams, [])
                    routed_quant_stream.wait_stream.assert_not_called()
                    self.assertEqual(seen_pre_quant, [None])

    def test_eager_shared_expert_overlap_scoped_to_ml4_on_sm100(self):
        for is_ml4, is_sm100 in ((False, True), (True, True), (True, False)):
            overlap = is_ml4 and is_sm100
            with self.subTest(is_ml4=is_ml4, is_sm100=is_sm100):
                moe, _ = _build_single_group_moe(
                    _ML4_TEXT if is_ml4 else _ML3_TEXT, is_sm100=is_sm100
                )
                moe.gate_and_topk = lambda *args, **kwargs: object()

                alt_stream = SimpleNamespace(wait_stream=MagicMock())
                main_stream = SimpleNamespace(wait_stream=MagicMock())
                moe.alt_stream = alt_stream

                in_alt = [False]
                shared_ran_in_alt = []

                @contextlib.contextmanager
                def _fake_stream_ctx(s):
                    prev = in_alt[0]
                    in_alt[0] = s is alt_stream
                    try:
                        yield
                    finally:
                        in_alt[0] = prev

                def _forward_shared(h, *args, **kwargs):
                    shared_ran_in_alt.append(in_alt[0])
                    return h * 2.0

                moe._forward_shared_experts = _forward_shared
                experts = MagicMock(side_effect=lambda h, topk: h + 1.0)
                experts.moe_runner_config = SimpleNamespace(inplace=False)
                experts.quant_method = object()
                moe.experts = experts

                with (
                    patch.object(deepseek_v2_mod, "_is_cuda", True),
                    patch.object(deepseek_v2_mod, "_use_aiter_gfx95", False),
                    patch.object(
                        deepseek_v2_mod,
                        "is_in_breakable_cuda_graph",
                        return_value=False,
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=False,
                    ),
                    patch.object(torch.compiler, "is_compiling", return_value=False),
                    patch.object(
                        torch.cuda, "current_stream", return_value=main_stream
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    ),
                    patch.object(torch.cuda, "stream", _fake_stream_ctx),
                ):
                    out = moe.forward_normal(torch.ones(4, 8), return_moe_output=True)

                self.assertEqual(shared_ran_in_alt, [overlap])
                self.assertEqual(alt_stream.wait_stream.called, overlap)
                self.assertEqual(main_stream.wait_stream.called, overlap)
                self.assertIsNotNone(out.shared)


_ML4_NOPE_INDEXER_CONFIG = SimpleNamespace(
    architectures=["MistralLarge4ForCausalLM"],
    indexer_nope_layer_flags=[False, True],
    indexer_ssmax_scaling=True,
    lerope=False,
)


def _ml4_model_with_nope_indexer(*, is_sm100: bool) -> Indexer:
    """Build layer 1's indexer as on a CUDA GPU, then run MistralLarge4Model's setup."""
    rope = SimpleNamespace(
        cos_sin_cache=torch.zeros(16, 64),
        head_size=64,
        rotary_dim=64,
        is_neox_style=False,
    )
    with (
        get_context().override_server_args(),
        override_platform(is_sm100=is_sm100),
        patch.object(dsa_indexer_mod, "_is_cuda", True),
        patch.object(dsa_indexer_mod, "resolve_num_sms", return_value=148),
        patch.object(dsa_indexer_mod, "get_rope_wrapper", return_value=rope),
    ):
        indexer = Indexer(
            hidden_size=256,
            index_n_heads=4,
            index_head_dim=128,
            rope_head_dim=64,
            index_topk=2048,
            q_lora_rank=256,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            layer_id=1,
            scale_fmt="ue8m0",
            is_neox_style=False,
            config=_ML4_NOPE_INDEXER_CONFIG,
        )

    def _fake_base_init(model, config, quant_config=None, prefix=""):
        nn.Module.__init__(model)
        model.config = config
        model.start_layer, model.end_layer = 0, 2
        model.layers = [
            SimpleNamespace(self_attn=SimpleNamespace(layer_id=0, indexer=None)),
            SimpleNamespace(self_attn=SimpleNamespace(layer_id=1, indexer=indexer)),
        ]

    with (
        override_platform(is_sm100=is_sm100),
        patch.object(DeepseekV2Model, "__init__", _fake_base_init),
        patch.object(MistralLarge4Model, "_share_provider_attention"),
        patch.object(MistralLarge4Model, "_configure_moe_layers"),
    ):
        MistralLarge4Model(_ML4_NOPE_INDEXER_CONFIG)
    return indexer


class TestMistralLarge4NopeIndexer(CustomTestCase):
    def test_nope_indexer_layers_take_skip_rope_only_on_sm100(self):
        """Off SM100 a NoPE indexer layer with SSMax keeps an identity rope;
        skip_rope needs the SM100-only fused NoPE indexer and raises without it."""
        for is_sm100 in (False, True):
            with self.subTest(is_sm100=is_sm100):
                indexer = _ml4_model_with_nope_indexer(is_sm100=is_sm100)
                self.assertEqual(indexer.skip_rope, is_sm100)
                if is_sm100:
                    self.assertIsNone(indexer.rotary_emb)
                else:
                    self.assertIsInstance(indexer.rotary_emb, IdentityRotaryEmbedding)
                    self.assertEqual(indexer.scale_fmt, "ue8m0")


_ML4_NUM_LAYERS = 72
_ML4_KV_SOURCES = list(range(_ML4_NUM_LAYERS))
for _consumer in range(39, _ML4_NUM_LAYERS, 4):
    _ML4_KV_SOURCES[_consumer] = 35


class TestMistralLarge4PipelineParallel(CustomTestCase):
    def test_default_partitions_keep_provider_with_consumers(self):
        expected = {
            1: [(0, 72)],
            2: [(0, 35), (35, 72)],
            3: [(0, 17), (17, 35), (35, 72)],
            4: [(0, 11), (11, 23), (23, 35), (35, 72)],
        }
        for pp_size, ranges in expected.items():
            with self.subTest(pp_size=pp_size):
                got = [
                    get_pp_indices(
                        _ML4_NUM_LAYERS,
                        rank,
                        pp_size,
                        kv_source_layers=_ML4_KV_SOURCES,
                    )
                    for rank in range(pp_size)
                ]
                self.assertEqual(got, ranges)

    def test_non_sharing_matches_legacy_even_split(self):
        identity = list(range(10))
        for pp_size in (1, 2, 3, 4):
            for rank in range(pp_size):
                self.assertEqual(
                    get_pp_indices(10, rank, pp_size, kv_source_layers=identity),
                    get_pp_indices(10, rank, pp_size),
                )

    def test_multiple_disjoint_kv_sharing_groups(self):
        # 16 layers: provider 2 -> {4, 6}, provider 10 -> {12, 14}
        sources = list(range(16))
        sources[4] = sources[6] = 2
        sources[12] = sources[14] = 10
        got = [
            get_pp_indices(16, rank, 2, kv_source_layers=sources) for rank in range(2)
        ]
        self.assertEqual(got, [(0, 8), (8, 16)])

    def test_custom_valid_partition_accepted(self):
        for partitions in ([35, 37], [34, 38], [16, 19, 37]):
            part = ",".join(map(str, partitions))
            with (
                self.subTest(partition=part),
                patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": part}),
            ):
                self.assertEqual(
                    get_pp_indices(
                        _ML4_NUM_LAYERS,
                        len(partitions) - 1,
                        len(partitions),
                        kv_source_layers=_ML4_KV_SOURCES,
                    ),
                    (_ML4_NUM_LAYERS - partitions[-1], _ML4_NUM_LAYERS),
                )

    def test_custom_partition_splitting_kv_sharing_layers_raises(self):
        for part in ("36,36", "24,24,24", "18,18,18,18"):
            with (
                self.subTest(partition=part),
                patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": part}),
                self.assertRaisesRegex(
                    ValueError,
                    r"SGLANG_PP_LAYER_PARTITION=.*KV-sharing layers 35-71",
                ),
            ):
                get_pp_indices(
                    _ML4_NUM_LAYERS,
                    0,
                    len(part.split(",")),
                    kv_source_layers=_ML4_KV_SOURCES,
                )

    def test_pp_size_exceeding_layer_groups_raises(self):
        # ML4 has 36 layer groups: [0]..[34] and [35..71].
        with self.assertRaisesRegex(ValueError, r"Cannot split 36 .* into 37"):
            get_pp_indices(_ML4_NUM_LAYERS, 0, 37, kv_source_layers=_ML4_KV_SOURCES)


def _post_load_model(attn, *, lerope_alpha=None):
    """The smallest MistralLarge4ForCausalLM that runs post_load_weights over one layer."""
    language_model = object.__new__(ml4_mod.MistralLarge4Model)
    nn.Module.__init__(language_model)
    layer = nn.Module()
    layer.self_attn = attn
    language_model.layers = nn.ModuleList([layer])
    language_model.start_layer, language_model.end_layer = 0, 1
    language_model.lerope_alpha = lerope_alpha
    model = object.__new__(ml4_mod.MistralLarge4ForCausalLM)
    nn.Module.__init__(model)
    model.model = language_model
    model.config = SimpleNamespace(max_position_embeddings=4096)
    return model


def _mla_stub(heads=2, qk_nope=3, v_dim=4, rank=5):
    attn = object.__new__(MistralLarge4AttentionMLA)
    nn.Module.__init__(attn)
    attn.kv_b_proj = SimpleNamespace(
        weight=torch.randn(heads * (qk_nope + v_dim), rank, dtype=torch.bfloat16),
        quant_method=None,
    )
    attn.qk_nope_head_dim, attn.v_head_dim = qk_nope, v_dim
    attn.w_kc = attn.w_vc = attn.w_scale = None
    attn.indexer = None
    return attn


class TestMistralLarge4PostLoadRefresh(CustomTestCase):
    def test_post_load_hook_refreshes_gathered_w_vc_in_place(self):
        """A weight update that runs only post_load_weights (P2P/RDMA) must refresh the
        gathered DCP W_UV buffer in place, at the address a captured graph reads."""
        heads, qk_nope, v_dim = 2, 3, 4
        attn = _mla_stub(heads=heads, qk_nope=qk_nope, v_dim=v_dim)
        model = _post_load_model(attn)
        # DCP2: the peer rank's heads follow this rank's.
        dcp_group = SimpleNamespace(all_gather=lambda t, dim: torch.cat([t, -t], dim))

        with patch.object(
            ml4_mod, "get_parallel", return_value=SimpleNamespace(dcp_group=dcp_group)
        ):
            model.post_load_weights()
            gathered = attn._prepare_dcp_v_weights(dcp_group)
            address = gathered.data_ptr()
            new_weight = torch.randn_like(attn.kv_b_proj.weight)
            attn.kv_b_proj.weight.copy_(new_weight)
            model.post_load_weights()

        w_vc = new_weight.unflatten(0, (heads, qk_nope + v_dim))[:, qk_nope:]
        w_vc = w_vc.transpose(1, 2)
        self.assertEqual(attn._dcp_v_weights.data_ptr(), address)
        self.assertTrue(torch.equal(attn._dcp_v_weights, torch.cat([w_vc, -w_vc])))

    def test_post_load_hook_refreshes_lerope(self):
        """A weight update that runs only post_load_weights (P2P/RDMA) must rebuild the
        LeRoPE frequencies from the new lerope.alpha."""
        rope = object.__new__(DeepseekScalingRotaryEmbedding)
        nn.Module.__init__(rope)
        attn = _mla_stub()
        attn.rotary_emb = rope
        alpha = nn.Parameter(torch.zeros(4), requires_grad=False)
        model = _post_load_model(attn, lerope_alpha=alpha)
        seen = []
        with patch.object(
            DeepseekScalingRotaryEmbedding,
            "set_lerope_alpha",
            lambda self, a: seen.append(a.clone()),
        ):
            alpha.data.fill_(0.5)
            model.post_load_weights()

        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0], torch.full((4,), 0.5)))


class TestMistralLarge4IndexerSSMax(CustomTestCase):
    def test_dummy_load_passes_the_positive_factor_check(self):
        """--load-format dummy must start: its indexer SSMax factor is one,
        while a checkpoint whose factor is not positive is still rejected."""
        indexer = object.__new__(Indexer)
        nn.Module.__init__(indexer)
        indexer.ssmax_scaling_s = nn.Parameter(torch.empty(32), requires_grad=False)
        indexer.ssmax_scaling_b = nn.Parameter(torch.empty(32), requires_grad=False)
        attn = _mla_stub()
        attn.layer_id, attn.indexer = 0, indexer
        model = _post_load_model(attn)

        weight_utils_mod.initialize_dummy_weights(model)
        model.post_load_weights()

        indexer.ssmax_scaling_b.data[5] = -1.0
        with self.assertRaisesRegex(ValueError, "requires a positive factor"):
            model.post_load_weights()

    def test_head_gate_ssmax_reads_the_forward_log1p_cache(self):
        """The indexer's head-gate SSMax reads the log1p(positions) the model caches per
        forward, also for a graph-trimmed leading slice, without its own log1p."""
        s = torch.tensor([0.5, 1.0, 2.0])
        b = torch.tensor([1.0, 0.5, 0.25])
        indexer = object.__new__(Indexer)
        nn.Module.__init__(indexer)
        indexer.ssmax_scaling_s = nn.Parameter(s, requires_grad=False)
        indexer.ssmax_scaling_b = nn.Parameter(b, requires_grad=False)
        # The last two rows are CUDA graph padding.
        positions = torch.tensor([0, 7, 300, 4095, 0, 0])
        log1p_pos = torch.log1p(positions.to(torch.float32))
        forward_batch = object.__new__(forward_batch_info_mod.ForwardBatch)
        forward_batch.ssmax_log1p_positions = (positions, log1p_pos)
        weights = torch.randn(4, 3, dtype=torch.bfloat16)

        with patch.object(torch, "log1p", wraps=torch.log1p) as log1p:
            out = indexer._apply_ssmax_to_head_gates(
                weights, positions[:4], forward_batch
            )

        log1p.assert_not_called()
        factor = log1p_pos[:4, None] * s + b
        self.assertTrue(torch.equal(out, (weights.float() * factor).to(weights.dtype)))

    def test_sampled_prefill_topk_defaults_on_for_ml4_with_sgl_kernel_topk(self):
        """An unset SGLANG_OPT_USE_PREFILL_LITE_TOPK enables LITE_TOPK for ML4 only on
        the sgl-kernel DSA top-k; an explicit value wins on every backend."""
        indexer = object.__new__(Indexer)
        indexer._INDEX_K_DTYPE = "fp8"
        indexer.n_heads = 64
        indexer.index_topk = 2048
        indexer.num_init_tokens = 0
        indexer.num_local_tokens = 0
        indexer.linear_gate = None

        lite = dsa_indexer_mod.SampledPrefillTopk.LITE_TOPK
        ml4_cfg = SimpleNamespace(architectures=["MistralLarge4ForCausalLM"])
        other_cfg = SimpleNamespace(architectures=["DeepseekV32ForCausalLM"])
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k != "SGLANG_OPT_USE_PREFILL_LITE_TOPK"
        }

        with (
            patch.object(
                dsa_indexer_mod, "is_fp8_indexer_supported", return_value=True
            ),
            patch.dict(os.environ, clean_env, clear=True),
        ):
            with get_context().override_server_args(dsa_topk_backend="sgl-kernel"):
                self.assertEqual(indexer._choose_sampled_prefill_topk(ml4_cfg), lite)
                self.assertIsNone(indexer._choose_sampled_prefill_topk(other_cfg))
                with patch.dict(os.environ, {"SGLANG_OPT_USE_PREFILL_LITE_TOPK": "0"}):
                    self.assertIsNone(indexer._choose_sampled_prefill_topk(ml4_cfg))
            for backend in ("flashinfer", "torch"):
                with get_context().override_server_args(dsa_topk_backend=backend):
                    self.assertIsNone(indexer._choose_sampled_prefill_topk(ml4_cfg))
                    with patch.dict(
                        os.environ, {"SGLANG_OPT_USE_PREFILL_LITE_TOPK": "1"}
                    ):
                        self.assertEqual(
                            indexer._choose_sampled_prefill_topk(ml4_cfg), lite
                        )


if __name__ == "__main__":
    unittest.main()
