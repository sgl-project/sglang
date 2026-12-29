"""SAIL INT8/FP8 MegaMoE platform contracts; numerical tests use separate PPU files."""

import copy
import importlib.util
import multiprocessing as mp
import runpy
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from transformers import PretrainedConfig

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.fp8_mega_moe import use_mega_moe_backend
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt import environ
from sglang.srt.arg_groups import mega_moe_hook as hook
from sglang.srt.arg_groups.model_override_base import ResolvedView, resolved_view
from sglang.srt.arg_groups.overrides import _a2a_backend_overrides, declare_resolution
from sglang.srt.arg_groups.platform_hook import handle_sail_backends
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import mega_moe as sail
from sglang.srt.hardware_backend.sail.moe import mega_moe_config as config
from sglang.srt.hardware_backend.sail.moe import mega_moe_sm80 as int8
from sglang.srt.hardware_backend.sail.quantization import fp8_mega_moe as fp8
from sglang.srt.hardware_backend.sail.quantization import mxfp4
from sglang.srt.hardware_backend.sail.quantization.moe import (
    make_compressed_fp8_moe_scheme,
)
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, mega_moe
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8_moe as fp8_scheme,
)
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.runtime_context import get_flags, override_platform

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


def model(arch="Glm5NextForConditionalGeneration", quant=None, *, method=None):
    hf_config = PretrainedConfig(architectures=[arch])
    hf_config.model_type = "deepseek_v41"
    if quant is not None:
        hf_config.quantization_config = quant
    return NS(
        hf_config=hf_config,
        hf_text_config=NS(
            num_hidden_layers=1,
            first_k_dense_replace=0,
            moe_layer_freq=1 if arch == "Glm5NextForConditionalGeneration" else [1],
            n_routed_experts=2,
            num_local_experts=2,
        ),
        quantization=method or (quant["quant_method"].lower() if quant else "mxfp4"),
        is_fp4_experts=False,
        hf_quant_config=quant or {},
    )


def args(**overrides):
    values = dict(
        moe_a2a_backend="megamoe",
        encoder_only=False,
        model_path="/checkpoint",
        load_format="auto",
        quantization=None,
        disaggregation_mode="decode",
        cuda_graph_config=NS(
            decode=NS(max_bs=32, backend="disabled"),
            prefill=NS(max_bs=0, bs=[], backend="disabled"),
        ),
        max_running_requests=64,
        attn_dp_size=1,
        tp_size=1,
        ep_size=1,
        pp_size=1,
        attn_cp_size=1,
        enable_lora=None,
        lora_paths=None,
        lora_target_modules=None,
        cp_strategy=None,
        speculative_adaptive=False,
        speculative_algorithm=None,
        speculative_num_draft_tokens=None,
        speculative_eagle_topk=None,
        enable_dynamic_chunking=False,
        chunked_prefill_size=32,
        max_prefill_tokens=32,
        enable_prefill_cp=False,
        disable_attn_tp_gather=False,
        enable_eplb=False,
    )
    return NS(**(values | overrides))


def quant_config(targets=None, ignore=None):
    return dict(
        quant_method="compressed-tensors",
        format="float-quantized",
        config_groups={
            "group_0": dict(
                targets=targets or ["Linear"],
                weights=dict(num_bits=8, type="float", strategy="channel"),
                input_activations=dict(
                    num_bits=8, type="float", strategy="token", dynamic=True
                ),
            )
        },
        ignore=ignore or [],
    )


class TestSailMxfp4WeightNameMapping(unittest.TestCase):
    def setUp(self):
        from sglang.srt.layers.quantization import mxfp4 as shared
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
        from sglang.srt.runtime_context import get_context

        self.shared = shared
        self.model_class = Glm5NextForConditionalGeneration
        self.enterContext(patch.object(shared, "_is_sail", True))
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)

    def config(self):
        return self.shared.Mxfp4Config.from_config(
            {
                "quant_method": "mxfp4",
                "fp8_channelwise_layers": [
                    f"model.language_model.layers.0.mlp.{name}"
                    for name in ("gate_proj", "up_proj")
                ],
                "ignore": ["model.language_model.layers.0.self_attn.o_proj"],
                "packed_modules_mapping": dict(self.model_class.packed_modules_mapping),
            }
        )

    def test_maps_fp8_and_unquantized_names_without_mutating_checkpoint_lists(self):
        quant = self.config()
        original_fp8 = quant.fp8_channelwise_layers
        original_ignore = quant.ignored_layers
        quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        self.assertEqual(
            quant.fp8_channelwise_layers,
            [f"model.layers.0.mlp.{name}" for name in ("gate_proj", "up_proj")],
        )
        self.assertEqual(quant.ignored_layers, ["model.layers.0.self_attn.o_proj"])
        self.assertTrue(all("language_model" in name for name in original_fp8))
        self.assertEqual(
            original_ignore, ["model.language_model.layers.0.self_attn.o_proj"]
        )
        quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        self.assertEqual(len(quant.fp8_channelwise_layers), 2)

    def test_glm_dsa_nextn_remaps_only_draft_mixed_precision_lists(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN

        model = GlmMoeDsaForCausalLMNextN
        owner = NS(_map_mtp_ckpt_name=model._map_mtp_ckpt_name)
        layer = LinearBase(32, 16)
        for depth, index in ((78, 78), (1, 0)):
            prefix = f"model.layers.{index}"
            cfg = NS(num_hidden_layers=depth, q_lora_rank=16)
            fp8_names = [
                f"{prefix}.mlp.shared_experts.gate_proj",
                f"{prefix}.mlp.shared_experts.up_proj",
                f"{prefix}.self_attn.q_a_proj",
                f"{prefix}.self_attn.kv_a_proj_with_mqa",
                "model.layers.61.self_attn.o_proj",
            ]
            ignored = [f"{prefix}.eh_proj", f"{prefix}.mlp.gate"]
            quant = self.shared.Mxfp4Config(
                is_checkpoint_mxfp4_serialized=True,
                fp8_channelwise_layers=fp8_names.copy(),
                ignored_layers=ignored.copy(),
            )
            with self.subTest(depth=depth), override_platform(is_sail=True):
                draft = model._resolve_nextn_quant_config(owner, cfg, quant)
                self.assertEqual(quant.fp8_channelwise_layers, fp8_names)
                self.assertEqual(quant.ignored_layers, ignored)
                self.assertEqual(quant.packed_modules_mapping, {})
                self.assertEqual(draft.fp8_channelwise_layers[-1], fp8_names[-1])
                for name in (
                    "model.decoder.mlp.shared_experts.gate_up_proj",
                    "model.decoder.self_attn.fused_qkv_a_proj_with_mqa",
                ):
                    self.assertIsInstance(
                        draft.get_quant_method(layer, name), W8A8Fp8LinearMethod
                    )
                for name in ("model.eh_proj", "model.decoder.mlp.gate"):
                    self.assertIsInstance(
                        draft.get_quant_method(layer, name), UnquantizedLinearMethod
                    )
            with override_platform(is_sail=False):
                self.assertIs(
                    model._resolve_nextn_quant_config(owner, cfg, quant), quant
                )

    def test_fused_dense_fp8_weights_keep_full_input_width_on_each_tp_rank(self):
        from sglang.srt.layers.linear import MergedColumnParallelLinear
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
        from sglang.srt.runtime_context import get_parallel

        quant = self.config()
        quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        weights = torch.arange(16 * 32).reshape(16, 32).remainder(8)
        weights = weights.to(torch.float8_e4m3fn)
        for rank in (0, 1):
            with (
                self.subTest(rank=rank),
                get_parallel().override(
                    tp_size=2,
                    tp_rank=rank,
                    attn_tp_size=2,
                    attn_tp_rank=rank,
                    attn_dp_size=1,
                    attn_cp_size=1,
                    moe_tp_size=2,
                ),
            ):
                layer = MergedColumnParallelLinear(
                    32,
                    [16, 16],
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=quant,
                    prefix="model.layers.0.mlp.gate_up_proj",
                )
                self.assertIsInstance(layer.quant_method, W8A8Fp8LinearMethod)
                self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(layer.weight.shape), (16, 32))
                for shard in (0, 1):
                    layer.weight_loader(layer.weight, weights, shard)
                expected = weights[rank * 8 : (rank + 1) * 8].float()
                torch.testing.assert_close(layer.weight[:8].float(), expected)
                torch.testing.assert_close(layer.weight[8:].float(), expected)

    def test_fused_vision_qkv_exclusion_preserves_checkpoint_storage(self):
        from sglang.srt.layers.linear import QKVParallelLinear
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        quant = self.config()
        quant.ignored_layers = ["model.visual.blocks.0.attn.qkv"]
        quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        self.assertEqual(quant.ignored_layers, ["visual.blocks.0.attn.qkv_proj"])
        layer = QKVParallelLinear(
            32,
            4,
            8,
            8,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant,
            prefix="visual.blocks.0.attn.qkv_proj",
        )
        self.assertIsInstance(layer.quant_method, UnquantizedLinearMethod)
        self.assertEqual(tuple(layer.weight.shape), (96, 32))
        weight = torch.arange(96 * 32).reshape(96, 32).to(torch.bfloat16)
        layer.weight_loader(layer.weight, weight)
        torch.testing.assert_close(layer.weight, weight)

    def test_unquantized_and_unlisted_mxfp4_routes_remain_distinct(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        quant = self.config()
        quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        layer = LinearBase(32, 16)
        self.assertIsInstance(
            quant.get_quant_method(layer, "model.layers.0.self_attn.o_proj"),
            UnquantizedLinearMethod,
        )
        # Exercise both capability branches independently of the CI host.
        prefix = "model.layers.1.mlp.gate_up_proj"
        with (
            patch.object(mxfp4, "_is_sail", True),
            patch.object(mxfp4.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        ):
            with patch.object(mxfp4, "get_device_sm", return_value=89):
                self.assertIsInstance(
                    quant.get_quant_method(layer, prefix), mxfp4.Mxfp4LinearMethod
                )
            with (
                patch.object(mxfp4, "get_device_sm", return_value=80),
                self.assertRaisesRegex(RuntimeError, "SAIL MXFP4 dense requires SM89"),
            ):
                quant.get_quant_method(layer, prefix)
        empty = self.shared.Mxfp4Config()
        empty.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        self.assertIsNone(empty.ignored_layers)
        self.assertIsNone(empty.fp8_channelwise_layers)

    def test_shared_expert_fusion_respects_mixed_checkpoint_precision(self):
        from sglang.srt.models import glm5_next

        hf = NS(n_shared_experts=1, num_hidden_layers=1, first_k_dense_replace=0)
        for routed in ("mxfp4", "fp8", "unquantized"):
            for shared in ("mxfp4", "fp8", "unquantized"):
                with self.subTest(routed=routed, shared=shared):
                    quant = self.config()
                    quant.fp8_channelwise_layers = []
                    quant.ignored_layers = []
                    groups = {
                        routed: ["model.language_model.layers.0.mlp.experts"],
                    }
                    groups.setdefault(shared, []).extend(
                        f"model.language_model.layers.0.mlp.shared_experts.{name}"
                        for name in ("gate_proj", "up_proj", "down_proj")
                    )
                    quant.fp8_channelwise_layers = groups.get("fp8", [])
                    quant.ignored_layers = groups.get("unquantized", [])
                    quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
                    with (
                        patch.object(glm5_next, "is_sail", return_value=True),
                        patch.object(glm5_next, "_is_cuda", True),
                        patch.object(glm5_next, "_device_sm", 89),
                        patch.object(
                            glm5_next,
                            "get_moe_a2a_backend",
                            return_value=MoeA2ABackend.NONE,
                        ),
                    ):
                        reason = self.model_class.shared_experts_fusion_disable_reason(
                            hf, quant
                        )
                        if routed == shared:
                            self.assertIsNone(reason)
                        else:
                            self.assertIn("different precisions", reason)
                            with patch.object(glm5_next, "is_sail", return_value=False):
                                self.assertIsNone(
                                    self.model_class.shared_experts_fusion_disable_reason(
                                        hf, quant
                                    )
                                )

    def test_non_sail_mapper_retains_existing_behavior(self):
        quant = self.config()
        before = (list(quant.ignored_layers), list(quant.fp8_channelwise_layers))
        with patch.object(self.shared, "_is_sail", False):
            quant.apply_weight_name_mapper(self.model_class.hf_to_sglang_mapper)
        self.assertEqual((quant.ignored_layers, quant.fp8_channelwise_layers), before)


class TestSailSharedFp8BlockMetadata(unittest.TestCase):
    def setUp(self):
        from sglang.srt.models import deepseek_v2
        from sglang.srt.runtime_context import get_context

        self.model_module = deepseek_v2
        override = get_context().override_server_args(
            device="cpu", enable_lora=False, lora_paths=None
        )
        override.install()
        self.addCleanup(override.restore)

    def channel_method(self):
        from sglang.srt.layers.quantization.w8a8_fp8 import (
            W8A8Fp8Config,
            W8A8Fp8LinearMethod,
        )

        return W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))

    def block_method(self, block_size):
        from sglang.srt.layers.quantization import fp8 as shared_fp8

        quant = shared_fp8.Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=block_size
        )
        # These metadata tests do not select or execute a GPU GEMM kernel.
        with (
            patch.object(shared_fp8, "dispatch_w8a8_block_fp8_linear"),
            patch.object(
                shared_fp8, "can_serve_block_fp8_as_mxfp8", return_value=False
            ),
        ):
            return shared_fp8.Fp8LinearMethod(quant)

    def build_moe(self, gate_method, down_method, *, is_sail=True):
        module = self.model_module
        shared = torch.nn.Module()
        shared.swiglu_limit = None
        for name, method in (("gate_up_proj", gate_method), ("down_proj", down_method)):
            projection = torch.nn.Module()
            projection.quant_method = method
            projection.weight = torch.nn.Parameter(
                torch.empty((2, 2), dtype=torch.float8_e4m3fn)
            )
            projection.output_size_per_partition = 2
            setattr(shared, name, projection)
        experts = torch.nn.Module()
        experts.should_fuse_routed_scaling_factor_in_topk = False
        experts.runner_backend = MoeRunnerBackend.TRITON
        experts.routing_method_type = module.RoutingMethodType.DeepSeekV3
        config = NS(
            routed_scaling_factor=1.0,
            n_shared_experts=1,
            n_routed_experts=2,
            num_experts_per_tok=1,
            hidden_size=2,
            moe_intermediate_size=2,
            hidden_act="silu",
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            scoring_func="softmax",
            quantization_config={},
        )
        # Keep the real MoE constructor and shared metadata logic intact.
        with (
            patch.object(module, "_is_sail", is_sail),
            patch.object(module, "_is_npu", False),
            patch.object(module, "_use_aiter", False),
            patch.object(
                module, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
            patch.object(
                module, "get_moe_runner_backend", return_value=MoeRunnerBackend.TRITON
            ),
            patch.object(module, "get_num_fused_shared_experts", return_value=0),
            patch.object(
                module, "get_moe_impl_class", return_value=Mock(return_value=experts)
            ),
            patch.object(
                module, "MoEGate", return_value=NS(e_score_correction_bias=None)
            ),
            patch.object(module, "TopK"),
            patch.object(
                module, "is_routed_scaling_factor_fused_in_topk", return_value=False
            ),
            patch.object(module, "DeepseekV2MLP", return_value=shared),
            patch.object(module, "get_platform", return_value=NS(is_sm100=False)),
            patch.object(
                module,
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            ),
        ):
            return module.DeepseekV2MoE(config, layer_id=0)

    def test_channelwise_fp8_omits_block_metadata(self):
        moe = self.build_moe(self.channel_method(), self.channel_method())
        self.assertTrue(moe.shared_experts_is_fp8)
        self.assertIsNone(moe.shared_experts_weight_block_size)

    def test_block_fp8_preserves_metadata_on_sail_and_other_platforms(self):
        for is_sail in (True, False):
            with self.subTest(is_sail=is_sail):
                moe = self.build_moe(
                    self.block_method([128, 128]),
                    self.block_method([128, 128]),
                    is_sail=is_sail,
                )
                self.assertTrue(moe.shared_experts_is_fp8)
                self.assertEqual(moe.shared_experts_weight_block_size, [128, 128])

    def test_block_fp8_rejects_inconsistent_block_sizes(self):
        for is_sail in (True, False):
            with self.subTest(is_sail=is_sail), self.assertRaises(AssertionError):
                self.build_moe(
                    self.block_method([128, 128]),
                    self.block_method([64, 128]),
                    is_sail=is_sail,
                )

    def test_sail_rejects_mixed_channelwise_and_block_methods(self):
        for channel_first in (True, False):
            methods = [self.channel_method(), self.block_method([128, 128])]
            if not channel_first:
                methods.reverse()
            with (
                self.subTest(channel_first=channel_first),
                self.assertRaisesRegex(ValueError, "both gate/up and down projections"),
            ):
                self.build_moe(*methods)

    def test_non_sail_channelwise_method_retains_existing_behavior(self):
        with self.assertRaises(AttributeError):
            self.build_moe(self.channel_method(), self.channel_method(), is_sail=False)


class TestSailMegaMoEImports(CustomTestCase):
    def test_runtime_modules_probe_the_public_device_api(self):
        from sglang.srt.hardware_backend.sail.moe import mega_gate

        for module in (sail, mega_gate):
            with self.subTest(module=module.__name__):
                spec = importlib.util.spec_from_file_location(
                    module.__name__, module.__file__
                )
                isolated = importlib.util.module_from_spec(spec)
                with patch("sglang.srt.utils.get_device_sm", return_value=89) as probe:
                    spec.loader.exec_module(isolated)
                probe.assert_called_once_with()
                self.assertEqual(isolated._device_sm, 89)


class TestSailMegaMoEQuantization(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            override_platform(is_sail=True, device_sm=89, is_hip=False)
        )
        self.stack.enter_context(patch.object(sail, "_device_sm", 89))
        self.stack.enter_context(
            patch.object(sail, "_mega_moe_max_num_sms", return_value=130)
        )
        self.stack.enter_context(
            patch("torch.cuda.current_stream", return_value="stream0")
        )
        self.stack.enter_context(
            patch("torch.cuda.is_current_stream_capturing", return_value=False)
        )
        self.stack.enter_context(use_mega_moe_backend(sail))
        self.stack.enter_context(
            get_flags().moe.override(
                a2a_backend=MoeA2ABackend.MEGAMOE,
                runner_backend=MoeRunnerBackend.AUTO,
            )
        )
        self.stack.enter_context(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(64)
        )
        self.dg = ModuleType("deep_gemm")
        self.dg.get_num_sms = Mock(return_value=132)
        self.dg.set_num_sms = Mock()
        self.dg.mega_moe_pre_dispatch = Mock()
        self.dg.get_symm_buffer_for_mega_moe = Mock(
            side_effect=lambda *a, **kw: NS(
                buffer=NS(nbytes=1024),
                x=torch.ones(1, 256),
                x_sf=object(),
                topk_idx=torch.zeros(1, 2, dtype=torch.int64),
                topk_weights=torch.ones(1, 2),
            )
        )
        self.stack.enter_context(patch.dict(sys.modules, {"deep_gemm": self.dg}))
        sail._workspaces().clear()
        self.addCleanup(sail._workspaces().clear)
        self.stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=NS(
                    moe_tp_size=1,
                    moe_ep_size=1,
                    moe_ep_group=NS(device_group=NS(rank=lambda: 0, size=lambda: 1)),
                    attn_dp_size=1,
                    attn_tp_size=1,
                    attn_cp_size=1,
                ),
            )
        )
        self.stack.enter_context(
            patch.object(
                hook,
                "attn_dp_enabled_of",
                side_effect=lambda cfg: cfg.attn_dp_size > 1,
            )
        )

    @contextmanager
    def scheme(
        self,
        *,
        arch="Glm5NextForConditionalGeneration",
        strategy="channel",
        input_strategy="token",
        dynamic=True,
        cpu_offload_gb=0,
        offload_group_size=0,
    ):
        from compressed_tensors.quantization import QuantizationArgs

        weights = QuantizationArgs(num_bits=8, type="float", strategy=strategy)
        inputs = QuantizationArgs(
            num_bits=8, type="float", strategy=input_strategy, dynamic=dynamic
        )
        with (
            patch.object(fp8_scheme, "_is_sail", True),
            patch.object(fp8, "process_model_config", return_value=model(arch)),
            patch.object(
                fp8,
                "get_exec",
                return_value=NS(
                    offload=NS(
                        cpu_offload_gb=cpu_offload_gb,
                        offload_group_size=offload_group_size,
                    )
                ),
            ),
        ):
            yield make_compressed_fp8_moe_scheme(weights, inputs)

    def fp8_apis(self):
        self.dg.fp8_fp8_mega_moe = Mock(side_effect=lambda y, *a, **kw: y.fill_(3.25))
        self.dg.transform_weights_for_fp8_mega_moe = Mock(
            side_effect=lambda a, b, **kw: (a, b)
        )

    def experts(self, mma="fp8xfp8"):
        return NS(
            num_experts=2,
            _mega_moe_mma_type=mma,
            _mega_moe_weights_built=True,
            mega_l1_weights=(object(), object()),
            mega_l2_weights=(object(), object()),
            w13_weight=torch.zeros((2, 8, 8), dtype=torch.int8),
            w2_weight=torch.zeros((2, 8, 4), dtype=torch.int8),
            w13_weight_scale=torch.ones(2, 8),
            w2_weight_scale=torch.ones(2, 8),
        )

    def run_experts(self, experts, tokens=2, *, runtime=mega_moe, **kwargs):
        return runtime.run_mega_routed_experts(
            experts,
            torch.ones(tokens, 256, dtype=torch.bfloat16),
            torch.zeros(tokens, 2, dtype=torch.int32) if tokens else None,
            torch.ones(tokens, 2, dtype=torch.float64) if tokens else None,
            hidden_size=256,
            intermediate_size=128,
            top_k=2,
            num_tokens=tokens,
            **kwargs,
        )

    def test_fp8_weight_and_scale_interleave_ownership_and_idempotency(self):
        self.fp8_apis()
        rows = torch.arange(256).reshape(2, 16, 8).transpose(0, 1).reshape(-1)
        self.dg.transform_weights_for_fp8_mega_moe.side_effect = lambda a, b, **kw: (
            (a[0].view(torch.uint8)[:, rows].view(a[0].dtype), a[1][:, rows]),
            b,
        )
        for arch in fp8.CHANNELWISE_FP8_ARCHS:
            with self.subTest(arch=arch), self.scheme(arch=arch) as method:
                layer = torch.nn.Module()
                layer.num_fused_shared_experts = 0
                layer._mega_moe_weights_built = False
                layer.with_bias = False
                layer.moe_tp_size = 1
                layer.moe_runner_config = NS(is_gated=True)
                method.create_weights(layer, 1, 256, 128, torch.bfloat16)
                layer.w13_weight.data.copy_(
                    (torch.arange(256) * 0.25)[None, :, None].expand(1, 256, 256)
                )
                layer.w13_weight_scale.data.copy_(torch.arange(256)[None, :, None] + 1)
                layer.w2_weight.data.zero_()
                original = layer.w13_weight.view(torch.uint8).clone()
                parameter = layer.w13_weight
                method.process_weights_after_loading(layer)
                pointer = layer.w13_weight.data_ptr()
                method.process_weights_after_loading(layer)
                self.assertIs(layer.w13_weight, parameter)
                self.assertIs(layer.mega_l1_weights[0], parameter)
                self.assertEqual(pointer, layer.w13_weight.data_ptr())
                torch.testing.assert_close(
                    layer.w13_weight.view(torch.uint8), original[:, rows]
                )
                torch.testing.assert_close(
                    layer.w13_weight_scale[0, :16, 0],
                    torch.tensor([*range(1, 9), *range(129, 137)], dtype=torch.float32),
                )
                with self.assertRaisesRegex(RuntimeError, "ordinary MoE runner"):
                    method.apply_weights(layer, None)
                with self.assertRaisesRegex(RuntimeError, "reload"):
                    method.restore_weights_before_loading(layer)
                self.assertIn(
                    "Online weight updates", layer._derived_weight_cache_error
                )
                self.assertIn("cannot be exported", layer._weight_export_error)

    def test_fp8_requires_only_selected_vendor_exports(self):
        sail.validate_mega_moe(89)
        with self.assertRaisesRegex(ValueError, "fp8_fp8_mega_moe"):
            with self.scheme():
                pass
        self.fp8_apis()
        with self.scheme() as method:
            self.assertTrue(method.use_ppu_mega_moe)
        for name in ("fp4_fp4_mega_moe", "fp8_fp4_mega_moe", "bf16_fp4_mega_moe"):
            self.assertFalse(hasattr(self.dg, name))

    def test_fp8_rejects_quantization_arch_offload_runner_and_sm(self):
        self.fp8_apis()
        for options, error in (
            ({"strategy": "tensor", "input_strategy": "tensor"}, "channelwise"),
            ({"input_strategy": "tensor", "dynamic": False}, "channelwise"),
            ({"arch": "DeepseekV3ForCausalLM"}, "no ordinary-runner fallback"),
            ({"cpu_offload_gb": 1}, "offloading"),
            ({"offload_group_size": 2}, "offloading"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, error),
            ):
                with self.scheme(**options):
                    pass
        with get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON):
            with self.assertRaisesRegex(ValueError, "directly"):
                with self.scheme():
                    pass
        for sm in (80, 90, 100):
            with (
                override_platform(device_sm=sm),
                self.assertRaisesRegex(ValueError, "SM89"),
            ):
                with self.scheme():
                    pass

    def test_fp8_layer_and_runner_contracts(self):
        self.fp8_apis()
        with self.scheme() as method:
            for attributes, error in (
                ({"num_fused_shared_experts": 1}, "separate shared"),
                ({"with_bias": True}, "expert bias"),
                ({"moe_tp_size": 2}, "unsharded"),
            ):
                layer = NS(
                    **(
                        dict(num_fused_shared_experts=0, moe_tp_size=1, with_bias=False)
                        | attributes
                    )
                )
                with (
                    self.subTest(attributes=attributes),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    method.create_weights(layer, 1, 256, 128, torch.bfloat16)
            layer = NS(num_fused_shared_experts=0, moe_tp_size=1, with_bias=False)
            for h, i in ((0, 128), (256, 0), (128, 128), (256, 64), (-256, 128)):
                with self.subTest(h=h, i=i), self.assertRaises(ValueError):
                    method.create_weights(layer, 1, h, i, torch.bfloat16)
            base = dict(
                is_gated=True,
                apply_router_weight_on_input=False,
                no_combine=False,
                activation="silu",
            )
            for overrides in (
                dict(is_gated=False),
                dict(apply_router_weight_on_input=True),
                dict(no_combine=True),
                dict(activation="gelu"),
            ):
                with self.assertRaises(ValueError):
                    method.create_moe_runner(layer, NS(**(base | overrides)))
            method.create_moe_runner(layer, NS(**base))
            self.assertIsNone(method.get_moe_runner_backend(layer))

    def test_fp8_dispatch_oai_scaling_and_idle_placeholder(self):
        self.fp8_apis()
        experts = self.experts()
        experts.moe_runner_config = NS(gemm1_alpha=1.7)
        for tokens in (2, 0, 1):
            output = self.run_experts(
                experts,
                tokens,
                runtime=sail,
                activation="swigluoai",
                activation_clamp=10.0,
                routed_scaling_factor=2.0,
            )
            self.assertEqual(output.shape, (tokens, 256))
            if tokens:
                torch.testing.assert_close(output, torch.full_like(output, 6.5))
            dispatch = self.dg.mega_moe_pre_dispatch.call_args
            self.assertEqual(dispatch.kwargs["group_size"], 0)
            self.assertEqual(dispatch.args[1].dtype, torch.int64)
            self.assertEqual(dispatch.args[2].dtype, torch.float32)
            torch.testing.assert_close(dispatch.args[2], torch.ones(tokens, 2))
            call = self.dg.fp8_fp8_mega_moe.call_args
            self.assertEqual(call.args[0].shape[0], max(tokens, 1))
            self.assertEqual(call.kwargs["activation"], "swiglu_oai")
            self.assertEqual(call.kwargs["activation_alpha"], 1.7)
            self.assertEqual(call.kwargs["activation_clamp"], 10.0)
            self.assertNotIn("recipe", call.kwargs)

    def test_fp8_workspace_keys_quantization_activation_stream_and_precision(self):
        group = object()

        def workspace(mma, activation="swiglu"):
            return sail._get_mega_moe_symm_buffer(
                group, 8, 64, 2, 256, 128, mma_type=mma, activation=activation
            )

        a = workspace("fp8xfp8")
        self.assertIs(a, workspace("fp8xfp8"))
        self.assertEqual(
            self.dg.get_symm_buffer_for_mega_moe.call_args.kwargs["quantization"],
            "channelwise",
        )
        self.assertIsNot(a, workspace("fp8xfp8", "swiglu_oai"))
        self.assertIsNot(a, workspace("fp8xmxfp4"))
        self.assertNotIn(
            "quantization", self.dg.get_symm_buffer_for_mega_moe.call_args.kwargs
        )
        with patch("torch.cuda.current_stream", return_value="stream1"):
            self.assertIsNot(a, workspace("fp8xfp8"))

    def test_mandatory_mega_moe_checks_loaded_banks_before_kv_sizing(self):
        from sglang.srt.hardware_backend.sail.moe.kimi_k3 import SailKimiK3MoE
        from sglang.srt.hardware_backend.sail.moe.minimax_m3 import SailMiniMaxM3MoE

        # An ignore list or a per-layer override can leave a bank unpacked
        # even when the checkpoint's global quantization supports MegaMoE.
        for cls in (SailMiniMaxM3MoE, SailKimiK3MoE):
            for experts in (
                NS(_mega_moe_weights_built=False),
                NS(_mega_moe_mma_type="mxf4xmxf4", _mega_moe_weights_built=False),
            ):
                block = NS(experts=experts, _use_mega_moe=True)
                block.allocate_mega_moe_buffer = cls.allocate_mega_moe_buffer.__get__(
                    block
                )
                module = NS(modules=lambda: [block])
                with self.subTest(cls=cls, experts=experts):
                    with self.assertRaisesRegex(RuntimeError, "packed routed experts"):
                        mega_moe.allocate_mega_moe_buffers(module)
                    with get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE):
                        mega_moe.allocate_mega_moe_buffers(module)
        self.dg.get_symm_buffer_for_mega_moe.assert_not_called()

    def test_qwen_preallocates_the_forward_layout_before_kv_sizing(self):
        """Qwen must charge its packed workspace to the pre-KV memory budget."""
        from sglang.srt.models import qwen2_moe as qwen

        experts = self.experts("mxf4xmxf4")
        experts.runner_backend = MoeRunnerBackend.AUTO
        experts.routing_method_type = None
        cfg = NS(
            model_type="qwen4_exp_text",
            num_experts=2,
            hidden_size=256,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=0,
            norm_topk_prob=True,
            num_experts_per_tok=2,
        )
        with (
            patch.object(qwen, "is_sail", return_value=True),
            patch.object(qwen, "get_parallel", return_value=NS(tp_size=1)),
            patch.object(
                qwen, "get_exec", return_value=NS(moe=NS(ep_num_redundant_experts=0))
            ),
            patch.object(
                qwen,
                "current_shared_experts",
                return_value=NS(num_fused_shared_experts=0),
            ),
            patch.object(qwen, "get_moe_impl_class", return_value=lambda **kw: experts),
            patch.object(qwen, "ReplicatedLinear", return_value=torch.nn.Identity()),
            patch.object(qwen, "TopK"),
        ):
            block = qwen.Qwen2MoeSparseMoeBlock(0, cfg, is_nextn=True)
        buffers = mega_moe._collect_mega_moe_buffers(block)
        self.assertEqual(len(buffers), 1)
        actual = mega_moe.mega_moe_symm_buffer(
            experts, hidden_size=256, intermediate_size=128, top_k=2
        )
        self.assertIs(next(iter(buffers.values())), actual)
        experts._mega_moe_weights_built = False
        with self.assertRaisesRegex(RuntimeError, "packed routed experts"):
            mega_moe._collect_mega_moe_buffers(block)

    def test_fp8_workspace_preallocation_reuses_the_serving_stream(self):
        """Preallocation on the forward stream avoids another serving workspace."""
        from sglang.srt.models.minimax_m3 import _get_minimax_m3_moe_cls

        default_stream, forward_stream = Mock(), Mock()
        active_stream = [default_stream]

        @contextmanager
        def stream_scope(stream):
            previous = active_stream[0]
            active_stream[0] = stream
            try:
                yield
            finally:
                active_stream[0] = previous

        class MiniMaxBlock(torch.nn.Module):
            allocate_mega_moe_buffer = (
                _get_minimax_m3_moe_cls().allocate_mega_moe_buffer
            )

        model = MiniMaxBlock()
        model.config = NS(hidden_size=256, intermediate_size=128, num_experts_per_tok=2)
        model.experts = self.experts()
        model.experts._minimax_activation = "swigluoai"
        model.experts.moe_runner_config = NS(gemm1_alpha=1.7)
        self.fp8_apis()
        with (
            patch("torch.cuda.current_stream", side_effect=lambda: active_stream[0]),
            patch("torch.cuda.stream", side_effect=stream_scope),
        ):
            mega_moe.allocate_mega_moe_buffers(model, forward_stream=forward_stream)
            self.dg.get_symm_buffer_for_mega_moe.assert_called_once()
            with stream_scope(forward_stream):
                self.run_experts(model.experts, activation="swigluoai")
                serving_buffer = self.dg.fp8_fp8_mega_moe.call_args.args[3]
            self.assertIs(active_stream[0], default_stream)
        self.assertEqual(len(sail._workspaces()), 1)
        self.assertIs(next(iter(sail._workspaces().values())), serving_buffer)
        self.dg.get_symm_buffer_for_mega_moe.assert_called_once()
        forward_stream.wait_stream.assert_called_once_with(default_stream)
        default_stream.wait_stream.assert_called_once_with(forward_stream)

    def test_pp_warmup_reuses_preallocated_fp8_workspace(self):
        """PP dummy forwards must not allocate a second GLM workspace after KV sizing."""
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils

        init, forward = Mock(), Mock()
        block = torch.nn.Module()
        block.experts = self.experts()
        block.config = NS(
            hidden_size=256, moe_intermediate_size=128, num_experts_per_tok=2
        )
        block.num_fused_shared_experts = 0
        block.mega_shared_l1_weights = None
        block.mega_moe_buffer = lambda: mega_moe._mega_moe_buffer(block)
        runner = Mock(
            model_runner=NS(device="cuda", forward_stream=forward, is_generation=True)
        )
        warmed = []
        runner._dummy_run.side_effect = lambda **kw: warmed.append(
            block.mega_moe_buffer()
        )

        def stream_scope(stream):
            return patch("torch.cuda.current_stream", return_value=stream)

        with (
            stream_scope(init),
            patch("torch.cuda.stream", side_effect=stream_scope),
            patch(
                "torch.cuda.get_device_properties",
                return_value=NS(multi_processor_count=80),
            ),
            patch(
                "sglang.srt.layers.cp.padding.get_cp_padding_align_size", return_value=1
            ),
            patch(
                "sglang.srt.layers.dp_attention.require_mlp_sync", return_value=False
            ),
            patch.object(compile_utils, "_is_sail", True),
            patch.object(
                compile_utils, "get_disagg", return_value=NS(disaggregation_mode="null")
            ),
            patch.object(
                compile_utils,
                "get_parallel",
                return_value=NS(pp_size=2, pp_rank=0, tp_rank=0, attn_tp_size=1),
            ),
        ):
            mega_moe.allocate_mega_moe_buffers(block, forward_stream=forward)
            (preallocated,) = sail._workspaces().values()
            compile_utils.pp_parallel_deep_gemm_warmup(runner)
            self.assertIs(torch.cuda.current_stream(), init)
            with stream_scope(forward):
                self.assertIs(block.mega_moe_buffer(), preallocated)

        self.assertTrue(warmed)
        self.assertEqual(forward.wait_stream.call_count, 2)
        self.assertEqual(init.wait_stream.call_count, 2)
        self.assertTrue(all(buf is preallocated for buf in warmed))
        self.assertEqual(len(sail._workspaces()), 1)
        self.dg.get_symm_buffer_for_mega_moe.assert_called_once()

    def test_fp8_readiness_capture_and_no_fallback(self):
        experts = self.experts()
        for sm in (80, 89, 90, 100):
            with patch.object(sail, "_device_sm", sm):
                self.assertEqual(mega_moe.is_mega_moe_experts_ready(experts), sm == 89)
        with self.assertRaisesRegex(RuntimeError, "eager"):
            sail.validate_execution(experts, capturing=True)
        with self.assertRaisesRegex(RuntimeError, "no unpacked fallback"):
            sail.validate_execution(experts, 65, 64, capturing=False)
        with self.assertRaisesRegex(RuntimeError, "no unpacked fallback"):
            self.run_experts(experts, 65)
        self.dg.mega_moe_pre_dispatch.assert_not_called()
        experts._mega_moe_weights_built = False
        with self.assertRaisesRegex(RuntimeError, "packed"):
            mega_moe.should_use_mega_moe(
                NS(experts=experts, moe_a2a_backend=MoeA2ABackend.MEGAMOE),
                torch.ones(1, 256),
            )
        experts._mega_moe_weights_built = True
        with patch.object(sail, "get_is_capture_mode", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "eager"):
                mega_moe.should_use_mega_moe(
                    NS(experts=experts, moe_a2a_backend=MoeA2ABackend.MEGAMOE),
                    torch.ones(1, 256),
                )
        for options in (
            dict(num_shared_experts=1),
            dict(shared_l1_weights=()),
            dict(shared_l2_weights=()),
        ):
            with self.assertRaisesRegex(ValueError, "separate shared"):
                self.run_experts(experts, **options)

    def test_native_and_compressed_mxfp4_select_the_same_expert_method(self):
        from compressed_tensors.quantization import QuantizationArgs

        from sglang.srt.hardware_backend.sail.quantization.mxfp4_mega_moe import (
            SailMxfp4MegaMoEMethod,
        )
        from sglang.srt.layers.quantization import mxfp4 as shared
        from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors

        native = shared.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        compressed = compressed_tensors.CompressedTensorsConfig(
            target_scheme_map={},
            ignore=[],
            quant_format="mxfp4-pack-quantized",
            sparsity_scheme_map={},
            sparsity_ignore_list=[],
        )
        weights = QuantizationArgs(
            num_bits=4, type="float", strategy="group", group_size=32, symmetric=True
        )
        for backend, expected in (
            (MoeA2ABackend.MEGAMOE, SailMxfp4MegaMoEMethod),
            (MoeA2ABackend.NONE, shared.Mxfp4MoEMethod),
        ):
            with (
                self.subTest(backend=backend),
                get_flags().moe.override(
                    runner_backend=MoeRunnerBackend.DEEP_GEMM, a2a_backend=backend
                ),
                patch.object(shared, "_is_sail", True),
                patch.object(compressed_tensors, "_is_sail", True),
                patch.object(
                    shared,
                    "get_exec",
                    return_value=NS(moe=NS(flashinfer_mxfp4_moe_precision="default")),
                ),
                patch.object(
                    compressed,
                    "_get_moe_scheme_dict",
                    return_value={"weights": weights},
                ),
            ):
                for quant_config in (native, compressed):
                    layer = Mock(spec=FusedMoE, serves_fused_mxfp4=True)
                    method = quant_config.get_quant_method(
                        layer, "model.layers.0.experts"
                    )
                    self.assertIs(type(method), expected)

    def test_unpacked_experts_cannot_fall_back_across_ep_ranks(self):
        """The local dispatcher cannot combine experts owned by another EP rank."""
        bank = NS(_mega_moe_weights_built=False, moe_ep_size=1)
        block = NS(experts=bank, moe_a2a_backend=MoeA2ABackend.MEGAMOE)
        rows = torch.ones(3, 256)
        self.assertFalse(mega_moe.should_use_mega_moe(block, rows))
        bank.moe_ep_size = 2
        block.mega_moe_buffer = lambda: None
        with self.assertRaisesRegex(RuntimeError, "expert parallel"):
            mega_moe._collect_mega_moe_buffers(NS(modules=lambda: [block]))
        with self.assertRaisesRegex(RuntimeError, "expert parallel"):
            mega_moe.should_use_mega_moe(block, rows)

    def test_mxfp4_packing_blocks_local_and_dp_oversized_fallback(self):
        for mma, transform_name in (
            ("mxf4xmxf4", "transform_weights_for_mega_moe"),
            ("fp8xmxfp4", "transform_weights_for_w4a8_mega_moe"),
            ("bf16xmxfp4", "transform_weights_for_w4a16_mega_moe"),
        ):
            with self.subTest(mma=mma):
                layer = torch.nn.Module()
                layer.num_experts = 2
                layer._mega_moe_weights_built = False
                for name, shape in (
                    ("w13_weight", (2, 8, 8)),
                    ("w2_weight", (2, 8, 4)),
                    ("w13_weight_scale", (2, 8, 1)),
                    ("w2_weight_scale", (2, 8, 1)),
                ):
                    layer.register_parameter(
                        name,
                        torch.nn.Parameter(
                            torch.ones(shape, dtype=torch.uint8), requires_grad=False
                        ),
                    )
                transform = Mock(
                    side_effect=lambda a, b: (
                        (a[0] + 1, a[1] + 1),
                        (b[0] + 1, b[1] + 1),
                    )
                )
                setattr(self.dg, transform_name, transform)
                with (
                    patch("torch.cuda.empty_cache"),
                    patch.object(
                        mxfp4, "get_exec", return_value=NS(moe=NS(enable_eplb=False))
                    ),
                ):
                    mxfp4.process_mega_moe_weights(layer, mma_type=mma, with_bias=False)
                    pointer = layer.w13_weight.data_ptr()
                    mxfp4.process_mega_moe_weights(layer, mma_type=mma, with_bias=False)
                transform.assert_called_once()
                self.assertEqual(pointer, layer.w13_weight.data_ptr())
                self.assertTrue(torch.all(layer.w13_weight == 2))
                self.assertTrue(torch.all(layer.w2_weight_scale == 2))
                regular_runner = Mock()

                def admit(tokens):
                    hidden = torch.ones(tokens, 256, dtype=torch.bfloat16)
                    selected = mega_moe.should_use_mega_moe(
                        NS(experts=layer, moe_a2a_backend=MoeA2ABackend.MEGAMOE), hidden
                    )
                    if not selected:
                        regular_runner(hidden)
                    return selected

                with (
                    patch.object(sail, "get_is_capture_mode", return_value=False),
                    patch.object(sail, "get_dp_global_num_tokens", return_value=None),
                    patch.object(sail, "is_dsa_enable_prefill_cp", return_value=False),
                    patch.object(sail, "_log_mega_moe_hit"),
                ):
                    for tokens in (0, 1, 64):
                        self.assertTrue(admit(tokens))
                    with get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE):
                        self.assertTrue(admit(1))
                    with self.assertRaisesRegex(AssertionError, "no non-mega fallback"):
                        admit(65)
                    with patch.object(
                        sail, "get_dp_global_num_tokens", return_value=[1, 65]
                    ):
                        with self.assertRaisesRegex(
                            AssertionError, "65 tokens per rank"
                        ):
                            admit(1)
                        with patch.object(
                            sail, "is_dsa_enable_prefill_cp", return_value=True
                        ):
                            self.assertTrue(admit(1))
                            with self.assertRaisesRegex(
                                AssertionError, "no non-mega fallback"
                            ):
                                admit(65)
                    with patch.object(sail, "get_is_capture_mode", return_value=True):
                        self.assertTrue(admit(64))
                        with self.assertRaisesRegex(AssertionError, "exceeds cap"):
                            self.run_experts(layer, 65)
                self.assertTrue(layer._mega_moe_weights_localized)
                regular_runner.assert_not_called()
                self.dg.mega_moe_pre_dispatch.assert_not_called()

    def test_mixed_fp8_mxfp4_loading_uses_the_selected_sail_precision(self):
        """Mixed-checkpoint FP32 scales use vendor packing instead of CUDA UTCCP."""
        from sglang.srt.layers.quantization import fp8 as shared_fp8

        for mma, transform_name in (
            ("mxf4xmxf4", "transform_weights_for_mega_moe"),
            ("fp8xmxfp4", "transform_weights_for_w4a8_mega_moe"),
            ("bf16xmxfp4", "transform_weights_for_w4a16_mega_moe"),
        ):
            for w4a4_flag in (False, True):
                with self.subTest(mma=mma, w4a4_flag=w4a4_flag):
                    layer = torch.nn.Module()
                    layer._mega_moe_weights_built = False
                    layer._mega_moe_w4a4 = w4a4_flag
                    for name, dtype, value in (
                        ("w13_weight", torch.int8, 1),
                        ("w2_weight", torch.int8, 1),
                        ("w13_weight_scale_inv", torch.float32, 2**-15),
                        ("w2_weight_scale_inv", torch.float32, 2**-14),
                    ):
                        layer.register_parameter(
                            name,
                            torch.nn.Parameter(
                                torch.full((2, 8, 8), value, dtype=dtype),
                                requires_grad=False,
                            ),
                        )
                    quant = shared_fp8.Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        weight_block_size=[128, 128],
                        is_fp4_experts=True,
                    )
                    with patch.object(shared_fp8, "_is_sail", True):
                        method = quant.get_quant_method(
                            Mock(spec=FusedMoE), "model.layers.0.mlp.experts"
                        )

                    def transform(a, b):
                        pairs = (
                            (a[0].clone(), a[1].to(torch.uint16)),
                            (b[0].clone(), b[1].to(torch.uint16)),
                        )
                        return (
                            tuple(pair + (0.25,) for pair in pairs)
                            if mma == "fp8xmxfp4"
                            else pairs
                        )

                    vendor_transform = Mock(side_effect=transform)
                    setattr(self.dg, transform_name, vendor_transform)
                    with (
                        patch.object(shared_fp8, "_is_sail", True),
                        patch.object(
                            mxfp4,
                            "get_exec",
                            return_value=NS(moe=NS(enable_eplb=False)),
                        ),
                        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(
                            mma == "fp8xmxfp4"
                        ),
                        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(
                            mma == "bf16xmxfp4"
                        ),
                        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
                        patch.object(
                            mega_moe, "build_mega_moe_experts_weights"
                        ) as cuda_packer,
                        patch("torch.cuda.empty_cache"),
                    ):
                        method.process_weights_after_loading_block_quant(layer)
                        pointer = layer.w13_weight.data_ptr()
                        method.process_weights_after_loading_block_quant(layer)
                    cuda_packer.assert_not_called()
                    vendor_transform.assert_called_once()
                    l1, l2 = vendor_transform.call_args.args
                    self.assertEqual(l1[0].dtype, torch.uint8)
                    self.assertTrue(torch.all(l1[1] == 112))
                    self.assertTrue(torch.all(l2[1] == 113))
                    self.assertEqual(layer._mega_moe_mma_type, mma)
                    self.assertTrue(layer._mega_moe_weights_localized)
                    self.assertEqual(layer.w13_weight.data_ptr(), pointer)
                    self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.uint16)
                    if mma == "fp8xmxfp4":
                        self.assertEqual(layer.mega_l1_weights[2], 0.25)
        with self.assertRaisesRegex(ValueError, "powers of two"):
            mxfp4._raw_mxfp4_scales(torch.tensor([3.0]))
        layer = torch.nn.Module()
        layer.moe_tp_size = 1
        layer.num_fused_shared_experts = 0
        layer.moe_runner_config = NS(is_gated=True)
        with patch.object(shared_fp8, "_is_sail", True):
            method.create_weights(layer, 2, 128, 128, torch.bfloat16)
        self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.uint8)
        self.assertEqual(layer.w2_weight_scale_inv.dtype, torch.uint8)
        layer.w13_weight_scale_inv.data.copy_(
            torch.full_like(layer.w13_weight_scale_inv, 112)
        )
        self.assertTrue(torch.all(layer.w13_weight_scale_inv == 112))

    def test_w4a8_eplb_is_rejected_before_weight_packing(self):
        """Reject EPLB because bank-local inverse scales cannot follow mixed experts."""
        checkpoint = model("DeepseekV4ForCausalLM")
        with (
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            patch.object(mxfp4, "get_exec", return_value=NS(moe=NS(enable_eplb=True))),
            self.assertRaisesRegex(ValueError, "W4A8.*enable-eplb"),
        ):
            mxfp4.process_mega_moe_weights(NS(), mma_type="fp8xmxfp4", with_bias=False)
        with (
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            self.assertRaisesRegex(ValueError, "W4A8.*enable-eplb"),
        ):
            config.validate_resolved_model(args(enable_eplb=True), checkpoint)
        for mma in ("mxf4xmxf4", "bf16xmxfp4"):
            mxfp4.validate_mega_moe_eplb(mma, True)

    def test_block_fp8_deepep_runner_receives_deepgemm_quant_info(self):
        """DeepEP and Mooncake BLOCK checkpoints pass DeepGEMM quant info, not Triton."""
        from compressed_tensors.quantization import QuantizationStrategy

        from sglang.srt.hardware_backend.sail.moe.deepgemm_ep import (
            SailDeepGemmEpRunnerCore,
        )
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

        for a2a, configured_backend in (
            (MoeA2ABackend.DEEPEP, MoeRunnerBackend.AUTO),
            (MoeA2ABackend.MOONCAKE, MoeRunnerBackend.AUTO),
            (MoeA2ABackend.DEEPEP, MoeRunnerBackend.FLASHINFER_TRTLLM),
            (MoeA2ABackend.MOONCAKE, MoeRunnerBackend.FLASHINFER_TRTLLM),
            (MoeA2ABackend.NONE, MoeRunnerBackend.DEEP_GEMM),
        ):
            layer = NS(
                w13_weight=torch.ones(1, 256, 128).to(torch.float8_e4m3fn),
                w2_weight=torch.ones(1, 128, 128).to(torch.float8_e4m3fn),
                w13_weight_scale=torch.ones(1, 2, 1),
                w2_weight_scale=torch.ones(1, 1, 1),
            )
            with (
                self.subTest(a2a=a2a),
                get_flags().moe.override(
                    a2a_backend=a2a, runner_backend=configured_backend
                ),
                patch.object(fp8_scheme, "_is_sail", True),
                patch.object(fp8_scheme, "_is_xpu", False),
                patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(
                    fp8_scheme,
                    "MoeRunner",
                    side_effect=lambda backend, cfg: NS(
                        runner_backend=backend, run=lambda dispatch, info: info
                    ),
                ),
            ):
                scheme = make_compressed_fp8_moe_scheme(
                    weight_quant=NS(
                        strategy=QuantizationStrategy.BLOCK,
                        block_structure=[128, 128],
                        dynamic=False,
                    ),
                    input_quant=NS(strategy=QuantizationStrategy.TOKEN, dynamic=True),
                )
                self.assertIs(type(scheme), fp8_scheme.CompressedTensorsW8A8Fp8MoE)
                scheme.create_moe_runner(layer, NS())
                info = scheme.apply_weights(layer, NS(hidden_states=torch.ones(1, 128)))
            self.assertIsInstance(info, DeepGemmMoeQuantInfo)
            self.assertTrue(scheme.runner.runner_backend.is_deep_gemm())
            self.assertFalse(scheme.use_flashinfer_trtllm)
            self.assertEqual(info.block_shape, [128, 128])
            self.assertIs(info.w13_scale, layer.w13_weight_scale)
            self.assertIs(info.w2_scale, layer.w2_weight_scale)
            self.assertFalse(info.per_channel_quant)
            self.assertIsNone(SailDeepGemmEpRunnerCore._sail_quant_family(NS(), info))

    def test_glm_mxfp4_startup_budget_is_sail_only(self):
        self.dg.fp4_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        for arch in ("GlmMoeDsaForCausalLM", "Glm5NextForConditionalGeneration"):
            cfg = args(disaggregation_mode="prefill", chunked_prefill_size=65)
            checkpoint = model(arch)
            with (
                self.subTest(arch=arch),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(hook, "model_config_of", return_value=checkpoint),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            ):
                with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                with (
                    override_platform(is_sail=False),
                    patch.object(hook, "validate_mega_moe_token_budget") as validate,
                ):
                    hook.validate_mega_moe_token_budget_for_model(None)
                    validate.assert_not_called()
                cfg.chunked_prefill_size = 64
                cfg.cuda_graph_config.prefill = NS(backend="full", max_bs=64, bs=[128])
                with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.pp_size, cfg.enable_dynamic_chunking = 2, True
                with self.assertRaisesRegex(ValueError, "dynamic chunking"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.disaggregation_mode = "decode"
                hook.validate_mega_moe_token_budget_for_model(None)

    def test_packed_mxfp4_eager_budget_covers_automatic_and_speculative_batches(self):
        from sglang.srt.configs.model_config import KIMI_K3_ARCHS

        self.dg.fp4_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        mixed = model("DeepseekV4ForCausalLM", method="fp8")
        mixed.is_fp4_experts = True
        for checkpoint in (
            model("GlmMoeDsaForCausalLM"),
            model("Glm5NextForConditionalGeneration"),
            model("DeepseekV4ForCausalLM"),
            mixed,
            *(model(arch) for arch in KIMI_K3_ARCHS),
        ):
            cfg = args(max_running_requests=65)
            with (
                self.subTest(
                    arch=checkpoint.hf_config.architectures[0],
                    method=checkpoint.quantization,
                ),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(hook, "model_config_of", return_value=checkpoint),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            ):
                with self.assertRaisesRegex(ValueError, "rows on one rank = 65"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.max_running_requests = 64
                hook.validate_mega_moe_token_budget_for_model(None)
                cfg.max_running_requests = None
                with self.assertRaisesRegex(ValueError, "4096 .*automatic"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.max_running_requests = 32
                cfg.speculative_algorithm = "EAGLE"
                cfg.speculative_num_draft_tokens = 2
                cfg.speculative_eagle_topk = 4
                with self.assertRaisesRegex(ValueError, "rows on one rank = 128"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.attn_dp_size = cfg.tp_size = 2
                hook.validate_mega_moe_token_budget_for_model(None)

    def test_kimi_packed_experts_require_capacity_for_eager_and_prefill(self):
        """K3 has no unpacked fallback even for batches outside graph buckets."""
        from sglang.srt.configs.model_config import KIMI_K3_ARCHS

        self.dg.fp4_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        for arch in KIMI_K3_ARCHS:
            cfg = args(max_running_requests=65)
            with (
                self.subTest(arch=arch),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(hook, "model_config_of", return_value=model(arch)),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            ):
                with self.assertRaisesRegex(ValueError, "decode / verify"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.disaggregation_mode = "prefill"
                cfg.max_prefill_tokens = 65
                with self.assertRaisesRegex(ValueError, "largest prefill forward"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.ep_size = cfg.tp_size = 2
                cfg.disable_attn_tp_gather = False
                hook.validate_mega_moe_token_budget_for_model(None)
                cfg.disable_attn_tp_gather = True
                with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                    hook.validate_mega_moe_token_budget_for_model(None)

    def test_dp_selector_counts_local_sp_rows_only_without_cp(self):
        from sglang.srt.runtime_context import get_parallel

        moe = NS(
            moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            experts=self.experts("int8xint8"),
        )
        parallel = get_parallel()
        parallel.attn_dp_size = parallel.attn_tp_size = 2
        x = torch.empty(64, 32)
        with (
            patch.object(sail, "_device_sm", 80),
            patch.object(sail, "get_is_capture_mode", return_value=False),
            patch.object(sail, "_log_mega_moe_hit"),
            patch.object(sail, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                sail, "get_dp_global_num_tokens", return_value=[0, 128]
            ) as rows,
        ):
            self.assertTrue(sail.should_use_mega_moe(moe, x))
            for counts, cp in (([0, 129], 1), ([65], 1), ([0, 65], 2)):
                rows.return_value = counts
                parallel.attn_cp_size = cp
                with self.assertRaisesRegex(RuntimeError, "65 tokens"):
                    sail.should_use_mega_moe(moe, x)

    def test_int8_sm_budget_and_dispatch_are_isolated(self):
        experts = self.experts("int8xint8")
        self.dg.int8_int8_mega_moe = Mock(side_effect=lambda y, *a, **kw: y.zero_())
        with patch.object(sail, "_device_sm", 80):
            with self.assertRaisesRegex(RuntimeError, "no unpacked fallback"):
                self.run_experts(experts, 65)
            self.dg.mega_moe_pre_dispatch.assert_not_called()
            for tokens in (2, 0):
                result = self.run_experts(experts, tokens, routed_scaling_factor=2.0)
                self.assertEqual(result.shape, (tokens, 256))
                call = self.dg.int8_int8_mega_moe.call_args
                self.assertEqual(call.args[0].shape, (max(tokens, 1), 256))
                self.assertNotEqual(call.args[0].data_ptr(), 0)
                self.assertIs(call.args[1][0], experts.w13_weight)
                self.assertIs(call.args[2][1], experts.w2_weight_scale)
                self.assertEqual(
                    self.dg.mega_moe_pre_dispatch.call_args.kwargs["mma_type"],
                    "int8xint8",
                )
                self.assertEqual(
                    self.dg.mega_moe_pre_dispatch.call_args.kwargs["group_size"], 0
                )
                torch.testing.assert_close(
                    self.dg.mega_moe_pre_dispatch.call_args.args[2],
                    torch.full((tokens, 2), 2.0),
                )
        self.dg.get_num_sms.assert_not_called()
        self.dg.set_num_sms.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "supported SM"):
            self.run_experts(experts)

    def test_int8_minimax_graph_masks_and_activation(self):
        experts = self.experts("int8xint8")
        experts.moe_runner_config = NS(gemm1_alpha=1.702)
        batch = NS(moe_num_token_non_padded=lambda: torch.tensor(1))
        x = torch.ones(2, 256, dtype=torch.bfloat16)
        x[1].fill_(float("nan"))
        x, live = sail.prepare_mega_moe_input(experts, x, batch)
        ids, weights = sail.mask_routes(
            torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2), live
        )
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue(torch.all(ids[1] == -1))
        self.assertEqual(weights[1].count_nonzero().item(), 0)
        self.dg.int8_int8_mega_moe = Mock(side_effect=lambda y, *a, **kw: y.fill_(1))
        with patch.object(sail, "_device_sm", 80):
            y = sail.run_mega_routed_experts(
                experts,
                x,
                ids,
                weights,
                hidden_size=256,
                intermediate_size=128,
                top_k=2,
                num_tokens=2,
                activation="swigluoai",
                activation_clamp=7.0,
            )
        sail.mask_output_(y, live)
        self.assertEqual(y[1].count_nonzero().item(), 0)
        call = self.dg.int8_int8_mega_moe.call_args
        self.assertEqual(call.kwargs["activation"], "swiglu_oai")
        self.assertEqual(call.kwargs["activation_alpha"], 1.702)
        self.assertEqual(call.kwargs["activation_clamp"], 7.0)

    def test_int8_pack_owning_parameters_and_loading_guards(self):
        layer = torch.nn.Module()
        layer._mega_moe_weights_built = False
        for name, shape, dtype in (
            ("w13_weight", (2, 8, 8), torch.int8),
            ("w2_weight", (2, 8, 4), torch.int8),
            ("w13_weight_scale", (2, 8, 1), torch.float32),
            ("w2_weight_scale", (2, 8, 1), torch.float32),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False),
            )
        parameter = layer.w13_weight
        self.dg.transform_weights_for_mega_moe = Mock(side_effect=lambda a, b: (a, b))
        with patch(
            "sglang.srt.runtime_context.get_model", return_value=NS(load_format="auto")
        ):
            with self.assertRaisesRegex(ValueError, "loader"):
                int8.process_weights_after_loading(layer)
            self.dg.transform_weights_for_mega_moe.assert_not_called()
        with patch(
            "sglang.srt.runtime_context.get_model", return_value=NS(load_format="dummy")
        ):
            int8.process_weights_after_loading(layer)
            int8.process_weights_after_loading(layer)
        self.dg.transform_weights_for_mega_moe.assert_called_once()
        self.assertIs(layer.w13_weight, parameter)
        self.assertEqual(layer.w13_weight_scale.shape, (2, 8))
        self.assertIn("cannot be exported", layer._weight_export_error)
        self.assertIn("Online weight updates", layer._derived_weight_cache_error)
        with self.assertRaisesRegex(RuntimeError, "reload"):
            int8.restore_weights_before_loading(layer)
        with (
            patch.object(int8, "selected", return_value=True),
            patch("sglang.srt.layers.quantization.w8a8_int8._is_sail", True),
        ):
            method = W8A8Int8Config({}).get_quant_method(
                Mock(spec=FusedMoE), "model.layers.0.mlp.experts"
            )
            method.create_moe_runner(layer, NS())
            self.assertIsNone(method.get_moe_runner_backend(layer))
            with self.assertRaisesRegex(RuntimeError, "MegaMoE path"):
                method.apply(layer, None)

    def test_int8_checkpoint_shard_validation_and_completeness(self):
        from sglang.srt.hardware_backend.sail.quantization.int8_mega_moe import (
            SailInt8MegaMoEMethod,
        )

        # The loader for logical expert 1 populates both local replicas.
        # Expert 0 lives on a peer. A missing source for it is legal here.
        layer = torch.nn.Module()
        layer._mega_moe_weights_built = False
        layer.layer_id, layer.num_global_routed_experts = 0, 3
        layer.moe_tp_size, layer.num_fused_shared_experts = 1, 0
        layer.uses_expert_location, layer.is_draft = True, False
        layer._weight_loader_expert_ids = lambda param, i: iter(
            (0, 1) if i == 1 else ()
        )
        load = Mock()
        method = SailInt8MegaMoEMethod(W8A8Int8Config({}))
        for hidden, width in ((1024, 256), (2049, 256), (2048, 128)):
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                method.create_weights(
                    layer, 2, hidden, width, torch.bfloat16, weight_loader=load
                )
        method.create_weights(layer, 2, 2048, 256, torch.bfloat16, weight_loader=load)
        self.assertEqual(layer._mega_moe_mma_type, "int8xint8")
        tracker = layer.w13_weight.weight_loader
        with self.assertRaisesRegex(ValueError, "INT8 weight"):
            tracker(layer.w13_weight, torch.ones(256, 2048), "gate", "w1", 1)
        with self.assertRaisesRegex(ValueError, "channel scale"):
            tracker(layer.w13_weight_scale, torch.ones(1), "scale", "w1", 1)
        load.assert_not_called()
        for shard in ("w1", "w3", "w2"):
            shape = (2048, 256) if shard == "w2" else (256, 2048)
            name = "w2_weight" if shard == "w2" else "w13_weight"
            weight = getattr(layer, name)
            weight.weight_loader(
                weight, torch.ones(shape, dtype=torch.int8), name, shard, 1
            )
            scale = getattr(layer, name + "_scale")
            if shard == "w2":
                load.side_effect = RuntimeError("copy failed")
                with self.assertRaisesRegex(RuntimeError, "copy failed"):
                    tracker(scale, torch.ones(shape[0]), name + "_scale", shard, 1)
                load.side_effect = None
                self.assertNotIn((1, "w2", True), tracker.loaded)
            scale.weight_loader(scale, torch.ones(shape[0]), name + "_scale", shard, 1)
            self.assertEqual(load.call_args.args[1].shape, (shape[0], 1))
        self.dg.transform_weights_for_mega_moe = Mock(side_effect=lambda a, b: (a, b))
        with patch(
            "sglang.srt.runtime_context.get_model", return_value=NS(load_format="auto")
        ):
            method.process_weights_after_loading(layer)
        self.assertTrue(layer._mega_moe_weights_built)
        self.assertFalse(tracker.loaded)
        self.dg.transform_weights_for_mega_moe.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "reload"):
            tracker(
                layer.w2_weight,
                torch.ones(2048, 256, dtype=torch.int8),
                "w2_weight",
                "w2",
                1,
            )

    def test_int8_draft_shards_with_target_redundancy(self):
        from sglang.srt.hardware_backend.sail.quantization import int8_mega_moe

        shards = {
            (expert, shard, scale)
            for expert in range(2)
            for shard in ("w1", "w3", "w2")
            for scale in (False, True)
        }
        # NextN omits the target's redundant expert in V4, retains it in GLM.
        # DSpark has its own count independent of the target config.
        for algorithm, slots, target in (
            ("EAGLE", 2, 2),
            ("EAGLE", 3, 2),
            ("DSPARK", 2, 4),
        ):
            layer = torch.nn.Module()
            layer.layer_id = 0
            layer.is_draft = True
            layer.uses_expert_location = False
            layer._mega_moe_weights_built = False
            layer.num_global_routed_experts = slots
            layer.moe_tp_size, layer.num_fused_shared_experts = 1, 0
            layer._weight_loader_expert_ids = lambda param, i: iter((i,))
            with (
                self.subTest(algorithm=algorithm, slots=slots),
                patch.object(
                    int8_mega_moe,
                    "get_spec",
                    return_value=NS(speculative_algorithm=algorithm),
                ),
                patch.object(
                    int8_mega_moe,
                    "process_model_config",
                    return_value=NS(hf_text_config=NS(n_routed_experts=target)),
                ),
            ):
                method = int8_mega_moe.SailInt8MegaMoEMethod(W8A8Int8Config({}))
                method.create_weights(
                    layer, slots, 2048, 256, torch.bfloat16, weight_loader=Mock()
                )
                tracker = layer.w13_weight.weight_loader
                tracker.loaded.update(shards - {(1, "w2", True)})
                with self.assertRaisesRegex(ValueError, "expert 1, w2 channel scale"):
                    tracker.finish()
                self.assertFalse(tracker.loaded)
                tracker.loaded.update(shards)
                method.restore_weights_before_loading(layer)
                self.assertFalse(tracker.loaded)
                with self.assertRaisesRegex(ValueError, "expert 0, w1 weight"):
                    tracker.finish()
                tracker.loaded.update(shards)
                tracker.finish()
                self.assertFalse(tracker.loaded)

    def test_int8_nextn_mappings_and_forced_shared_experts(self):
        from sglang.srt.layers.moe.utils import resolve_shared_experts_config
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN

        model_cls = GlmMoeDsaForCausalLMNextN
        owner = NS(_map_mtp_ckpt_name=model_cls._map_mtp_ckpt_name)
        for depth, index in ((1, 0), (78, 78)):
            prefix = f"model.layers.{index}"
            ignored = [
                f"{prefix}.eh_proj",
                f"{prefix}.mlp.gate",
                "model.layers.61.mlp.gate",
            ]
            quant = W8A8Int8Config({"ignore": ignored.copy()})
            cfg = NS(num_hidden_layers=depth)
            with override_platform(device_sm=80):
                draft = model_cls._resolve_nextn_quant_config(owner, cfg, quant)
                self.assertEqual(quant.ignore, ignored)
                self.assertEqual(
                    draft.ignore,
                    ["model.eh_proj", "model.decoder.mlp.gate", ignored[-1]],
                )
                with patch(
                    "sglang.srt.layers.moe.utils.get_exec",
                    return_value=NS(
                        moe=NS(
                            disable_shared_experts_fusion=False,
                            enforce_shared_experts_fusion=True,
                        )
                    ),
                ):
                    layout = resolve_shared_experts_config(model_cls, cfg, quant)
                self.assertTrue(layout.fusion_disabled)
                self.assertEqual(layout.num_fused_shared_experts, 0)
            self.assertIs(
                model_cls._resolve_nextn_quant_config(owner, cfg, quant), quant
            )

    def test_int8_draft_uses_resolved_backend_and_own_checkpoint(self):
        from sglang.srt.configs import model_execution

        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        cfg = args(
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="megamoe",
            enable_single_batch_overlap=True,
            enable_two_batch_overlap=False,
            load_format="sharded_state",
            quantization="fp8",
            disaggregation_mode="prefill",
        )
        checkpoint = model("GlmMoeDsaForCausalLMNextN", method="w8a8_int8")
        checkpoint.hf_config.model_type = "other"
        checkpoint.model_path = "/draft"
        runner = NS(
            model_role=model_execution.ModelRole.DRAFT,
            server_args=cfg,
            model_config=checkpoint,
            draft_load_format="safetensors",
        )
        backends = NS(a2a_backend=MoeA2ABackend.NONE)
        with (
            override_platform(device_sm=80),
            patch.object(
                model_execution,
                "model_execution_config",
                return_value=NS(moe_backends=backends),
            ) as entry,
        ):
            # A stray speculative flag must not affect a target, or a multi-layer
            # draft whose resolved backend is inherited from that target.
            hook.check_mega_moe_compat(cfg)
            hook.validate_mega_moe_token_budget_for_model(cfg)
            entry.assert_not_called()
            cfg.speculative_algorithm = "EAGLE"
            hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            entry.assert_called_once_with(model_execution.ModelRole.DRAFT)
            backends.a2a_backend = MoeA2ABackend.MEGAMOE
            with self.assertRaisesRegex(ValueError, "overlap"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            cfg.enable_single_batch_overlap = False
            hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            runner.draft_load_format = None
            with self.assertRaisesRegex(ValueError, "postprocessed sharded"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            cfg.load_format = "auto"
            for fmt in ("presharded", "sharded_state"):
                runner.draft_load_format = fmt
                with self.assertRaisesRegex(ValueError, "postprocessed sharded"):
                    hook.validate_mega_moe_token_budget_for_model(
                        cfg, draft_runner=runner
                    )
            runner.draft_load_format = "auto"
            checkpoint.model_path = "instance://draft"
            with self.assertRaisesRegex(ValueError, "remote instance"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            checkpoint.model_path = "/draft"
            cfg.max_prefill_tokens = 65
            with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            checkpoint.quantization = "fp8"
            with self.assertRaisesRegex(ValueError, "w8a8_int8"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            checkpoint.quantization = "w8a8_int8"
            checkpoint.hf_config.architectures = ["DeepseekV3ForCausalLMNextN"]
            with self.assertRaisesRegex(ValueError, "PPU SM80 requires"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            # MiniMax DSpark retains the target's num_local_experts even
            # though configure_minimax_m3_dspark forces a dense FFN.
            checkpoint.hf_text_config.moe_layer_freq = [0]
            for arch in ("Step5MTP", "DSparkMiniMaxDraftModel"):
                checkpoint.hf_config.architectures = [arch]
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            checkpoint.hf_config.architectures = ["DeepseekV4ForCausalLMDSpark"]
            checkpoint.hf_config.model_type = "deepseek_v41"
            with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            checkpoint.hf_config.architectures = ["LlamaForCausalLM"]
            checkpoint.hf_text_config = NS()
            hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)

    def test_w4a8_requires_original_weights_for_inverse_scales(self):
        """Tensor-only shards cannot restore the two bank-specific inverse scales."""
        self.dg.fp8_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_w4a8_mega_moe = Mock()
        cfg = args()
        with (
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(
                hook, "model_config_of", return_value=model("Qwen3MoeForCausalLM")
            ),
        ):
            hook.validate_mega_moe_token_budget_for_model(None)
            for fmt in ("sharded_state", "presharded"):
                cfg.load_format = fmt
                with (
                    self.subTest(fmt=fmt),
                    self.assertRaisesRegex(ValueError, "inverse scales"),
                ):
                    hook.validate_mega_moe_token_budget_for_model(None)

    def test_packed_draft_only_mxfp4_checks_its_own_capacity(self):
        from sglang.srt.configs import model_execution

        self.dg.fp4_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        cfg = args(
            moe_a2a_backend="none",
            speculative_algorithm="EAGLE",
            speculative_moe_a2a_backend="megamoe",
            enable_single_batch_overlap=False,
            enable_two_batch_overlap=False,
            disaggregation_mode="prefill",
            chunked_prefill_size=65,
        )
        runner = NS(
            model_role=model_execution.ModelRole.DRAFT,
            server_args=cfg,
            model_config=model("GlmMoeDsaForCausalLMNextN", method="mxfp4"),
            draft_load_format="safetensors",
        )
        runner.model_config.model_path = "/draft"
        with (
            override_platform(device_sm=89),
            patch.object(
                model_execution,
                "model_execution_config",
                return_value=NS(moe_backends=NS(a2a_backend=MoeA2ABackend.MEGAMOE)),
            ),
        ):
            hook.validate_mega_moe_token_budget_for_model(cfg)
            with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            cfg.chunked_prefill_size = 64
            hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            from sglang.srt.runtime_context import get_parallel

            with (
                patch.object(get_parallel(), "moe_tp_size", 2),
                self.assertRaisesRegex(ValueError, "unsharded expert"),
            ):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)
            runner.draft_load_format = "remote_instance"
            with self.assertRaisesRegex(ValueError, "remote instance"):
                hook.validate_mega_moe_token_budget_for_model(cfg, draft_runner=runner)

    def test_glm5_nextn_draft_uses_its_own_fp8_scheme_and_graph_policy(self):
        """A routed NextN bank needs the FP8 API even when the target is not packed."""
        from sglang.srt.configs import model_execution
        from sglang.srt.runtime_context import get_parallel

        self.fp8_apis()
        cfg = args(
            moe_a2a_backend="none",
            enable_single_batch_overlap=False,
            enable_two_batch_overlap=False,
        )
        draft = model("Glm5NextForConditionalGenerationNextN", quant_config())
        draft.model_path = "/draft"
        runner = NS(
            model_config=draft,
            model_role=model_execution.ModelRole.DRAFT,
            draft_load_format="auto",
            server_args=cfg,
        )
        with patch.object(
            model_execution,
            "model_execution_config",
            return_value=NS(moe_backends=NS(a2a_backend=MoeA2ABackend.MEGAMOE)),
        ):
            config.validate_draft_mega_moe(runner)
            cfg.cuda_graph_config.decode.backend = "full"
            with self.assertRaisesRegex(ValueError, "disable-cuda-graph"):
                config.validate_draft_mega_moe(runner)
            self.assertEqual(config.presharded_layout(draft), "fp8xfp8")
            draft.hf_text_config.quantization_config = {"ignore": ["model.layers.1.*"]}
            draft.quantization = None
            config.validate_draft_mega_moe(runner)
            self.assertEqual(config.presharded_layout(draft), "bf16")
            with (
                patch.object(get_parallel(), "moe_ep_size", 2),
                self.assertRaisesRegex(ValueError, "unquantized GLM5"),
            ):
                config.validate_draft_mega_moe(runner)

    def test_draft_fp8_runner_keeps_its_own_architecture(self):
        """The outer model must not control a draft's scheme or activation."""
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader import loader

        self.fp8_apis()
        draft = model(fp8.GLM5_NEXTN_ARCH, quant_config())

        def build(**kwargs):
            with self.scheme(arch="DeepseekV3ForCausalLM") as method:
                return method

        with (
            patch.object(loader, "get_model_architecture", return_value=(build, None)),
            patch.object(loader, "check_stage_producers"),
        ):
            method = loader._initialize_model(draft, LoadConfig())
        runner = NS(
            is_gated=True,
            apply_router_weight_on_input=False,
            no_combine=False,
            activation="gelu",
        )
        with self.assertRaisesRegex(ValueError, "activation"):
            method.create_moe_runner(NS(), runner)
        runner.activation = "silu"
        method.create_moe_runner(NS(), runner)
        self.assertTrue(method.use_ppu_mega_moe)
        with self.assertRaisesRegex(ValueError, "no ordinary-runner fallback"):
            with self.scheme(arch="DeepseekV3ForCausalLM"):
                pass

    def test_int8_admission_for_draft_models_and_loading_modes(self):
        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        cfg = args(disaggregation_mode="prefill")
        with (
            override_platform(device_sm=80),
            patch.object(hook, "resolving_view", return_value=cfg),
        ):
            for arch in (
                "GlmMoeDsaForCausalLM",
                "GlmMoeDsaForCausalLMNextN",
                "Glm5NextForConditionalGeneration",
                "Glm5NextForConditionalGenerationNextN",
                "MiniMaxM3SparseForCausalLM",
                "MiniMaxM3SparseForConditionalGeneration",
            ):
                checkpoint = model(arch, method="w8a8_int8")
                checkpoint.hf_config.model_type = "other"
                with (
                    self.subTest(arch=arch),
                    patch.object(hook, "model_config_of", return_value=checkpoint),
                ):
                    cfg.max_prefill_tokens = 64
                    hook.validate_mega_moe_token_budget_for_model(None)
                    cfg.max_prefill_tokens = 65
                    with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                        hook.validate_mega_moe_token_budget_for_model(None)
            cfg.pp_size, cfg.enable_dynamic_chunking = 2, True
            with self.assertRaisesRegex(ValueError, "dynamic chunking"):
                config.resolve_token_budget(cfg, checkpoint, None)
            cfg.moe_a2a_backend = cfg.speculative_moe_a2a_backend = "none"
            hook.validate_mega_moe_token_budget_for_model(None)

    def test_int8_interleave_and_dp_row_bounds(self):
        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        cfg = args(
            disaggregation_mode="prefill",
            tp_size=8,
            enable_prefill_cp=True,
            attn_cp_size=8,
            cp_strategy="interleave",
            max_prefill_tokens=513,
        )
        checkpoint = model("GlmMoeDsaForCausalLM", method="w8a8_int8")
        with (
            override_platform(device_sm=80),
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(hook, "model_config_of", return_value=checkpoint),
        ):
            with self.assertRaisesRegex(ValueError, "required_per_rank=72"):
                hook.validate_mega_moe_token_budget_for_model(None)
            cfg.enable_prefill_cp, cfg.attn_cp_size, cfg.attn_dp_size = False, 1, 4
            cfg.max_prefill_tokens = 128
            hook.validate_mega_moe_token_budget_for_model(None)
            cfg.cuda_graph_config.prefill = NS(backend="full", max_bs=129, bs=[129])
            with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                hook.validate_mega_moe_token_budget_for_model(None)
            cfg.disaggregation_mode = "decode"
            cfg.max_running_requests = 64
            cfg.speculative_algorithm, cfg.speculative_adaptive = "EAGLE", True
            with patch(
                "sglang.srt.arg_groups.overrides.max_speculative_num_draft_tokens",
                return_value=5,
            ):
                with self.assertRaisesRegex(ValueError, "rows on one rank = 80"):
                    hook.validate_mega_moe_token_budget_for_model(None)

    def test_int8_exclusions_follow_glm_weight_names_only_on_sail(self):
        from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration

        mapper = Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        projection = "layers.1.mlp.shared_experts.gate_proj"
        names = [f"model.language_model.{projection}", f"model.{projection}"]
        checkpoint = {"ignore": names.copy()}
        for is_sail in (True, False):
            with (
                self.subTest(is_sail=is_sail),
                patch("sglang.srt.layers.quantization.w8a8_int8._is_sail", is_sail),
            ):
                quant = W8A8Int8Config(checkpoint)
                quant.apply_weight_name_mapper(mapper)
                self.assertEqual(quant.ignore, [names[1]] if is_sail else names)
                self.assertEqual(quant.quant_description["ignore"], quant.ignore)
                self.assertEqual(checkpoint["ignore"], names)

    def test_int8_shared_fusion_respects_projection_ignore_and_nextn(self):
        prefix = "model.layers.1.mlp.shared_experts"
        text = NS(num_hidden_layers=1, num_nextn_predict_layers=1)
        with (
            patch("sglang.srt.layers.quantization.w8a8_int8._is_sail", True),
            patch(
                "sglang.srt.runtime_context.process_model_config",
                return_value=NS(hf_text_config=text),
            ),
        ):
            self.assertTrue(W8A8Int8Config({}).can_fuse_shared_expert())
            for ignore in (
                prefix,
                f"{prefix}.gate_proj",
                r"re:.*\.shared_experts\.down_proj$",
            ):
                quant = W8A8Int8Config({"ignore": [ignore]})
                self.assertFalse(quant.can_fuse_shared_expert())
            text.num_nextn_predict_layers = 0
            self.assertTrue(
                W8A8Int8Config({"ignore": [prefix]}).can_fuse_shared_expert()
            )

    def test_int8_layout_skips_fp4_probe_for_resolved_quantization(self):
        for quant, expert_dtype in (("w8a8_int8", ""), (None, "INT8"), ("fp8", "int8")):
            with self.subTest(quant=quant, expert_dtype=expert_dtype):
                layout, events = self._load_dsv4_layout(True, 80, quant, expert_dtype)
                self.assertFalse(layout.is_fp4_experts)
                self.assertEqual(events, ["resolve"])
        for routed, expected in (("mxfp4", True), ("fp8", False)):
            layout, events = self._load_dsv4_layout(
                False, 90, "w8a8_int8", "int8", routed
            )
            self.assertEqual(layout.is_fp4_experts, expected)
            self.assertEqual(events, ["resolve"])

    def test_packed_experts_reject_lora_before_initializing_wrapper(self):
        # The target pool governs hot loads, including PEFT projection aliases.
        cfg = args(enable_lora=True)
        for arch, method in (
            ("GlmMoeDsaForCausalLM", "w8a8_int8"),
            ("DeepseekV4ForCausalLM", "fp8"),
            ("Glm5NextForConditionalGeneration", "mxfp4"),
            ("MiniMaxM3SparseForCausalLM", "compressed-tensors"),
            ("Step5ForCausalLM", "mxfp4"),
        ):
            with (
                self.subTest(arch=arch),
                patch.object(
                    hook, "model_config_of", return_value=model(arch, method=method)
                ),
            ):
                for targets in (
                    {"experts"},
                    {"mlp.experts"},
                    {"all"},
                    {"gate_proj", "down_proj"},
                    {"up_proj", "down_proj"},
                ):
                    cfg.lora_target_modules = targets
                    with self.assertRaisesRegex(ValueError, "routed-expert LoRA"):
                        hook.validate_mega_moe_token_budget_for_model(cfg)
                cfg.moe_a2a_backend = "none"
                hook.validate_mega_moe_token_budget_for_model(cfg)
                cfg.moe_a2a_backend = "megamoe"

    def test_lora_uses_preloaded_adapter_union_and_explicit_pool(self):
        import json
        import tempfile

        self.dg.fp4_fp4_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        cfg = args()
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for index, targets in enumerate(
                (["q_proj", "v_proj"], ["gate_proj"], ["down_proj"], "all-linear")
            ):
                path = Path(temp) / str(index)
                path.mkdir()
                (path / "adapter_config.json").write_text(
                    json.dumps({"target_modules": targets})
                )
                paths.append(str(path))
            checkpoint = model()
            with patch.object(hook, "model_config_of", return_value=checkpoint):
                for adapters in (paths[:3], paths[-1:]):
                    cfg.lora_paths = adapters
                    with (
                        self.subTest(adapters=adapters),
                        self.assertRaisesRegex(ValueError, "LoRA"),
                    ):
                        hook.validate_mega_moe_token_budget_for_model(cfg)
                cfg.lora_paths = {"attention": paths[0]}
                cfg.max_running_requests = 65
                # Attention-only adapters pass LoRA admission and reach capacity checks.
                with self.assertRaisesRegex(ValueError, "rows on one rank = 65"):
                    hook.validate_mega_moe_token_budget_for_model(cfg)
                cfg.lora_target_modules = {"q_proj", "v_proj"}
                cfg.max_running_requests = 64
                hook.validate_mega_moe_token_budget_for_model(cfg)

    def test_startup_resolves_real_expert_targets_and_ignores(self):
        self.assertTrue(
            config.channelwise_fp8_routed_experts(model(quant=quant_config()))
        )
        with self.assertRaisesRegex(ValueError, "matching target"):
            config.channelwise_fp8_routed_experts(
                model(quant=quant_config(targets=["re:.*self_attn.*"]))
            )
        for ignored in ("re:.*experts.*", "re:.*experts.*down_proj$"):
            with self.assertRaisesRegex(ValueError, "quantized experts|multiple"):
                config.channelwise_fp8_routed_experts(
                    model(quant=quant_config(ignore=[ignored]))
                )
        tensor_config = quant_config()
        tensor_config["config_groups"]["group_0"]["weights"]["strategy"] = "tensor"
        with self.assertRaisesRegex(ValueError, "channelwise FP8"):
            config.channelwise_fp8_routed_experts(model(quant=tensor_config))

    def test_startup_uses_loader_quantization_metadata(self):
        self.fp8_apis()
        checkpoint = model("MiniMaxM3SparseForConditionalGeneration")
        checkpoint.quantization = "compressed-tensors"
        with self.assertRaisesRegex(ValueError, "quantization metadata"):
            config.validate_resolved_model(args(), checkpoint)

        # The top-level cache misses both multimodal and legacy metadata.
        checkpoint.hf_config.compression_config = quant_config()
        self.assertEqual(
            config.validate_resolved_model(args(), checkpoint), (False, True)
        )
        checkpoint.hf_config.compression_config = quant_config(
            ignore=["re:.*experts.*"]
        )
        text = PretrainedConfig()
        text.quantization_config = quant_config()
        checkpoint.hf_config.text_config = text
        self.assertEqual(
            config.validate_resolved_model(args(), checkpoint), (False, True)
        )
        checkpoint.hf_config.quantization_config = quant_config(
            ignore=["re:.*experts.*"]
        )
        with self.assertRaisesRegex(ValueError, "quantized experts"):
            config.validate_resolved_model(args(), checkpoint)

    def test_startup_uses_resolved_quantization_for_expert_packing(self):
        """A compatible CLI override can change the loader without changing HF metadata."""
        self.fp8_apis()
        for arch in fp8.CHANNELWISE_FP8_ARCHS:
            with self.subTest(arch=arch, case="normalized"):
                quant = quant_config()
                quant["quant_method"] = "Compressed-Tensors"
                checkpoint = model(arch, quant)
                self.assertEqual(
                    config.validate_resolved_model(args(), checkpoint), (False, True)
                )
                cfg = args()
                cfg.cuda_graph_config.decode.backend = "full"
                with self.assertRaisesRegex(ValueError, "disable-cuda-graph"):
                    config.validate_resolved_model(cfg, checkpoint)
            mixed = model(arch, method="fp8")
            mixed.is_fp4_experts = True
            self.assertFalse(config.channelwise_fp8_routed_experts(mixed))
            self.assertFalse(
                config.channelwise_fp8_routed_experts(model(arch, method="mxfp4"))
            )
            for method in ("w8a8_fp8", "w8a8_int8", "fp8"):
                with (
                    self.subTest(arch=arch, method=method),
                    self.assertRaisesRegex(ValueError, method),
                ):
                    config.validate_resolved_model(
                        args(), model(arch, quant_config(), method=method)
                    )

    def test_startup_uses_sparse_layer_names_for_fp8_only_vendor(self):
        self.fp8_apis()
        for arch, prefix, layer in (
            ("MiniMaxM3SparseForCausalLM", "model", 1),
            ("MiniMaxM3SparseForConditionalGeneration", "language_model.model", 1),
            ("Glm5NextForConditionalGeneration", "model", 2),
        ):
            for quant in (
                quant_config(
                    targets=[f"re:^{prefix}[.]layers[.]{layer}[.]mlp[.]experts[.].*"]
                ),
                quant_config(ignore=["re:.*[.]layers[.]0[.]mlp[.]experts[.].*"]),
            ):
                with self.subTest(arch=arch, quant=quant):
                    checkpoint = model(arch, quant)
                    checkpoint.hf_text_config = NS(
                        num_hidden_layers=layer + 1,
                        first_k_dense_replace=1,
                        moe_layer_freq=2 if layer == 2 else [0, 1],
                        n_routed_experts=2,
                        num_local_experts=2,
                    )
                    cfg = args()
                    self.assertEqual(
                        config.validate_resolved_model(cfg, checkpoint), (False, True)
                    )
                    cfg.cuda_graph_config.decode.backend = "full"
                    with self.assertRaisesRegex(ValueError, "disable-cuda-graph"):
                        config.validate_resolved_model(cfg, checkpoint)

    def test_startup_checks_every_sparse_bank_and_routed_expert(self):
        for ignored in (
            "re:.*[.]layers[.]1[.]mlp[.]experts[.].*",
            "re:.*[.]experts[.]1[.].*",
        ):
            checkpoint = model(quant=quant_config(ignore=[ignored]))
            checkpoint.hf_text_config.num_hidden_layers = 2
            with (
                self.subTest(ignored=ignored),
                self.assertRaisesRegex(ValueError, "quantized experts|multiple"),
            ):
                config.validate_resolved_model(args(), checkpoint)

    def test_startup_fp8_eager_and_precision_admission(self):
        self.fp8_apis()
        cfg = args()
        self.assertEqual(
            config.validate_resolved_model(cfg, model(quant=quant_config())),
            (False, True),
        )
        with (
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(
                hook, "model_config_of", return_value=model(quant=quant_config())
            ),
        ):
            hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = None
            with self.assertRaisesRegex(ValueError, "max-running-requests"):
                hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = 64
        for phase in ("decode", "prefill"):
            bad = copy.deepcopy(cfg)
            getattr(bad.cuda_graph_config, phase).backend = "full"
            with self.assertRaisesRegex(ValueError, "disable-cuda-graph"):
                config.validate_resolved_model(bad, model(quant=quant_config()))
        with (
            override_platform(device_sm=90),
            self.assertRaisesRegex(ValueError, "SM89"),
        ):
            config.validate_resolved_model(cfg, model(quant=quant_config()))

    def test_sm89_remote_instance_cannot_initialize_packed_weights(self):
        """The receiver does not run the expert post-load packing pass."""
        for cfg in (
            args(model_path="instance://seed"),
            args(load_format="remote_instance"),
        ):
            with (
                self.subTest(cfg=cfg),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(hook, "model_config_of", return_value=model()),
                self.assertRaisesRegex(ValueError, "remote instance"),
            ):
                hook.validate_mega_moe_token_budget_for_model(None)

    def test_startup_int8_rejects_remote_and_wrong_model(self):
        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        with override_platform(device_sm=80):
            config._validate_loading("auto", "/checkpoint")
            for fmt, path in (
                ("auto", "instance://seed"),
                ("remote_instance", "/checkpoint"),
            ):
                with self.assertRaisesRegex(ValueError, "remote instance"):
                    config._validate_loading(fmt, path)
            good = model("DeepseekV4ForCausalLM", method="w8a8_int8")
            self.assertEqual(
                config.validate_resolved_model(args(), good), (True, False)
            )
            for field, value in (("quantization", "fp8"), ("is_fp4_experts", True)):
                bad = copy.deepcopy(good)
                setattr(bad, field, value)
                with self.assertRaisesRegex(ValueError, "DeepSeek-V4.1"):
                    config.validate_resolved_model(args(), bad)
            good.hf_config.model_type = "deepseek_v4"
            with self.assertRaises(ValueError):
                config.validate_resolved_model(args(), good)

    def test_startup_eager_decode_and_speculative_bounds(self):
        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        self.fp8_apis()
        cfg = args(max_running_requests=128)
        with (
            override_platform(device_sm=80),
            patch.object(hook, "resolving_view", return_value=cfg),
            patch.object(
                hook,
                "model_config_of",
                return_value=model("DeepseekV4ForCausalLM", method="w8a8_int8"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "128"):
                hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = 64
            hook.validate_mega_moe_token_budget_for_model(None)
            cfg.speculative_algorithm = "EAGLE"
            cfg.speculative_num_draft_tokens = 2
            cfg.speculative_eagle_topk = 4
            with self.assertRaisesRegex(ValueError, "256"):
                hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = None
            with self.assertRaisesRegex(ValueError, "max-running-requests"):
                hook.validate_mega_moe_token_budget_for_model(None)
        for arch in fp8.CHANNELWISE_FP8_ARCHS:
            with (
                self.subTest(arch=arch),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(
                    hook, "model_config_of", return_value=model(arch, quant_config())
                ),
                self.assertRaisesRegex(ValueError, "max-running-requests"),
            ):
                hook.validate_mega_moe_token_budget_for_model(None)

    def test_prefill_budget_includes_graphs_max_tokens_cp_and_dp(self):
        self.fp8_apis()
        for arch in fp8.CHANNELWISE_FP8_ARCHS:
            cfg = args(disaggregation_mode="prefill", max_prefill_tokens=128)
            with (
                self.subTest(arch=arch),
                patch.object(hook, "resolving_view", return_value=cfg),
                patch.object(
                    hook, "model_config_of", return_value=model(arch, quant_config())
                ),
            ):
                with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                cfg.enable_prefill_cp, cfg.attn_cp_size = True, 2
                hook.validate_mega_moe_token_budget_for_model(None)
                cfg.enable_prefill_cp, cfg.attn_cp_size = False, 1
                cfg.max_prefill_tokens = 32
                cfg.cuda_graph_config.prefill = NS(backend="full", max_bs=129, bs=[256])
                with self.assertRaisesRegex(ValueError, "disable-cuda-graph"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                with self.assertRaisesRegex(ValueError, "256"):
                    config._validate_prefill(cfg, arch, 64, cover_prefill=True)
                cfg.cuda_graph_config.prefill = NS(backend="disabled", max_bs=0, bs=[])
                cfg.attn_dp_size, cfg.tp_size = 2, 4
                cfg.max_prefill_tokens = 64
                hook.validate_mega_moe_token_budget_for_model(None)
                cfg.max_prefill_tokens = 128
                hook.validate_mega_moe_token_budget_for_model(None)
                cfg.max_prefill_tokens = 129
                with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                    hook.validate_mega_moe_token_budget_for_model(None)

    def test_minimax_and_glm_mask_inputs_routes_shared_output_and_idle(self):
        from sglang.srt.models.minimax_m3 import _get_minimax_m3_moe_cls

        self.stack.enter_context(
            patch(
                "sglang.srt.models.minimax_m3.get_exec",
                return_value=NS(moe=NS(enable_eplb=False)),
            )
        )
        self.fp8_apis()
        experts = self.experts()
        experts._minimax_activation = "swigluoai"
        experts.moe_runner_config = NS(swiglu_limit=10.0, gemm1_alpha=1.7)
        shared_inputs = []

        def shared(x):
            shared_inputs.append(x.clone())
            return torch.ones_like(x)

        topk = Mock(
            return_value=NS(
                topk_ids=torch.zeros(3, 2, dtype=torch.int32),
                topk_weights=torch.ones(3, 2),
            )
        )

        class MiniMaxBlock(_get_minimax_m3_moe_cls()):
            def __init__(self, **attrs):
                torch.nn.Module.__init__(self)
                for key, value in attrs.items():
                    setattr(self, key, value)

        moe = MiniMaxBlock(
            mega_moe_fused_routing=False,
            experts=experts,
            moe_a2a_backend=MoeA2ABackend.MEGAMOE,
            config=NS(
                hidden_size=256,
                intermediate_size=128,
                moe_intermediate_size=128,
                num_experts_per_tok=2,
                swiglu_alpha=1.7,
                swiglu_limit=10.0,
            ),
            alt_stream=None,
            shared_experts=object(),
            _forward_shared_experts=shared,
            _compute_router_logits=lambda x: torch.zeros(x.shape[0], 2),
            topk=topk,
            trtllm_decode_with_mega_moe=False,
            layer_id=0,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
            num_fused_shared_experts=0,
            is_hash=False,
            gate=lambda x, **kw: torch.zeros(x.shape[0], 2),
            routed_scaling_factor_fused_in_topk=False,
            routed_scaling_factor=2.0,
        )
        batch = NS(
            num_token_non_padded=torch.tensor(2),
            moe_num_token_non_padded=lambda: torch.tensor(2),
        )
        x = torch.ones(3, 256, dtype=torch.bfloat16)
        x[2].fill_(float("nan"))
        minimax, next_residual = moe.forward_mega_moe(x, batch)
        self.assertIsNone(next_residual)
        self.assertTrue(torch.isfinite(shared_inputs[-1]).all())
        self.assertEqual(shared_inputs[-1][2].count_nonzero().item(), 0)
        torch.testing.assert_close(minimax[:2], torch.full_like(minimax[:2], 4.25))
        self.assertEqual(minimax[2].count_nonzero().item(), 0)
        staged, ids, weights = self.dg.mega_moe_pre_dispatch.call_args.args[:3]
        self.assertEqual(staged[2].count_nonzero().item(), 0)
        self.assertTrue((ids[2] == -1).all())
        self.assertEqual(weights[2].count_nonzero().item(), 0)
        self.assertEqual(
            self.dg.fp8_fp8_mega_moe.call_args.kwargs["activation_alpha"], 1.7
        )
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
            glm = mega_moe.forward_mega_moe(moe, x, batch)
        torch.testing.assert_close(glm[:2], torch.full_like(glm[:2], 7.5))
        self.assertEqual(glm[2].count_nonzero().item(), 0)
        dispatch = self.dg.mega_moe_pre_dispatch.call_args
        self.assertTrue(torch.all(dispatch.args[1][2] == -1))
        self.assertTrue(torch.all(dispatch.args[2][2] == 0))
        self.assertTrue(torch.isfinite(dispatch.args[0]).all())
        batch.num_token_non_padded = torch.tensor(0)
        idle, next_residual = moe.forward_mega_moe(x[:0], batch)
        self.assertIsNone(next_residual)
        self.assertEqual(idle.shape, (0, 256))
        self.assertEqual(self.dg.fp8_fp8_mega_moe.call_args.args[0].shape, (1, 256))
        self.assertEqual(
            self.dg.mega_moe_pre_dispatch.call_args.kwargs["num_tokens"], 0
        )

    def test_deepseek_loader_validates_before_cast_and_before_packing(self):
        from sglang.srt.models import deepseek_v4

        prefix = "model.layers.0.mlp.experts"
        params = {}
        load = Mock()
        layer = NS(
            layer_id=0,
            num_global_routed_experts=1,
            _mega_moe_weights_built=False,
            is_draft=False,
            uses_expert_location=False,
            _weight_loader_expert_ids=lambda param, expert: iter((0,)),
        )
        tracker = int8.ExpertCheckpointValidator(layer, load, 8, 4)
        for suffix in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            parameter = torch.nn.Parameter(torch.empty(1), requires_grad=False)
            parameter.weight_loader = tracker
            setattr(layer, suffix, parameter)
            params[f"{prefix}.{suffix}"] = parameter
        stub = NS(
            model=NS(start_layer=0, end_layer=1, layers=[]),
            config=NS(
                n_routed_experts=1,
                num_hidden_layers=1,
                model_type="deepseek_v41",
                vision_n_layers=0,
                moe_intermediate_size=4,
                hidden_size=8,
            ),
            num_fused_shared_experts=0,
            num_layers=1,
            vision=None,
            wo_a_fp8=True,
            use_npu_arch35_mxfp8_wo_a=False,
            quant_config=W8A8Int8Config({}),
            named_parameters=params.items,
            remap_weight_name_to_dpsk_hf_format=lambda name, **kw: name,
            pp_group=NS(is_first_rank=True, is_last_rank=True),
            post_load_weights=Mock(),
            _prewarm_mhc_kernels=Mock(),
        )
        weights = []
        for projection, shape in (
            ("gate_proj", (4, 8)),
            ("up_proj", (4, 8)),
            ("down_proj", (8, 4)),
        ):
            name = f"{prefix}.0.{projection}"
            weights.extend(
                [
                    (f"{name}.weight", torch.ones(shape, dtype=torch.int8)),
                    (f"{name}.weight_scale", torch.ones(shape[0])),
                ]
            )
        with self.assertRaisesRegex(ValueError, "INT8 weight"):
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                stub, [(weights[0][0], weights[0][1].bfloat16()), *weights[1:]]
            )
        self.assertFalse(
            any(call.args[1].dtype == torch.bfloat16 for call in load.call_args_list)
        )
        stub.post_load_weights.assert_not_called()
        self.dg.transform_weights_for_mega_moe = Mock(side_effect=lambda a, b: (a, b))
        with patch(
            "sglang.srt.runtime_context.get_model", return_value=NS(load_format="auto")
        ):
            int8.restore_weights_before_loading(layer)
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(stub, weights[:-1])
            with self.assertRaisesRegex(ValueError, "missing expert shards"):
                int8.process_weights_after_loading(layer)
            self.dg.transform_weights_for_mega_moe.assert_not_called()
            self.assertFalse(tracker.loaded)
            int8.restore_weights_before_loading(layer)
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(stub, weights)
            int8.process_weights_after_loading(layer)
        self.dg.transform_weights_for_mega_moe.assert_called_once()
        self.assertTrue(layer._mega_moe_weights_built)
        self.assertEqual(
            next(
                call.args[1].shape
                for call in load.call_args_list
                if call.args[0] is layer.w2_weight_scale
            ),
            (8, 1),
        )

    def test_model_config_resolves_quantization_before_dsv4_layout(self):
        for is_sail, sm, quant in (
            (True, 80, "w8a8_int8"),
            (True, 80, None),
            (True, 89, "w8a8_int8"),
            (False, 80, "w8a8_int8"),
            (False, 90, "fp8"),
        ):
            instance, events = self._load_dsv4_layout(is_sail, sm, quant)
            self.assertEqual(instance.quantization, quant)
            expected = ["resolve"] if quant == "w8a8_int8" else ["resolve", "probe"]
            self.assertEqual(events, expected)
            self.assertEqual(instance.is_fp4_experts, expected != ["resolve"])
            self.assertEqual(instance.hf_config.topk_group, 8)

    def _load_dsv4_layout(self, is_sail, sm, quant, expert_dtype=None, routed=None):
        from sglang.srt.configs import model_config as mc

        events = []
        hf = mc.PretrainedConfig(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v41",
            vision_n_layers=0,
            n_group=8,
            topk_group=4,
            quantization_config={
                "expert_dtype": expert_dtype,
                "routed_experts_quant_method": routed,
            },
        )

        def resolve(config):
            events.append("resolve")
            config.quantization = quant

        def probe(path, weights_path=None):
            events.append("probe")
            return True

        with ExitStack() as stack:
            stack.enter_context(override_platform(is_sail=is_sail, device_sm=sm))
            stack.enter_context(patch("sglang.srt.utils.is_sail", return_value=is_sail))
            stack.enter_context(
                patch("sglang.srt.utils.get_device_sm", return_value=sm)
            )
            stack.enter_context(patch.object(mc, "get_config", return_value=hf))
            stack.enter_context(
                patch.object(mc, "get_hf_text_config", side_effect=lambda cfg: cfg)
            )
            stack.enter_context(
                patch.object(mc, "get_generation_config", return_value=NS())
            )
            stack.enter_context(
                patch.object(mc, "_get_and_verify_dtype", return_value=torch.bfloat16)
            )
            stack.enter_context(
                patch(
                    "sglang.srt.configs.deepseek_v4.try_detect_fp4_experts",
                    side_effect=probe,
                )
            )
            stack.enter_context(envs.SGLANG_DSV4_FP4_EXPERTS.override(None))
            stack.enter_context(envs.SGLANG_DSV4_FP4_DEQUANT.override(False))
            for name in (
                "_validate_quantize_and_serve_config",
                "_maybe_pull_model_for_runai",
                "_maybe_pull_model_tokenizer_from_remote",
                "_config_draft_model",
                "_derive_multimodal_cuda_graph_support",
                "_derive_context_length",
                "_derive_model_shapes",
                "_derive_hybrid_model",
            ):
                stack.enter_context(patch.object(mc.ModelConfig, name))
            stack.enter_context(
                patch.object(
                    mc.ModelConfig, "_get_sliding_window_size", return_value=None
                )
            )
            stack.enter_context(
                patch.object(mc.ModelConfig, "_verify_quantization", resolve)
            )
            instance = mc.ModelConfig("/checkpoint", enable_multimodal=False)
        return instance, events

    def test_isolation_projection_keeps_cuda_changes_and_rejects_active_state(self):
        verifier = runpy.run_path(
            str(
                Path(__file__).resolve().parents[3]
                / "test/manual/moe/verify_sail_megamoe_isolation.py"
            )
        )

        def projected(source):
            (entry,) = verifier["definitions"](source).values()
            return verifier["dump"](verifier["migration_ast"](entry, source))

        original = "def run():\n    cuda_kernel()\n"
        guarded = (
            "def run():\n    if get_platform().is_sail:\n"
            "        ppu_kernel()\n    else:\n        cuda_kernel()\n"
        )
        self.assertEqual(projected(original), projected(guarded))
        self.assertNotEqual(
            projected(original),
            projected(guarded.replace("cuda_kernel()", "wrong_cuda_kernel()")),
        )
        used_input = (
            "def apply_weights(dispatch_output):\n"
            "    x = dispatch_output.hidden_states\n    return x\n"
        )
        missing_input = used_input.replace(
            "    x = dispatch_output.hidden_states\n", ""
        )
        self.assertNotEqual(projected(used_input), projected(missing_input))
        for source in (
            "def run():\n    self.use_ppu_mega_moe = True\n",
            "def run():\n    valid_rows = torch.ones(1)\n",
            "def run():\n    validate_mega_moe_token_budget(None, 'x', limits=policy)\n",
            "def run():\n    validate_mega_moe_token_budget(None, 'x', ppu_channelwise_fp8=True)\n",
        ):
            with self.assertRaises(AssertionError):
                projected(source)

    def test_non_sail_quantization_shape_and_budget_are_unchanged(self):
        with (
            override_platform(is_sail=False),
            use_mega_moe_backend(None),
        ):
            with self.assertRaises(ValueError):
                mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp8")
            mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp8")
            cfg = args(max_running_requests=None)
            with patch.object(hook, "resolving_view", return_value=cfg):
                hook.validate_mega_moe_token_budget(None, "MiniMaxM3SparseForCausalLM")
            with patch.object(fp8_scheme, "_is_sail", False):
                from compressed_tensors.quantization import QuantizationArgs

                method = fp8_scheme.CompressedTensorsW8A8Fp8MoE(
                    QuantizationArgs(num_bits=8, type="float", strategy="channel"),
                    QuantizationArgs(
                        num_bits=8, type="float", strategy="token", dynamic=True
                    ),
                )
                self.assertFalse(hasattr(method, "use_ppu_mega_moe"))


def _probe_spawned_reservation(writer):
    """Read the worker budget without rerunning the launcher's argument hooks."""
    with writer:
        field = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        writer.send((sail.reserved_num_sms(), field.get(), field.is_set()))


class _SailExpertLoading(CustomTestCase):
    device_sm: int

    def setUp(self):
        super().setUp()
        from sglang.srt.layers.moe.fused_moe_triton import layer as layer_module
        from sglang.srt.runtime_context import get_context, get_parallel

        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_context().override_server_args(model_path="dummy"))
        stack.enter_context(override_platform(is_sail=True, device_sm=self.device_sm))
        stack.enter_context(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        stack.enter_context(
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            )
        )
        stack.enter_context(patch.object(layer_module, "_is_sail", True))
        stack.enter_context(
            patch.object(
                layer_module,
                "create_moe_dispatcher",
                return_value=NS(quant_config={}, set_quant_config=Mock()),
            )
        )
        self.dg = ModuleType("deep_gemm")
        self.dg.transform_weights_for_mega_moe = Mock(side_effect=lambda a, b: (a, b))
        stack.enter_context(patch.dict(sys.modules, {"deep_gemm": self.dg}))


class TestSailMixedMegaMoELoading(_SailExpertLoading):
    device_sm = 89

    def setUp(self):
        super().setUp()
        from sglang.srt.layers.quantization import fp8 as shared_fp8

        self.stack.enter_context(patch.object(shared_fp8, "_is_sail", True))
        self.stack.enter_context(
            patch.object(mxfp4, "mega_moe_precision", return_value="mxf4xmxf4")
        )
        self.quant = shared_fp8.Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            is_fp4_experts=True,
        )

    def _experts(self, fused_shared=0):
        return FusedMoE(
            num_experts=2,
            num_fused_shared_experts=fused_shared,
            hidden_size=128,
            intermediate_size=128,
            layer_id=0,
            top_k=1,
            params_dtype=torch.bfloat16,
            quant_config=self.quant,
        )

    def test_mixed_method_only_selected_for_sail_mega_moe(self):
        from sglang.srt.hardware_backend.sail.quantization.mixed_fp8 import (
            SailFp8MoEMethod,
        )
        from sglang.srt.layers.quantization import fp8 as shared_fp8

        for sail_platform, backend, expected in (
            (True, MoeA2ABackend.MEGAMOE, SailFp8MoEMethod),
            (False, MoeA2ABackend.MEGAMOE, shared_fp8.Fp8MoEMethod),
            (True, MoeA2ABackend.NONE, shared_fp8.Fp8MoEMethod),
        ):
            with (
                self.subTest(sail_platform=sail_platform, backend=backend),
                patch.object(shared_fp8, "_is_sail", sail_platform),
                get_flags().moe.override(a2a_backend=backend),
            ):
                method = self.quant.get_quant_method(
                    Mock(spec=FusedMoE), "model.layers.0.mlp.experts"
                )
                self.assertIs(type(method), expected)

    def test_presharded_cache_follows_packed_expert_layout(self):
        """The same pre-pack signature cannot identify different processed layouts."""
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.loader import PreshardedModelLoader

        loader = PreshardedModelLoader(LoadConfig(load_format="presharded"))
        cfg = NS(
            model_path="/model",
            quantization="mxfp4",
            dtype=torch.bfloat16,
            is_draft_model=False,
            hf_config=NS(architectures=["Qwen3MoeForCausalLM"]),
        )
        with patch.object(loader, "_compute_structural_signature", return_value="same"):
            with override_platform(is_sail=False):
                original = loader._presharded_dir(cfg)
            with patch.object(mxfp4, "mega_moe_precision", return_value="mxf4xmxf4"):
                a4 = loader._presharded_dir(cfg)
            with patch.object(mxfp4, "mega_moe_precision", return_value="bf16xmxfp4"):
                a16 = loader._presharded_dir(cfg)
            with get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE):
                self.assertEqual(loader._presharded_dir(cfg), original)
            self.assertEqual(len({original, a4, a16}), 3)

    def test_compressed_expert_names_reach_both_fused_matrices(self):
        """Packed gate, up and down projections must all reach the expert bank."""
        from sglang.srt.models import glm5_next, minimax_m3, minimax_m3_vl

        prefix = "model.layers.0.mlp.experts."
        owner = torch.nn.Module()
        owner.model = NS(start_layer=0, end_layer=1)
        owner.config = NS(
            n_routed_experts=2,
            num_local_experts=2,
            encoder_only=False,
            text_config=NS(num_local_experts=2),
        )
        vl = minimax_m3_vl.MiniMaxM3SparseForConditionalGeneration
        owner._load_llm_weight = vl._load_llm_weight.__get__(owner)
        owner.num_fused_shared_experts = 0
        owner.quant_config = None
        for cls, names in (
            (
                glm5_next.Glm5NextForConditionalGeneration,
                ("gate_proj", "up_proj", "down_proj"),
            ),
            (minimax_m3.MiniMaxM3SparseForCausalLM, ("w1", "w3", "w2")),
            (vl, ("w1", "w3", "w2")),
        ):
            with (
                self.subTest(model=cls.__name__),
                patch.object(minimax_m3_vl, "build_minimax_fused_qkv_index"),
                patch.object(
                    glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                ),
            ):
                bank = self._experts()
                bank.w13_weight.data.zero_()
                bank.w2_weight.data.zero_()
                owner.named_parameters = lambda: bank.named_parameters(
                    prefix=prefix[:-1]
                )
                checkpoint_prefix = (
                    "language_model.model.layers.0.block_sparse_moe.experts."
                    if cls is vl
                    else prefix
                )
                weights = [
                    (
                        f"{checkpoint_prefix}1.{name}.weight_packed",
                        torch.full((128, 64), i, dtype=torch.uint8),
                    )
                    for i, name in enumerate(names, 1)
                ]
                cls.load_weights(owner, weights)
                self.assertTrue(torch.all(bank.w13_weight[1, :128] == 1))
                self.assertTrue(torch.all(bank.w13_weight[1, 128:] == 2))
                self.assertTrue(torch.all(bank.w2_weight[1] == 3))
                self.assertEqual(bank.w13_weight[0].count_nonzero(), 0)

    def test_stacked_scales_preserve_exponents(self):
        layer = self._experts()
        down = layer.w2_weight_scale_inv
        scales = torch.stack([torch.full((128, 4), 2.0**e) for e in (-15, -14)])
        down.weight_loader(down, scales, "w2_weight_scale_inv", "w2", None)
        self.assertTrue(torch.all(down[0] == 112))
        self.assertTrue(torch.all(down[1] == 113))

    def test_mixed_scale_shards_reach_packer_as_e8m0_bytes(self):
        """Sub-unit scales must keep their exponents across the expert shard copy."""
        layer = self._experts()
        gate_up = layer.w13_weight_scale_inv
        down = layer.w2_weight_scale_inv
        for i in range(2):
            codes = torch.full((128, 4), 114 + i, dtype=torch.uint8)
            gate_up.weight_loader(
                gate_up,
                torch.full((128, 4), 2.0 ** (-15 + i)),
                "w13_weight_scale_inv",
                shard_id="w1",
                expert_id=i,
            )
            gate_up.weight_loader(gate_up, codes, "w13_weight_scale_inv", "w3", i)
            down.weight_loader(
                down, codes.view(torch.float8_e8m0fnu), "w2_weight_scale_inv", "w2", i
            )
        layer.quant_method.process_weights_after_loading_block_quant(layer)
        l1, l2 = self.dg.transform_weights_for_mega_moe.call_args.args
        for i in range(2):
            self.assertTrue(torch.all(l1[1][i, :128] == 112 + i))
            self.assertTrue(torch.all(l1[1][i, 128:] == 114 + i))
            self.assertTrue(torch.all(l2[1][i] == 114 + i))

    def test_invalid_fp32_scale_does_not_mutate_the_bank(self):
        """Invalid FP32 scales must be rejected before a uint8 copy hides them."""
        param = self._experts().w2_weight_scale_inv
        before = param.detach().clone()
        for value in (3.0, -0.0):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "powers of two"),
            ):
                param.weight_loader(
                    param, torch.full((128, 4), value), "w2_weight_scale_inv", "w2", 0
                )
            torch.testing.assert_close(param, before)

    def test_fused_shared_expert_encodes_after_fp8_requantization(self):
        """The source FP8 block scale and the final MXFP4 scale use different grids."""
        layer = self._experts(fused_shared=1)
        weight, scale = layer.w2_weight, layer.w2_weight_scale_inv
        scale.weight_loader(scale, torch.ones(1, 1), "w2_weight_scale_inv", "w2", 1)
        # A group maximum of 3 maps to MXFP4 scale 0.5 (E8M0 byte 126).
        weight.weight_loader(
            weight,
            torch.full((128, 128), 3.0).to(torch.float8_e4m3fn),
            "w2_weight",
            "w2",
            1,
        )
        self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
        self.assertTrue(torch.all(scale[1].view(torch.uint8) == 126))
        layer.quant_method.process_weights_after_loading_block_quant(layer)
        _, l2 = self.dg.transform_weights_for_mega_moe.call_args.args
        self.assertTrue(torch.all(l2[1][1] == 126))


class TestSailInt8ModelLoading(_SailExpertLoading):
    device_sm = 80

    def setUp(self):
        super().setUp()
        self.stack.enter_context(
            patch("sglang.srt.layers.quantization.w8a8_int8._is_sail", True)
        )
        self.quant = W8A8Int8Config({})

    def _model(self, nextn=False):
        from sglang.srt.models import glm4_moe

        cls = (
            glm4_moe.GlmMoeDsaForCausalLMNextN
            if nextn
            else glm4_moe.GlmMoeDsaForCausalLM
        )

        class _ExpertsOnly(cls):
            """Run the native target or NextN loader on a single real expert bank."""

            def __init__(self, quant_config):
                torch.nn.Module.__init__(self)
                self.config = NS(
                    n_routed_experts=2,
                    hidden_size=2048,
                    moe_intermediate_size=256,
                    num_hidden_layers=2,
                    num_nextn_predict_layers=1,
                )
                self.quant_config = quant_config
                self.num_fused_shared_experts = 0
                self.pp_group = NS(is_last_rank=True)
                self.model = torch.nn.Module()
                block = torch.nn.Module()
                block.mlp = torch.nn.Module()
                block.mlp.experts = FusedMoE(
                    num_experts=2,
                    hidden_size=2048,
                    intermediate_size=256,
                    layer_id=0,
                    top_k=2,
                    quant_config=quant_config,
                    params_dtype=torch.bfloat16,
                )
                if nextn:
                    self.model.decoder = block
                else:
                    self.model.layers = torch.nn.ModuleList([block])

        owner = _ExpertsOnly(self.quant)
        block = owner.model.decoder if nextn else owner.model.layers[0]
        return owner, block.mlp.experts

    def _checkpoint(self, nextn=False):
        prefix = "model.layers.2" if nextn else "model.layers.0"
        for expert in range(2):
            for projection, channels, width in (
                ("gate_proj", 256, 2048),
                ("up_proj", 256, 2048),
                ("down_proj", 2048, 256),
            ):
                name = f"{prefix}.mlp.experts.{expert}.{projection}"
                yield (
                    name + ".weight",
                    torch.full((channels, width), expert + 1, dtype=torch.int8),
                )
                yield (
                    name + ".weight_scale",
                    torch.full((channels,), (expert + 1) / 128, dtype=torch.float16),
                )

    def _load(self, owner, weights):
        from sglang.srt.models.deepseek_common import deepseek_weight_loader

        with (
            patch.object(
                deepseek_weight_loader, "should_async_load", return_value=True
            ),
            patch.object(owner, "post_load_weights"),
        ):
            owner.load_weights(weights)

    def test_glm_target_and_draft_validate_before_packing(self):
        for draft in (False, True):
            with self.subTest(draft=draft):
                owner, experts = self._model(draft)
                self._load(owner, self._checkpoint(draft))
                self.assertIsNone(experts.runner_backend)
                self.assertTrue(torch.all(experts.w13_weight[1] == 2))
                self.assertTrue(torch.all(experts.w2_weight_scale[1] == 2 / 128))
                experts.quant_method.process_weights_after_loading(experts)
                self.assertTrue(experts._mega_moe_weights_built)
                self.assertFalse(experts.w13_weight.weight_loader.loaded)

    def test_glm_next_and_minimax_loading(self):
        from sglang.srt.models import glm5_next, minimax_m3

        for cls in (
            glm5_next.Glm5NextForConditionalGeneration,
            minimax_m3.MiniMaxM3SparseForCausalLM,
        ):
            with self.subTest(arch=cls.__name__):
                owner, experts = self._model()
                owner.model.start_layer, owner.model.end_layer = 0, 1
                owner.config.num_local_experts = 2
                weights = self._checkpoint()
                if cls is minimax_m3.MiniMaxM3SparseForCausalLM:
                    weights = [
                        (
                            name.replace("gate_proj", "w1")
                            .replace("up_proj", "w3")
                            .replace("down_proj", "w2"),
                            tensor,
                        )
                        for name, tensor in weights
                    ]
                with (
                    patch.object(minimax_m3, "build_minimax_fused_qkv_index"),
                    patch.object(
                        glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                    ),
                ):
                    cls.load_weights(owner, weights)
                self.assertTrue(torch.all(experts.w13_weight[1] == 2))
                self.assertTrue(torch.all(experts.w2_weight_scale[1] == 2 / 128))
                experts.quant_method.process_weights_after_loading(experts)
                self.assertTrue(experts._mega_moe_weights_built)

    def test_async_shard_failure_cannot_authorize_packing(self):
        owner, experts = self._model()
        weights = list(self._checkpoint())
        name, value = weights[-1]
        weights[-1] = (name, value[:1])
        with self.assertRaisesRegex(ValueError, "channel scale"):
            self._load(owner, weights)
        with self.assertRaisesRegex(ValueError, "missing expert shards"):
            experts.quant_method.process_weights_after_loading(experts)
        self.dg.transform_weights_for_mega_moe.assert_not_called()


class TestSailMoeA2aBackend(CustomTestCase):
    """Preserve MegaMoE in the platform hook; validate SAIL SM and precision APIs."""

    def setUp(self):
        super().setUp()
        self.addCleanup(environ._drop_frozen_reads)
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Isolate switches modified by the hook and MegaMoE precision opt-ins.
        stack.enter_context(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.override(2))
        for var in (
            envs.SGLANG_SAIL_DEEPGEMM_DENSE,
            envs.SGLANG_SAIL_DEEPGEMM_MOE,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA,
        ):
            stack.enter_context(var.override(False))

    @staticmethod
    def _run_hook(backend, waterfill=False):
        cfg = NS(
            moe_a2a_backend=backend,
            moe_runner_backend="auto",
            enable_waterfill=waterfill,
        )
        declared = _a2a_backend_overrides(ResolvedView(cfg))
        if declared:
            declare_resolution(cfg, "_a2a_backend_overrides", **declared)
        # The hook only reads MLA afterwards to tweak prefill CUDA graphs, which
        # needs a real checkpoint; that branch is not under test here.
        with patch(
            "sglang.srt.arg_groups.platform_hook.use_mla_backend",
            return_value=False,
        ):
            handle_sail_backends(cfg)
        return cfg

    def test_mega_moe_reserved_sms_default_and_explicit_override(self):
        """Platform defaults stay implicit; explicit budgets win."""
        reserved_sms = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        for is_sail in (False, True):
            for explicit in (None, "", 0, 8):
                with (
                    self.subTest(is_sail=is_sail, explicit=explicit),
                    override_platform(is_sail=is_sail),
                    patch.object(reserved_sms, "default", 2),
                    reserved_sms.override("" if explicit is None else explicit),
                    patch.object(reserved_sms, "set", wraps=reserved_sms.set) as setter,
                ):
                    if explicit is None:
                        reserved_sms.clear()
                    is_explicit = explicit not in (None, "")
                    self.assertEqual(reserved_sms.get(), explicit if is_explicit else 2)
                    self.assertEqual(reserved_sms.is_set(), is_explicit)
                    expected = explicit if is_explicit else (0 if is_sail else 2)
                    for _ in range(2):
                        self._run_hook("megamoe")
                        self.assertEqual(reserved_sms.default, 2)
                        self.assertEqual(
                            reserved_sms.get(), explicit if is_explicit else 2
                        )
                        self.assertEqual(
                            sail.reserved_num_sms() if is_sail else reserved_sms.get(),
                            expected,
                        )
                        self.assertEqual(reserved_sms.is_set(), is_explicit)
                    setter.assert_not_called()

    def test_mega_moe_reserved_sms_allows_later_adjustment(self):
        """Later IO policies can change implicit budgets, including frozen reads."""
        reserved_sms = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        for is_sail in (False, True):
            for frozen in (False, True):
                with (
                    self.subTest(is_sail=is_sail, frozen=frozen),
                    override_platform(is_sail=is_sail),
                    patch.object(reserved_sms, "default", 2),
                    reserved_sms.override(""),
                    patch.object(environ, "_frozen_reads", {} if frozen else None),
                ):
                    reserved_sms.clear()
                    self.assertEqual(reserved_sms.get(), 2)
                    self.assertFalse(reserved_sms.is_set())
                    self._run_hook("megamoe")
                    self.assertEqual(reserved_sms.get(), 2)
                    self.assertEqual(sail.reserved_num_sms(), 0)
                    self.assertFalse(reserved_sms.is_set())
                    reserved_sms.set(8)
                    self.assertEqual(reserved_sms.get(), 8)
                    self.assertTrue(reserved_sms.is_set())
                    self._run_hook("megamoe")
                    self.assertEqual(reserved_sms.get(), 8)
                    self.assertEqual(sail.reserved_num_sms(), 8)
                    self.assertTrue(reserved_sms.is_set())

    def test_mega_moe_reserved_sms_default_change_invalidates_frozen_reads(self):
        """Explicit changes update the effective cap even after a cached read."""
        field = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        with (
            field.override(""),
            patch.object(environ, "_frozen_reads", {}),
            patch.object(sail, "_device_sm", 89),
            patch.object(sail, "_physical_num_sms", return_value=140),
        ):
            self.assertEqual(field.get(), 2)
            self.assertEqual(sail._mega_moe_max_num_sms(), 140)
            self.assertFalse(field.is_set())
            field.set(8)
            self.assertEqual(sail._mega_moe_max_num_sms(), 132)
            self.assertTrue(field.is_set())
            field.clear()
            self.assertEqual(field.get(), 2)
            self.assertEqual(sail._mega_moe_max_num_sms(), 140)
            self.assertFalse(field.is_set())

    def test_mega_moe_reservation_in_spawned_worker(self):
        ctx = mp.get_context("spawn")
        field = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        for explicit, expected in ((None, (0, 2, False)), (8, (8, 8, True))):
            with self.subTest(explicit=explicit), field.override(explicit or ""):
                if explicit is None:
                    field.clear()
                with override_platform(is_sail=True):
                    self._run_hook("megamoe")
                reader, writer = ctx.Pipe(duplex=False)
                worker = ctx.Process(target=_probe_spawned_reservation, args=(writer,))
                worker.start()
                writer.close()
                try:
                    with reader:
                        self.assertTrue(reader.poll(120))
                        self.assertEqual(reader.recv(), expected)
                finally:
                    worker.join(30)
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()
                self.assertEqual(worker.exitcode, 0)

    def test_sail_preserves_megamoe_with_or_without_waterfill(self):
        with override_platform(is_sail=True):
            for waterfill in (False, True):
                with self.subTest(waterfill=waterfill):
                    cfg = self._run_hook("megamoe", waterfill)
                    self.assertEqual(resolved_view(cfg).moe_a2a_backend, "megamoe")

    def test_sail_megamoe_requires_only_selected_precision_apis(self):
        """Require selected precision APIs without depending on unselected ones."""
        from sglang.srt.hardware_backend.sail.moe.mega_moe_config import (
            validate_resolved_model,
        )

        model_config = NS(
            hf_config=NS(architectures=["DeepseekV3ForCausalLM"]),
            hf_quant_config={},
        )
        cfg = NS(
            moe_a2a_backend="megamoe",
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            enable_eplb=False,
        )
        common = ("get_symm_buffer_for_mega_moe", "mega_moe_pre_dispatch")
        for precision, compute, transform in (
            ("w4a4", "fp4_fp4_mega_moe", "transform_weights_for_mega_moe"),
            ("w4a8", "fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
            ("w4a16", "bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
        ):
            vendor = ModuleType("deep_gemm")
            for name in (*common, compute, transform):
                setattr(vendor, name, lambda *a, **kw: None)
            with (
                self.subTest(precision=precision),
                override_platform(is_sail=True, device_sm=89),
                patch.dict(sys.modules, {"deep_gemm": vendor}),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(precision == "w4a8"),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(precision == "w4a16"),
            ):
                hook.check_mega_moe_compat(cfg)
                self.assertEqual(
                    validate_resolved_model(cfg, model_config), (False, False)
                )
                for name in (*common, compute, transform):
                    with (
                        self.subTest(missing=name),
                        patch.object(vendor, name, None),
                    ):
                        if name in common:
                            with self.assertRaisesRegex(ValueError, name):
                                hook.check_mega_moe_compat(cfg)
                        else:
                            hook.check_mega_moe_compat(cfg)
                        with self.assertRaisesRegex(ValueError, name):
                            validate_resolved_model(cfg, model_config)
                with (
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(True),
                ):
                    hook.check_mega_moe_compat(cfg)
                    with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                        validate_resolved_model(cfg, model_config)

    def test_sail_preserves_supported_backends_and_waterfill_resolution(self):
        cases = (
            ("none", False, "none"),
            ("deepep", False, "deepep"),
            ("none", True, "deepep"),
            ("deepep", True, "deepep"),
        )
        with override_platform(is_sail=True):
            for backend, waterfill, expected in cases:
                with self.subTest(backend=backend, waterfill=waterfill):
                    cfg = self._run_hook(backend, waterfill)
                    # The record keeps what the operator typed; the pass declares
                    # the waterfill rewrite and the hook must accept it.
                    self.assertEqual(cfg.moe_a2a_backend, backend)
                    self.assertEqual(resolved_view(cfg).moe_a2a_backend, expected)

    def test_other_platforms_keep_megamoe(self):
        with override_platform(is_sail=False):
            cfg = NS(
                moe_a2a_backend="megamoe",
                moe_runner_backend="auto",
                enable_waterfill=True,
            )
            handle_sail_backends(cfg)
            self.assertEqual(resolved_view(cfg).moe_a2a_backend, "megamoe")


if __name__ == "__main__":
    unittest.main()
