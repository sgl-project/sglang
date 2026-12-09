"""SAIL INT8/FP8 MegaMoE platform contracts; numerical tests use separate PPU files."""

import ast
import copy
import importlib.util
import runpy
import sys
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_ppu_ci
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
from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe_scheme import (
    SailFp8MegaMoEScheme,
)
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, mega_moe
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8_moe as fp8_scheme,
)
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.runtime_context import get_flags, override_platform

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


def model(arch="Glm5NextForConditionalGeneration", quant=None):
    return NS(
        hf_config=NS(architectures=[arch], model_type="deepseek_v41"),
        quantization="w8a8_int8",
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
        speculative_algorithm=None,
        speculative_num_draft_tokens=None,
        speculative_eagle_topk=None,
        enable_dynamic_chunking=False,
        chunked_prefill_size=32,
        max_prefill_tokens=32,
        enable_prefill_cp=False,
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
        self.assertIsInstance(
            quant.get_quant_method(layer, "model.layers.1.mlp.gate_up_proj"),
            mxfp4.Mxfp4LinearMethod,
        )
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
        self.stack.enter_context(patch.object(mega_moe, "_is_sail", True))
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
                x=object(),
                x_sf=object(),
                topk_idx=object(),
                topk_weights=object(),
            )
        )
        self.stack.enter_context(patch.dict(sys.modules, {"deep_gemm": self.dg}))
        sail._MEGA_MOE_SYMM_BUFFER.clear()
        self.addCleanup(sail._MEGA_MOE_SYMM_BUFFER.clear)
        self.stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=NS(
                    moe_ep_group=NS(device_group=object()),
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
            yield SailFp8MegaMoEScheme(weights, inputs)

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

    def run_experts(self, experts, tokens=2, **kwargs):
        return mega_moe.run_mega_routed_experts(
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
                    **(dict(num_fused_shared_experts=0, moe_tp_size=1) | attributes)
                )
                with (
                    self.subTest(attributes=attributes),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    method.create_weights(layer, 1, 256, 128, torch.bfloat16)
            layer = NS(num_fused_shared_experts=0, moe_tp_size=1)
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
        for tokens in (2, 0, 1):
            output = self.run_experts(
                experts,
                tokens,
                activation="swigluoai",
                activation_alpha=1.7,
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
            return mega_moe._get_mega_moe_symm_buffer(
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

    def test_fp8_workspace_preallocation_reuses_the_serving_stream(self):
        """Preallocation on the forward stream avoids another serving workspace."""
        default_stream, forward_stream = Mock(), Mock()
        active_stream = [default_stream]
        group = object()

        @contextmanager
        def stream_scope(stream):
            previous = active_stream[0]
            active_stream[0] = stream
            try:
                yield
            finally:
                active_stream[0] = previous

        def workspace():
            buf = sail._get_mega_moe_symm_buffer(
                group, 8, 64, 2, 256, 128, mma_type="fp8xfp8"
            )
            buf.buffer = NS(nbytes=1024)
            return buf

        model = torch.nn.Module()
        model.experts = self.experts()
        model.mega_moe_buffer = workspace
        with (
            patch("torch.cuda.current_stream", side_effect=lambda: active_stream[0]),
            patch("torch.cuda.stream", side_effect=stream_scope),
        ):
            mega_moe.allocate_mega_moe_buffers(model, forward_stream=forward_stream)
            with stream_scope(forward_stream):
                serving_buffer = workspace()
            self.assertIs(active_stream[0], default_stream)
        self.assertEqual(len(sail._MEGA_MOE_SYMM_BUFFER), 1)
        self.assertIs(next(iter(sail._MEGA_MOE_SYMM_BUFFER.values())), serving_buffer)
        self.dg.get_symm_buffer_for_mega_moe.assert_called_once()
        forward_stream.wait_stream.assert_called_once_with(default_stream)
        default_stream.wait_stream.assert_called_once_with(forward_stream)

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

    def test_mxfp4_packing_blocks_local_and_dp_oversized_fallback(self):
        for mma, transform_name in (
            ("mxf4xmxf4", "transform_weights_for_mega_moe"),
            ("fp8xmxfp4", "transform_weights_for_w4a8_mega_moe"),
            ("bf16xmxfp4", "transform_weights_for_w4a16_mega_moe"),
        ):
            with self.subTest(mma=mma):
                layer = torch.nn.Module()
                layer.num_experts = 2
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
                    method = object.__new__(shared_fp8.Fp8MoEMethod)
                    method.is_fp4_expert = True
                    method.dequant_fp4_to_fp8 = False
                    method.with_bias = False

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
        method.quant_config = NS(
            weight_block_size=[128, 128],
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
        )
        method.use_mxfp8 = False
        method.use_marlin = False
        method.block_quant = True
        method.weight_block_size = [128, 128]
        method.w2_weight_block_size = None
        layer = torch.nn.Module()
        layer.moe_tp_size = 1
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
        ):
            scheme = object.__new__(fp8_scheme.CompressedTensorsW8A8Fp8MoE)
            scheme.weight_quant = NS(strategy=QuantizationStrategy.BLOCK)
            scheme.weight_block_size = [128, 128]
            scheme.block_quant = True
            scheme.use_flashinfer_trtllm = configured_backend.is_flashinfer_trtllm()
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
                patch(
                    "sglang.srt.layers.moe.MoeRunner",
                    side_effect=lambda backend, cfg: NS(
                        runner_backend=backend, run=lambda dispatch, info: info
                    ),
                ),
            ):
                scheme.create_moe_runner(layer, NS())
                info = scheme.apply_weights(layer, NS(hidden_states=torch.ones(1, 128)))
            self.assertIsInstance(info, DeepGemmMoeQuantInfo)
            self.assertTrue(scheme.runner.runner_backend.is_deep_gemm())
            self.assertFalse(scheme.use_flashinfer_trtllm)
            self.assertEqual(info.block_shape, [128, 128])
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
                patch.object(config, "model_config_of", return_value=checkpoint),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
            ):
                with self.assertRaisesRegex(ValueError, "required_per_rank=65"):
                    hook.validate_mega_moe_token_budget_for_model(None)
                with (
                    override_platform(is_sail=False),
                    patch.object(hook, "model_config_of", return_value=checkpoint),
                    patch.object(hook, "validate_mega_moe_token_budget") as validate,
                ):
                    hook.validate_mega_moe_token_budget_for_model(None)
                    validate.assert_not_called()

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

    def test_int8_pack_owning_parameters_and_loading_guards(self):
        layer = torch.nn.Module()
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
            layer.w13_weight._sm80_int8_checkpoint_validated = True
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
                object.__new__(FusedMoE), "model.layers.0.mlp.experts"
            )
            method.create_moe_runner(layer, NS())
            self.assertIsNone(method.get_moe_runner_backend(layer))
            with self.assertRaisesRegex(RuntimeError, "MegaMoE path"):
                method.apply(layer, None)

    def test_int8_checkpoint_shard_validation_and_completeness(self):
        prefix = "model.layers.0.mlp.experts"
        params = {
            f"{prefix}.{suffix}": torch.nn.Parameter(
                torch.empty(1), requires_grad=False
            )
            for suffix in (
                "w13_weight",
                "w2_weight",
                "w13_weight_scale",
                "w2_weight_scale",
            )
        }
        stub = NS(
            config=NS(moe_intermediate_size=4, hidden_size=8, n_routed_experts=2),
            num_fused_shared_experts=0,
        )
        tracker = int8.ExpertCheckpointValidator(stub, params)
        with self.assertRaisesRegex(ValueError, "INT8 weight"):
            tracker.validate(f"{prefix}.w13_weight", "gate", torch.ones(4, 8), 0, "w1")
        with self.assertRaisesRegex(ValueError, "channel scale"):
            tracker.validate(
                f"{prefix}.w13_weight_scale", "scale", torch.ones(1), 0, "w1"
            )
        with self.assertRaisesRegex(ValueError, "missing expert shards"):
            tracker.finish()
        for expert in range(2):
            for shard in ("w1", "w3", "w2"):
                shape = (8, 4) if shard == "w2" else (4, 8)
                suffix = "w2" if shard == "w2" else "w13"
                tracker.validate(
                    f"{prefix}.{suffix}_weight",
                    "weight",
                    torch.ones(shape, dtype=torch.int8),
                    expert,
                    shard,
                )
                scale = tracker.validate(
                    f"{prefix}.{suffix}_weight_scale",
                    "scale",
                    torch.ones(shape[0]),
                    expert,
                    shard,
                )
                self.assertEqual(scale.shape, (shape[0], 1))
        tracker.finish()
        self.assertTrue(params[f"{prefix}.w13_weight"]._sm80_int8_checkpoint_validated)

    def test_int8_shared_fusion_respects_projection_ignore_and_nextn(self):
        prefix = "model.layers.1.mlp.shared_experts"
        self.assertTrue(int8.can_fuse_shared_expert_at(W8A8Int8Config({}), prefix))
        for ignore in (
            prefix,
            f"{prefix}.gate_proj",
            r"re:.*\.shared_experts\.down_proj$",
        ):
            quant = W8A8Int8Config({"ignore": [ignore]})
            self.assertFalse(int8.can_fuse_shared_expert_at(quant, prefix))
            self.assertIsNotNone(
                int8.shared_experts_fusion_disable_reason(
                    NS(num_hidden_layers=1, num_nextn_predict_layers=1), quant
                )
            )

    def test_int8_layout_skips_fp4_probe_for_resolved_quantization(self):
        for quant, expert_dtype in (("w8a8_int8", ""), (None, "INT8")):
            m = NS(quantization=quant, model_path="/checkpoint", is_fp4_experts=True)
            with patch(
                "sglang.srt.configs.deepseek_v4.try_detect_fp4_experts"
            ) as probe:
                int8.infer_expert_layout(m, {"expert_dtype": expert_dtype})
                self.assertFalse(m.is_fp4_experts)
                probe.assert_not_called()

    def test_packed_experts_reject_lora_before_initializing_wrapper(self):
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        for mma in ("fp8xfp8", "int8xint8"):
            with (
                patch("sglang.srt.utils.is_sail", return_value=True),
                self.assertRaisesRegex(ValueError, "LoRA"),
            ):
                FusedMoEWithLoRA(self.experts(mma), None)

    def test_startup_resolves_real_expert_targets_and_ignores(self):
        self.assertTrue(config.channelwise_fp8_routed_experts(quant_config()))
        self.assertFalse(
            config.channelwise_fp8_routed_experts(
                quant_config(targets=["re:.*self_attn.*"])
            )
        )
        for ignored in ("re:.*experts.*", "re:.*experts.*down_proj$"):
            self.assertFalse(
                config.channelwise_fp8_routed_experts(quant_config(ignore=[ignored]))
            )
        tensor_config = quant_config()
        tensor_config["config_groups"]["group_0"]["weights"]["strategy"] = "tensor"
        self.assertFalse(config.channelwise_fp8_routed_experts(tensor_config))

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
                config, "model_config_of", return_value=model(quant=quant_config())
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

    def test_startup_int8_rejects_remote_and_wrong_model(self):
        self.dg.int8_int8_mega_moe = Mock()
        self.dg.transform_weights_for_mega_moe = Mock()
        with override_platform(device_sm=80):
            config.validate_remote_loading(args(), False)
            for cfg, remote in (
                (args(), True),
                (args(load_format="remote_instance"), False),
            ):
                with self.assertRaisesRegex(ValueError, "remote instance"):
                    config.validate_remote_loading(cfg, remote)
            good = model("DeepseekV4ForCausalLM")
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
        cfg = args(max_running_requests=128)
        with patch.object(hook, "resolving_view", return_value=cfg):
            with self.assertRaisesRegex(ValueError, "128"):
                config.validate_mega_moe_token_budget(
                    cfg, "DeepseekV4ForCausalLM", require_eager_decode_bound=True
                )
            cfg.max_running_requests = 64
            config.validate_mega_moe_token_budget(
                cfg, "DeepseekV4ForCausalLM", require_eager_decode_bound=True
            )
            cfg.speculative_algorithm = "EAGLE"
            cfg.speculative_num_draft_tokens = 2
            cfg.speculative_eagle_topk = 4
            with self.assertRaisesRegex(ValueError, "256"):
                config.validate_mega_moe_token_budget(
                    cfg, "DeepseekV4ForCausalLM", require_eager_decode_bound=True
                )
            cfg.max_running_requests = None
            for arch, kwargs in (
                ("DeepseekV4ForCausalLM", dict(require_eager_decode_bound=True)),
                ("Glm5NextForConditionalGeneration", dict(ppu_channelwise_fp8=True)),
                ("MiniMaxM3SparseForCausalLM", {}),
            ):
                with self.assertRaisesRegex(ValueError, "max-running-requests"):
                    config.validate_mega_moe_token_budget(cfg, arch, **kwargs)

    def test_prefill_budget_includes_graphs_max_tokens_cp_and_dp(self):
        for arch in fp8.CHANNELWISE_FP8_ARCHS:
            cfg = args(disaggregation_mode="prefill", max_prefill_tokens=128)
            with patch.object(hook, "resolving_view", return_value=cfg):
                with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                    config.validate_mega_moe_token_budget(
                        cfg, arch, ppu_channelwise_fp8=True
                    )
                cfg.enable_prefill_cp, cfg.attn_cp_size = True, 2
                config.validate_mega_moe_token_budget(
                    cfg, arch, ppu_channelwise_fp8=True
                )
                cfg.enable_prefill_cp, cfg.attn_cp_size = False, 1
                cfg.max_prefill_tokens = 32
                cfg.cuda_graph_config.prefill = NS(backend="full", max_bs=129, bs=[256])
                with self.assertRaisesRegex(ValueError, "256"):
                    config.validate_mega_moe_token_budget(
                        cfg, arch, ppu_channelwise_fp8=True
                    )
                cfg.cuda_graph_config.prefill = NS(backend="disabled", max_bs=0, bs=[])
                cfg.attn_dp_size, cfg.tp_size = 2, 4
                cfg.max_prefill_tokens = 64
                config.validate_mega_moe_token_budget(
                    cfg, arch, ppu_channelwise_fp8=True
                )
                cfg.max_prefill_tokens = 65
                with self.assertRaisesRegex(ValueError, "required_per_rank=66"):
                    config.validate_mega_moe_token_budget(
                        cfg, arch, ppu_channelwise_fp8=True
                    )

    def test_minimax_and_glm_mask_inputs_routes_shared_output_and_idle(self):
        from sglang.srt.models.minimax_m3 import MiniMaxM3MoE

        self.stack.enter_context(
            patch(
                "sglang.srt.hardware_backend.sail.moe.mega_moe.get_exec",
                return_value=NS(moe=NS(enable_eplb=False)),
            )
        )
        self.fp8_apis()
        experts = self.experts()
        experts._minimax_activation = "swigluoai"
        experts.moe_runner_config = NS(swiglu_limit=10.0)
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
        moe = NS(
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
            _add_shared=lambda y, s, forked: y + s if s is not None else y,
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
        minimax, next_residual = MiniMaxM3MoE.forward_mega_moe(moe, x, batch)
        self.assertIsNone(next_residual)
        self.assertTrue(torch.isfinite(shared_inputs[-1]).all())
        self.assertEqual(shared_inputs[-1][2].count_nonzero().item(), 0)
        torch.testing.assert_close(minimax[:2], torch.full_like(minimax[:2], 4.25))
        self.assertEqual(minimax[2].count_nonzero().item(), 0)
        self.assertEqual(
            self.dg.fp8_fp8_mega_moe.call_args.kwargs["activation_alpha"], 1.7
        )
        with patch.object(sail, "should_use_mega_gate", return_value=False):
            glm = mega_moe.forward_mega_moe(moe, x, batch)
        torch.testing.assert_close(glm[:2], torch.full_like(glm[:2], 7.5))
        self.assertEqual(glm[2].count_nonzero().item(), 0)
        dispatch = self.dg.mega_moe_pre_dispatch.call_args
        self.assertTrue(torch.all(dispatch.args[1][2] == -1))
        self.assertTrue(torch.all(dispatch.args[2][2] == 0))
        self.assertTrue(torch.isfinite(dispatch.args[0]).all())
        batch.num_token_non_padded = torch.tensor(0)
        idle, next_residual = MiniMaxM3MoE.forward_mega_moe(moe, x[:0], batch)
        self.assertIsNone(next_residual)
        self.assertEqual(idle.shape, (0, 256))
        self.assertEqual(self.dg.fp8_fp8_mega_moe.call_args.args[0].shape, (1, 256))
        self.assertEqual(
            self.dg.mega_moe_pre_dispatch.call_args.kwargs["num_tokens"], 0
        )

    def test_deepseek_loader_validates_before_cast_and_before_post_load(self):
        from sglang.srt.models import deepseek_v4

        prefix = "model.layers.0.mlp.experts"
        params = {}
        for suffix in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            parameter = torch.nn.Parameter(torch.empty(1), requires_grad=False)
            parameter.weight_loader = Mock()
            params[f"{prefix}.{suffix}"] = parameter
        stub = NS(
            model=NS(start_layer=0, end_layer=1, layers=[]),
            config=NS(
                n_routed_experts=1,
                num_hidden_layers=1,
                model_type="deepseek_v41",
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
        with patch.object(int8, "selected", return_value=True):
            with self.assertRaisesRegex(ValueError, "INT8 weight"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    stub, [(weights[0][0], weights[0][1].bfloat16()), *weights[1:]]
                )
            params[f"{prefix}.w13_weight"].weight_loader.assert_not_called()
            with self.assertRaisesRegex(ValueError, "missing expert shards"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(stub, weights[:-1])
            stub.post_load_weights.assert_not_called()
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(stub, weights)
        stub.post_load_weights.assert_called_once()
        self.assertTrue(params[f"{prefix}.w13_weight"]._sm80_int8_checkpoint_validated)
        self.assertEqual(
            params[f"{prefix}.w2_weight_scale"].weight_loader.call_args.args[1].shape,
            (8, 1),
        )

    def test_model_config_initialization_defers_only_sail_sm80_layout(self):
        from sglang.srt.configs import model_config as mc

        class InitializationComplete(Exception):
            pass

        for is_sail, sm, quant in (
            (True, 80, "w8a8_int8"),
            (True, 80, None),
            (True, 89, "w8a8_int8"),
            (False, 80, "w8a8_int8"),
        ):
            events = []
            hf = mc.PretrainedConfig(
                architectures=["DeepseekV4ForCausalLM"],
                model_type="deepseek_v41",
                vision_n_layers=0,
                n_group=8,
                topk_group=4,
                quantization_config={},
            )
            instance = object.__new__(mc.ModelConfig)

            def resolve(config):
                events.append("resolve")
                config.quantization = quant

            def probe(path):
                events.append("probe")
                return True

            with ExitStack() as stack:
                stack.enter_context(override_platform(is_sail=is_sail, device_sm=sm))
                stack.enter_context(
                    patch("sglang.srt.utils.is_sail", return_value=is_sail)
                )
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
                    patch.object(
                        mc, "_get_and_verify_dtype", return_value=torch.bfloat16
                    )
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
                # Stop after real initialization, before unrelated EOS/sampling setup.
                stack.enter_context(
                    patch.object(
                        mc.ModelConfig,
                        "_get_hf_eos_token_id",
                        side_effect=InitializationComplete,
                    )
                )
                with self.assertRaises(InitializationComplete):
                    mc.ModelConfig.__init__(
                        instance, "/checkpoint", enable_multimodal=False
                    )
            expected = (
                (["resolve"] if quant == "w8a8_int8" else ["resolve", "probe"])
                if is_sail and sm == 80
                else ["probe", "resolve"]
            )
            self.assertEqual(events, expected)
            self.assertEqual(instance.is_fp4_experts, expected != ["resolve"])
            self.assertEqual(instance.hf_config.topk_group, 8)

    def test_isolation_projection_keeps_cuda_changes_and_rejects_active_state(self):
        verifier = runpy.run_path(
            str(
                Path(__file__).resolve().parents[3]
                / "test/manual/moe/verify_sail_megamoe_isolation.py"
            )
        )
        gate = verifier["CudaProjection"]
        projection = verifier["MigrationProjection"]

        def projected(source):
            return projection().visit(gate().visit(ast.parse(source)))

        original = "def run():\n    cuda_kernel()\n"
        guarded = (
            "def run():\n    if get_platform().is_sail:\n"
            "        ppu_kernel()\n    else:\n        cuda_kernel()\n"
        )
        self.assertEqual(ast.dump(projected(original)), ast.dump(projected(guarded)))
        self.assertNotEqual(
            ast.dump(projected(original)),
            ast.dump(
                projected(guarded.replace("cuda_kernel()", "wrong_cuda_kernel()"))
            ),
        )
        used_input = (
            "def apply_weights(dispatch_output):\n"
            "    x = dispatch_output.hidden_states\n    return x\n"
        )
        missing_input = used_input.replace(
            "    x = dispatch_output.hidden_states\n", ""
        )
        self.assertNotEqual(
            ast.dump(projected(used_input)), ast.dump(projected(missing_input))
        )
        for source in (
            "def run():\n    self.use_ppu_mega_moe = True\n",
            "def run():\n    valid_rows = torch.ones(1)\n",
            "def run():\n    validate_mega_moe_token_budget(None, 'x', ppu_channelwise_fp8=True)\n",
        ):
            with self.assertRaises(AssertionError):
                projected(source)

    def test_non_sail_quantization_shape_and_budget_are_unchanged(self):
        with (
            override_platform(is_sail=False),
            patch.object(mega_moe, "_is_sail", False),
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


class TestSailMoeA2aBackend(CustomTestCase):
    """Preserve MegaMoE in the platform hook; validate SAIL SM and precision APIs."""

    def setUp(self):
        super().setUp()
        self.addCleanup(environ._drop_frozen_reads)
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Isolate switches modified by the hook and MegaMoE precision opt-ins.
        stack.enter_context(
            patch.object(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS, "default", 2)
        )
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
                        self.assertEqual(reserved_sms.default, 0 if is_sail else 2)
                        self.assertEqual(reserved_sms.get(), expected)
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
                    self.assertEqual(reserved_sms.get(), 0 if is_sail else 2)
                    self.assertFalse(reserved_sms.is_set())
                    reserved_sms.set(8)
                    self.assertEqual(reserved_sms.get(), 8)
                    self.assertTrue(reserved_sms.is_set())
                    self._run_hook("megamoe")
                    self.assertEqual(reserved_sms.get(), 8)
                    self.assertTrue(reserved_sms.is_set())

    def test_mega_moe_reserved_sms_default_change_invalidates_frozen_reads(self):
        """Default updates invalidate cached reads without replacing explicit values."""
        reserved_sms = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        with (
            reserved_sms.override(""),
            patch.object(environ, "_frozen_reads", {}),
        ):
            self.assertEqual(reserved_sms.get(), 2)
            reserved_sms.set_default(0)
            self.assertEqual(reserved_sms.get(), 0)
            self.assertFalse(reserved_sms.is_set())
            reserved_sms.set(8)
            self.assertEqual(reserved_sms.get(), 8)
            reserved_sms.set_default(2)
            self.assertEqual(reserved_sms.get(), 8)
            self.assertTrue(reserved_sms.is_set())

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
