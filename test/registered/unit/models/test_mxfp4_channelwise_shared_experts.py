"""Mixed MXFP4/FP8 shared experts must keep their separate linear layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.topk import TopKOutputFormat
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config
from sglang.srt.models import deepseek_v2
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Gate(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.e_score_correction_bias = torch.zeros(4)


class _Experts(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.should_fuse_routed_scaling_factor_in_topk = False
        self.runner_backend = MoeRunnerBackend.TRITON
        self.routing_method_type = kwargs["routing_method_type"]


class _TopK(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.topk_config = SimpleNamespace(
            apply_routed_scaling_factor_on_output=False,
            output_format=TopKOutputFormat.STANDARD,
        )

    def bind_runner_backend(self, *args, **kwargs):
        pass


class _SharedLinears(nn.Module):
    """Real quantized linears without a distributed process group."""

    def __init__(self, hidden_size, intermediate_size, quant_config, prefix, **kwargs):
        super().__init__()
        self.swiglu_limit = None
        self.gate_up_proj = ReplicatedLinear(
            hidden_size,
            2 * intermediate_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=prefix + ".gate_up_proj",
        )
        self.gate_up_proj.output_size_per_partition = 2 * intermediate_size
        self.down_proj = ReplicatedLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix=prefix + ".down_proj",
        )


class TestMxfp4SharedExperts(unittest.TestCase):
    def test_explicit_shared_precision_vetoes_packed_fusion(self):
        for field in ("ignored_layers", "fp8_channelwise_layers"):
            for name in (
                "model.language_model.layers.10.mlp.shared_experts.down_proj",
                "model.layers.10.mlp.shared_experts.gate_proj",
            ):
                with self.subTest(field=field, name=name):
                    config = Mxfp4Config(**{field: [name]})
                    self.assertFalse(config.can_fuse_shared_expert())

    def test_unrelated_precision_entries_keep_fusion_available(self):
        for names in (
            None,
            [],
            ["lm_head", "model.layers.10.self_attn.q_a_proj"],
            ["model.layers.10.mlp.shared_expert_gate"],
        ):
            with self.subTest(names=names):
                config = Mxfp4Config(ignored_layers=names, fp8_channelwise_layers=names)
                self.assertTrue(config.can_fuse_shared_expert())

    def _construct(self, quant_config):
        override = get_context().override_server_args(
            disable_shared_experts_fusion=True, moe_runner_backend="triton"
        )
        override.install()
        self.addCleanup(override.restore)
        config = SimpleNamespace(
            model_type="deepseek_v3",
            routed_scaling_factor=1.0,
            n_shared_experts=1,
            n_routed_experts=4,
            hidden_act="silu",
            hidden_size=128,
            moe_intermediate_size=128,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            quantization_config={},
        )
        with (
            get_parallel().override(
                tp_size=1, moe_tp_size=1, moe_ep_size=1, moe_dp_size=1
            ),
            patch.object(deepseek_v2, "get_num_fused_shared_experts", return_value=0),
            patch.object(deepseek_v2, "MoEGate", _Gate),
            patch.object(deepseek_v2, "TopK", _TopK),
            patch.object(deepseek_v2, "get_moe_impl_class", return_value=_Experts),
            patch.object(deepseek_v2, "DeepseekV2MLP", _SharedLinears),
            patch.object(deepseek_v2, "_is_npu", False),
            patch.object(deepseek_v2, "_use_aiter", False),
        ):
            return deepseek_v2.DeepseekV2MoE(
                config, 10, quant_config=quant_config, prefix="model.layers.10.mlp"
            )

    def test_channelwise_shared_linears_construct_without_block_config(self):
        model = self._construct(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))
        self.assertTrue(model.shared_experts_is_fp8)
        self.assertIsNone(model.shared_experts_weight_block_size)
        self.assertEqual(
            model.shared_experts.gate_up_proj.weight.dtype, torch.float8_e4m3fn
        )
        self.assertEqual(
            model.shared_experts.down_proj.weight.dtype, torch.float8_e4m3fn
        )

    def test_block_fp8_shared_linears_preserve_block_size(self):
        model = self._construct(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        self.assertTrue(model.shared_experts_is_fp8)
        self.assertEqual(model.shared_experts_weight_block_size, [128, 128])


if __name__ == "__main__":
    unittest.main()
