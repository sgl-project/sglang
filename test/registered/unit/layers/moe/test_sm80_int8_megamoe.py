import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import mega_moe_hook
from sglang.srt.layers.moe import mega_moe_sm80
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM80INT8MegaMoE(CustomTestCase):
    def test_startup_validates_eager_decode_capacity(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="auto",
            quantization="w8a8_int8",
            disaggregation_mode="decode",
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=32)),
            max_running_requests=128,
            attn_dp_size=1,
            tp_size=1,
            speculative_algorithm=None,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", architectures=["DeepseekV4ForCausalLM"]
            ),
            quantization="w8a8_int8",
            is_fp4_experts=False,
            hf_quant_config={},
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80, is_hip=False),
            ),
            patch.object(mega_moe_hook, "model_config_of", return_value=model_config),
            patch.object(mega_moe_sm80, "require_sm80_int8_mega_moe_apis"),
            mega_moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                64
            ),
        ):
            with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.max_running_requests = 64
            mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.speculative_algorithm = "EAGLE"
            cfg.speculative_num_draft_tokens = 2
            cfg.speculative_eagle_topk = 4
            with self.assertRaisesRegex(ValueError, "required_per_rank=256"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)
            cfg.load_format = "remote_instance"
            with self.assertRaisesRegex(ValueError, "remote instance loading"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(None)

    def test_checkpoint_experts_are_validated_before_loading_and_packing(self):
        prefix = "model.layers.0.mlp.experts"
        params = {}
        for suffix in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            param = torch.nn.Parameter(torch.empty(1), requires_grad=False)
            param.weight_loader = Mock()
            params[f"{prefix}.{suffix}"] = param
        model = SimpleNamespace(
            model=SimpleNamespace(start_layer=0, end_layer=1, layers=[]),
            config=SimpleNamespace(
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
            remap_weight_name_to_dpsk_hf_format=lambda name, **kwargs: name,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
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
            weights.append((f"{name}.weight", torch.zeros(shape, dtype=torch.int8)))
            weights.append((f"{name}.weight_scale", torch.ones(shape[0])))
        with (
            patch.object(deepseek_v4, "_is_sail", True),
            patch.object(deepseek_v4, "get_device_sm", return_value=80),
            patch.object(deepseek_v4, "get_moe_a2a_backend") as backend,
        ):
            backend.return_value.is_megamoe.return_value = True
            name, tensor = weights[0]
            with self.assertRaisesRegex(ValueError, "INT8 weight"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [(name, tensor.to(torch.bfloat16)), *weights[1:]]
                )
            params[f"{prefix}.w13_weight"].weight_loader.assert_not_called()
            with self.assertRaisesRegex(ValueError, "floating-point channel scale"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [weights[0], (weights[1][0], torch.ones(1)), *weights[2:]]
                )
            with self.assertRaisesRegex(ValueError, "missing expert shards"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights[:-1])
            model.post_load_weights.assert_not_called()
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights)
        model.post_load_weights.assert_called_once()
        self.assertTrue(params[f"{prefix}.w13_weight"]._sm80_int8_checkpoint_validated)
        scale_call = params[f"{prefix}.w2_weight_scale"].weight_loader.call_args
        self.assertEqual(scale_call.args[1].shape, (8, 1))

    def test_packing_declares_export_and_online_update_guards(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight"):
            setattr(
                experts, name, torch.nn.Parameter(torch.zeros(1, requires_grad=False))
            )
            setattr(experts, f"{name}_scale", torch.nn.Parameter(torch.ones(1, 1)))
        transform = Mock(side_effect=lambda l1, l2: (l1, l2))
        with patch.dict(
            "sys.modules",
            {"deep_gemm": SimpleNamespace(transform_weights_for_mega_moe=transform)},
        ):
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
        transform.assert_called_once()
        self.assertIn("cannot be exported", experts._weight_export_error)
        self.assertIn("Online weight updates", experts._derived_weight_cache_error)

    def test_shared_expert_fusion_respects_projection_precision(self):
        prefix = "model.layers.0.mlp.shared_experts"
        self.assertTrue(W8A8Int8Config({}).can_fuse_shared_expert_at(prefix))
        for ignored in (f"{prefix}.gate_proj", r"re:.*\.shared_experts\.down_proj$"):
            with self.subTest(ignored=ignored):
                config = W8A8Int8Config({"ignore": [ignored]})
                self.assertFalse(config.can_fuse_shared_expert_at(prefix))


if __name__ == "__main__":
    unittest.main()
