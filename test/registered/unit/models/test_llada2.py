"""Unit tests for LLaDA2 model validation and routing metadata."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.moe import RouterGate
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.models.llada2 import (
    LLaDA2MoeSparseMoeBlock,
    _prepare_llada2_language_weights,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestLLaDA2BlockRoutingValidation(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON, a2a_backend=MoeA2ABackend.NONE
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )

    def _build_experts(self, method):
        with patch.object(method, "create_weights"):
            return FusedMoE(
                num_experts=4,
                top_k=2,
                hidden_size=8,
                intermediate_size=256,
                layer_id=0,
                quant_method=method,
            )

    def test_fused_scaling_contract_applies_scale_once(self):
        block = LLaDA2MoeSparseMoeBlock.__new__(LLaDA2MoeSparseMoeBlock)
        nn.Module.__init__(block)
        block.layer_id = 0
        block.routed_scaling_factor = 2.5
        block.topk = SimpleNamespace(
            topk_config=SimpleNamespace(allow_routed_experts_capture=False)
        )
        block.experts = SimpleNamespace(
            runner_backend=None, should_fuse_routed_scaling_factor_in_topk=True
        )

        router_logits = torch.zeros((1, 4), dtype=torch.float32)
        topk_weights = torch.tensor([[0.25, 0.75]], dtype=torch.float32)
        topk_ids = torch.tensor([[0, 1]], dtype=torch.int32)

        result = block._make_block_topk_output(
            router_logits,
            topk_weights,
            topk_ids,
        )

        torch.testing.assert_close(
            result.topk_weights,
            topk_weights * block.routed_scaling_factor,
        )
        torch.testing.assert_close(topk_weights, torch.tensor([[0.25, 0.75]]))
        self.assertIs(result.topk_ids, topk_ids)
        self.assertIs(result.router_logits, router_logits)


class TestLLaDA2LanguageModel(CustomTestCase):
    def test_fp32_router_logits_are_not_rounded_to_the_activation_dtype(self):
        """An fp32 router must score bf16 activations in fp32, as the reference does."""
        config = SimpleNamespace(
            num_experts=4, hidden_size=8, moe_router_enable_expert_bias=True
        )
        gate = RouterGate(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            params_dtype=torch.float32,
            has_correction_bias=config.moe_router_enable_expert_bias,
            correction_bias_name="expert_bias",
        )
        with torch.no_grad():
            gate.weight.copy_(torch.arange(32).reshape(4, 8) / 37)
        hidden = (torch.arange(24).reshape(3, 8) / 19).to(torch.bfloat16)

        logits = gate(hidden)

        self.assertEqual(logits.dtype, torch.float32)
        expected = F.linear(hidden.float(), gate.weight)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)

    def test_language_checkpoint_layout_is_normalized(self):
        """Prefixed names and fused expert tensors load as the native layout."""
        fused = torch.arange(24).reshape(2, 3, 4)
        fused_scale = torch.rand(2, 1, 1)
        lm_head = torch.randn(4, 3)

        expanded = list(
            _prepare_llada2_language_weights(
                [
                    ("model.language_model.layers.1.mlp.experts.gate_proj", fused),
                    (
                        "model.language_model.layers.1.mlp.experts.gate_proj_scale",
                        fused_scale,
                    ),
                    ("model.lm_head.weight", lm_head),
                ],
                num_experts=2,
            )
        )

        self.assertEqual(
            [name for name, _ in expanded],
            [
                "model.layers.1.mlp.experts.0.gate_proj.weight",
                "model.layers.1.mlp.experts.1.gate_proj.weight",
                "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv",
                "model.layers.1.mlp.experts.1.gate_proj.weight_scale_inv",
                "lm_head.weight",
            ],
        )
        torch.testing.assert_close(expanded[0][1], fused[0])
        torch.testing.assert_close(expanded[1][1], fused[1])
        torch.testing.assert_close(expanded[2][1], fused_scale[0])
        torch.testing.assert_close(expanded[3][1], fused_scale[1])
        torch.testing.assert_close(expanded[4][1], lm_head)
        with self.assertRaisesRegex(ValueError, "expected first dimension 2"):
            list(
                _prepare_llada2_language_weights(
                    [("model.layers.1.mlp.experts.down_proj", torch.empty(3, 4, 5))],
                    num_experts=2,
                )
            )


if __name__ == "__main__":
    unittest.main()
