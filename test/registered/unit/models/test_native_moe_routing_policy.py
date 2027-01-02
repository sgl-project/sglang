"""Model routing policies retain equivalent native selectors and materialized fallbacks."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.layers.moe.topk as topk_module
from sglang.srt.batch_overlap.operations import _StateDict
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import TopKOutputFormat
from sglang.srt.layers.moe.utils import (
    DeepEPMode,
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_flags, get_model, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestNativeMoeRoutingPolicy(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )
        self.enterContext(get_model().override(shared_experts=SharedExpertsConfig()))
        self.enterContext(patch.object(Fp8MoEMethod, "create_weights"))
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_device",
                return_value="cpu",
            )
        )
        self.quant_config = Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
        self.logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]])
        self.bias = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0])

    def _mimo(self, *, bias=True, renormalize=True):
        from sglang.srt.models.mimo_v2 import MiMoV2MoE

        config = SimpleNamespace(
            n_routed_experts=8,
            num_experts_per_tok=2,
            hidden_size=4,
            moe_intermediate_size=128,
            hidden_act="silu",
            topk_method="noaux_tc" if bias else "group_limited_greedy",
            norm_topk_prob=renormalize,
            n_group=2,
            topk_group=1,
            scoring_func="sigmoid" if bias else "softmax",
        )
        block = MiMoV2MoE(config, layer_id=0, quant_config=self.quant_config)
        if bias:
            block.gate.e_score_correction_bias.data.copy_(self.bias)
        return block

    def _qwen3(self):
        from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock

        config = SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            hidden_size=4,
            moe_intermediate_size=128,
        )
        return Qwen3MoeSparseMoeBlock(0, config, quant_config=self.quant_config)

    def _bailing(self, *, grouped, bias, renormalize=True):
        from sglang.srt.models.bailing_moe import BailingMoESparseMoeBlock

        config = SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            num_shared_experts=None,
            hidden_size=4,
            moe_intermediate_size=128,
            hidden_act="silu",
            n_group=2 if grouped else 0,
            topk_group=1 if grouped else 0,
            norm_topk_prob=renormalize,
            routed_scaling_factor=2.5,
            moe_router_enable_expert_bias=bias,
        )
        block = BailingMoESparseMoeBlock(
            config=config, layer_id=0, quant_config=self.quant_config
        )
        if bias:
            block.gate.expert_bias.data.copy_(self.bias)
        return block

    def _cohere(self, *, renormalize):
        from sglang.srt.models.cohere2_moe import Cohere2MoeSparseMoeBlock

        return Cohere2MoeSparseMoeBlock(
            config=SimpleNamespace(
                num_experts=8,
                num_experts_per_tok=2,
                hidden_size=4,
                intermediate_size=128,
                expert_selection_fn="sigmoid",
                norm_topk_prob=renormalize,
            ),
            layer_id=0,
            quant_config=self.quant_config,
        )

    def _implicit_bailing_policy(
        self, kind, *, grouped=True, bias=True, renormalize=True, block_routing=False
    ):
        from sglang.srt.models.bailing_moe_linear import BailingMoE as LinearBailingMoE
        from sglang.srt.models.bailing_moe_v3 import BailingMoE
        from sglang.srt.models.llada2 import LLaDA2MoeSparseMoeBlock

        factory = {
            "v3": BailingMoE,
            "linear": LinearBailingMoE,
            "llada2": LLaDA2MoeSparseMoeBlock,
        }[kind]
        config = SimpleNamespace(
            num_experts=8,
            num_experts_per_tok=2,
            num_shared_experts=None if kind == "llada2" else 0,
            hidden_size=4,
            moe_intermediate_size=128,
            hidden_act="silu",
            n_group=2 if grouped else 0,
            topk_group=1 if grouped else 0,
            norm_topk_prob=renormalize,
            routed_scaling_factor=2.5,
            moe_router_enable_expert_bias=bias,
            score_function="sigmoid" if bias else "softmax",
            expert_capacity=4 if block_routing else None,
            block_size=2,
        )
        result = factory(config=config, layer_id=0, quant_config=self.quant_config)
        if bias:
            result.gate.expert_bias.data.copy_(self.bias)
        return result

    @staticmethod
    def _weighted_experts(ids, weights, hidden_states):
        values = ids.float() + 1
        return (values * weights).sum(dim=-1, keepdim=True).expand_as(hidden_states)

    def _native_output(self, block, *, block_quant=True):
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

        hidden_states = torch.ones((1, 4))
        self.assertEqual(
            block.topk.topk_config.output_format, TopKOutputFormat.BYPASSED
        )
        routing = block.topk.forward_cuda(hidden_states, self.logits)
        policy = block.experts.routing_method_type
        self.assertEqual(block.experts.moe_runner_config.routing_method_type, policy)

        def native_kernel(
            *, routing_logits, routing_method_type, output=None, **kwargs
        ):
            self.assertEqual(routing_method_type, policy)
            if not block_quant:
                # DeepSeekV3 routing keeps the gate's FP32 logits; others get BF16.
                expected_dtype = (
                    torch.float32
                    if routing_method_type == RoutingMethodType.DeepSeekV3
                    and self.logits.dtype == torch.float32
                    else torch.bfloat16
                )
                self.assertEqual(routing_logits.dtype, expected_dtype)
                self.assertFalse(kwargs["use_routing_scales_on_input"])
            if routing_method_type == RoutingMethodType.DeepSeekV3:
                scores = routing_logits.float().sigmoid()
                choices = scores + kwargs["routing_bias"]
                group_scores = choices.reshape(1, 2, 4).topk(2, dim=-1).values.sum(-1)
                selected = group_scores.argmax(-1).item()
                ids = choices[:, selected * 4 : (selected + 1) * 4].topk(2).indices
                ids = ids + selected * 4
                weights = scores.gather(1, ids)
            elif routing_method_type == RoutingMethodType.SigmoidRenorm:
                weights, ids = routing_logits.float().sigmoid().topk(2)
            else:
                self.assertEqual(
                    routing_method_type, RoutingMethodType.RenormalizeNaive
                )
                weights, ids = routing_logits.float().softmax(-1).topk(2)
            weights = weights / weights.sum(-1, keepdim=True)
            weights = weights * kwargs["routed_scaling_factor"]
            result = self._weighted_experts(ids, weights, hidden_states)
            if output is None:
                return result.to(torch.bfloat16)
            output.copy_(result)

        quant_info = flashinfer_trtllm.FlashInferTrtllmFp8MoeQuantInfo(
            w13_weight=torch.empty(8, 256, 4),
            w2_weight=torch.empty(8, 4, 128),
            global_num_experts=8,
            local_expert_offset=0,
            local_num_experts=8,
            intermediate_size=128,
            routing_method_type=policy,
            block_quant=block_quant,
            weight_block_k=128,
            w13_weight_scale_inv=torch.ones(8, 2, 1),
            w2_weight_scale_inv=torch.ones(8, 1, 1),
            w13_input_scale=torch.ones(1),
            output1_scales_scalar=torch.ones(8),
            output1_scales_gate_scalar=torch.ones(8),
            output2_scales_scalar=torch.ones(8),
        )
        provider = ModuleType("flashinfer.fused_moe")
        provider.Fp8QuantizationType = SimpleNamespace(MxFp8=1, DeepSeekFp8=0)
        with (
            patch.dict(sys.modules, {"flashinfer.fused_moe": provider}),
            patch.object(
                flashinfer_trtllm,
                "per_token_group_quant_fp8",
                return_value=(hidden_states, torch.ones((1, 1))),
            ),
            patch.object(
                flashinfer_trtllm,
                "trtllm_fp8_block_scale_moe_out_wrapper",
                side_effect=native_kernel,
            ),
            patch.object(
                flashinfer_trtllm,
                "scaled_fp8_quant",
                return_value=(hidden_states, torch.ones(1)),
            ),
            patch.object(
                flashinfer_trtllm,
                "trtllm_fp8_per_tensor_scale_moe_wrapper",
                side_effect=native_kernel,
            ),
        ):
            return flashinfer_trtllm.fused_experts_none_to_flashinfer_trtllm_fp8(
                StandardDispatchOutput(hidden_states, None, routing),
                quant_info,
                block.experts.moe_runner_config,
            ).hidden_states

    @torch.no_grad()
    def test_tbo_dispatch_preserves_padded_idle_rows(self):
        """Skipping padded idle rows leaves EP dispatch with fewer routes than activations."""
        ctx = ForwardContext(
            attn_backend=None,
            moe_num_token_non_padded=lambda: torch.tensor(0, dtype=torch.int32),
        )
        with (
            get_parallel().override(tp_size=2, attn_dp_size=2, moe_ep_size=2),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON,
                a2a_backend=MoeA2ABackend.DEEPEP,
                deepep_mode=DeepEPMode.NORMAL,
            ),
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.create_moe_dispatcher",
                side_effect=lambda *args, **kwargs: Mock(spec=["dispatch_a"]),
            ),
            # Use eager Torch selectors so the CPU test needs no compiled kernels.
            patch.object(
                topk_module, "fused_topk_native", topk_module.fused_topk_torch_native
            ),
            patch.object(
                topk_module,
                "biased_grouped_topk",
                topk_module.biased_grouped_topk_impl.eager,
            ),
        ):
            for block in (self._qwen3(), self._mimo()):
                with self.subTest(model=type(block).__name__):
                    block.topk.topk_config.torch_native = True
                    block.gate.weight.copy_(self.logits.T / 4)

                    state = _StateDict()
                    state.forward_batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)
                    state.hidden_states_mlp_input = torch.ones(1, 4)
                    state.tbo_subbatch_index = 1

                    with forward_context(ctx):
                        block.op_gate(state)
                        block.op_select_experts(state)
                        block.op_dispatch_a(state)

                    args = block.experts.dispatcher.dispatch_a.call_args.kwargs
                    routes = args["topk_output"]
                    self.assertEqual(args["hidden_states"].shape, (1, 4))
                    self.assertEqual(routes.topk_ids.shape, (1, 2))
                    self.assertEqual(routes.topk_weights.shape, (1, 2))
                    self.assertTrue((routes.topk_ids == -1).all().item())

    def test_unpadded_per_tensor_fp8_keeps_the_logits_policy_and_scale(self):
        """The routed adapter must not alter an admitted logits-only invocation."""
        block = self._implicit_bailing_policy("v3")
        output = self._native_output(block, block_quant=False)
        scores = self.logits[:, 4:6].sigmoid()
        weights = scores / scores.sum(-1, keepdim=True) * 2.5
        expected = self._weighted_experts(torch.tensor([[4, 5]]), weights, output).to(
            torch.bfloat16
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_mimo_grouped_bias_retains_native_selection_and_weights(self):
        """Equivalent grouped routing must not incur materialized dispatch."""
        block = self._mimo()
        output = self._native_output(block)
        weights = self.logits[:, 4:6].sigmoid()
        weights = weights / weights.sum(-1, keepdim=True)
        expected = self._weighted_experts(torch.tensor([[4, 5]]), weights, output)
        torch.testing.assert_close(output, expected)
        for bias, renormalize in ((False, True), (True, False)):
            with self.subTest(bias=bias, renormalize=renormalize):
                fallback = self._mimo(bias=bias, renormalize=renormalize)
                self.assertEqual(
                    fallback.topk.topk_config.output_format, TopKOutputFormat.STANDARD
                )

    def test_bailing_native_subsets_preserve_nonunit_scale(self):
        """Native declarations must match the configured router, including its factor."""
        for grouped, bias, ids in ((True, True, [4, 5]), (False, False, [0, 1])):
            with self.subTest(grouped=grouped):
                block = self._bailing(grouped=grouped, bias=bias)
                output = self._native_output(block)
                scores = self.logits.sigmoid() if bias else self.logits.softmax(-1)
                indices = torch.tensor([ids])
                weights = scores.gather(1, indices)
                weights = weights / weights.sum(-1, keepdim=True) * 2.5
                torch.testing.assert_close(
                    output, self._weighted_experts(indices, weights, output)
                )
        for grouped, bias, renormalize in (
            (True, False, True),
            (False, True, True),
            (False, False, False),
        ):
            with self.subTest(grouped=grouped, bias=bias, renormalize=renormalize):
                fallback = self._bailing(
                    grouped=grouped, bias=bias, renormalize=renormalize
                )
                self.assertEqual(
                    fallback.topk.topk_config.output_format, TopKOutputFormat.STANDARD
                )

    def test_cohere_normalized_sigmoid_keeps_native_and_finite_fallback(self):
        """Sigmoid normalization keeps the native policy and finite zero-score fallback."""
        block = self._cohere(renormalize=True)
        output = self._native_output(block)
        weights = self.logits[:, :2].sigmoid()
        weights = weights / weights.sum(-1, keepdim=True)
        torch.testing.assert_close(
            output, self._weighted_experts(torch.tensor([[0, 1]]), weights, output)
        )
        with (
            get_flags().moe.override(runner_backend=MoeRunnerBackend.TRITON),
            patch.object(
                topk_module,
                "fused_topk_native",
                side_effect=topk_module.fused_topk_torch_native,
            ),
        ):
            fallback = self._cohere(renormalize=True)
            routing = fallback.topk.forward_native(
                torch.ones((1, 4)), torch.full((1, 8), -1000.0)
            )
        self.assertTrue(torch.isfinite(routing.topk_weights).all().item())
        torch.testing.assert_close(routing.topk_weights, torch.zeros((1, 2)))
        fallback = self._cohere(renormalize=False)
        self.assertEqual(
            fallback.topk.topk_config.output_format, TopKOutputFormat.STANDARD
        )
        routing = fallback.topk.forward_native(torch.ones((1, 4)), self.logits)
        expected = self.logits.sigmoid().topk(2).values.sort(-1).values
        torch.testing.assert_close(routing.topk_weights.sort(-1).values, expected)


    def test_bailing_deepseek_v3_preserves_fp32_and_casts_fp16_to_bf16(self):
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        with set_default_torch_dtype(torch.float16):
            block = self._bailing(grouped=True, bias=True)
        self.logits = block.gate(torch.ones(1, 4, dtype=torch.half))
        self.assertEqual(self.logits.dtype, torch.half)
        self._native_output(block, block_quant=False)

        block_fp32 = self._bailing(grouped=True, bias=True)
        self.logits = block_fp32.gate(torch.ones(1, 4, dtype=torch.float32))
        self.assertEqual(self.logits.dtype, torch.float32)
        self._native_output(block_fp32, block_quant=False)


if __name__ == "__main__":
    unittest.main()
