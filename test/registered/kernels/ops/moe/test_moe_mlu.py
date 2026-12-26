"""Check MLU MoE runner selection, expert outputs and routed scaling."""

import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.mlu.kernels.moe import (
    deepseek_moe_reference,
    make_deepseek_moe,
    moe_reference,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


def _make_layer(*, top_k=2, params_dtype=torch.bfloat16, **kwargs):
    return FusedMoE(
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        layer_id=0,
        top_k=top_k,
        params_dtype=params_dtype,
        **kwargs,
    )


def _run_moe(layer, x, ids, weights):
    topk_output = StandardTopKOutput(
        topk_weights=weights.to("mlu"),
        topk_ids=ids.to("mlu"),
        router_logits=None,
    )
    return layer(x.to("mlu"), topk_output).cpu()


class TestMoeMLU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        setup_single_process_dist(cls)

    def _use_runner(self, backend: MoeRunnerBackend):
        self.enterContext(
            get_context().override_server_args(
                device="mlu",
                moe_runner_backend=backend.value,
                moe_a2a_backend="none",
                disable_cuda_graph=True,
                disable_shared_experts_fusion=True,
            )
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=backend,
                runner_backend_explicit=not backend.is_auto(),
                a2a_backend=MoeA2ABackend.NONE,
            )
        )

    def test_auto_runner_selection(self):
        """Select the runner before allocating its expert biases."""
        self._use_runner(MoeRunnerBackend.AUTO)
        for dtype, activation, backend, bias_dtype in (
            (torch.float16, "silu", MoeRunnerBackend.TRITON, torch.float32),
            (torch.bfloat16, "silu", MoeRunnerBackend.MLU, torch.bfloat16),
            (torch.bfloat16, "gelu", MoeRunnerBackend.TRITON, torch.float32),
        ):
            with self.subTest(dtype=dtype, activation=activation):
                layer = _make_layer(
                    params_dtype=dtype, activation=activation, with_bias=True
                )
                self.assertEqual(layer.runner_backend, backend)
                self.assertEqual(layer.w13_weight_bias.dtype, bias_dtype)
                self.assertEqual(layer.w2_weight_bias.dtype, bias_dtype)

    def test_auto_triton_single_token_compile(self):
        """The native compile path assumes gated experts and output weighting."""
        self._use_runner(MoeRunnerBackend.AUTO)
        for options in (dict(is_gated=False), dict(apply_router_weight_on_input=True)):
            with self.subTest(**options):
                layer = _make_layer(top_k=1, **options)
                self.assertEqual(layer.runner_backend, MoeRunnerBackend.TRITON)
                method = layer.quant_method
                method.enter_torch_compile(num_tokens=1)
                self.addCleanup(method.leave_torch_compile)
                self.assertEqual(method._forward_method, method.forward_mlu)

    def test_triton_runner(self):
        """TopK-scaled routes must not be scaled again by the model's MoE block."""
        self._use_runner(MoeRunnerBackend.TRITON)
        torch.manual_seed(17)
        x = torch.randn(7, 128, dtype=torch.bfloat16)
        ids = torch.tensor([[2, 0], [0, 2], [3, 0], [1, 2], [2, 0], [0, 3], [2, 1]])
        weights = torch.rand(7, 2) * 1.3 + 0.1
        for top_k in (2, 1):
            with self.subTest(top_k=top_k):
                case_ids = ids[:, :top_k].contiguous()
                case_weights = weights[:, :top_k].contiguous()
                # Routing weights already include the factor.
                layer = _make_layer(top_k=top_k, routed_scaling_factor=2.5).to("mlu")
                for parameter in layer.parameters():
                    parameter.normal_(std=0.05)
                self.assertEqual(layer.runner_backend, MoeRunnerBackend.TRITON)
                expected = moe_reference(layer, x, case_ids, case_weights)
                actual = _run_moe(layer, x, case_ids, case_weights)
                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)

        # Check scaling at the model boundary, before adding the shared expert.
        model = make_deepseek_moe(hidden_size=128)
        expected = deepseek_moe_reference(model, x, model.experts)
        actual = model(x.to("mlu"))
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=7.5e-3)

    def test_unquantized_standard_dispatch(self):
        # Reordering or weighting the wrong route must change the output;
        # padding must neither run an expert nor leak its bias into the result.
        self._use_runner(MoeRunnerBackend.MLU)
        torch.manual_seed(17)
        x = torch.randn(7, 256, dtype=torch.bfloat16)
        x[0].zero_()
        ids = torch.tensor([[2, 0], [0, 2], [2, -1], [-1, 0], [-1, -1], [0, 2], [2, 0]])
        weights = torch.rand(7, 2) * 1.3 + 0.1

        for with_bias in (False, True):
            layer = FusedMoE(
                num_experts=4,  # Experts 1 and 3 receive no tokens.
                hidden_size=256,
                intermediate_size=128,
                layer_id=0,
                top_k=2,
                params_dtype=torch.bfloat16,
                with_bias=with_bias,
            )
            for parameter in layer.parameters():
                parameter.normal_(std=0.05)
            layer.to("mlu")
            self.assertEqual(layer.runner_backend, MoeRunnerBackend.MLU)

            for case, case_ids in (
                ("mixed", ids),
                ("all_padding", torch.full_like(ids, -1)),
                ("empty", ids[:0]),
            ):
                with self.subTest(with_bias=with_bias, routing=case):
                    case_x = x[: case_ids.shape[0]]
                    case_weights = weights[: case_ids.shape[0]]
                    expected = moe_reference(layer, case_x, case_ids, case_weights)
                    actual = _run_moe(layer, case_x, case_ids, case_weights)
                    # Allow TMO's approximate SiLU and subsequent BF16 rounding.
                    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=3e-3)
                    padded = actual[case_ids.eq(-1).all(dim=1)]
                    torch.testing.assert_close(
                        padded, torch.zeros_like(padded), rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
