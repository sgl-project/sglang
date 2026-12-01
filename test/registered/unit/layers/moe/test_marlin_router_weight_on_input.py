"""CPU unit tests for Marlin MoE layers that apply the router weight to the
expert input: the gate that admits them, the refusals with a w1 bias, the
callers that pass the flag to fused_marlin_moe, and the float32 top-k weights
the Marlin GEMM reads."""

import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe import moe_wna16_marlin
from sglang.srt.layers.moe.fused_moe_triton import fused_marlin_moe
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.marlin import (
    MarlinMoeQuantInfo,
    fused_experts_none_to_marlin,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import marlin_utils_fp4, mxfp4
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.layers.quantization.marlin_utils import (
    check_moe_marlin_supports_layer,
)
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _runner_config() -> MoeRunnerConfig:
    return MoeRunnerConfig(
        num_experts=4,
        num_local_experts=4,
        hidden_size=256,
        intermediate_size_per_partition=128,
        activation="silu",
        is_gated=True,
        apply_router_weight_on_input=True,
    )


def _dispatch_output(num_tokens: int = 2):
    # Nonzero inputs and a router weight other than 1, so a caller that also
    # scales the input or the output by the weight changes what the tests see.
    generator = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        hidden_states=torch.randn(num_tokens, 256, generator=generator).to(
            torch.bfloat16
        ),
        topk_output=SimpleNamespace(
            topk_weights=torch.full((num_tokens, 1), 0.5),
            topk_ids=torch.zeros(num_tokens, 1, dtype=torch.int32),
            router_logits=torch.zeros(num_tokens, 4),
        ),
    )


def _fake_fused_marlin_moe(seen: dict):
    """Records the call and returns its input unchanged, so the caller's output
    equals its input only if the caller leaves the router weight to the kernel."""

    def fake(*args, **kwargs):
        seen.update(kwargs)
        seen["args"] = args
        return kwargs.get("hidden_states", args[0] if args else None).clone()

    return fake


class TestMarlinRouterWeightOnInput(CustomTestCase):
    def test_gate_admits_router_weight_on_input_without_w13_bias(self):
        """The Marlin runner weights GEMM1's rows after adding the w13 bias, so
        only a layer without one can take its router weight on the input."""
        layer = SimpleNamespace(
            hidden_size=256,
            intermediate_size_per_partition=128,
            moe_runner_config=_runner_config(),
        )
        self.assertTrue(check_moe_marlin_supports_layer(layer, 128))
        self.assertFalse(check_moe_marlin_supports_layer(layer, 128, has_w13_bias=True))
        # AWQ and AutoRound pick a Marlin method that runs under auto only.
        moe = get_flags().moe
        self.addCleanup(setattr, moe, "runner_backend", moe.runner_backend)
        for backend, admitted in (
            (MoeRunnerBackend.AUTO, True),
            (MoeRunnerBackend.TRITON, False),
        ):
            moe.runner_backend = backend
            self.assertEqual(
                check_moe_marlin_supports_layer(layer, 128, auto_only=True), admitted
            )
        self.assertTrue(check_moe_marlin_supports_layer(layer, 128))
        layer.moe_runner_config.apply_router_weight_on_input = False
        self.assertTrue(check_moe_marlin_supports_layer(layer, 128, has_w13_bias=True))
        self.assertTrue(check_moe_marlin_supports_layer(layer, 128, auto_only=True))

    def test_awq_keeps_wna16_under_a_passed_backend(self):
        """AWQMoEScheme runs Marlin under auto only, so an AWQ layer that
        applies the router weight on the input takes Marlin under auto and
        keeps the WNA16 method under --moe-runner-backend triton; a layer
        without the flag is unchanged."""
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import moe_wna16
        from sglang.srt.layers.quantization.awq import awq

        moe = get_flags().moe
        saved = moe.runner_backend
        self.addCleanup(setattr, moe, "runner_backend", saved)
        with mock.patch.object(awq, "verify_marlin_supported"):
            config = awq.AWQMarlinConfig.from_config(
                {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                }
            )
        auto, triton = MoeRunnerBackend.AUTO, MoeRunnerBackend.TRITON
        for on_input, backend, method in (
            (True, auto, "AWQMoEMethod"),
            (True, triton, "MoeWNA16Method"),
            (False, auto, "AWQMoEMethod"),
        ):
            with self.subTest(on_input=on_input, backend=backend.value):
                moe.runner_backend = backend
                layer = FusedMoE.__new__(FusedMoE)
                torch.nn.Module.__init__(layer)
                layer.hidden_size, layer.intermediate_size_per_partition = 256, 128
                layer.moe_runner_config = _runner_config()
                layer.moe_runner_config.apply_router_weight_on_input = on_input
                with mock.patch.object(
                    moe_wna16, "get_device_capability", return_value=(9, 0)
                ):
                    quant_method = config.get_quant_method(layer, "experts")
                self.assertEqual(type(quant_method).__name__, method)

    def test_mxfp4_marlin_refuses_router_weight_on_input(self):
        """Mxfp4MoEMethod's Marlin path always carries a w13 bias, so a layer
        with its router weight on the input stops at weight prep."""
        method = mxfp4.Mxfp4MoEMethod.__new__(mxfp4.Mxfp4MoEMethod)
        method.use_marlin, method.use_mega_moe = True, False
        method.moe_runner_config = _runner_config()
        layer = SimpleNamespace(
            hidden_size=256,
            intermediate_size_per_partition=128,
            moe_runner_config=method.moe_runner_config,
        )
        platform = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)
        with (
            mock.patch.object(
                mxfp4,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_mori=lambda: False),
            ),
            mock.patch.object(mxfp4, "get_platform", return_value=platform),
            mock.patch.object(marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"),
        ):
            with self.assertRaisesRegex(RuntimeError, "not supported by Marlin"):
                method.process_weights_after_loading(layer)

    def test_mxfp4_marlin_method_refuses_router_weight_on_input_with_w13_bias(self):
        """Mxfp4MarlinMoEMethod passes a w13 bias to the Marlin runner when the
        layer has one, so such a layer with its router weight on the input
        stops at weight prep."""
        from sglang.srt.layers.quantization import mxfp4_marlin_moe

        method = mxfp4_marlin_moe.Mxfp4MarlinMoEMethod.__new__(
            mxfp4_marlin_moe.Mxfp4MarlinMoEMethod
        )
        method._fp8 = mock.Mock()
        layer = torch.nn.Module()
        layer.hidden_size, layer.intermediate_size_per_partition = 256, 128
        layer.moe_runner_config = _runner_config()
        layer.w13_weight_bias = torch.nn.Parameter(torch.zeros(4, 256))
        platform = SimpleNamespace(is_sm90=True, is_sm120=False)
        with mock.patch.object(mxfp4_marlin_moe, "get_platform", return_value=platform):
            with self.assertRaisesRegex(RuntimeError, "Marlin constraints"):
                method.process_weights_after_loading(layer)

    def test_fused_marlin_moe_refuses_router_weight_on_input_with_w1_bias(self):
        """Marlin adds the w1 bias before it weights GEMM1's rows, so the call
        stops before any kernel runs."""
        # The unwrapped function: the registered op has no CPU kernel.
        fused = inspect.unwrap(fused_marlin_moe.fused_marlin_moe)
        with self.assertRaisesRegex(AssertionError, "w1 bias"):
            fused(
                hidden_states=torch.zeros(1, 64, dtype=torch.bfloat16),
                w1=torch.zeros(1, 4, 8, dtype=torch.int32),
                w2=torch.zeros(1, 2, 128, dtype=torch.int32),
                w1_scale=torch.zeros(1),
                w2_scale=torch.zeros(1),
                gating_output=torch.zeros(1, 1),
                topk_weights=torch.ones(1, 1),
                topk_ids=torch.zeros(1, 1, dtype=torch.int32),
                w1_bias=torch.zeros(1, 32, dtype=torch.bfloat16),
                num_bits=4,
                apply_router_weight_on_input=True,
            )

    def test_marlin_runner_passes_the_flag(self):
        seen = {}
        quant_info = MarlinMoeQuantInfo(
            w13_qweight=None,
            w2_qweight=None,
            w13_scales=torch.zeros(1),
            w2_scales=torch.zeros(1),
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
        )
        dispatch_output = _dispatch_output()
        with (
            mock.patch.object(
                fused_marlin_moe, "fused_marlin_moe", _fake_fused_marlin_moe(seen)
            ),
            mock.patch(
                "sglang.srt.layers.quantization.marlin_utils.marlin_make_workspace"
            ),
        ):
            combine_input = fused_experts_none_to_marlin(
                dispatch_output, quant_info, _runner_config()
            )
        self.assertIs(seen["apply_router_weight_on_input"], True)
        torch.testing.assert_close(
            seen["topk_weights"].float(), torch.full((2, 1), 0.5)
        )
        self.assertTrue(
            torch.equal(combine_input.hidden_states, dispatch_output.hidden_states)
        )

    def test_compressed_tensors_wna16_passes_the_flag(self):
        """This scheme calls fused_marlin_moe directly, not through the runner."""
        method = CompressedTensorsWNA16MoE.__new__(CompressedTensorsWNA16MoE)
        method.moe_runner_config = _runner_config()
        method.num_bits, method.sym, method.is_k_full = 4, True, True
        layer = SimpleNamespace(
            **{
                name: None
                for name in (
                    "w13_weight_packed",
                    "w2_weight_packed",
                    "w13_weight_scale",
                    "w2_weight_scale",
                    "w13_weight_g_idx",
                    "w2_weight_g_idx",
                    "w13_g_idx_sort_indices",
                    "w2_g_idx_sort_indices",
                    "workspace",
                )
            }
        )
        dispatch_output = _dispatch_output()
        topk = dispatch_output.topk_output
        dispatch_output.topk_output = (
            topk.topk_weights,
            topk.topk_ids,
            topk.router_logits,
        )
        seen = {}
        with mock.patch.object(
            fused_marlin_moe, "fused_marlin_moe", _fake_fused_marlin_moe(seen)
        ):
            combine_input = method.apply_weights(layer, dispatch_output)
        self.assertIs(seen["apply_router_weight_on_input"], True)
        torch.testing.assert_close(seen["args"][6].float(), torch.full((2, 1), 0.5))
        self.assertTrue(
            torch.equal(combine_input.hidden_states, dispatch_output.hidden_states)
        )

    def test_marlin_gemm_reads_float32_top_k_weights(self):
        """The kernel reads the top-k weights as a flat float32 array whatever
        dtype the router returned, and only when it multiplies by them."""
        weights = torch.rand(3, 4, dtype=torch.bfloat16).t()
        for mul_topk_weights in (True, False):
            with self.subTest(mul_topk_weights=mul_topk_weights):
                module = mock.MagicMock()
                with mock.patch.object(
                    moe_wna16_marlin,
                    "_jit_moe_wna16_marlin_module",
                    return_value=module,
                ):
                    moe_wna16_marlin.moe_wna16_marlin_gemm(
                        torch.zeros(4, 64, dtype=torch.bfloat16),
                        torch.zeros(12, 64, dtype=torch.bfloat16),
                        torch.zeros(1),
                        None,
                        torch.zeros(1, 1),
                        None,
                        None,
                        None,
                        None,
                        torch.zeros(1),
                        torch.zeros(16, dtype=torch.int32),
                        torch.zeros(1, dtype=torch.int32),
                        torch.zeros(1, dtype=torch.int32),
                        weights,
                        moe_block_size=16,
                        top_k=3,
                        mul_topk_weights=mul_topk_weights,
                        is_ep=False,
                        b_q_type=SimpleNamespace(id=0),
                        size_m=4,
                        size_n=64,
                        size_k=64,
                    )
                passed = module.moe_wna16_marlin_gemm.call_args.args[13]
                if mul_topk_weights:
                    self.assertEqual(passed.dtype, torch.float32)
                    self.assertTrue(passed.is_contiguous())
                    self.assertTrue(torch.equal(passed, weights.float()))
                else:
                    self.assertIs(passed, weights)


if __name__ == "__main__":
    unittest.main()
