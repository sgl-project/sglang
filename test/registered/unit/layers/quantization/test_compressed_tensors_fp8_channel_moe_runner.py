"""CPU tests for the batch-invariant channel-wise FP8 paths on gfx950.

Deterministic inference on gfx950 runs compressed-tensors channel-wise FP8 linears
through a batch-invariant Triton GEMM and moves the automatic MoE runner choice from
AITER's fused MoE to the Triton runner. Nothing changes on other devices or in
normal mode; there, an explicit AITER runner or an all-to-all dispatcher is refused.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8 as linear_module,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8_moe as moe_module,
)
from sglang.test.test_utils import CustomTestCase


def _moe_scheme(strategy):
    # Dynamic per-token activations for channel-wise weights, static per-tensor
    # ones otherwise: the two schemes the constructor accepts without a block size.
    per_channel = strategy == QuantizationStrategy.CHANNEL
    return moe_module.CompressedTensorsW8A8Fp8MoE(
        SimpleNamespace(strategy=strategy),
        SimpleNamespace(
            strategy=(
                QuantizationStrategy.TOKEN
                if per_channel
                else QuantizationStrategy.TENSOR
            ),
            dynamic=per_channel,
        ),
    )


class TestBatchInvariantPredicate(CustomTestCase):
    def test_only_deterministic_mode_on_gfx950(self):
        for is_gfx950, deterministic, expected in [
            (True, True, True),
            (True, False, False),
            (False, True, False),
        ]:
            with (
                self.subTest(is_gfx950=is_gfx950, deterministic=deterministic),
                mock.patch.object(fp8_utils, "_is_gfx95_supported", is_gfx950),
                mock.patch.object(
                    fp8_utils,
                    "_deterministic_inference_enabled",
                    return_value=deterministic,
                ),
            ):
                self.assertIs(
                    fp8_utils.fp8_channel_batch_invariant_on_gfx950(), expected
                )


class TestChannelExpertsRunner(CustomTestCase):
    def _runner(
        self,
        requested,
        use_aiter=True,
        strategy=QuantizationStrategy.CHANNEL,
        batch_invariant=False,
        a2a_none=True,
    ):
        a2a = SimpleNamespace(
            supports_aiter=lambda: True, is_none=lambda: a2a_none, value="mori"
        )
        with (
            mock.patch.object(moe_module, "_use_aiter", use_aiter),
            mock.patch.object(moe_module, "_is_sail", False),
            mock.patch.object(
                moe_module, "get_moe_runner_backend", return_value=requested
            ),
            mock.patch.object(moe_module, "get_moe_a2a_backend", return_value=a2a),
            mock.patch.object(
                moe_module,
                "fp8_channel_batch_invariant_on_gfx950",
                return_value=batch_invariant,
            ),
            mock.patch.object(moe_module, "MoeRunner") as runner_cls,
        ):
            _moe_scheme(strategy).create_moe_runner(None, SimpleNamespace())
        return runner_cls.call_args.args[0]

    def test_auto_runner_uses_aiter_in_normal_mode(self):
        self.assertEqual(self._runner(MoeRunnerBackend.AUTO), MoeRunnerBackend.AITER)
        self.assertEqual(
            self._runner(MoeRunnerBackend.AUTO, use_aiter=False),
            MoeRunnerBackend.TRITON,
        )

    def test_deterministic_mode_moves_auto_runner_to_triton(self):
        self.assertEqual(
            self._runner(MoeRunnerBackend.AUTO, batch_invariant=True),
            MoeRunnerBackend.TRITON,
        )
        self.assertEqual(
            self._runner(MoeRunnerBackend.TRITON, batch_invariant=True),
            MoeRunnerBackend.TRITON,
        )

    def test_deterministic_mode_refuses_batch_variant_setups(self):
        """An explicit AITER runner would stay batch-variant, and an all-to-all
        dispatcher has no Triton pre-permute: both must fail at startup."""
        with self.assertRaisesRegex(ValueError, "moe-runner-backend aiter"):
            self._runner(MoeRunnerBackend.AITER, batch_invariant=True)
        with self.assertRaisesRegex(ValueError, "moe-a2a-backend is mori"):
            self._runner(MoeRunnerBackend.AUTO, batch_invariant=True, a2a_none=False)
        # Normal mode keeps both.
        self.assertEqual(self._runner(MoeRunnerBackend.AITER), MoeRunnerBackend.AITER)
        self.assertEqual(
            self._runner(MoeRunnerBackend.AUTO, a2a_none=False), MoeRunnerBackend.AITER
        )

    def test_other_strategies_are_unchanged(self):
        self.assertEqual(
            self._runner(MoeRunnerBackend.AUTO, strategy=QuantizationStrategy.TENSOR),
            MoeRunnerBackend.TRITON,
        )


class TestChannelLinearDispatch(CustomTestCase):
    def test_batch_invariant_channel_linear_takes_the_triton_gemm(self):
        scheme = linear_module.CompressedTensorsW8A8Fp8(
            SimpleNamespace(
                strategy=QuantizationStrategy.CHANNEL, block_structure=None
            ),
            is_static_input_scheme=False,
        )
        # Set by process_weights_after_loading in deterministic mode on gfx950.
        scheme.batch_invariant_channel = True
        layer = SimpleNamespace(
            weight=torch.empty(8, 4), weight_scale=torch.ones(4, 1), input_scale=None
        )
        x = torch.empty(2, 8)
        with (
            mock.patch.object(linear_module, "_is_cpu", False),
            mock.patch.object(
                linear_module, "apply_fp8_channel_linear_batch_invariant"
            ) as gemm,
            mock.patch.object(linear_module, "apply_fp8_ptpc_linear") as ptpc,
            mock.patch.object(linear_module, "apply_fp8_linear") as linear,
        ):
            scheme.apply_weights(layer, x)
        gemm.assert_called_once_with(
            input=x, weight=layer.weight, weight_scale=layer.weight_scale, bias=None
        )
        ptpc.assert_not_called()
        linear.assert_not_called()


if __name__ == "__main__":
    unittest.main()
