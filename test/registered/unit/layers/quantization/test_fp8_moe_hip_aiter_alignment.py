"""FP8 MoE preprocessing must follow the selected runner's weight layout."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import Parameter

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _method(runner):
    method = Fp8MoEMethod.__new__(Fp8MoEMethod)
    method.runner = SimpleNamespace(runner_backend=runner)
    return method


class TestFp8MoeHipAiterWeightLayout(CustomTestCase):
    def _process(self, runner):
        E, N2, H = 2, 8, 16
        w13 = torch.randn(E, N2, H)
        w2 = torch.randn(E, H, N2 // 2)
        layer = SimpleNamespace(
            w13_weight=Parameter(w13.clone(), requires_grad=False),
            w2_weight=Parameter(w2.clone(), requires_grad=False),
            w13_weight_scale=torch.full((E,), 2.0),
            w2_weight_scale=torch.full((E,), 3.0),
            w13_weight_scale1=torch.ones(E, N2),
            w2_weight_scale1=torch.ones(E, H),
        )
        calls = []

        def fake_shuffle(t, layout):
            calls.append(layout)
            return t + 1

        with ExitStack() as stack:
            stack.enter_context(patch.object(fp8_module, "_use_aiter", True))
            stack.enter_context(
                # Imported only when SGLANG_USE_AITER is set at import time.
                patch.object(
                    fp8_module, "shuffle_weight", side_effect=fake_shuffle, create=True
                )
            )
            _method(runner).process_weights_hip_scale_padding(layer)
        return layer, w13, w2, calls

    def test_triton_runner_preserves_weights_and_scales(self):
        layer, w13, w2, calls = self._process(MoeRunnerBackend.TRITON)
        self.assertEqual(calls, [])
        torch.testing.assert_close(layer.w13_weight.data, w13)
        torch.testing.assert_close(layer.w2_weight.data, w2)
        torch.testing.assert_close(layer.w13_weight_scale1, torch.ones(2, 8))

    def test_aiter_runner_gets_shuffled_weights_and_column_scales(self):
        layer, w13, w2, calls = self._process(MoeRunnerBackend.AITER)
        self.assertEqual(calls, [(16, 16), (16, 16)])
        torch.testing.assert_close(layer.w13_weight.data, w13 + 1)
        torch.testing.assert_close(layer.w2_weight.data, w2 + 1)
        torch.testing.assert_close(layer.w13_weight_scale1, torch.full((2, 8), 2.0))
        torch.testing.assert_close(layer.w2_weight_scale1, torch.full((2, 16), 3.0))


if __name__ == "__main__":
    unittest.main()
