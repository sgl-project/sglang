"""CPU regressions for W4AFP8 DeepEP dispatcher dtypes."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLDispatchOutput
from sglang.srt.layers.quantization import w4afp8
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestW4AFP8DeepEPDispatcherDtype(CustomTestCase):
    def test_normal_rejects_fp8_and_preserves_empty_bf16(self):
        method = w4afp8.W4AFp8MoEMethod(SimpleNamespace())
        empty_topk_ids = torch.empty((0, 1), dtype=torch.int64)
        empty_topk_weights = torch.empty((0, 1), dtype=torch.float32)

        fp8_dispatch_output = SimpleNamespace(
            hidden_states=torch.empty((0, 128), dtype=torch.float8_e4m3fn),
            topk_ids=empty_topk_ids,
            topk_weights=empty_topk_weights,
        )
        with self.assertRaisesRegex(RuntimeError, "requires BF16"):
            method.apply_deepep_normal(SimpleNamespace(), fp8_dispatch_output)

        bf16_dispatch_output = SimpleNamespace(
            hidden_states=torch.empty((0, 128), dtype=torch.bfloat16),
            topk_ids=empty_topk_ids,
            topk_weights=empty_topk_weights,
        )
        output = method.apply_deepep_normal(SimpleNamespace(), bf16_dispatch_output)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.shape, (0, 128))

    def test_low_latency_requires_fp8_scales(self):
        method = w4afp8.W4AFp8MoEMethod(SimpleNamespace())
        dispatch_output = DeepEPLLDispatchOutput(
            hidden_states=torch.empty((1, 1, 128), dtype=torch.bfloat16),
            hidden_states_scale=None,
            topk_ids=torch.empty((0, 1), dtype=torch.int64),
            topk_weights=torch.empty((0, 1), dtype=torch.float32),
            masked_m=torch.zeros(1, dtype=torch.int32),
            expected_m=0,
        )

        with self.assertRaisesRegex(RuntimeError, "requires FP8"):
            method.apply_deepep_ll(SimpleNamespace(), dispatch_output)


if __name__ == "__main__":
    unittest.main()
