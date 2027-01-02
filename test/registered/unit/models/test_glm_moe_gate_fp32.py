"""Regression tests for FP32 MoE router logits."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import RouterGate
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _model_load_weights_direct,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRouterGate(CustomTestCase):
    def test_bf16_load_updates_fp32_weight_in_place(self):
        """BF16 runtime updates must overwrite the canonical FP32 gate weight."""
        hidden_states = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        initial = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        updated = initial + 1

        with set_default_torch_dtype(torch.bfloat16):
            gate = RouterGate(
                hidden_size=4,
                num_experts=3,
                has_correction_bias=True,
                params_dtype=torch.float32,
            )
        self.assertEqual(gate.weight.dtype, torch.float32)
        weight_ptr = gate.weight.data_ptr()

        default_weight_loader(gate.weight, initial)
        torch.testing.assert_close(gate.weight, initial.float())

        _model_load_weights_direct(gate, [("weight", updated)])
        self.assertEqual(gate.weight.data_ptr(), weight_ptr)
        torch.testing.assert_close(gate.weight, updated.float())
        torch.testing.assert_close(
            gate(hidden_states),
            F.linear(hidden_states.float(), updated.float()),
        )

    def test_bf16_gate_preserves_close_expert_scores(self):
        gate = RouterGate(2, 2, params_dtype=torch.bfloat16)
        with torch.no_grad():
            gate.weight.copy_(torch.tensor([[1.0, 0.0], [1.0, 2**-10]]))

        # Rounding the logits to BF16 would tie the experts.
        x = torch.ones(2, 3, 2, dtype=torch.bfloat16)
        logits = gate(x)
        torch.testing.assert_close(logits, F.linear(x.float(), gate.weight.float()))
        self.assertTrue((logits.argmax(dim=-1) == 1).all())


if __name__ == "__main__":
    unittest.main()
