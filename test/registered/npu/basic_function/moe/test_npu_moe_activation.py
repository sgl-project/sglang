"""Numerical regression tests for Ascend MoE activation dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.moe import activation
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUUnquantMoEMethod
from sglang.srt.layers.moe.moe_runner import ascend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=17, suite="extra-b-test-1-npu-a3")


class TestAscendMoEActivation(CustomTestCase):
    def test_split_gate_up_without_a2a(self):
        """MiniMax's routed experts must retain the gate scale and the up offset."""
        kernel = NPUUnquantMoEMethod()
        config = MoeRunnerConfig(
            layer=SimpleNamespace(w13_kernel=kernel, w2_kernel=kernel),
            gate_up_interleaved=False,
            gemm1_alpha=1.702,
            gemm1_beta=1.0,
            gemm1_clamp_limit=7.0,
        )
        gate = torch.tensor([1.0, -1.0, 10.0, -10.0]).repeat(4, 48)
        up = torch.tensor([0.0, 8.0, -9.0, 2.0]).repeat(4, 48)
        x = torch.cat([gate, up], dim=-1).bfloat16().npu()
        g = gate.clamp(max=7.0)
        expected = g * torch.sigmoid(1.702 * g) * (up.clamp(-7.0, 7.0) + 1.0)

        # Keep the real runner and activation, isolating them from the two GMMs.
        def identity(quant_info, hidden_states, *args, **kwargs):
            return hidden_states

        with (
            patch.object(
                ascend, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
            ),
            patch.object(kernel, "apply", identity),
            patch.object(
                activation, "get_parallel", return_value=SimpleNamespace(tp_size=1)
            ),
        ):
            for gather, kind, groups in [(False, 0, [1, 1, 4]), (True, 1, [1, 0, 3])]:
                with self.subTest(gather=gather, group_list_type=kind):
                    config.use_tp_all_gather_activation = gather
                    runner = ascend.AscendRunnerCore(config)
                    inputs = ascend.AscendRunnerInput(
                        x, None, torch.tensor(groups).npu(), kind
                    )
                    output = runner.run(inputs, None, {}).hidden_states
                    torch.testing.assert_close(output.cpu(), expected.bfloat16())

            # A clamp alone requests the existing SiLU-then-clamp behavior.
            config.use_tp_all_gather_activation = False
            config.gemm1_alpha = config.gemm1_beta = None
            runner = ascend.AscendRunnerCore(config)
            inputs = ascend.AscendRunnerInput(x, None, torch.tensor([4]).npu(), 1)
            output = runner.run(inputs, None, {}).hidden_states
            expected = torch.nn.functional.silu(gate).clamp(max=7.0) * up.clamp(
                -7.0, 7.0
            )
            torch.testing.assert_close(output.cpu(), expected.bfloat16())


if __name__ == "__main__":
    unittest.main()
