"""Inkling2 prefill SP follows ROCM_QUICK_REDUCE_QUANTIZATION (inkling2_sp_hip): INT4 / INT6 / INT8 as set, exact
for NONE, unset or an unknown value; at the exact level the attention-input gather skips the FP8 rows."""

import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.communication.quick_rs_ag_hip import FP, INT4, INT6, INT8
from sglang.srt.models.inkling_common import inkling2_sp_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "ROCM_QUICK_REDUCE_QUANTIZATION"


class TestInkling2SpQuickReduceLevel(CustomTestCase):
    def test_level_follows_env(self):
        for value, level in (
            ("INT4", INT4),
            ("INT6", INT6),
            ("INT8", INT8),
            ("NONE", FP),
            ("FP", FP),
            ("bogus", FP),
        ):
            with mock.patch.dict(os.environ, {ENV: value}):
                self.assertEqual(inkling2_sp_hip.quick_reduce_level(), level, value)

    def test_unset_is_exact(self):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(inkling2_sp_hip.quick_reduce_level(), FP)

    def test_exact_level_gathers_without_fp8(self):
        calls = []

        class _Layers:
            def all_gather(self, block, level):
                calls.append(block.dtype)
                return block

        comms = mock.Mock(level=FP, layers=_Layers())
        step = mock.Mock(comms=comms, tokens=4)
        step.gather = lambda block: inkling2_sp_hip.SpStep.gather(step, block)
        block = torch.zeros((4, 512), dtype=torch.bfloat16)
        out = inkling2_sp_hip.SpStep.gather_attention_input(step, block)
        self.assertEqual(calls, [torch.bfloat16])
        self.assertEqual(out.shape, (4, 512))


if __name__ == "__main__":
    unittest.main()
