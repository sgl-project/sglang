"""DeepSeek-V2 megakernel slots: the MoE router's tiny-GEMM cutoff on a covered step."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.nvidia.spec import MegakernelSlots
from sglang.srt.models import deepseek_v2
from sglang.srt.runtime_context import get_context, get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRouterTinyGemmRows(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _route(self, rows, slots):
        gate = SimpleNamespace(
            weight=torch.zeros(8, 4, dtype=torch.bfloat16),
            tiny_router_gemm_max_tokens=16,
        )
        tiny = MagicMock(return_value="tiny")
        with (
            patch.object(deepseek_v2, "tiny_gemm_bf16", tiny, create=True),
            get_forward().scoped(megakernel_slots=slots),
        ):
            deepseek_v2.MoEGate.forward(
                gate, torch.zeros(rows, 4, dtype=torch.bfloat16)
            )
        return tiny.called

    def test_a_covered_step_takes_its_own_cutoff(self):
        covered = MegakernelSlots(router_tiny_gemm_max_rows=160)
        self.assertTrue(self._route(100, covered))
        self.assertFalse(self._route(161, covered))
        self.assertFalse(self._route(100, None))  # the gate's own cutoff, 16
        self.assertTrue(self._route(16, MegakernelSlots()))


if __name__ == "__main__":
    unittest.main()
