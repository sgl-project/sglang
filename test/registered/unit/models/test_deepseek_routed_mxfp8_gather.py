"""The gate of the routed MXFP8 DP gather."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.deepseek_common.amd import routed_mxfp8_gather
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

NOT_LOCAL = "shared expert not local (SGLANG_DP_SHARED_EXPERT_LOCAL)"


class TestSharedExpertGate(unittest.TestCase):
    def _reason(self, shared_experts, do_shared_local):
        # A draft layer returns right after the shared expert check.
        moe = SimpleNamespace(shared_experts=shared_experts, is_nextn=True)
        batch = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: True)
        )
        with patch.object(routed_mxfp8_gather, "_ENABLED", True):
            return routed_mxfp8_gather._skip_reason(
                moe, torch.empty(0, 32), batch, 0, do_shared_local
            )

    def test_a_separate_shared_expert_must_run_on_the_local_rows(self):
        self.assertEqual(self._reason(object(), do_shared_local=False), NOT_LOCAL)
        self.assertIsNone(self._reason(object(), do_shared_local=True))

    def test_a_fused_shared_expert_needs_no_local_copy(self):
        self.assertIsNone(self._reason(None, do_shared_local=False))


if __name__ == "__main__":
    unittest.main()
