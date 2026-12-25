"""CPU checks of the Kimi K3.1 sparse verify graph policy: the variant an early-staged
verify metadata picks from the host length is the one its replay resolves."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.kernel_plugins.nvidia import kimi_k31_verify_dsa_binding as dsa_binding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestK31SparseVerifyGraphVariants(CustomTestCase):
    def _policy(self, dcp=1, split_min=65536):
        with patch.object(dsa_binding, "_attn_dcp", return_value=(dcp, 0)):
            return dsa_binding.K31SparseVerifyGraphVariants(8, split_min=split_min)

    def test_the_host_length_picks_the_replays_variant(self):
        policy = self._policy()
        with patch.object(dsa_binding, "_attn_dcp", return_value=(1, 0)):
            for committed in (0, 2040, 2041, 30000, 65528, 65529, 200000):
                # the replay's seq_lens_cpu includes this step's verify block
                batch = SimpleNamespace(seq_lens_cpu=torch.tensor([committed + 8]))
                self.assertEqual(
                    policy.select_for_max_seq_len(committed), policy.select(batch)
                )
            self.assertIsNone(policy.select_for_max_seq_len(None))

    def test_dcp_has_only_the_sparse_variant(self):
        policy = self._policy(dcp=2)
        with patch.object(dsa_binding, "_attn_dcp", return_value=(2, 0)):
            self.assertEqual(policy.capture_labels, ("sparse",))
            self.assertEqual(policy.select_for_max_seq_len(10), "sparse")


if __name__ == "__main__":
    unittest.main()
