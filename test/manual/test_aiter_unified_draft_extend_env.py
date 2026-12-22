"""
Unit test for the aiter NEXTN spec-decode draft_extend routing flag.

aiter_backend.py routes EAGLE-v2 draft_extend (KV catch-up) through
unified_attention (GQA-packed + split-KV) instead of the occupancy-starved
mha_batch_prefill FMHA by default on eligible devices. Check that the
opt-out only lasts for the scope of the override.

Run:
    python test/manual/test_aiter_unified_draft_extend_env.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../python"))


class TestAiterUnifiedDraftExtendEnv(unittest.TestCase):
    def test_default_on(self):
        from sglang.srt.environ import envs

        self.assertTrue(envs.kernel_enabled("aiter_unified_draft_extend"))

    def test_opt_out_restores_default(self):
        from sglang.srt.environ import envs

        kernel = "aiter_unified_draft_extend"
        with envs.override_kernel(kernel, False):
            self.assertFalse(envs.kernel_enabled(kernel))
        self.assertTrue(envs.kernel_enabled(kernel))


if __name__ == "__main__":
    unittest.main()
