"""Gate-routing tests for EAGLE verify: sampling vs. greedy (argmax).

Guards the correctness contract of the ROCm fix in
``eagle_utils._verify_uses_greedy``: on every non-HIP platform the gate must
reduce byte-for-byte to the pre-patch predicate
(``is_all_greedy or is_cpu or is_hip or is_xpu``), and HIP may take the
sampling path only when rejection sampling is on and the batch isn't all-greedy.
A regression that forced greedy on CUDA, or that let HIP sample without rejection
sampling, would turn a case here red. Pure-boolean logic, so it runs on CPU CI.
"""

import unittest

from sglang.srt.speculative.eagle_utils import _verify_uses_greedy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# (name, is_cpu, is_npu, is_hip, is_xpu); CUDA == no platform flag set.
_PLATFORMS = {
    "cuda": (False, False, False, False),
    "hip": (False, False, True, False),
    "cpu": (True, False, False, False),
    "npu": (False, True, False, False),
    "xpu": (False, False, False, True),
}


class TestEagleGateRouting(CustomTestCase):
    def _gate(self, is_all_greedy, platform, use_rej, tree_sampling=False):
        is_cpu, _, is_hip, is_xpu = _PLATFORMS[platform]
        return _verify_uses_greedy(
            is_all_greedy=is_all_greedy,
            is_cpu=is_cpu,
            is_hip=is_hip,
            is_xpu=is_xpu,
            use_rejection_sampling=use_rej,
            tree_sampling=tree_sampling,
        )

    def test_hip_samples_only_with_rejection_and_non_greedy(self):
        # The single new sampling entry: HIP + rejection sampling + not all-greedy.
        self.assertFalse(self._gate(False, "hip", True))
        # Every other HIP combination still commits greedy (argmax).
        self.assertTrue(self._gate(True, "hip", True))
        self.assertTrue(self._gate(True, "hip", False))
        self.assertTrue(self._gate(False, "hip", False))

    def test_hip_tree_samples_with_the_tree_sampler(self):
        # A draft tree (topk > 1) cannot use rejection sampling; with the Triton
        # target-only tree sampler it still honors a non-greedy batch.
        self.assertFalse(self._gate(False, "hip", False, tree_sampling=True))
        self.assertTrue(self._gate(True, "hip", False, tree_sampling=True))
        # The tree sampler changes nothing off HIP.
        for platform in ("cuda", "npu", "cpu", "xpu"):
            for greedy in (False, True):
                self.assertEqual(
                    self._gate(greedy, platform, False, tree_sampling=True),
                    self._gate(greedy, platform, False),
                )

    def test_cuda_and_npu_keyed_on_all_greedy_only(self):
        # Both sample whenever the batch isn't all-greedy, regardless of the flag.
        for platform in ("cuda", "npu"):
            self.assertFalse(self._gate(False, platform, False))
            self.assertFalse(self._gate(False, platform, True))
            self.assertTrue(self._gate(True, platform, False))
            self.assertTrue(self._gate(True, platform, True))


if __name__ == "__main__":
    unittest.main()
