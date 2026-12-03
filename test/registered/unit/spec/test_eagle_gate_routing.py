"""Gate-routing tests for EAGLE verify: sampling vs. greedy (argmax).

Guards ``eagle_utils._verify_uses_greedy``: CUDA, NPU and XPU sample whenever
the batch isn't all-greedy, while HIP may sample only when rejection sampling
routes verify through the Triton chain sampler. A regression that forced greedy
on CUDA / XPU, or that let HIP sample without rejection sampling, would turn a
case here red. Pure-boolean logic, so it runs on CPU CI.
"""

import unittest

from sglang.srt.speculative.eagle_utils import _verify_uses_greedy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# name -> (is_cpu, is_hip); CUDA, NPU and XPU set neither flag.
_PLATFORMS = {
    "cuda": (False, False),
    "hip": (False, True),
    "cpu": (True, False),
}


class TestEagleGateRouting(CustomTestCase):
    def _gate(self, is_all_greedy, platform, use_rej):
        is_cpu, is_hip = _PLATFORMS[platform]
        return _verify_uses_greedy(
            is_all_greedy=is_all_greedy,
            is_cpu=is_cpu,
            is_hip=is_hip,
            use_rejection_sampling=use_rej,
        )

    def test_hip_samples_only_with_rejection_and_non_greedy(self):
        # The single sampling entry: HIP + rejection sampling + not all-greedy.
        self.assertFalse(self._gate(False, "hip", True))
        # Every other HIP combination still commits greedy (argmax).
        self.assertTrue(self._gate(True, "hip", True))
        self.assertTrue(self._gate(True, "hip", False))
        self.assertTrue(self._gate(False, "hip", False))

    def test_cuda_npu_xpu_keyed_on_all_greedy_only(self):
        # They sample whenever the batch isn't all-greedy, regardless of the flag.
        self.assertFalse(self._gate(False, "cuda", False))
        self.assertFalse(self._gate(False, "cuda", True))
        self.assertTrue(self._gate(True, "cuda", False))
        self.assertTrue(self._gate(True, "cuda", True))

    def test_cpu_always_greedy(self):
        for is_all_greedy in (False, True):
            for use_rej in (False, True):
                self.assertTrue(self._gate(is_all_greedy, "cpu", use_rej))


if __name__ == "__main__":
    unittest.main()
