"""Gate-routing tests for EAGLE verify: sampling vs. greedy (argmax).

Guards ``eagle_utils._verify_uses_greedy``: CUDA and NPU sample whenever the
batch isn't all-greedy, while HIP and XPU, which have no target-only
sampling-verify kernel wired in, may sample only when rejection sampling routes
verify through the Triton chain sampler. A regression that forced greedy on
CUDA, or that let HIP / XPU sample without rejection sampling, would turn a case
here red. Pure-boolean logic, so it runs on CPU CI.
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
    def _gate(self, is_all_greedy, platform, use_rej):
        is_cpu, _, is_hip, is_xpu = _PLATFORMS[platform]
        return _verify_uses_greedy(
            is_all_greedy=is_all_greedy,
            is_cpu=is_cpu,
            is_hip=is_hip,
            is_xpu=is_xpu,
            use_rejection_sampling=use_rej,
        )

    def test_hip_and_xpu_sample_only_with_rejection_and_non_greedy(self):
        for platform in ("hip", "xpu"):
            with self.subTest(platform=platform):
                # The only sampling entry: rejection sampling + not all-greedy.
                self.assertFalse(self._gate(False, platform, True))
                # Every other combination still commits greedy (argmax).
                self.assertTrue(self._gate(True, platform, True))
                self.assertTrue(self._gate(True, platform, False))
                self.assertTrue(self._gate(False, platform, False))

    def test_cuda_and_npu_keyed_on_all_greedy_only(self):
        # Both sample whenever the batch isn't all-greedy, regardless of the flag.
        for platform in ("cuda", "npu"):
            self.assertFalse(self._gate(False, platform, False))
            self.assertFalse(self._gate(False, platform, True))
            self.assertTrue(self._gate(True, platform, False))
            self.assertTrue(self._gate(True, platform, True))

    def test_cpu_always_greedy(self):
        for is_all_greedy in (False, True):
            for use_rej in (False, True):
                self.assertTrue(self._gate(is_all_greedy, "cpu", use_rej))


if __name__ == "__main__":
    unittest.main()
