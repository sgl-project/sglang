"""Check the greedy and sampled routes for EAGLE and Frozen-KV verification.

HIP permits sampled verification for chain rejection sampling and for Frozen-KV
MTP with a registered target-only verifier.
"""

import unittest

from sglang.srt.speculative.eagle_utils import _verify_uses_greedy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


# (name, is_cpu, is_npu, is_hip, is_xpu); CUDA == no platform flag set.
_PLATFORMS = {
    "cuda": (False, False, False, False),
    "hip": (False, False, True, False),
    "cpu": (True, False, False, False),
    "npu": (False, True, False, False),
    "xpu": (False, False, False, True),
}


class TestEagleGateRouting(CustomTestCase):
    def _gate(self, is_all_greedy, platform, use_rej, **sampling):
        is_cpu, _, is_hip, is_xpu = _PLATFORMS[platform]
        return _verify_uses_greedy(
            is_all_greedy=is_all_greedy,
            is_cpu=is_cpu,
            is_hip=is_hip,
            is_xpu=is_xpu,
            use_rejection_sampling=use_rej,
            **sampling,
        )

    def test_hip_default_route_requires_rejection_and_non_greedy(self):
        self.assertFalse(self._gate(False, "hip", True))
        self.assertTrue(self._gate(True, "hip", True))
        self.assertTrue(self._gate(True, "hip", False))
        self.assertTrue(self._gate(False, "hip", False))

    def test_hip_target_only_sampling_gate(self):
        cases = (
            ("FROZEN_KV_MTP", False, True, False),
            ("FROZEN_KV_MTP", False, False, True),
            ("FROZEN_KV_MTP", True, True, True),
            ("EAGLE", False, True, True),
            ("EAGLE3", False, True, True),
        )
        for algorithm, is_all_greedy, has_sampler, expected_greedy in cases:
            with self.subTest(
                algorithm=algorithm,
                is_all_greedy=is_all_greedy,
                has_sampler=has_sampler,
            ):
                self.assertIs(
                    self._gate(
                        is_all_greedy,
                        "hip",
                        False,
                        speculative_algorithm=algorithm,
                        has_target_only_sampler=has_sampler,
                    ),
                    expected_greedy,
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
