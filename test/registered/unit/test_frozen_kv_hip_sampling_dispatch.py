import unittest

from sglang.srt.speculative.verify_policy import verify_uses_greedy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestFrozenKvHipSamplingDispatch(unittest.TestCase):
    def test_verification_route(self):
        frozen_kv_on_hip = dict(
            is_all_greedy=False,
            is_cpu=False,
            is_hip=True,
            is_xpu=False,
            use_rejection_sampling=False,
            speculative_algorithm="FROZEN_KV_MTP",
            has_target_only_sampler=True,
        )
        cases = [
            ("sampled Frozen-KV", {}, False),
            ("missing sampler", {"has_target_only_sampler": False}, True),
            ("explicit greedy", {"is_all_greedy": True}, True),
            ("EAGLE", {"speculative_algorithm": "EAGLE"}, True),
            (
                "EAGLE rejection sampling",
                {"speculative_algorithm": "EAGLE", "use_rejection_sampling": True},
                False,
            ),
            ("EAGLE3", {"speculative_algorithm": "EAGLE3"}, True),
            ("CPU", {"is_hip": False, "is_cpu": True}, True),
            ("XPU", {"is_hip": False, "is_xpu": True}, True),
            ("CUDA", {"is_hip": False}, False),
        ]
        for name, overrides, expected_greedy in cases:
            with self.subTest(name=name):
                self.assertIs(
                    verify_uses_greedy(**(frozen_kv_on_hip | overrides)),
                    expected_greedy,
                )


if __name__ == "__main__":
    unittest.main()
