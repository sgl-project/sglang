"""DecodeTokenEstimator: the new-token ratio after a KV-full retraction."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FLOOR = 0.098


def _ratio_after_retract(max_new_tokens, current):
    """38 kept requests with 1,500 output tokens each."""
    kept_reqs = [
        SimpleNamespace(
            output_ids=[0] * 1500,
            sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
        )
        for _ in range(38)
    ]
    estimator = DecodeTokenEstimator(
        init_ratio=0.7, min_ratio=FLOOR, decay=0.001, new_token_ratio=current
    )
    estimator.on_retract(kept_reqs)
    return estimator.new_token_ratio


class TestOnRetract(CustomTestCase):
    def test_unset_max_tokens_stops_at_the_floor(self):
        # max_tokens unset: max_new_tokens is about context minus prompt.
        self.assertEqual(_ratio_after_retract(130070, current=0.5), FLOOR)

    def test_a_higher_estimate_raises_the_ratio(self):
        ratio = _ratio_after_retract(2048, current=FLOOR)
        self.assertAlmostEqual(ratio, (1500 + 20) / 2048, places=3)


if __name__ == "__main__":
    unittest.main()
