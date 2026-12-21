import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.server_fixtures.disaggregation_fixture import (
    HeterogeneousTPServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_MLA,
)

register_cuda_ci(est_time=265, stage="extra-b", runner_config="8-gpu-h20")


class TestDisaggregationMooncakePrefillLargerTP(HeterogeneousTPServerBase):
    model_path = DEFAULT_MODEL_NAME_FOR_TEST_MLA
    prefill_tp_size = 4
    decode_tp_size = 2

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"Evaluation metrics: {metrics}")

        self.assertGreater(metrics["score"], 0.60)


class TestDisaggregationMooncakeDecodeLargerTP(HeterogeneousTPServerBase):
    model_path = DEFAULT_MODEL_NAME_FOR_TEST_MLA
    prefill_tp_size = 2
    decode_tp_size = 4

    def test_gsm8k(self):
        args = gsm8k_completion_args(self.base_url, self.model)
        metrics = run_eval(args)
        print(f"Evaluation metrics: {metrics}")

        self.assertGreater(metrics["score"], 0.60)


if __name__ == "__main__":
    unittest.main()
