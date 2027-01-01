from __future__ import annotations

import unittest

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.mock_model.utils import (
    MOCK_MODEL_PATH,
    run_mock_model_bench_server_traffic,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=102, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(
    est_time=77,
    stage="extra-a",
    runner_config="1-gpu-small-amd",
    disabled="Static KV canary excludes ROCm in the first release (#57766)",
)


class TestE2ESpeculativeEagle(CustomTestCase):
    def test_spec_eagle_no_canary_violation(self) -> None:
        run_mock_model_bench_server_traffic(
            extra_server_args=[
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-draft-model-path",
                MOCK_MODEL_PATH,
                "--speculative-num-steps",
                "1",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "2",
                "--mem-fraction-static",
                "0.45",
            ],
            input_check_enabled=False,
        )


if __name__ == "__main__":
    unittest.main()
