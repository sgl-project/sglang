import unittest

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.run_eval import gsm8k_completion_args, run_eval
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_amd_ci(est_time=178, suite="base-b-test-2-gpu-large-amd")


class TestKimiLinearAMD(DefaultServerBase):
    model = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
    # Keep AITER prefill, but avoid the accuracy loss in absorbed MLA decode
    # on Kimi-Linear's layers without RoPE.
    other_args = [
        "--tp-size",
        "2",
        "--trust-remote-code",
        "--decode-attention-backend",
        "triton",
        "--prefill-attention-backend",
        "aiter",
    ]

    def test_gsm8k(self):
        metrics = run_eval(gsm8k_completion_args(self.base_url, self.model))
        self.assertGreater(metrics["score"], 0.88)


if __name__ == "__main__":
    unittest.main()
