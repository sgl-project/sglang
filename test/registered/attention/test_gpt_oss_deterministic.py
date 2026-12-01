"""
Usage:
cd test/registered/attention
python3 -m unittest test_gpt_oss_deterministic.TestGptOssFa3Deterministic
"""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_deterministic_utils import (
    COMMON_SERVER_ARGS,
    TestDeterministicBase,
)

register_cuda_ci(est_time=300, stage="extra-a", runner_config="1-gpu-large")

GPT_OSS = "openai/gpt-oss-20b"


class TestGptOssFa3Deterministic(TestDeterministicBase):
    """gpt-oss mixes full-attention and sliding-window layers with head dim 64,
    the FA3 shapes whose extend rows changed with the batch and the split point."""

    @classmethod
    def get_model(cls):
        return GPT_OSS

    @classmethod
    def get_server_args(cls):
        return list(COMMON_SERVER_ARGS) + ["--attention-backend", "fa3"]


if __name__ == "__main__":
    unittest.main()
