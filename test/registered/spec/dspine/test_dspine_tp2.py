# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest

import test_dspine

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=600, stage="extra-a", runner_config="2-gpu-large")


class TestDSpineTP2(test_dspine.TestDSpine):
    tp_size = 2


if __name__ == "__main__":
    unittest.main()
