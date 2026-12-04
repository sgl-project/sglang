"""SGLANG_ROCM_BCG_PREFIX_EXTEND on a hybrid KDA + MLA model.

Prefix extends here also restore linear-attention state from the radix cache.
"""

import unittest

from test_bcg_prefix_extend import BcgPrefixExtendMixin

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=1200, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)


class TestBcgPrefixExtendKimiLinear(BcgPrefixExtendMixin, CustomTestCase):
    model = "moonshotai/Kimi-Linear-48B-A3B-Instruct"


if __name__ == "__main__":
    unittest.main()
