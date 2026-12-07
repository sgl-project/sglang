import unittest

from test_unified_radix_cache_kl_dsv4 import DSV4FlashHiCacheMixin

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=452, stage="nightly", runner_config="8-gpu-h200")


class TestUnifiedDeepSeekV4FlashHiCachePP4TP2(DSV4FlashHiCacheMixin, CustomTestCase):
    """DeepSeek V4 Flash FP8 + HiCache + UnifiedRadixCache under PP4 TP2."""

    tree_core_backend = "python"
    pp_size = 4
    tp_size = 2

    @unittest.skip("PP4TP2 coverage uses accuracy and cache-hit KL cases.")
    def test_multiturn_logprobs_match(self):
        pass


if __name__ == "__main__":
    unittest.main()
