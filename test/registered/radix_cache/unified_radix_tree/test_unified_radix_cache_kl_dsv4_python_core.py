"""Python tree core twins of the DeepSeek V4 Flash UnifiedRadixCache tests.

The Rust core is the default and runs per commit in
test_unified_radix_cache_kl_dsv4.py; these keep the Python fallback core
covered nightly on the same launches.
"""

import unittest

from test_unified_radix_cache_kl_dsv4 import (
    DSV4FlashDSparkHiCacheL3Mixin,
    DSV4FlashEagleHiCacheL3Mixin,
    DSV4FlashHiCacheL3Mixin,
    DSV4FlashHiCacheMixin,
    DSV4FlashHiCachePageFirstDirectMixin,
)

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=1100, stage="nightly", runner_config="4-gpu-h100")


class TestUnifiedDeepSeekV4FlashHiCache(DSV4FlashHiCacheMixin, CustomTestCase):
    tree_core_backend = "python"


class TestUnifiedDeepSeekV4FlashHiCachePageFirstDirect(
    DSV4FlashHiCachePageFirstDirectMixin, CustomTestCase
):
    tree_core_backend = "python"


class TestUnifiedDeepSeekV4FlashHiCacheL3(DSV4FlashHiCacheL3Mixin, CustomTestCase):
    tree_core_backend = "python"


class TestUnifiedDeepSeekV4FlashEagleHiCacheL3(
    DSV4FlashEagleHiCacheL3Mixin, CustomTestCase
):
    tree_core_backend = "python"


class TestUnifiedDeepSeekV4FlashDSparkHiCacheL3(
    DSV4FlashDSparkHiCacheL3Mixin, CustomTestCase
):
    tree_core_backend = "python"


if __name__ == "__main__":
    unittest.main()
