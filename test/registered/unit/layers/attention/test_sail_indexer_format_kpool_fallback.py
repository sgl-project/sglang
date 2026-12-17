"""SAIL index-format selection: pooled keys never take the packed FP4 layout.

Pooled keys use int8 or fp8, while single-pool FP4 requires SM89 or newer.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _format(index_kpool, *, fp4_requested, device_sm, env_fp4=False):
    from sglang.srt.hardware_backend.sail.attention import indexer_format

    with (
        patch(
            "sglang.srt.hardware_backend.sail.attention.get_platform",
            return_value=SimpleNamespace(device_sm=device_sm),
        ),
        envs.SGLANG_OPT_USE_FP4_INDEXER_CACHE.override(env_fp4),
        envs.SGLANG_SAIL_BF16_INDEXER.override(False),
    ):
        return indexer_format(index_kpool, fp4_requested=fp4_requested)


class TestSailIndexerFormatKpoolFallback(CustomTestCase):
    def test_pooled_keys_with_fp4_request_fall_back_to_int8(self):
        self.assertEqual(_format(4, fp4_requested=True, device_sm=80), "int8")

    def test_pooled_keys_with_fp4_request_fall_back_to_fp8_on_newer_parts(self):
        self.assertEqual(_format(4, fp4_requested=True, device_sm=89), "fp8")

    def test_single_pool_fp4_still_resolves_on_newer_parts(self):
        self.assertEqual(_format(1, fp4_requested=True, device_sm=89), "fp4")

    def test_single_pool_fp4_gate_on_older_parts_still_raises(self):
        with self.assertRaises(ValueError):
            _format(1, fp4_requested=True, device_sm=80)

    def test_env_fp4_cache_never_forces_pooled_fp4(self):
        for kpool, expected in ((1, "fp4"), (4, "fp8")):
            with self.subTest(kpool=kpool):
                self.assertEqual(
                    _format(kpool, fp4_requested=False, device_sm=89, env_fp4=True),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
