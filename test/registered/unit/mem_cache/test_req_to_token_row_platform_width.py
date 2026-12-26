"""A platform can widen the request-to-token row, and every request table follows.

python -m pytest test/registered/unit/mem_cache/test_req_to_token_row_platform_width.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.srt.platforms as platforms  # noqa: E402
from sglang.srt.disaggregation.decode import DecodeReqToTokenPool  # noqa: E402
from sglang.srt.mem_cache import kv_cache_configurator as kcc  # noqa: E402
from sglang.srt.mem_cache.allocation_sizing import (  # noqa: E402
    get_max_decode_ahead,
    get_req_to_token_row_width,
)
from sglang.srt.runtime_context import get_schedule, reset_context  # noqa: E402
from sglang.test.unified_allocator_fixtures import (  # noqa: E402
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Page-table entries per aligned vector on the fake platform.
_VECTOR = 8


class _AlignedRowPlatform:
    """Widens each row so the page table built from it fills whole vectors."""

    def get_req_to_token_row_width(self, row_width, *, page_size):
        step = page_size * _VECTOR
        return -(-row_width // step) * step


class _NarrowingPlatform:
    def get_req_to_token_row_width(self, row_width, *, page_size):
        return row_width - 1


class TestPlatformReqToTokenRowWidth(CustomTestCase):
    def setUp(self):
        super().setUp()
        setup_allocator_context()
        self.addCleanup(reset_context)

    def test_default_platform_keeps_the_context_width(self):
        for page_size in (1, 16, 64):
            with (
                self.subTest(page_size=page_size),
                get_schedule().override(page_size=page_size),
            ):
                self.assertEqual(
                    get_req_to_token_row_width(1000),
                    1000 + get_max_decode_ahead(page_size),
                )

    def test_platform_widens_the_row_to_its_alignment(self):
        for page_size in (1, 16, 64):
            with (
                self.subTest(page_size=page_size),
                get_schedule().override(page_size=page_size),
                patch.object(platforms, "current_platform", _AlignedRowPlatform()),
            ):
                needed = 1000 + get_max_decode_ahead(page_size)
                width = get_req_to_token_row_width(1000)
                self.assertEqual(width % (page_size * _VECTOR), 0)
                self.assertGreaterEqual(width, needed)
                self.assertLess(width, needed + page_size * _VECTOR)

    def test_platform_cannot_narrow_the_row(self):
        with (
            get_schedule().override(page_size=16),
            patch.object(platforms, "current_platform", _NarrowingPlatform()),
        ):
            with self.assertRaises(AssertionError):
                get_req_to_token_row_width(1000)

    def _build_req_pool(self, disagg):
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        cfg.mambaish_config = None
        cfg.model_config = SimpleNamespace(context_len=40, hf_config=None)
        cfg.device = "cpu"
        with (
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(
                kcc,
                "get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=False)
                ),
            ),
        ):
            return cfg._build_req_to_token_pool(max_num_reqs=2)

    def test_decode_and_default_tables_use_the_platform_width(self):
        page_size = 16
        cases = {
            "default": SimpleNamespace(
                disaggregation_mode="null", enable_pd_role_switch=False
            ),
            "pd_decode": SimpleNamespace(
                disaggregation_mode="decode",
                enable_pd_role_switch=False,
                disaggregation_decode_extra_slots=2,
            ),
        }
        for name, disagg in cases.items():
            with (
                self.subTest(table=name),
                get_schedule().override(page_size=page_size),
                patch.object(platforms, "current_platform", _AlignedRowPlatform()),
            ):
                pool = self._build_req_pool(disagg)
                if name == "pd_decode":
                    self.assertIsInstance(pool, DecodeReqToTokenPool)
                width = pool.req_to_token.shape[1]
                self.assertEqual(width, get_req_to_token_row_width(40))
                self.assertEqual(width % (page_size * _VECTOR), 0)


if __name__ == "__main__":
    unittest.main()
