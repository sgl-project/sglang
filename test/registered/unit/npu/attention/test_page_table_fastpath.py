"""Bit-identity checks for the Ascend page-table fast path.

``SGLANG_NPU_PAGE_TABLE_FASTPATH`` only rewrites the values the default path
writes, with cheaper operations: it samples the page-leading token inside the
index, shifts instead of dividing a power-of-two page size, masks instead of a
power-of-two remainder, and reuses the constant decode query-lens ramp. Every
helper therefore has to match the arithmetic it replaces exactly, including
dtype and shape.
"""

import os
import unittest
from unittest import mock

import torch
from sglang.srt.hardware_backend.npu.attention.page_table_utils import (
    div_pow2,
    is_pow2,
    mod_pow2,
    page_ids_from_token_table,
    page_table_fastpath,
    query_lens_all_ones,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _default_page_table(token_table, rows, num_tokens, page_size):
    """What the backend did before the fast path existed.

    The ``max(1, ...)`` guard belongs to the DSA call site, not to the table
    builder, so it is applied there and not here.
    """
    token_table_rows = token_table[rows, :num_tokens]
    return (token_table_rows[:, ::page_size] // page_size).to(torch.int32)


class TestPageIds(unittest.TestCase):
    def _check(self, page_size, num_tokens, rows_dtype, row_width=2048):
        g = torch.Generator().manual_seed(page_size * 131 + num_tokens)
        # Slot ids are non-negative and far below the int32 range.
        table = torch.randint(
            0, 1 << 20, (8, row_width), generator=g, dtype=torch.int32
        )
        rows = torch.arange(0, 8).to(rows_dtype)
        expected = _default_page_table(table, rows, num_tokens, page_size)
        got = page_ids_from_token_table(table, rows, num_tokens, page_size)
        self.assertEqual(got.dtype, expected.dtype)
        self.assertEqual(tuple(got.shape), tuple(expected.shape))
        self.assertTrue(
            torch.equal(got, expected),
            f"page_size={page_size} num_tokens={num_tokens} "
            f"rows_dtype={rows_dtype}",
        )

    def test_power_of_two_page_sizes(self):
        for page_size in (1, 2, 4, 32, 128):
            for num_tokens in (0, 1, 5, 31, 32, 33, 1152, 1153, 2048):
                self._check(page_size, num_tokens, torch.int64)

    def test_non_power_of_two_page_size_falls_back_to_division(self):
        for page_size in (3, 6, 40):
            for num_tokens in (1, 5, 33, 1153):
                self._check(page_size, num_tokens, torch.int64)

    def test_int32_row_ids(self):
        for page_size in (4, 32):
            self._check(page_size, 1152, torch.int32)

    def test_empty_table_stays_empty(self):
        self._check(32, 0, torch.int64)
        # The DSA call site asks for at least one column of its own accord.
        self._check(32, max(1, 0), torch.int64)

    def test_clamps_to_row_width(self):
        # num_tokens past the row width must clamp exactly like the default path.
        self._check(32, 4096, torch.int64, row_width=64)


class TestPow2Arithmetic(unittest.TestCase):
    def test_matches_integer_division_and_remainder(self):
        g = torch.Generator().manual_seed(7)
        values = torch.cat(
            [
                torch.zeros(4, dtype=torch.int32),
                torch.randint(0, 1 << 30, (4096,), generator=g, dtype=torch.int32),
                torch.tensor([(1 << 31) - 1, 127, 128, 129], dtype=torch.int32),
            ]
        )
        for divisor in (1, 2, 4, 8, 32, 128):
            self.assertTrue(torch.equal(div_pow2(values, divisor), values // divisor))
            self.assertTrue(torch.equal(mod_pow2(values, divisor), values % divisor))

    def test_is_pow2(self):
        for value in (1, 2, 4, 32, 128):
            self.assertTrue(is_pow2(value))
        for value in (0, 3, 6, 40, 100):
            self.assertFalse(is_pow2(value))


class TestQueryLensRamp(unittest.TestCase):
    def test_plain_decode_is_the_constant_ramp(self):
        for batch in (1, 16, 32):
            query_lens = torch.ones(batch, dtype=torch.int32)
            self.assertTrue(
                torch.equal(
                    query_lens.cumsum(0, dtype=torch.int64),
                    torch.arange(1, batch + 1, dtype=torch.int64),
                )
            )

    def test_only_plain_decode_qualifies(self):
        self.assertTrue(query_lens_all_ones(ForwardMode.DECODE, 0, ForwardMode.DECODE))
        # Padding zeroes a suffix: the cumsum becomes a plateau.
        self.assertFalse(query_lens_all_ones(ForwardMode.DECODE, 4, ForwardMode.DECODE))
        # An idle replay zeroes every row.
        self.assertFalse(query_lens_all_ones(ForwardMode.DECODE, 0, ForwardMode.IDLE))
        self.assertFalse(query_lens_all_ones(ForwardMode.IDLE, 0, ForwardMode.IDLE))
        # Verify and draft-extend query a constant block above one token.
        self.assertFalse(
            query_lens_all_ones(ForwardMode.TARGET_VERIFY, 0, ForwardMode.TARGET_VERIFY)
        )
        self.assertFalse(
            query_lens_all_ones(
                ForwardMode.DRAFT_EXTEND_V2, 0, ForwardMode.DRAFT_EXTEND_V2
            )
        )
        self.assertFalse(query_lens_all_ones(ForwardMode.EXTEND, 0, ForwardMode.EXTEND))


class TestEnvGate(unittest.TestCase):
    def test_default_is_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_NPU_PAGE_TABLE_FASTPATH", None)
            self.assertFalse(page_table_fastpath())

    def test_enabled_by_env(self):
        for value in ("1", "true", "on"):
            with mock.patch.dict(os.environ, {"SGLANG_NPU_PAGE_TABLE_FASTPATH": value}):
                self.assertTrue(page_table_fastpath())
        with mock.patch.dict(os.environ, {"SGLANG_NPU_PAGE_TABLE_FASTPATH": "0"}):
            self.assertFalse(page_table_fastpath())


if __name__ == "__main__":
    unittest.main()
