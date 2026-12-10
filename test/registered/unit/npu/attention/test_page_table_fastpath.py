"""Bit-identity checks for the Ascend page-table fast path.

``SGLANG_NPU_PAGE_TABLE_FASTPATH`` only rewrites the values the default path
writes, with cheaper operations: it samples the page-leading token inside the
index, shifts instead of dividing a power-of-two page size, masks instead of a
power-of-two remainder, reuses the constant decode query-lens ramp, and skips
the columns a bucket already holds while the pool's slot-write epoch and the
batch's rows are unchanged. Every helper therefore has to match the arithmetic
it replaces exactly, including dtype and shape, and the incremental writer has
to leave the buffer holding what a full write would have written.
"""

import os
import unittest
from unittest import mock

import torch
from sglang.srt.hardware_backend.npu.attention.page_table_utils import (
    PageTableCursor,
    div_pow2,
    host_rows,
    is_pow2,
    mod_pow2,
    page_ids_from_token_table,
    page_table_fastpath,
    page_table_is_incremental,
    query_lens_all_ones,
    reuse_from_column,
    write_page_table,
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


def _reference_write(dst, table, rows, num_tokens, columns, page_size, clear_tail):
    """A page-table write that always rewrites every column."""
    ids = _default_page_table(table, rows, num_tokens, page_size)
    dst[: rows.numel(), :columns].copy_(ids[:, :columns])
    if clear_tail and columns < dst.shape[1]:
        dst[: rows.numel(), columns:].fill_(0)


def _decode_incremental(
    cursor, epoch, columns, rows, batch, speculative_chain=False, reuse_from=None
):
    return page_table_is_incremental(
        fastpath=True,
        speculative_chain=speculative_chain,
        mode=ForwardMode.DECODE,
        num_padding=0,
        actual_forward_mode=ForwardMode.DECODE,
        rows_host=rows,
        cursor=cursor,
        epoch=epoch,
        columns=columns,
        batch=batch,
        reuse_from=cursor.columns if reuse_from is None else reuse_from,
    )


class TestPageIds(unittest.TestCase):
    def _check(self, page_size, num_tokens, rows_dtype, row_width=2048, start_col=0):
        g = torch.Generator().manual_seed(page_size * 131 + num_tokens + start_col)
        # Slot ids are non-negative and far below the int32 range.
        table = torch.randint(
            0, 1 << 20, (8, row_width), generator=g, dtype=torch.int32
        )
        rows = torch.arange(0, 8).to(rows_dtype)
        expected = _default_page_table(table, rows, num_tokens, page_size)[
            :, start_col:
        ]
        got = page_ids_from_token_table(table, rows, num_tokens, page_size, start_col)
        self.assertEqual(got.dtype, expected.dtype)
        self.assertEqual(tuple(got.shape), tuple(expected.shape))
        self.assertTrue(
            torch.equal(got, expected),
            f"page_size={page_size} num_tokens={num_tokens} "
            f"rows_dtype={rows_dtype} start_col={start_col}",
        )

    def test_power_of_two_page_sizes(self):
        for page_size in (1, 2, 4, 32, 128):
            for num_tokens in (0, 1, 5, 31, 32, 33, 1152, 1153, 2048):
                self._check(page_size, num_tokens, torch.int64)

    def test_non_power_of_two_page_size_falls_back_to_division(self):
        for page_size in (3, 6, 40):
            for num_tokens in (1, 5, 33, 1153):
                self._check(page_size, num_tokens, torch.int64)

    def test_start_column_matches_column_slice(self):
        for page_size in (4, 32):
            for start_col in (0, 1, 3, 35):
                self._check(page_size, 1153, torch.int64, start_col=start_col)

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


class TestIncrementalWrite(unittest.TestCase):
    PAGE = 32
    BS = 4
    COLUMNS = 8

    def _table(self):
        g = torch.Generator().manual_seed(11)
        return torch.randint(0, 1 << 20, (self.BS, 512), generator=g, dtype=torch.int32)

    def test_sequence_matches_full_rewrite(self):
        """Growing a batch's page table column by column leaves the full result."""
        table = self._table()
        rows = torch.arange(self.BS)
        rows_key = tuple(rows.tolist())
        dst = torch.zeros(self.BS, self.COLUMNS, dtype=torch.int32)
        cursor = PageTableCursor()
        epoch = 5

        for columns in range(1, self.COLUMNS + 1):
            num_tokens = columns * self.PAGE
            incremental = _decode_incremental(cursor, epoch, columns, rows, self.BS)
            write_page_table(
                dst,
                table,
                rows,
                num_tokens,
                columns,
                self.PAGE,
                cursor,
                epoch,
                incremental,
                rows_key,
            )
            expected = torch.zeros_like(dst)
            _reference_write(
                expected, table, rows, num_tokens, columns, self.PAGE, False
            )
            self.assertTrue(
                torch.equal(dst, expected), f"column {columns} of the sequence"
            )

    def test_epoch_change_rewrites_every_column(self):
        """A bumped slot-write epoch must not reuse any cached column."""
        table = self._table()
        rows = torch.arange(self.BS)
        dst = torch.zeros(self.BS, self.COLUMNS, dtype=torch.int32)
        cursor = PageTableCursor()

        for columns in range(1, 4):
            num_tokens = columns * self.PAGE
            epoch = 100 + columns  # every step invalidates the previous one
            incremental = _decode_incremental(cursor, epoch, columns, rows, self.BS)
            self.assertFalse(incremental)
            write_page_table(
                dst,
                table,
                rows,
                num_tokens,
                columns,
                self.PAGE,
                cursor,
                epoch,
                incremental,
                tuple(rows.tolist()),
            )
            expected = torch.zeros_like(dst)
            _reference_write(
                expected, table, rows, num_tokens, columns, self.PAGE, False
            )
            self.assertTrue(torch.equal(dst, expected), f"epoch step {columns}")

    def test_row_change_rewrites_every_column(self):
        table = self._table()
        rows = torch.arange(self.BS)
        dst = torch.zeros(self.BS, self.COLUMNS, dtype=torch.int32)
        cursor = PageTableCursor()

        self.assertFalse(_decode_incremental(cursor, 0, 1, rows, self.BS))
        write_page_table(
            dst,
            table,
            rows,
            self.PAGE,
            1,
            self.PAGE,
            cursor,
            0,
            False,
            tuple(rows.tolist()),
        )
        # Same epoch, different rows: the cached columns describe other rows.
        other = torch.arange(self.BS) + 100
        self.assertFalse(_decode_incremental(cursor, 0, 2, other, self.BS))

    def test_tail_is_cleared_only_on_a_full_write(self):
        table = self._table()
        rows = torch.arange(self.BS)
        dst = torch.full((self.BS, self.COLUMNS), 7, dtype=torch.int32)
        cursor = PageTableCursor()

        write_page_table(
            dst,
            table,
            rows,
            self.PAGE,
            1,
            self.PAGE,
            cursor,
            0,
            False,
            tuple(rows.tolist()),
            clear_tail=True,
        )
        self.assertTrue(
            torch.equal(dst[:, 1:], torch.zeros(self.BS, 7, dtype=torch.int32))
        )

        dst.fill_(7)
        cursor = PageTableCursor(columns=1, epoch=0, rows=tuple(rows.tolist()))
        write_page_table(
            dst,
            table,
            rows,
            2 * self.PAGE,
            2,
            self.PAGE,
            cursor,
            0,
            True,
            tuple(rows.tolist()),
            clear_tail=True,
            reuse_from=1,
        )
        # An incremental write leaves the untouched tail alone, exactly like the
        # default path does when it copies only the columns it owns.
        self.assertTrue(
            torch.equal(dst[:, 2:], torch.full((self.BS, 6), 7, dtype=torch.int32))
        )


class TestIncrementalGate(unittest.TestCase):
    def setUp(self):
        self.rows = torch.arange(2)
        self.cursor = PageTableCursor(columns=2, epoch=3, rows=(0, 1))
        self.kwargs = {
            "fastpath": True,
            "speculative_chain": False,
            "mode": ForwardMode.DECODE,
            "num_padding": 0,
            "actual_forward_mode": ForwardMode.DECODE,
            "rows_host": self.rows,
            "cursor": self.cursor,
            "epoch": 3,
            "columns": 2,
            "batch": 2,
            "reuse_from": 2,
        }

    def _call(self, **overrides):
        return page_table_is_incremental(**{**self.kwargs, **overrides})

    def test_accepts_the_unchanged_case(self):
        self.assertTrue(self._call())

    def test_rejects_unknown_or_changed_inputs(self):
        self.assertFalse(self._call(fastpath=False))
        self.assertFalse(self._call(reuse_from=None))
        self.assertFalse(self._call(num_padding=1))
        self.assertFalse(self._call(rows_host=None))
        self.assertFalse(self._call(epoch=None))
        self.assertFalse(self._call(epoch=4))
        self.assertFalse(self._call(rows_host=torch.arange(2) + 5))
        # A shrinking table cannot keep the columns it no longer describes.
        self.assertFalse(self._call(columns=1))
        # A verify may reuse columns only when its draft run is the contiguous one.
        self.assertFalse(self._call(mode=ForwardMode.TARGET_VERIFY))
        self.assertTrue(
            self._call(mode=ForwardMode.TARGET_VERIFY, speculative_chain=True)
        )
        self.assertFalse(
            self._call(mode=ForwardMode.DRAFT_EXTEND_V2, speculative_chain=True)
        )
        self.assertFalse(self._call(mode=ForwardMode.EXTEND, speculative_chain=True))
        self.assertFalse(self._call(actual_forward_mode=ForwardMode.IDLE))
        empty = PageTableCursor()
        self.assertFalse(self._call(cursor=empty))
        self.assertFalse(self._call(cursor=PageTableCursor(columns=2, epoch=3)))

    def test_host_rows_only_accepts_cpu_tensors(self):
        self.assertIs(host_rows(self.rows), self.rows)
        self.assertIsNone(host_rows(None))


class TestDraftWindow(unittest.TestCase):
    PAGE = 32
    BS = 2

    def test_reuse_from_is_the_batch_minimum_page(self):
        seq_lens = torch.tensor([1152, 1180], dtype=torch.int32)
        self.assertEqual(
            reuse_from_column(
                speculative_chain=True,
                seq_lens_cpu=seq_lens,
                batch=2,
                page_size=self.PAGE,
                written=40,
            ),
            1152 // self.PAGE,
        )
        # Without a chain draft a step only appends new columns, so everything
        # already written stays reusable.
        self.assertEqual(
            reuse_from_column(
                speculative_chain=False,
                seq_lens_cpu=seq_lens,
                batch=2,
                page_size=self.PAGE,
                written=40,
            ),
            40,
        )
        # A window wider than what was written rewrites at most `written`.
        self.assertEqual(
            reuse_from_column(
                speculative_chain=True,
                seq_lens_cpu=seq_lens,
                batch=2,
                page_size=self.PAGE,
                written=3,
            ),
            3,
        )
        # An unusable mirror answers None, which fails the gate closed.
        self.assertIsNone(
            reuse_from_column(
                speculative_chain=True,
                seq_lens_cpu=None,
                batch=2,
                page_size=self.PAGE,
                written=40,
            )
        )
        self.assertIsNone(
            reuse_from_column(
                speculative_chain=True,
                seq_lens_cpu=torch.tensor([4, 5]),
                batch=4,
                page_size=self.PAGE,
                written=40,
            )
        )

    def test_only_the_draft_window_is_rewritten(self):
        """Columns before the draft window keep their bytes."""
        table = torch.randint(0, 1 << 20, (self.BS, 2048), dtype=torch.int32)
        rows = torch.arange(self.BS)
        window = 36
        columns = 37
        cursor = PageTableCursor(columns=window, epoch=1, rows=tuple(rows.tolist()))
        dst = torch.zeros(self.BS, 64, dtype=torch.int32)
        dst[:, :window] = 999  # a value no slot in this table produces

        write_page_table(
            dst,
            table,
            rows,
            1152 + 32,
            columns,
            self.PAGE,
            cursor,
            1,
            True,
            tuple(rows.tolist()),
            reuse_from=window,
        )
        self.assertTrue(
            torch.equal(
                dst[:, :window],
                torch.full((self.BS, window), 999, dtype=torch.int32),
            )
        )
        expected_column = table[rows, window * self.PAGE : 1152 + 32 : self.PAGE] >> 5
        self.assertTrue(torch.equal(dst[:, window:columns], expected_column))

    def test_without_a_window_every_column_is_rewritten(self):
        table = torch.randint(0, 1 << 20, (self.BS, 2048), dtype=torch.int32)
        rows = torch.arange(self.BS)
        cursor = PageTableCursor(columns=2, epoch=1, rows=tuple(rows.tolist()))
        dst = torch.full((self.BS, 8), 999, dtype=torch.int32)

        write_page_table(
            dst,
            table,
            rows,
            3 * self.PAGE,
            3,
            self.PAGE,
            cursor,
            1,
            True,
            tuple(rows.tolist()),
            reuse_from=0,
        )
        self.assertFalse(bool((dst[:, :3] == 999).any()))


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
