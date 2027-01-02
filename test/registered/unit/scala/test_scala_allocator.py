# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA page allocation, quarantine and NUMA placement of canonical rows.

The membership ledger never reads a device tensor back, so three derived
properties carry the whole transfer path:

- the host shadow hands out exactly the pages the native kernels used, in the
  same order, through merges, staging and reuse (a drifted shadow streams the
  wrong canonical rows);
- a freed page is reusable only after its quarantine epoch, is counted as
  eviction credit meanwhile, and can be named by one free only (a page freed
  twice is reused while another owner still maps it);
- shared code sees SCALA only on a real allocator with an attached ledger, so
  every upstream test double keeps the native path.
"""

import ctypes
import random
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.mem_cache.allocator.base import (
    BaseTokenToKVPoolAllocator,
    note_decode_preallocation,
    retire_scala_pages,
    scala_ledger_of,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.scala import numa
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.membership import (
    MembershipLedger,
    attach_membership_ledger,
    free_row_ranges,
)
from sglang.srt.scala.prefill_budget import ScalaPrefillBudget
from sglang.srt.utils.device import async_h2d
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

PAGE = 4
NUM_PAGES = 48


def _allocator(
    *, need_sort=False, num_pages=NUM_PAGES, cls=ScalaPagedTokenToKVPoolAllocator
):
    allocator = cls(
        size=num_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=SimpleNamespace(page_size=PAGE),
        need_sort=need_sort,
    )
    # CPU tensors: take the torch-native allocation kernels on every platform.
    allocator.use_triton_kernels = False
    return allocator


def _rows(pages):
    return torch.tensor(
        [page * PAGE + offset for page in pages for offset in range(PAGE)],
        dtype=torch.int64,
    )


def _ids(values):
    return torch.tensor(list(values), dtype=torch.int64)


def _staged(allocator):
    return [page for ids in allocator.staged_pages for page in ids.tolist()]


def _quarantine(allocator):
    return (
        set(allocator._scala_free_group_pages),
        set(allocator._scala_pending_pages),
        set(allocator._scala_retired_pages),
    )


class _Row:
    """One request row as SGLang tracks it: its length and its pages in order."""

    def __init__(self, seq_len=0, pages=()):
        self.seq_len = seq_len
        self.pages = list(pages)

    def last_loc(self):
        if self.seq_len == 0:
            return -1
        return self.pages[-1] * PAGE + (self.seq_len - 1) % PAGE


class TestHostShadow(unittest.TestCase):
    def _check(self, allocator, rows):
        self.assertEqual(allocator._scala_free_pages_cpu, allocator.free_pages.tolist())
        self.assertEqual(allocator._scala_release_pages_cpu, _staged(allocator))
        # Every page is in exactly one place: free, staged, quarantined or owned.
        census = (
            allocator._scala_free_pages_cpu
            + allocator._scala_release_pages_cpu
            + [page for pages in _quarantine(allocator) for page in pages]
            + [page for row in rows for page in row.pages]
        )
        self.assertEqual(sorted(census), list(range(1, NUM_PAGES + 1)))

    def _extend(self, allocator, picks, extend_lens):
        prefix_lens = [row.seq_len for row in picks]
        seq_lens = [p + n for p, n in zip(prefix_lens, extend_lens)]
        out = allocator.alloc_extend(
            _ids(prefix_lens),
            _ids(prefix_lens),
            _ids(seq_lens),
            _ids(seq_lens),
            _ids(row.last_loc() for row in picks),
            sum(extend_lens),
        )
        taken = allocator.take_scala_allocated_pages()
        if out is None:
            self.assertEqual(taken, ())
            return None
        cursor = 0
        expected = []
        for row, prefix_len, seq_len in zip(picks, prefix_lens, seq_lens):
            count = -(-seq_len // PAGE) - -(-prefix_len // PAGE)
            row.pages = row.pages + list(taken[cursor : cursor + count])
            row.seq_len = seq_len
            cursor += count
            expected.extend(
                row.pages[position // PAGE] * PAGE + position % PAGE
                for position in range(prefix_len, seq_len)
            )
        self.assertEqual(cursor, len(taken))
        # The device rows are the ones the host page ids predict.
        self.assertEqual(out.tolist(), expected)
        return len(taken)

    def _decode(self, allocator, picks):
        seq_lens = [row.seq_len + 1 for row in picks]
        last_locs = [row.last_loc() for row in picks]
        out = allocator.alloc_decode(_ids(seq_lens), _ids(seq_lens), _ids(last_locs))
        taken = allocator.take_scala_allocated_pages()
        if out is None:
            self.assertEqual(taken, ())
            return None
        cursor = 0
        expected = []
        for row, last_loc in zip(picks, last_locs):
            if row.seq_len % PAGE == 0:
                row.pages = row.pages + [taken[cursor]]
                cursor += 1
                expected.append(row.pages[-1] * PAGE)
            else:
                expected.append(last_loc + 1)
            row.seq_len += 1
        self.assertEqual(cursor, len(taken))
        self.assertEqual(out.tolist(), expected)
        return len(taken)

    def _alloc(self, allocator, rows, num_pages):
        out = allocator.alloc(num_pages * PAGE)
        taken = allocator.take_scala_allocated_pages()
        if out is None:
            self.assertEqual(taken, ())
            return None
        self.assertEqual((out[::PAGE] // PAGE).tolist(), list(taken))
        rows.append(_Row(seq_len=num_pages * PAGE, pages=taken))
        return len(taken)

    def _free(self, allocator, rng, row):
        grouped = rng.random() < 0.5
        if grouped:
            allocator.free_group_begin()
        split = rng.randrange(len(row.pages) + 1)
        # Tail first, then the prefix: the two frees of one request release.
        for pages in (row.pages[split:], row.pages[:split]):
            if pages:
                allocator.free(_rows(pages), host_page_ids=pages)
        if grouped:
            allocator.free_group_end()

    def test_shadow_matches_the_device_free_list_through_seeded_transitions(self):
        for need_sort in (False, True):
            for seed in (3, 17):
                with self.subTest(need_sort=need_sort, seed=seed):
                    rng = random.Random(seed)
                    allocator = _allocator(need_sort=need_sort)
                    rows: list[_Row] = []
                    taken = refused = 0
                    for _ in range(500):
                        kind = rng.choice(
                            ("admit", "continue", "decode", "decode", "alloc")
                            + ("free", "free", "retire", "retire")
                        )
                        got = 0
                        if kind == "admit":
                            picks = [_Row() for _ in range(rng.randint(1, 3))]
                            lens = [rng.randint(1, 3 * PAGE + 2) for _ in picks]
                            got = self._extend(allocator, picks, lens)
                            if got is not None:
                                rows.extend(picks)
                        elif kind == "continue" and rows:
                            picks = rng.sample(rows, min(len(rows), 2))
                            lens = [rng.randint(1, 2 * PAGE) for _ in picks]
                            got = self._extend(allocator, picks, lens)
                        elif kind == "decode" and rows:
                            got = self._decode(allocator, list(rows))
                        elif kind == "alloc":
                            got = self._alloc(allocator, rows, rng.randint(1, 3))
                        elif kind == "free" and rows:
                            self._free(
                                allocator, rng, rows.pop(rng.randrange(len(rows)))
                            )
                        elif kind == "retire":
                            allocator.retire_scala_pages(
                                has_inflight_consumer=rng.random() < 0.6
                            )
                        if got is None:
                            refused += 1
                        else:
                            taken += got
                        self._check(allocator, rows)
                    # The workload must reuse quarantined pages and hit a dry pool.
                    self.assertGreater(taken, 4 * NUM_PAGES)
                    self.assertGreater(refused, 10)

    def test_clear_and_resize_rebuild_the_shadow_and_drop_the_quarantine(self):
        for reset in ("clear", "resize"):
            for need_sort in (False, True):
                with self.subTest(reset=reset, need_sort=need_sort):
                    allocator = _allocator(need_sort=need_sort, num_pages=8)
                    allocator.alloc(6 * PAGE)  # its page record stays unconsumed
                    allocator.free(_rows([3]), host_page_ids=(3,))
                    allocator.retire_scala_pages(has_inflight_consumer=True)
                    allocator.free(_rows([1]), host_page_ids=(1,))
                    # Page 3 is released (staged under need_sort), 1 is retired.
                    allocator.retire_scala_pages(has_inflight_consumer=True)
                    allocator.free(_rows([2]), host_page_ids=(2,))
                    allocator.free_group_begin()
                    allocator.free(_rows([4]), host_page_ids=(4,))
                    self.assertEqual(_quarantine(allocator), ({4}, {2}, {1}))

                    num_pages = 8
                    if reset == "clear":
                        allocator.clear()
                    else:
                        num_pages = 10
                        allocator.resize(
                            SimpleNamespace(max_total_num_tokens=num_pages * PAGE)
                        )

                    every_page = list(range(1, num_pages + 1))
                    self.assertIsNone(allocator.free_group)
                    self.assertEqual(_quarantine(allocator), (set(), set(), set()))
                    self.assertEqual(allocator.scala_quarantined_page_count, 0)
                    self.assertEqual(allocator.take_scala_allocated_pages(), ())
                    self.assertEqual(allocator._scala_free_pages_cpu, every_page)
                    self.assertEqual(allocator.free_pages.tolist(), every_page)
                    self.assertEqual(allocator._scala_release_pages_cpu, [])
                    self.assertEqual(allocator.staged_pages, [])
                    # Nothing of the old epochs is released into the fresh pool.
                    allocator.retire_scala_pages(has_inflight_consumer=False)
                    self.assertEqual(allocator.free_pages.tolist(), every_page)
                    self.assertEqual(allocator.available_size(), num_pages * PAGE)
                    allocator.alloc(PAGE)
                    self.assertEqual(allocator.take_scala_allocated_pages(), (1,))


class TestQuarantine(unittest.TestCase):
    def test_retirement_stages_sorted_page_ids_without_a_blocking_device_copy(self):
        """Releasing pages on the schedule stream must not wait for the next forward."""
        allocator = _allocator(num_pages=4)
        allocator.alloc(4 * PAGE)
        allocator.take_scala_allocated_pages()
        allocator.free(_rows([3, 1]), host_page_ids=(3, 1))
        allocator.retire_scala_pages(has_inflight_consumer=True)
        with patch("sglang.srt.scala.allocator.async_h2d", wraps=async_h2d) as stage:
            allocator.retire_scala_pages(has_inflight_consumer=True)
        stage.assert_called_once_with(
            [1, 3], dtype=torch.int64, device=allocator.device
        )
        reused = allocator.alloc(2 * PAGE)
        self.assertEqual(reused.tolist(), _rows([1, 3]).tolist())
        self.assertEqual(allocator.take_scala_allocated_pages(), (1, 3))

    def test_two_epochs_hold_a_freed_page_from_the_next_two_allocations(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                allocator = _allocator(need_sort=need_sort, num_pages=3)
                allocator.alloc(2 * PAGE)
                self.assertEqual(allocator.take_scala_allocated_pages(), (1, 2))
                allocator.free_group_begin()
                allocator.free(_rows([1]), host_page_ids=(1,))
                allocator.free_group_end()
                self.assertEqual(allocator.scala_quarantined_page_count, 1)

                # Result U-1 is processed after U launched: page 1 moves to the
                # older epoch and stays invisible to the allocation for U+1.
                allocator.retire_scala_pages(has_inflight_consumer=True)
                self.assertEqual(allocator.alloc(PAGE).tolist(), _rows([3]).tolist())
                self.assertEqual(allocator.take_scala_allocated_pages(), (3,))
                self.assertIsNone(allocator.alloc(PAGE))

                # Processing U retires the last consumer; page 1 is published once.
                allocator.retire_scala_pages(has_inflight_consumer=True)
                self.assertEqual(allocator.scala_quarantined_page_count, 0)
                self.assertEqual(allocator.alloc(PAGE).tolist(), _rows([1]).tolist())
                self.assertEqual(allocator.take_scala_allocated_pages(), (1,))

    def test_quarantine_is_eviction_credit_but_never_allocatable(self):
        allocator = _allocator(num_pages=3)
        allocator.alloc(2 * PAGE)
        allocator.take_scala_allocated_pages()
        allocator.free(_rows([1]), host_page_ids=(1,))
        self.assertEqual(allocator.scala_quarantined_size, PAGE)
        self.assertEqual(allocator.available_size(), PAGE)
        self.assertEqual(allocator.owner_available_size(), 2 * PAGE)
        self.assertIsNone(allocator.alloc(2 * PAGE))
        self.assertEqual(allocator.take_scala_allocated_pages(), ())

        # The admission budget counts the quarantine as logical capacity.
        tree = SimpleNamespace(supports_mamba=lambda: False, evictable_size=lambda: 0)
        budget = allocator.create_prefill_budget(tree)
        self.assertIsInstance(budget, ScalaPrefillBudget)
        self.assertEqual(budget.remaining_total, 2 * PAGE)

        allocator.retire_scala_pages(has_inflight_consumer=False)
        self.assertEqual(allocator.scala_quarantined_size, 0)
        self.assertEqual(allocator.available_size(), 2 * PAGE)
        self.assertEqual(allocator.owner_available_size(), 2 * PAGE)
        self.assertEqual(budget.remaining_total, 2 * PAGE)

    def test_a_page_is_named_by_one_free_until_it_is_released(self):
        """A second free of a page raises wherever the first one is waiting.

        Inside a free group too: every request-finish release runs in one, and
        merging the ids there would quarantine once a page two owners freed.
        """
        allocator = _allocator(num_pages=6)
        allocator.alloc(5 * PAGE)
        allocator.free(_rows([1]), host_page_ids=(1,))
        allocator.retire_scala_pages(has_inflight_consumer=True)
        allocator.free(_rows([2]), host_page_ids=(2,))
        allocator.free_group_begin()
        allocator.free(_rows([3]), host_page_ids=(3,))
        waiting = ({3}, {2}, {1})
        self.assertEqual(_quarantine(allocator), waiting)

        repeats = {
            "twice in one group": (3,),
            "pending epoch": (2,),
            "retired epoch": (1,),
            "twice in one call": (4, 4),
            "beside a fresh page": (5, 3),
        }
        for name, pages in repeats.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, "more than once"):
                    allocator.free(_rows(pages), host_page_ids=pages)
                # Nothing is recorded when it raises, not even the fresh page.
                self.assertEqual(_quarantine(allocator), waiting)

        allocator.free_group_end()
        self.assertEqual(_quarantine(allocator), (set(), {2, 3}, {1}))
        with self.assertRaisesRegex(RuntimeError, "more than once"):
            allocator.free(_rows([4, 4]), host_page_ids=(4, 4))
        self.assertEqual(_quarantine(allocator), (set(), {2, 3}, {1}))

    def test_frees_without_host_page_ids_fail_closed(self):
        """Every native device-tensor free raises instead of releasing a page."""
        allocator = _allocator(num_pages=4)
        rows = allocator.alloc(2 * PAGE)
        native_frees = {
            "free": lambda: allocator.free(rows),
            "free_segment": lambda: allocator.free_segment(rows, start_pos=0),
            "free_segments": lambda: allocator.free_segments([(rows, 0)]),
            "free_page_ids": lambda: allocator.free_page_ids(_ids([1, 2])),
            "free_full": lambda: allocator.free_full(rows),
            "free_full_segments": lambda: allocator.free_full_segments([(rows, 0)]),
        }
        for name, free in native_frees.items():
            with self.subTest(name):
                with self.assertRaisesRegex(
                    RuntimeError, "SCALA frees require host physical-page ids"
                ):
                    free()
        with self.assertRaisesRegex(RuntimeError, "no host physical-page ids"):
            allocator.free(rows, host_page_ids=())
        self.assertEqual(_quarantine(allocator), (set(), set(), set()))
        self.assertEqual(allocator.available_size(), 2 * PAGE)
        self.assertEqual(allocator._scala_free_pages_cpu, [3, 4])

    def test_decode_allocation_keeps_the_ledgered_path(self):
        """The fused request-table write would allocate without a host record."""
        allocator = _allocator(num_pages=4)
        self.assertFalse(allocator.supports_fused_decode_write)
        seq_lens = _ids([1])
        for extra in (
            dict(req_to_token_write=(torch.zeros(1, 8), _ids([0]))),
            dict(swa=(allocator, torch.zeros(4))),
        ):
            with self.assertRaises(RuntimeError):
                allocator.alloc_decode(seq_lens, seq_lens, _ids([-1]), **extra)
        self.assertEqual(allocator.take_scala_allocated_pages(), ())
        self.assertEqual(allocator.available_size(), 4 * PAGE)


class TestRowRangeFrees(unittest.TestCase):
    def setUp(self):
        self.allocator = Mock(page_size=PAGE)
        self.kv = SimpleNamespace(scala_kv_pages=[11, 7, 23, 5])
        self.row = torch.arange(100, 116)  # req_to_token row of 16 positions

    def test_ranges_go_out_as_one_free_naming_the_owning_pages(self):
        # An empty range is skipped; a range ending mid-page frees its whole page.
        free_row_ranges(self.allocator, self.kv, self.row, [(4, 4), (4, 6), (12, 16)])
        self.allocator.free.assert_called_once()
        (freed,), kwargs = self.allocator.free.call_args
        self.assertEqual(freed.tolist(), [104, 105, 112, 113, 114, 115])
        self.assertEqual(kwargs, {"host_page_ids": (7, 5)})

    def test_nothing_to_free_makes_no_allocator_call(self):
        allocator = _allocator(num_pages=4)
        row = allocator.alloc(4 * PAGE)
        pages = allocator.take_scala_allocated_pages()
        kv = SimpleNamespace(scala_kv_pages=list(pages))
        with patch.object(allocator, "free", wraps=allocator.free) as free:
            for ranges in ([], [(8, 8)]):
                free_row_ranges(allocator, kv, row, ranges)
                free.assert_not_called()
                self.assertEqual(kv.scala_kv_pages, list(pages))
                self.assertEqual(allocator.scala_quarantined_size, 0)
                self.assertEqual(allocator.available_size(), 0)

    def test_every_range_is_checked_before_the_allocator_is_touched(self):
        with self.assertRaisesRegex(RuntimeError, "SCALA release is misaligned"):
            free_row_ranges(self.allocator, self.kv, self.row, [(0, 4), (6, 8)])
        with self.assertRaisesRegex(RuntimeError, "metadata is incomplete"):
            free_row_ranges(self.allocator, self.kv, self.row, [(0, 4), (12, 20)])
        self.allocator.free.assert_not_called()

    def test_a_range_over_a_page_freed_before_raises_at_the_allocator(self):
        """A tail free that names a tree-owned page must not quarantine it twice."""
        allocator = _allocator(num_pages=4)
        row = allocator.alloc(3 * PAGE)
        kv = SimpleNamespace(
            scala_kv_pages=list(allocator.take_scala_allocated_pages())
        )
        allocator.free_group_begin()
        free_row_ranges(allocator, kv, row, [(4, 12)])
        with self.assertRaisesRegex(RuntimeError, "more than once"):
            free_row_ranges(allocator, kv, row, [(0, 4), (8, 12)])
        allocator.free_group_end()
        self.assertEqual(_quarantine(allocator), (set(), {2, 3}, set()))


class _RegisteredDouble:
    """The allocator double SCALA tests hand to shared hooks (a virtual subclass)."""

    scala_ledger = object()


BaseTokenToKVPoolAllocator.register(_RegisteredDouble)


class TestSharedCodeGate(unittest.TestCase):
    def test_stand_ins_and_native_allocators_are_never_scala(self):
        """Upstream tests pass these to hooked code; each must stay a no-op."""
        req = object()
        magic = MagicMock()
        specced = Mock(spec=PagedTokenToKVPoolAllocator, scala_ledger=None)
        unattached = _allocator()
        unattached.alloc(PAGE)
        unattached.free(_rows([1]), host_page_ids=(1,))
        stand_ins = {
            "None": None,
            "object": object(),
            "namespace with a ledger attribute": SimpleNamespace(scala_ledger=object()),
            "MagicMock": magic,
            "mock with the allocator spec": specced,
            "native allocator": _allocator(cls=PagedTokenToKVPoolAllocator),
            "SCALA allocator without a ledger": unattached,
        }
        for name, allocator in stand_ins.items():
            with self.subTest(name):
                self.assertIsNone(scala_ledger_of(allocator))
                note_decode_preallocation(allocator, req, fill_len=8)
                retire_scala_pages(allocator, has_inflight_consumer=False)
        magic.scala_ledger.import_pd_decode_preallocation.assert_not_called()
        magic.retire_scala_pages.assert_not_called()
        self.assertEqual(unattached.scala_quarantined_page_count, 1)

    def test_an_attached_ledger_receives_the_import_and_the_retirement_flag(self):
        allocator = _allocator(num_pages=4)
        ledger = Mock()
        allocator.scala_ledger = ledger
        req = object()
        self.assertIs(scala_ledger_of(allocator), ledger)
        note_decode_preallocation(allocator, req, fill_len=8)
        ledger.import_pd_decode_preallocation.assert_called_once_with(
            req, allocator, fill_len=8
        )

        allocator.alloc(2 * PAGE)
        allocator.free(_rows([1]), host_page_ids=(1,))
        retire_scala_pages(allocator, has_inflight_consumer=True)
        self.assertEqual(allocator.scala_quarantined_page_count, 1)
        allocator.free(_rows([2]), host_page_ids=(2,))
        retire_scala_pages(allocator, has_inflight_consumer=False)
        self.assertEqual(allocator.scala_quarantined_page_count, 0)

        double = _RegisteredDouble()
        self.assertIs(scala_ledger_of(double), _RegisteredDouble.scala_ledger)

    def test_only_the_scala_allocator_accepts_a_ledger(self):
        pool = SimpleNamespace(page_size=PAGE, set_scala_paged_state_layout=Mock())
        attach = dict(
            track_request_slots=True,
            dcp_size=2,
            dcp_rank=1,
            mamba_cache_chunk_size=0,
            mamba_track_interval=0,
        )
        native = PagedTokenToKVPoolAllocator(
            8 * PAGE, 2 * PAGE, torch.bfloat16, "cpu", pool, False
        )
        with self.assertRaisesRegex(ValueError, "paged allocator over an arena pool"):
            attach_membership_ledger(native, **attach)
        self.assertIsNone(scala_ledger_of(native))

        # Under DCP the allocator page is the physical page times the DCP size.
        allocator = ScalaPagedTokenToKVPoolAllocator(
            8 * PAGE, 2 * PAGE, torch.bfloat16, "cpu", pool, False
        )
        table = object()
        attach_membership_ledger(allocator, request_table=table, **attach)
        ledger = scala_ledger_of(allocator)
        self.assertIsInstance(ledger, MembershipLedger)
        self.assertEqual(ledger.page_size, 2 * PAGE)
        self.assertIs(ledger.request_table, table)
        pool.set_scala_paged_state_layout.assert_called_once_with(
            ledger.paged_state_layout
        )


class TestScalaPrefillGateUsesAllocatorPage(unittest.TestCase):
    """The SCALA admission gate must round with the allocator's page.

    Under DCP the allocator's page is page_size x dcp_size and alloc_extend
    charges one allocator page per request that opens one. A gate that rounds
    with the smaller radix page admits batches the allocator then cannot
    place, and SCALA has no synchronous eviction to fall back on.
    """

    def make_budget(self, available_size, allocator_page):
        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=available_size,
            page_size=allocator_page,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        return ScalaPrefillBudget(allocator, SimpleNamespace(page_size=64))

    def test_dcp_page_rounding_stops_third_candidate(self):
        """Regression: a 16-rank DCP server died with "Prefill out of memory"
        while 4096 tokens were free and millions were evictable. The gate had
        rounded three candidates to 36 radix pages (2304 tokens) and admitted
        them; alloc_extend charged 5 allocator pages (5120 tokens) and returned
        None, and SCALA's deferred eviction could not cover the gap in-step."""
        budget = self.make_budget(available_size=4096, allocator_page=1024)
        self.assertTrue(budget.reserve_pages(prefix_len=0, seq_len=1025))
        self.assertTrue(budget.reserve_pages(prefix_len=0, seq_len=1025))
        self.assertEqual(budget.reserved_tokens, 4096)
        self.assertFalse(budget.reserve_pages(prefix_len=0, seq_len=65))
        self.assertFalse(budget.reclaim_pending)


def _fake_libnuma():
    lib = MagicMock()
    lib.numa_available.return_value = 0
    lib.numa_max_node.return_value = 1
    lib.get_mempolicy.return_value = 0
    lib.set_mempolicy.return_value = 0
    return lib


class TestMembindToGpuNode(CustomTestCase):
    def test_canonical_allocation_owns_exact_bytes_until_last_layer_view(self):
        """A non-power-of-two mirror must stay pinned while a transfer owns a view."""
        backing = torch.full((3, 5, 7), -1, dtype=torch.bfloat16)
        events = []

        @contextmanager
        def bind():
            events.append("bind")
            yield 1
            events.append("restore")

        def allocate(size):
            self.assertEqual(size, backing.nbytes)
            events.append("allocate")
            return ctypes.c_void_p(backing.data_ptr())

        with (
            patch("sglang.srt.scala.canonical.membind_to_gpu_node", bind),
            patch(
                "sglang.srt.distributed.device_communicators.cuda_wrapper.CudaRTLibrary"
            ) as runtime,
        ):
            runtime.return_value.cudaHostAlloc.side_effect = allocate
            runtime.return_value.cudaFreeHost.side_effect = lambda ptr: events.append(
                ptr.value
            )
            storage = CanonicalHostStorage.like(backing[0], layer_count=3)
        self.assertEqual(storage.nbytes, backing.nbytes)
        self.assertEqual(storage.buffer.shape, backing.shape)
        self.assertEqual(storage.buffer.dtype, backing.dtype)
        self.assertTrue(storage.buffer.is_contiguous())
        self.assertEqual(backing.count_nonzero().item(), 0)
        layer = storage.layers[-1]
        del storage
        self.assertEqual(events, ["bind", "allocate", "restore"])
        self.assertEqual(layer.data_ptr(), backing[-1].data_ptr())
        del layer
        self.assertEqual(events, ["bind", "allocate", "restore", backing.data_ptr()])

    @contextmanager
    def _gpu_numa(self):
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa.torch.cuda, "current_device", return_value=2),
            patch.object(numa, "get_libnuma", return_value=lib),
            patch.object(numa, "_query_numa_node_for_gpu", return_value=[1]),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            yield lib

    def test_binds_gpu_node_and_restores(self):
        """Restore the caller's interleave policy even if allocation fails."""

        def get_policy(mode, mask, *_):
            ctypes.cast(mode, ctypes.POINTER(ctypes.c_int))[0] = 3  # MPOL_INTERLEAVE
            mask[0] = 0b11
            return 0

        for fail in (False, True):
            with self.subTest(allocation_fails=fail), self._gpu_numa() as lib:
                lib.get_mempolicy.side_effect = get_policy
                outcome = (
                    self.assertRaisesRegex(MemoryError, "allocation")
                    if fail
                    else nullcontext()
                )
                with outcome, numa.membind_to_gpu_node() as node:
                    self.assertEqual(node, 1)
                    mode, mask, maxnode = lib.set_mempolicy.call_args.args
                    self.assertEqual(mode.value, numa._MPOL_BIND)
                    self.assertEqual(int(mask[0]), 1 << 1)
                    self.assertEqual(maxnode.value, 64)
                    if fail:
                        raise MemoryError("allocation")
                self.assertEqual(lib.set_mempolicy.call_count, 2)
                mode, mask, maxnode = lib.set_mempolicy.call_args.args
                self.assertEqual(
                    (mode.value, tuple(mask), maxnode.value), (3, (3,), 64)
                )

    def test_failed_save_or_bind_keeps_caller_policy(self):
        """An unsaved policy must never be replaced, even temporarily."""
        with self._gpu_numa() as lib:
            lib.get_mempolicy.return_value = -1
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
            lib.set_mempolicy.assert_not_called()

        with self._gpu_numa() as lib:
            lib.set_mempolicy.return_value = -1
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
            self.assertEqual(lib.set_mempolicy.call_count, 1)

    def test_restore_failure_preserves_allocation_error(self):
        """Report a failed restore without replacing the allocation exception."""
        with self._gpu_numa() as lib:
            lib.set_mempolicy.side_effect = [0, -1]
            with (
                self.assertLogs(numa.logger, level="WARNING") as logs,
                self.assertRaisesRegex(MemoryError, "allocation"),
                numa.membind_to_gpu_node(),
            ):
                raise MemoryError("allocation")
            self.assertIn("restore", logs.output[0])

    def test_noop_without_libnuma_or_node(self):
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa, "get_libnuma", return_value=None),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa.torch.cuda, "current_device", return_value=0),
            patch.object(numa, "get_libnuma", return_value=lib),
            patch.object(numa, "_query_numa_node_for_gpu", return_value=[]),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(True),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib.set_mempolicy.assert_not_called()

    def test_disabled_by_auto_numa_bind_switch(self):
        lib = _fake_libnuma()
        with (
            patch.object(numa.torch.cuda, "is_available", return_value=True),
            patch.object(numa, "get_libnuma", return_value=lib),
            numa.envs.SGLANG_AUTO_NUMA_BIND.override(False),
        ):
            with numa.membind_to_gpu_node() as node:
                self.assertIsNone(node)
        lib.set_mempolicy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
