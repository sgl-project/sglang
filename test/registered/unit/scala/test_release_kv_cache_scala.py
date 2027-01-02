# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Upstream's request release, end to end over SCALA objects.

Every finish, abort, retraction and preemption goes through
``release_kv_cache``: checkpoint, tail free, unlock, over-allocated free, row
release, ``mark_kv_released``. The SCALA allocator, prefix cache and ledger
each see a part of that sequence; these cases drive the whole of it and check
that every page ends with exactly one owner.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from test_unified_radix_scala_pages import (
    PAGE_SIZE,
    _make_cache,
    _RecordingScalaAllocator,
)

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_STR
from sglang.srt.mem_cache.allocation import (
    alloc_paged_token_slots_decode,
    alloc_paged_token_slots_extend,
    get_last_loc_torch,
)
from sglang.srt.mem_cache.allocator.base import retire_scala_pages
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import MembershipLedger
from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_override
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_PAGES = 16
NUM_ROWS = 4


def _req(rid, prompt):
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=16),
    )


class _KVSide:
    """The KV side of a scheduler over SCALA objects: what a prefill unit, a
    decode step and a processed result do to a request's row and pages."""

    def __init__(self):
        self.allocator = ScalaPagedTokenToKVPoolAllocator(
            size=NUM_PAGES * PAGE_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        # CPU tensors: take the torch-native allocation kernels on every platform.
        self.allocator.use_triton_kernels = False
        self.ledger = MembershipLedger(page_size=PAGE_SIZE, track_request_slots=False)
        self.allocator.scala_ledger = self.ledger
        self.table = ReqToTokenPool(
            size=NUM_ROWS, row_width=64, device="cpu", enable_memory_saver=False
        )
        self.cache = ScalaUnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.table,
                token_to_kv_pool_allocator=self.allocator,
                page_size=PAGE_SIZE,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        # Host page ids of every free the allocator receives, in order.
        self.freed_pages = []
        free = self.allocator.free

        def recording_free(free_index, *, host_page_ids=None):
            free(free_index, host_page_ids=host_page_ids)
            self.freed_pages.append(tuple(host_page_ids))

        self.allocator.free = recording_free

    def _batch(self, req, *, prefix_len=None, seq_len):
        return SimpleNamespace(
            reqs=[req],
            prefix_lens=[prefix_len],
            seq_lens_cpu=torch.tensor([seq_len]),
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            req_to_token_pool=self.table,
        )

    def prefill(self, req, *, sampled):
        """Match and lock the prefix, take the row and its pages, register
        them in the ledger; the forward samples the first output token."""
        req.init_next_round_input(self.cache)
        req.lock = self.cache.lock(req.last_node)
        req.extend_end = len(req.full_untruncated_fill_ids)
        prefix_len, seq_len = req.prefix_len, req.extend_end
        prefix_rows = self.cache.prefix_device_indices(req)

        acquire_rows(self.table, None, [req])
        row = req.kv.req_pool_idx
        self.table.write((row, slice(0, prefix_len)), prefix_rows)
        prefix_lens, seq_lens = torch.tensor([prefix_len]), torch.tensor([seq_len])
        new_rows = alloc_paged_token_slots_extend(
            self.cache,
            prefix_lens,
            prefix_lens,
            seq_lens,
            seq_lens,
            get_last_loc_torch(
                self.table.req_to_token, torch.tensor([row]), prefix_lens
            ),
            seq_len - prefix_len,
        )
        self.table.write((row, slice(prefix_len, seq_len)), new_rows)
        req.kv.set_row_len(seq_len)
        self.ledger.extend_snapshot(
            self._batch(req, prefix_len=prefix_len, seq_len=seq_len)
        )
        req.output_ids.append(sampled)

    def decode(self, req, *, sampled):
        """One decode step: the row grows by the last output token's position."""
        row, seq_len = req.kv.req_pool_idx, req.kv.kv_committed_len
        seq_lens = torch.tensor([seq_len])
        new_row = alloc_paged_token_slots_decode(
            tree_cache=self.cache,
            seq_lens=seq_lens + 1,
            seq_lens_cpu=seq_lens + 1,
            last_loc=self.table.req_to_token[torch.tensor([row]), seq_lens - 1],
        )
        self.table.write((row, seq_len), new_row.to(torch.int32))
        req.kv.allocate_decode(1)
        self.ledger.decode_snapshot(self._batch(req, seq_len=seq_len + 1))
        req.output_ids.append(sampled)

    def checkpoint(self, req):
        """Publish a running request's prefill, as its processed result does."""
        self.allocator.free_group_begin()
        checkpoint_kv_cache(req, self.cache)
        self.allocator.free_group_end()

    def release(self, req, *, checkpoint, in_free_group=True):
        """Release as a processed result does, inside one free group; a
        retraction for decode memory releases outside any group."""
        if in_free_group:
            self.allocator.free_group_begin()
        release_kv_cache(req, self.cache, checkpoint=checkpoint)
        if in_free_group:
            self.allocator.free_group_end()

    def retire(self, *, has_inflight_consumer):
        retire_scala_pages(self.allocator, has_inflight_consumer=has_inflight_consumer)

    def flush(self):
        # The scheduler's flush_cache order.
        self.cache.reset()
        self.table.clear()
        self.allocator.clear()

    @property
    def quarantined_pages(self):
        return self.allocator._scala_pending_pages | self.allocator._scala_retired_pages

    @property
    def tree_pages(self):
        pages = []
        pending = list(self.cache.root_node.children.values())
        while pending:
            node = pending.pop()
            pending.extend(node.children.values())
            pages.extend(
                node.component_data[ComponentType.FULL].metadata["scala_pages"]
            )
        return sorted(pages)


class TestReleaseKvCacheScala(CustomTestCase):
    def setUp(self):
        super().setUp()
        # release_kv_cache reads the published serving and speculative config.
        enter_override(self, get_context().override_server_args())
        self.kv = _KVSide()

    def assert_every_page_has_one_owner(self):
        """With no request running: free, quarantined and tree-owned pages
        partition the pool, and the host shadow is the device free list."""
        allocator = self.kv.allocator
        free = allocator.free_pages.tolist()
        self.assertEqual(allocator._scala_free_pages_cpu, free)
        self.assertEqual(
            sorted([*free, *self.kv.quarantined_pages, *self.kv.tree_pages]),
            list(range(1, NUM_PAGES + 1)),
        )
        self.assertEqual(allocator._scala_free_group_pages, set())
        self.assertEqual(self.kv.cache.components[ComponentType.FULL]._owners, {})

    def assert_released(self, req, *, pages_version):
        """The record holds nothing a second release could free."""
        kv = req.kv
        self.assertFalse(kv.holds_kv)
        self.assertTrue(kv.is_kv_released)
        self.assertEqual(kv.scala_kv_pages, [])
        self.assertIsNone(kv.scala_last_kv_slot)
        self.assertFalse(kv.scala_membership_registered)
        self.assertGreater(kv.scala_pages_version, pages_version)

    def test_finish_at_a_page_boundary_frees_nothing(self):
        req = _req("boundary", range(1, 8))
        self.kv.prefill(req, sampled=101)
        self.kv.decode(req, sampled=102)
        self.assertEqual(req.kv.kv_committed_len, 2 * PAGE_SIZE)
        self.assertEqual(req.kv.scala_kv_pages, [1, 2])
        pages_version = req.kv.scala_pages_version

        req.finished_reason = FINISH_LENGTH(length=2)
        self.kv.release(req, checkpoint=True)

        self.assertEqual(self.kv.freed_pages, [])
        self.assertEqual(self.kv.tree_pages, [1, 2])
        self.assertEqual(self.kv.quarantined_pages, set())
        self.assert_released(req, pages_version=pages_version)
        self.assert_every_page_has_one_owner()

    def test_finish_short_of_its_allocation_frees_tail_and_overallocated_pages(self):
        # A stop string found behind the committed tokens: the request owns
        # [0, 7) of a row allocated to 11. The tail [4, 7) and the page-aligned
        # over-allocated range [8, 11) are two frees of one free group.
        req = _req("stop", range(11, 17))
        self.kv.prefill(req, sampled=101)
        for sampled in range(102, 107):
            self.kv.decode(req, sampled=sampled)
        self.assertEqual(req.kv.kv_allocated_len, 11)
        self.assertEqual(req.kv.scala_kv_pages, [1, 2, 3])
        pages_version = req.kv.scala_pages_version

        req.finished_len = 1
        req.finished_reason = FINISH_MATCHED_STR(matched="stop")
        self.assertEqual(req.owned_kv_len(), 7)
        self.kv.release(req, checkpoint=True)

        self.assertEqual(self.kv.freed_pages, [(2,), (3,)])
        self.assertEqual(self.kv.tree_pages, [1])
        self.assertEqual(self.kv.quarantined_pages, {2, 3})
        self.assert_released(req, pages_version=pages_version)
        self.assert_every_page_has_one_owner()

    def test_finish_over_a_cached_prefix_frees_incoming_pages_then_its_tail(self):
        # Two requests prefill the same prompt before either is cached. The
        # second to finish finds the prefix in the tree: its own prefix pages
        # are the duplicates, the tree's pages stay, and its tail is freed
        # from the page list the insert rebound to the tree.
        prompt = range(21, 29)
        first, second = _req("first", prompt), _req("second", prompt)
        self.kv.prefill(first, sampled=201)
        self.kv.prefill(second, sampled=301)
        self.kv.decode(first, sampled=202)
        self.kv.decode(second, sampled=302)
        self.kv.decode(second, sampled=303)
        self.assertEqual(first.kv.scala_kv_pages, [1, 2, 5])
        self.assertEqual(second.kv.scala_kv_pages, [3, 4, 6])
        first_row = self.kv.table.req_to_token[first.kv.req_pool_idx, :8].clone()
        versions = first.kv.scala_pages_version, second.kv.scala_pages_version

        first.finished_reason = FINISH_LENGTH(length=2)
        self.kv.release(first, checkpoint=True)
        self.assertEqual(self.kv.freed_pages, [(5,)])
        self.assertEqual(self.kv.tree_pages, [1, 2])

        second.finished_reason = FINISH_LENGTH(length=3)
        second_row = second.kv.req_pool_idx
        self.kv.release(second, checkpoint=True)

        self.assertEqual(self.kv.freed_pages, [(5,), (3, 4), (6,)])
        self.assertEqual(self.kv.tree_pages, [1, 2])
        self.assertEqual(self.kv.quarantined_pages, {3, 4, 5, 6})
        # The released row was repointed at the tree's copy of the prefix.
        self.assertTrue(
            torch.equal(self.kv.table.req_to_token[second_row, :8], first_row)
        )
        self.assert_released(first, pages_version=versions[0])
        self.assert_released(second, pages_version=versions[1])
        self.assert_every_page_has_one_owner()

    def test_retraction_then_readmission_on_the_same_row(self):
        for in_free_group in (True, False):
            with self.subTest(in_free_group=in_free_group):
                self.kv = kv = _KVSide()
                prompt = range(31, 39)
                publisher, req = _req("publisher", prompt), _req("retracted", prompt)
                kv.prefill(publisher, sampled=401)
                kv.prefill(req, sampled=402)
                self.assertEqual(req.kv.scala_kv_pages, [3, 4])
                publisher.finished_reason = FINISH_LENGTH(length=1)
                kv.release(publisher, checkpoint=True)
                self.assertEqual(kv.tree_pages, [1, 2])

                # The prompt was cached meanwhile: publishing the running
                # request frees its copy and rebinds it to the tree's pages.
                kv.checkpoint(req)
                self.assertEqual(kv.freed_pages, [(3, 4)])
                self.assertEqual(req.kv.scala_kv_pages, [1, 2])
                self.assertEqual(req.kv.scala_last_kv_slot, 2 * PAGE_SIZE + 3)
                kv.decode(req, sampled=403)
                kv.decode(req, sampled=404)
                self.assertEqual(req.kv.scala_kv_pages, [1, 2, 5])
                row = req.kv.req_pool_idx
                pages_version = req.kv.scala_pages_version

                # The retraction frees the request's own page, not the tree's.
                kv.release(req, checkpoint=False, in_free_group=in_free_group)
                req.reset_for_retract()
                self.assertEqual(kv.freed_pages, [(3, 4), (5,)])
                self.assertEqual(kv.tree_pages, [1, 2])
                self.assert_released(req, pages_version=pages_version)
                self.assert_every_page_has_one_owner()
                kv.retire(has_inflight_consumer=False)
                self.assertEqual(kv.quarantined_pages, set())

                # Re-admitted with an empty mirror: it takes the prompt's pages
                # from the tree path it locked, and a new page for the rest.
                kv.prefill(req, sampled=405)
                self.assertEqual(req.kv.req_pool_idx, row)
                self.assertEqual(req.prefix_len, 2 * PAGE_SIZE)
                self.assertTrue(req.kv.scala_membership_registered)
                self.assertEqual(req.kv.scala_kv_pages[:2], [1, 2])
                (own_page,) = req.kv.scala_kv_pages[2:]
                pages_version = req.kv.scala_pages_version

                req.finished_reason = FINISH_LENGTH(length=4)
                kv.release(req, checkpoint=True)

                self.assertEqual(kv.freed_pages, [(3, 4), (5,), (own_page,)])
                self.assertEqual(kv.tree_pages, [1, 2])
                self.assertEqual(kv.quarantined_pages, {own_page})
                self.assert_released(req, pages_version=pages_version)
                self.assert_every_page_has_one_owner()

    def test_flush_leaves_nothing_quarantined_and_the_shadow_in_step(self):
        # Pages in the tree and in both quarantine epochs when the cache is flushed.
        for rid, prompt in (("retired", range(41, 47)), ("pending", range(51, 57))):
            req = _req(rid, prompt)
            self.kv.prefill(req, sampled=501)
            req.finished_reason = FINISH_LENGTH(length=1)
            self.kv.release(req, checkpoint=True)
            if rid == "retired":
                self.kv.retire(has_inflight_consumer=True)
        self.assertEqual(len(self.kv.allocator._scala_retired_pages), 1)
        self.assertEqual(len(self.kv.allocator._scala_pending_pages), 1)
        self.assertEqual(len(self.kv.tree_pages), 2)

        self.kv.flush()

        self.assertEqual(self.kv.allocator.scala_quarantined_page_count, 0)
        self.assertEqual(self.kv.tree_pages, [])
        self.assertEqual(self.kv.table.available_size(), NUM_ROWS)
        self.assertEqual(
            self.kv.allocator.free_pages.tolist(), list(range(1, NUM_PAGES + 1))
        )
        self.assert_every_page_has_one_owner()


def _request_table():
    return SimpleNamespace(
        req_to_token=torch.arange(40, 56, dtype=torch.int64).unsqueeze(0)
    )


class _NativeRowCache(BasePrefixCache):
    """Just enough of a native prefix cache to exercise free_kv_row."""

    def __init__(self, allocator):
        self.token_to_kv_pool_allocator = allocator
        self.logical_page_size = allocator.page_size
        self.req_to_token_pool = _request_table()

    def reset(self):
        raise NotImplementedError

    def match_prefix(self, params):
        raise NotImplementedError

    def checkpoint(self, req, **kwargs):
        raise NotImplementedError

    def evict(self, params):
        raise NotImplementedError

    def inc_lock_ref(self, node):
        raise NotImplementedError

    def dec_lock_ref(self, node):
        raise NotImplementedError


class TestFreeKvRowScalaPages(CustomTestCase):
    @staticmethod
    def _kv(*, pages=()):
        return ReqKvInfo(req_pool_idx=0, scala_kv_pages=list(pages))

    def test_native_free_call_is_unchanged(self):
        allocator = SimpleNamespace(
            scala_ledger=None,
            page_size=PAGE_SIZE,
            target_window_pool=lambda: None,
            free=Mock(),
            free_segments=Mock(),
            free_full_segments=Mock(),
        )
        cache = _NativeRowCache(allocator)

        cache.free_kv_row(ReqKvInfo(req_pool_idx=0, cache_protected_len=2), [(2, 7)])

        args, kwargs = allocator.free_segments.call_args
        ((indices, start_pos),) = args[0]
        self.assertTrue(torch.equal(indices, torch.arange(42, 47)))
        self.assertEqual(start_pos, 2)
        self.assertEqual(kwargs, {})
        allocator.free_segments.assert_called_once()
        allocator.free.assert_not_called()
        allocator.free_full_segments.assert_not_called()

    def test_scala_full_release_uses_all_owned_host_pages(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        cache.free_kv_row(self._kv(pages=(11, 7, 23)), [(0, 10)])

        ((indices, pages),) = allocator.free_calls
        self.assertTrue(torch.equal(indices, torch.arange(40, 50)))
        self.assertEqual(pages, (11, 7, 23))

    def test_scala_protected_release_selects_exact_host_pages(self):
        # One range, and the same rows as two ranges that meet inside a page:
        # the shared page is named once.
        for ranges, expected_pages in (
            ([(4, 7)], (7,)),
            ([(4, 11)], (7, 23)),
            ([(4, 9), (9, 11)], (7, 23)),
        ):
            with self.subTest(ranges=ranges):
                allocator = _RecordingScalaAllocator()
                cache = _make_cache(allocator, _request_table())

                cache.free_kv_row(self._kv(pages=(11, 7, 23)), ranges)

                ((indices, pages),) = allocator.free_calls
                expected_indices = torch.arange(44, 40 + ranges[-1][1])
                self.assertTrue(torch.equal(indices, expected_indices))
                self.assertEqual(pages, expected_pages)

    def test_scala_missing_host_page_ownership_is_rejected(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        with self.assertRaisesRegex(RuntimeError, "metadata is incomplete"):
            cache.free_kv_row(self._kv(pages=(11, 7)), [(0, 10)])
        self.assertEqual(allocator.free_calls, [])

    def test_scala_misaligned_protected_release_is_rejected(self):
        allocator = _RecordingScalaAllocator()
        cache = _make_cache(allocator, _request_table())

        with self.assertRaisesRegex(RuntimeError, "release is misaligned"):
            cache.free_kv_row(self._kv(pages=(11, 7)), [(2, 8)])
        self.assertEqual(allocator.free_calls, [])


if __name__ == "__main__":
    unittest.main()
