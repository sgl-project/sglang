# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SCALA membership ledger (no GPU, no server).

Guards the derived properties that the transfer path depends on: exact row
derivation across partial pages and page boundaries for prefill chunks and
decode tokens, page-union dedup for shared prefixes, and the version contract
(snapshots keep their version while the batch's page union is unchanged and
bump on every change: new page, admission, exit, radix replacement,
retraction).  Bug regression: request serials, not object ids, key the
snapshot cache so a recycled Req object never revives stale pages.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.decode_tracking import DecodeBoundaries, DecodeTracking
from sglang.srt.scala.membership import (
    MembershipLedger,
    reset_request_pages,
    set_request_pages,
)
from sglang.srt.scala.paged_layout import PagedStateLayout


class _Allocator:
    """Host page shadow stand-in: hands out pages in allocation order."""

    def __init__(self, first_page=1):
        self.next_page = first_page
        self.pending = ()

    def allocate(self, count):
        pages = tuple(range(self.next_page, self.next_page + count))
        self.next_page += count
        self.pending += pages
        return pages

    def take_scala_allocated_pages(self):
        pages, self.pending = self.pending, ()
        return pages


def _req(
    *,
    prefix_len=0,
    req_pool_idx=0,
    needs_clear=False,
    cow_src=None,
    extend_len=1,
    next_track_idx=0,
    last_node=None,
):
    req = SimpleNamespace(
        rid="r",
        last_node=last_node,
        prefix_len=prefix_len,
        extend_len=extend_len,
        kv=ReqKvInfo(
            req_pool_idx=req_pool_idx,
            mamba_needs_clear=needs_clear,
            mamba_cow_src_index=None if cow_src is None else torch.tensor([cow_src]),
            mamba_next_track_idx=next_track_idx,
        ),
    )
    return req


def _batch(reqs, *, prefix_lens, seq_lens, allocator, tree_cache=None):
    return SimpleNamespace(
        reqs=list(reqs),
        prefix_lens=list(prefix_lens),
        seq_lens_cpu=torch.tensor(list(seq_lens), dtype=torch.int64),
        token_to_kv_pool_allocator=allocator,
        tree_cache=tree_cache,
        req_to_token_pool=None,
        req_pool_indices_cpu=None,
    )


class _Pool:
    """Request-table stand-in: slot getters fail on a row nobody recorded."""

    def __init__(self):
        self.recorded = []

    def record_scala_request_slots(self, reqs):
        self.recorded.append(list(reqs))

    def _row(self, req_pool_idx):
        if not any(
            req.kv.req_pool_idx == req_pool_idx
            for reqs in self.recorded
            for req in reqs
        ):
            raise RuntimeError(f"row {req_pool_idx} has no recorded slots")
        return req_pool_idx

    def get_scala_mamba_slot(self, req_pool_idx):
        return self._row(req_pool_idx) * 10

    def get_scala_mamba_track_slot(self, req_pool_idx, track_idx):
        return 100 + self._row(req_pool_idx) * 10 + track_idx


PAGE = 4


class TestPrefillRows(unittest.TestCase):
    def test_first_chunk_claims_pages_and_exact_rows(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req()
        alloc.allocate(3)  # 10 tokens -> 3 pages
        snap = ledger.extend_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
        )
        self.assertEqual(req.kv.scala_kv_pages, [1, 2, 3])
        self.assertEqual(req.kv.scala_last_kv_slot, 3 * PAGE + 1)
        self.assertEqual(snap.rows.tolist(), list(range(4, 14)))
        # H2D covers pages owned before this unit: none for a first chunk
        self.assertEqual(snap.pages.tolist(), [])
        self.assertEqual(snap.mode, "prefill")

    def test_second_chunk_fills_partial_page_then_new_pages(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req()
        alloc.allocate(3)
        ledger.extend_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
        )
        # prefix now 10 (partial page 3 has 2 used rows); extend to 17 -> 2 rows in page 3 + 1 new page (4 rows) + 1 more page (1 row)
        alloc.allocate(2)
        snap = ledger.extend_snapshot(
            _batch([req], prefix_lens=[10], seq_lens=[17], allocator=alloc)
        )
        self.assertEqual(req.kv.scala_kv_pages, [1, 2, 3, 4, 5])
        self.assertEqual(snap.rows.tolist(), [14, 15, 16, 17, 18, 19, 20])
        self.assertEqual(req.kv.scala_last_kv_slot, 20)

    def test_shared_prefix_pages_are_transferred_once(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator(first_page=10)
        shared = [7, 8]  # radix pages owned by both requests
        a = _req(prefix_len=8)
        b = _req(prefix_len=8)
        for req in (a, b):
            set_request_pages(req, pages=list(shared), last_slot=35)
        alloc.allocate(2)  # one private page each
        snap = ledger.extend_snapshot(
            _batch([a, b], prefix_lens=[8, 8], seq_lens=[9, 10], allocator=alloc)
        )
        self.assertEqual(
            snap.pages.tolist(), [7, 8]
        )  # shared prefix once; fresh 10, 11 excluded
        self.assertEqual(a.kv.scala_kv_pages, [7, 8, 10])
        self.assertEqual(b.kv.scala_kv_pages, [7, 8, 11])
        self.assertEqual(snap.rows.tolist(), [40, 44, 45])

    def test_partial_prefix_without_tail_slot_fails_closed(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        # Registered pages but no tail slot: the partial page cannot be continued.
        req = _req(prefix_len=6)
        set_request_pages(req, pages=[1, 2], last_slot=None)
        with self.assertRaises(RuntimeError):
            ledger.extend_snapshot(
                _batch([req], prefix_lens=[6], seq_lens=[8], allocator=alloc)
            )

    def test_prefix_drift_is_never_repaired_from_the_device(self):
        """A registered request whose page list disagrees with its prefix fails."""
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req(prefix_len=10)  # 10 tokens of device prefix
        set_request_pages(req, pages=[1], last_slot=5)  # but only one page recorded
        with self.assertRaisesRegex(RuntimeError, "drifted"):
            ledger.extend_snapshot(
                _batch([req], prefix_lens=[10], seq_lens=[12], allocator=alloc)
            )
        unregistered = _req(prefix_len=10)
        with self.assertRaisesRegex(RuntimeError, "drifted"):
            ledger.extend_snapshot(
                _batch([unregistered], prefix_lens=[10], seq_lens=[12], allocator=alloc)
            )

    def test_unregistered_prefix_adopts_the_locked_tree_path(self):
        """A cached prefix is adopted at allocation, from the request's tree node."""
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator(first_page=10)
        # The locked node's path can run past the matched prefix.
        tree = SimpleNamespace(path_scala_pages=Mock(return_value=(7, 8, 9)))
        req = _req(prefix_len=8, last_node="locked-node")
        alloc.allocate(1)
        snap = ledger.extend_snapshot(
            _batch(
                [req], prefix_lens=[8], seq_lens=[10], allocator=alloc, tree_cache=tree
            )
        )
        tree.path_scala_pages.assert_called_once_with("locked-node")
        self.assertTrue(req.kv.scala_membership_registered)
        self.assertEqual(req.kv.scala_kv_pages, [7, 8, 10])
        self.assertEqual(req.kv.scala_last_kv_slot, 41)
        self.assertEqual(snap.pages.tolist(), [7, 8])
        self.assertEqual(snap.rows.tolist(), [40, 41])
        # A registered request is checked against its own pages, not adopted again.
        alloc.allocate(1)
        ledger.extend_snapshot(
            _batch(
                [req], prefix_lens=[10], seq_lens=[14], allocator=alloc, tree_cache=tree
            )
        )
        tree.path_scala_pages.assert_called_once_with("locked-node")
        self.assertEqual(req.kv.scala_kv_pages, [7, 8, 10, 11])
        # A path shorter than the prefix is drift, never a partial adoption.
        short = _req(prefix_len=16, last_node="locked-node")
        with self.assertRaisesRegex(RuntimeError, "drifted"):
            ledger.extend_snapshot(
                _batch(
                    [short],
                    prefix_lens=[16],
                    seq_lens=[17],
                    allocator=alloc,
                    tree_cache=tree,
                )
            )
        self.assertFalse(short.kv.scala_membership_registered)

    def test_unclaimed_or_missing_allocator_pages_fail_closed(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req()
        alloc.allocate(1)
        with self.assertRaises(RuntimeError):
            ledger.extend_snapshot(
                _batch([req], prefix_lens=[0], seq_lens=[9], allocator=alloc)
            )


class TestDecodeRows(unittest.TestCase):
    def _prefilled(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req()
        alloc.allocate(2)
        ledger.extend_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[7], allocator=alloc)
        )
        return ledger, alloc, req

    def test_decode_within_page_keeps_version_and_advances_row(self):
        ledger, alloc, req = self._prefilled()
        first = ledger.decode_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[8], allocator=alloc)
        )
        self.assertEqual(first.rows.tolist(), [11])
        self.assertEqual(first.mode, "decode")
        version = first.pages_version
        # seq_len 8 -> boundary: needs a new page; it is written this unit, so
        # the H2D union (pages owned before the unit) is unchanged
        alloc.allocate(1)
        second = ledger.decode_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[9], allocator=alloc)
        )
        self.assertEqual(second.rows.tolist(), [12])
        self.assertEqual(req.kv.scala_kv_pages, [1, 2, 3])
        self.assertEqual(second.pages_version, version)
        self.assertEqual(second.pages.tolist(), [1, 2])
        third = ledger.decode_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
        )
        self.assertEqual(third.rows.tolist(), [13])
        self.assertGreater(third.pages_version, second.pages_version)
        self.assertEqual(third.pages.tolist(), [1, 2, 3])

    def test_decode_requires_prefill_membership(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        with self.assertRaises(RuntimeError):
            ledger.decode_snapshot(
                _batch([_req()], prefix_lens=[0], seq_lens=[5], allocator=_Allocator())
            )


class TestDCPRows(unittest.TestCase):
    @staticmethod
    def _ledger(rank: int) -> MembershipLedger:
        return MembershipLedger(
            page_size=PAGE * 2,
            track_request_slots=False,
            paged_state_layout=PagedStateLayout(
                allocator_page_size=PAGE * 2,
                physical_page_size=PAGE,
                dcp_size=2,
                dcp_rank=rank,
            ),
        )

    def test_prefill_keeps_page_ids_and_localizes_owned_rows(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                ledger = self._ledger(rank)
                alloc = _Allocator()
                req = _req()
                alloc.allocate(2)
                first = ledger.extend_snapshot(
                    _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
                )
                self.assertEqual(first.rows.tolist(), [4, 5, 6, 7, 8])
                self.assertEqual(req.kv.scala_last_kv_slot, 17)
                second = ledger.decode_snapshot(
                    _batch([req], prefix_lens=[0], seq_lens=[11], allocator=alloc)
                )
                self.assertEqual(second.pages.tolist(), [1, 2])
                self.assertEqual(second.rows.tolist(), [9] if rank == 0 else [])

    def test_consecutive_decode_rows_alternate_owners(self):
        ledgers = [self._ledger(rank) for rank in (0, 1)]
        requests = []
        allocators = []
        for ledger in ledgers:
            alloc = _Allocator()
            req = _req()
            alloc.allocate(2)
            ledger.extend_snapshot(
                _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
            )
            requests.append(req)
            allocators.append(alloc)
        rows = [
            ledger.decode_snapshot(
                _batch([req], prefix_lens=[0], seq_lens=[11], allocator=alloc)
            ).rows.tolist()
            for ledger, req, alloc in zip(ledgers, requests, allocators)
        ]
        self.assertEqual(rows, [[9], []])
        rows = [
            ledger.decode_snapshot(
                _batch([req], prefix_lens=[0], seq_lens=[12], allocator=alloc)
            ).rows.tolist()
            for ledger, req, alloc in zip(ledgers, requests, allocators)
        ]
        self.assertEqual(rows, [[], [9]])

    def test_layout_rejects_mismatched_geometry(self):
        with self.assertRaisesRegex(ValueError, "physical page size times DCP"):
            PagedStateLayout(
                allocator_page_size=PAGE,
                physical_page_size=PAGE,
                dcp_size=2,
                dcp_rank=0,
            )

    def test_dcp16_rows_have_one_owner_across_page_boundary(self):
        import numpy as np

        rows = np.arange(PAGE * 16 - 8, PAGE * 16 + 24, dtype=np.int64)
        reconstructed = []
        for rank in range(16):
            layout = PagedStateLayout(
                allocator_page_size=PAGE * 16,
                physical_page_size=PAGE,
                dcp_size=16,
                dcp_rank=rank,
            )
            local = layout.local_rows(rows)
            reconstructed.extend((local * 16 + rank).tolist())
            token = np.array([PAGE * 16 + 3], dtype=np.int64)
            self.assertEqual(
                layout.local_rows(token).tolist(), [PAGE] if rank == 3 else []
            )
        self.assertEqual(sorted(reconstructed), rows.tolist())


class TestVersionContract(unittest.TestCase):
    def _two(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        a, b = _req(), _req()
        alloc.allocate(2)
        ledger.extend_snapshot(
            _batch([a, b], prefix_lens=[0, 0], seq_lens=[2, 3], allocator=alloc)
        )
        return ledger, alloc, a, b

    def test_exit_and_admission_change_the_union_version(self):
        ledger, alloc, a, b = self._two()
        both = ledger.decode_snapshot(
            _batch([a, b], prefix_lens=[0, 0], seq_lens=[3, 4], allocator=alloc)
        )
        only_a = ledger.decode_snapshot(
            _batch([a], prefix_lens=[0], seq_lens=[4], allocator=alloc)
        )
        self.assertNotEqual(both.pages_version, only_a.pages_version)
        self.assertEqual(only_a.pages.tolist(), [1])
        alloc.allocate(2)  # both cross a page boundary at seq_len 4
        back = ledger.decode_snapshot(
            _batch([a, b], prefix_lens=[0, 0], seq_lens=[5, 5], allocator=alloc)
        )
        self.assertNotEqual(back.pages_version, only_a.pages_version)
        self.assertEqual(
            back.pages.tolist(), [1, 2]
        )  # pages 3, 4 are written this unit

    def test_radix_replacement_and_retraction_bump_versions(self):
        ledger, alloc, a, b = self._two()
        base = ledger.decode_snapshot(
            _batch([a, b], prefix_lens=[0, 0], seq_lens=[3, 4], allocator=alloc)
        )
        # radix dedup replaces b's private page with a's shared page
        set_request_pages(b, pages=[1], last_slot=b.kv.scala_last_kv_slot)
        alloc.allocate(1)  # b crosses a page boundary at seq_len 4
        deduped = ledger.decode_snapshot(
            _batch([a, b], prefix_lens=[0, 0], seq_lens=[4, 5], allocator=alloc)
        )
        self.assertNotEqual(deduped.pages_version, base.pages_version)
        self.assertEqual(deduped.pages.tolist(), [1])  # page 3 is fresh this unit
        reset_request_pages(b)
        self.assertFalse(b.kv.scala_membership_registered)
        self.assertEqual(b.kv.scala_kv_pages, [])
        with self.assertRaises(RuntimeError):
            ledger.decode_snapshot(
                _batch([a, b], prefix_lens=[0, 0], seq_lens=[5, 6], allocator=alloc)
            )

    def test_released_request_readmitted_on_the_same_row_starts_empty(self):
        """mark_kv_released (retraction, finish) unregisters the page mirror."""
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        req = _req(req_pool_idx=5)
        alloc.allocate(3)
        ledger.extend_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[10], allocator=alloc)
        )
        before = ledger.decode_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[11], allocator=alloc)
        )
        self.assertEqual(before.pages.tolist(), [1, 2, 3])
        version, serial = req.kv.scala_pages_version, req.kv.scala_serial

        req.kv.mark_kv_released()
        self.assertEqual(req.kv.scala_kv_pages, [])
        self.assertIsNone(req.kv.scala_last_kv_slot)
        self.assertFalse(req.kv.scala_membership_registered)
        self.assertGreater(req.kv.scala_pages_version, version)
        self.assertEqual(req.kv.scala_serial, serial)

        alloc.allocate(2)
        snap = ledger.extend_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[6], allocator=alloc)
        )
        self.assertEqual(req.kv.scala_kv_pages, [4, 5])
        self.assertEqual(snap.pages.tolist(), [])
        self.assertEqual(snap.rows.tolist(), list(range(16, 22)))
        after = ledger.decode_snapshot(
            _batch([req], prefix_lens=[0], seq_lens=[7], allocator=alloc)
        )
        self.assertEqual(after.pages.tolist(), [4, 5])
        self.assertNotEqual(after.pages_version, before.pages_version)

    def test_recycled_request_object_never_hits_the_snapshot_cache(self):
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=False)
        alloc = _Allocator()
        old = _req()
        alloc.allocate(1)
        ledger.extend_snapshot(
            _batch([old], prefix_lens=[0], seq_lens=[1], allocator=alloc)
        )
        first = ledger.decode_snapshot(
            _batch([old], prefix_lens=[0], seq_lens=[2], allocator=alloc)
        )
        # A new request arrives with the same page-list version (0 bumps -> 1)
        fresh = _req()
        alloc.allocate(1)
        ledger.extend_snapshot(
            _batch([fresh], prefix_lens=[0], seq_lens=[1], allocator=alloc)
        )
        self.assertEqual(fresh.kv.scala_pages_version, old.kv.scala_pages_version)
        second = ledger.decode_snapshot(
            _batch([fresh], prefix_lens=[0], seq_lens=[2], allocator=alloc)
        )
        self.assertNotEqual(first.pages_version, second.pages_version)
        self.assertEqual(second.pages.tolist(), [2])


class TestRequestSlots(unittest.TestCase):
    def test_request_slots_are_sorted_unique_and_versioned_independently(self):
        pool = _Pool()
        ledger = MembershipLedger(page_size=PAGE, track_request_slots=True)
        alloc = _Allocator()
        a, b = _req(req_pool_idx=3, needs_clear=True), _req(req_pool_idx=1)
        alloc.allocate(2)
        batch = _batch([a, b], prefix_lens=[0, 0], seq_lens=[1, 1], allocator=alloc)
        batch.req_to_token_pool = pool
        batch.req_pool_indices_cpu = torch.tensor([3, 1])
        snap = ledger.extend_snapshot(batch)
        self.assertEqual(snap.request_slots.tolist(), [10, 30])
        self.assertEqual(snap.fresh_request_slots, (30,))
        a.kv.mamba_needs_clear = False  # SGLang consumes the flag after the snapshot
        batch2 = _batch([a, b], prefix_lens=[0, 0], seq_lens=[2, 2], allocator=alloc)
        batch2.req_to_token_pool = pool
        batch2.req_pool_indices_cpu = torch.tensor([3, 1])
        again = ledger.decode_snapshot(batch2)
        # Slots are recorded once, by the snapshot that registers the requests.
        self.assertEqual(pool.recorded, [[a, b]])
        self.assertEqual(again.slots_version, snap.slots_version)
        self.assertEqual(again.fresh_request_slots, ())
        self.assertEqual(again.cow_request_slots, ())
        self.assertEqual(again.tracked_request_slots, ())

    def test_radix_cow_and_checkpoint_slots_follow_sglang_rules(self):
        """COW pairs the slot with the donor, checkpoints use the ping-pong slot at boundaries."""

        pool = _Pool()
        ledger = MembershipLedger(
            page_size=PAGE,
            track_request_slots=True,
            mamba_cache_chunk_size=8,
            mamba_track_interval=16,
        )
        alloc = _Allocator()
        # a: seeded from donated slot 77 (no clear); b: fresh; c: short chunk (no checkpoint)
        a = _req(req_pool_idx=3, cow_src=77, extend_len=8, next_track_idx=1)
        b = _req(req_pool_idx=1, needs_clear=True, extend_len=9)
        c = _req(req_pool_idx=2, needs_clear=True, extend_len=7)
        alloc.allocate(7)  # 2 + 3 + 2 pages of 4 tokens
        batch = _batch(
            [a, b, c], prefix_lens=[0, 0, 0], seq_lens=[8, 9, 7], allocator=alloc
        )
        batch.req_to_token_pool = pool
        # SGLang's prefill track entries: a chunk at least one FLA chunk long
        # checkpoints into the ping-pong slot the request points at.
        track = dict(
            track_mask=[req.extend_len >= 8 for req in (a, b, c)],
            track_positions=[req.kv.mamba_next_track_idx for req in (a, b, c)],
        )
        with self.assertRaisesRegex(RuntimeError, "track mask"):
            ledger.extend_snapshot(batch)
        self.assertEqual(alloc.pending, tuple(range(1, 8)))  # nothing was consumed
        snap = ledger.extend_snapshot(batch, **track)
        self.assertEqual(snap.request_slots.tolist(), [10, 20, 30])
        self.assertEqual(snap.fresh_request_slots, (10, 20))
        self.assertEqual(snap.cow_request_slots, ((30, 77),))
        self.assertEqual(snap.tracked_request_slots, (110, 131))
        for req in (a, b, c):  # SGLang consumes the admission flags after prepare
            req.kv.mamba_cow_src_index = None
            req.kv.mamba_needs_clear = False
        # Both a and c reach a boundary. Only a has a write, to the launch
        # position, even if its next slot has since rotated. Preserve c's
        # retained checkpoint rather than writing back a stale arena row.
        a.kv.mamba_next_track_idx = 0
        alloc.allocate(1)  # b crosses a page boundary (16 % 4 == 0)
        batch2 = _batch(
            [a, b, c], prefix_lens=[0, 0, 0], seq_lens=[16, 17, 16], allocator=alloc
        )
        batch2.req_to_token_pool = pool
        batch2.decode_tracking = DecodeTracking(
            positions=(1, 0, 0),
            boundaries=DecodeBoundaries((True, False, False), (1, 1, 1), lazy=False),
        )
        again = ledger.decode_snapshot(batch2)
        self.assertEqual(again.cow_request_slots, ())
        self.assertEqual(again.tracked_request_slots, (131,))
        self.assertEqual(again.slots_version, snap.slots_version)
        with self.assertRaises(ValueError):
            MembershipLedger(
                page_size=PAGE, track_request_slots=True, mamba_cache_chunk_size=8
            )


if __name__ == "__main__":
    unittest.main()
