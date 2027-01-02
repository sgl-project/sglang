# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Seeded property test: SCALA membership against a from-scratch ground truth.

Thousands of realistic ownership transitions (shared prefixes with private
suffixes, interleaved admission and exit, page-boundary appends, radix dedup
/ COW replacement, aborts and retractions, tree eviction, batch reordering,
recurrent-slot allocation, checkpoints, donation and recycling) are generated
by ``sglang.test.scala.membership_sim`` with synthetic page ids.  The harness
hands the ledger what SGLang does at each event: a cached prefix is a locked
tree node whose page path the ledger adopts at allocation, a request that
leaves is released through ``ReqKvInfo.mark_kv_released``, and a retracted
request comes back as the same object on the same row.  After every
transition the SCALA paged allocator's host shadow (two-epoch quarantine,
page-id reuse) and the ``MembershipLedger`` snapshots (page union, exact
rows, request slots, fresh / COW / checkpoint slots) must agree with the
simulator, which recomputes everything from complete request state.

What turns this red: any incremental bookkeeping bug in the ledger (a page
kept after its last owner left, a shared page counted twice, a stale union
after COW, a wrong exact row after a boundary), a quarantine or reuse bug in
the allocator shadow, or a slot rule that drifts from SGLang's.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.decode_tracking import DecodeBoundaries, DecodeTracking
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import (
    MembershipLedger,
    replace_request_pages_after_radix_insert,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scala.membership_sim import (
    MembershipWorld,
    PageAllocatorHooks,
    random_transition,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGE = 4
CHUNK = 8  # mamba_cache_chunk_size: prefill chunks at least this long checkpoint
INTERVAL = 16  # mamba_track_interval: decode checkpoints when the new length hits it
MAX_ACTIVE = 24
PAGE_PAST_MATCH = 10**6  # never allocated: a locked path's page beyond the match


class _AllocatorHooks(PageAllocatorHooks):
    def __init__(self, allocator: ScalaPagedTokenToKVPoolAllocator) -> None:
        self.allocator = allocator

    def alloc(self, count: int) -> list[int]:
        indices = self.allocator.alloc(count * PAGE)
        if indices is None:
            raise AssertionError(
                "allocator exhausted; enlarge the pool for this workload"
            )
        return (indices[::PAGE] // PAGE).tolist()

    def free(self, pages: list[int]) -> None:
        indices = torch.tensor(
            [p * PAGE + t for p in pages for t in range(PAGE)], dtype=torch.int64
        )
        self.allocator.free(indices, host_page_ids=tuple(pages))

    def advance_epoch(self) -> None:
        self.allocator.retire_scala_pages(has_inflight_consumer=True)


class _Pool:
    """Request-table stand-in: a row's slot ids are mirrored when the ledger
    records its request and read from that mirror only.  A released row forgets
    them, where the real table would return the previous occupant's."""

    def __init__(self, world: MembershipWorld, rows: dict[int, str]) -> None:
        self.world = world
        self.rows = rows  # req_pool_idx -> rid
        self.mirror: dict[int, tuple[int, tuple[int, ...]]] = {}

    def record_scala_request_slots(self, reqs) -> None:
        for req in reqs:
            state = self.world.requests[self.rows[req.kv.req_pool_idx]]
            self.mirror[req.kv.req_pool_idx] = (state.slot, tuple(state.track_slots))

    def release(self, req_pool_idx: int) -> None:
        del self.mirror[req_pool_idx]

    def _recorded(self, req_pool_idx: int) -> tuple[int, tuple[int, ...]]:
        assert req_pool_idx in self.mirror, (
            f"slot read on row {req_pool_idx}, which the ledger never recorded"
        )
        return self.mirror[req_pool_idx]

    def get_scala_mamba_slot(self, req_pool_idx: int) -> int:
        return self._recorded(req_pool_idx)[0]

    def get_scala_mamba_track_slot(self, req_pool_idx: int, track_idx: int) -> int:
        return self._recorded(req_pool_idx)[1][track_idx]


class _Tree:
    """Prefix-cache stand-in: the node a request locked is named by its rid,
    and its page path runs one page past the match, as a locked path can."""

    def __init__(self, world: MembershipWorld) -> None:
        self.world = world
        self.adopted: set[str] = set()  # nodes whose path the ledger read

    def path_scala_pages(self, node: str) -> tuple[int, ...]:
        self.adopted.add(node)
        state = self.world.requests[node]
        matched = state.pages[: state.prefix_len // PAGE]
        return tuple(matched) + (PAGE_PAST_MATCH,)


def _fake_req(rid: str, row: int) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        last_node=None,
        prefix_len=0,
        extend_len=0,
        kv=ReqKvInfo(req_pool_idx=row, mamba_next_track_idx=0),
    )


class _Harness:
    def __init__(self, seed: int) -> None:
        self.allocator = ScalaPagedTokenToKVPoolAllocator(
            size=PAGE * 6000,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.world = MembershipWorld(
            page_size=PAGE,
            slot_count=4096,
            seed=seed,
            page_hooks=_AllocatorHooks(self.allocator),
        )
        self.ledger = MembershipLedger(
            page_size=PAGE,
            track_request_slots=True,
            mamba_cache_chunk_size=CHUNK,
            mamba_track_interval=INTERVAL,
        )
        self.reqs: dict[str, SimpleNamespace] = {}
        self.rows: dict[int, str] = {}
        self.pool = _Pool(self.world, self.rows)
        self.tree = _Tree(self.world)
        self.readmitted = 0
        self.max_shared = 0
        self.max_ranges = 0
        self.batch_sizes: set[int] = set()

    # -- units ---------------------------------------------------------------

    def _batch(self, rids, *, prefix_lens, seq_lens):
        return SimpleNamespace(
            reqs=[self.reqs[rid] for rid in rids],
            prefix_lens=list(prefix_lens),
            seq_lens_cpu=torch.tensor(list(seq_lens), dtype=torch.int64),
            token_to_kv_pool_allocator=self.allocator,
            req_to_token_pool=self.pool,
            tree_cache=self.tree,
        )

    def admit_unit(self, rids: list[str]) -> None:
        """Extend unit for newly admitted requests (pages were allocated by the world)."""
        prefix_lens, seq_lens = [], []
        for rid in rids:
            state = self.world.requests[rid]
            req = self.reqs.get(rid)
            if req is None:  # a readmitted request is already here, with its row
                req = self.reqs[rid] = _fake_req(rid, len(self.rows))
            self.rows[req.kv.req_pool_idx] = rid
            # Radix match: the request arrives unregistered, holding the node it
            # locked, and the ledger adopts the cached prefix from that node.
            req.last_node = rid if state.prefix_len else None
            req.kv.mamba_needs_clear = state.fresh_slot
            if state.cow_source_slot is not None:
                req.kv.mamba_cow_src_index = torch.tensor([state.cow_source_slot])
            req.kv.mamba_next_track_idx = state.next_track_idx
            req.prefix_len = state.prefix_len
            req.extend_len = state.prompt_len - state.prefix_len
            prefix_lens.append(state.prefix_len)
            seq_lens.append(state.prompt_len)
        # SGLang's prefill track entries: a chunk at least CHUNK long checkpoints
        # into the ping-pong slot the request points at.
        admitted = [self.reqs[rid] for rid in rids]
        snapshot = self.ledger.extend_snapshot(
            self._batch(rids, prefix_lens=prefix_lens, seq_lens=seq_lens),
            track_mask=[req.extend_len >= CHUNK for req in admitted],
            track_positions=[req.kv.mamba_next_track_idx for req in admitted],
        )
        self._check_slots(snapshot, rids, decode=False)
        expected_rows = sorted(
            row
            for rid in rids
            for row in self._rows_written(
                self.world.requests[rid], self.world.requests[rid].prefix_len
            )
        )
        assert snapshot.rows.tolist() == expected_rows, (
            snapshot.rows.tolist(),
            expected_rows,
        )
        for rid in rids:
            assert tuple(self.reqs[rid].kv.scala_kv_pages) == tuple(
                self.world.requests[rid].pages
            ), rid
            self.world.consume_admission(rid)
            self.reqs[rid].kv.mamba_needs_clear = False
            self.reqs[rid].kv.mamba_cow_src_index = None
        self._record_checkpoints(snapshot, rids)

    def decode_unit(self) -> None:
        rids = list(self.world.order)
        if not rids:
            self.world.advance_epoch()
            return
        before = self.world.truth()
        old_lens = [self.world.requests[rid].seq_len for rid in rids]
        for rid in rids:
            self.reqs[rid].kv.mamba_next_track_idx = self.world.requests[
                rid
            ].next_track_idx
        self.world.decode_step()  # allocates boundary pages in batch order, then retires an epoch
        new_lens = [self.world.requests[rid].seq_len for rid in rids]
        batch = self._batch(rids, prefix_lens=[0] * len(rids), seq_lens=new_lens)
        batch.decode_tracking = DecodeTracking(
            positions=tuple(req.kv.mamba_next_track_idx for req in batch.reqs),
            boundaries=DecodeBoundaries(
                mask=tuple(length % INTERVAL == 0 for length in new_lens),
                steps=(1,) * len(rids),
                lazy=False,
            ),
        )
        snapshot = self.ledger.decode_snapshot(batch)
        assert snapshot.mode == "decode"
        assert snapshot.pages.tolist() == list(before.active_pages), (
            "decode union drifted"
        )
        # incremental refcounts cover exactly the running batch's pages before this unit
        assert set(self.ledger._refcounts) == set(before.active_pages)
        assert self.ledger.shared_page_references == self._batch_shared(before)
        shared = sum(
            c - 1
            for p, c in before.page_refcounts.items()
            if p in set(before.active_pages) and c > 1
        )
        self.max_shared = max(self.max_shared, shared)
        for rid, old_len in zip(rids, old_lens):
            state = self.world.requests[rid]
            assert tuple(self.reqs[rid].kv.scala_kv_pages) == tuple(state.pages), rid
        expected_rows = [
            self.world.requests[rid].pages[-1] * PAGE
            + (self.world.requests[rid].seq_len - 1) % PAGE
            for rid in rids
        ]
        assert snapshot.rows.tolist() == expected_rows
        self._check_slots(snapshot, rids, decode=True, old_lens=old_lens)
        self._record_checkpoints(snapshot, rids)
        self.batch_sizes.add(len(rids))

    # -- checks --------------------------------------------------------------

    @staticmethod
    def _rows_written(state, prefix_len: int) -> list[int]:
        rows = []
        for position in range(prefix_len, state.prompt_len):
            rows.append(state.pages[position // PAGE] * PAGE + position % PAGE)
        return rows

    def _check_slots(self, snapshot, rids, *, decode: bool, old_lens=None) -> None:
        states = [self.world.requests[rid] for rid in rids]
        assert snapshot.request_slots.tolist() == sorted({s.slot for s in states})
        assert snapshot.fresh_request_slots == tuple(
            sorted(s.slot for s in states if s.fresh_slot)
        )
        assert snapshot.cow_request_slots == tuple(
            sorted(
                (s.slot, s.cow_source_slot)
                for s in states
                if s.cow_source_slot is not None
            )
        )
        if decode:
            expected = {
                self.world.current_track_slot(rid)
                for rid, old in zip(rids, old_lens)
                if (old + 1) % INTERVAL == 0
            }
        else:
            expected = {
                self.world.current_track_slot(rid)
                for rid in rids
                if self.world.requests[rid].prompt_len
                - self.world.requests[rid].prefix_len
                >= CHUNK
            }
        assert snapshot.tracked_request_slots == tuple(sorted(expected)), (
            snapshot.tracked_request_slots,
            expected,
        )
        # a checkpoint slot is never an active slot and never a donated tree slot
        assert not set(snapshot.tracked_request_slots) & set(snapshot.request_slots)
        assert not set(snapshot.tracked_request_slots) & set(self.world.tree_slots)

    def _record_checkpoints(self, snapshot, rids) -> None:
        tracked = set(snapshot.tracked_request_slots)
        for rid in rids:
            if self.world.current_track_slot(rid) in tracked:
                self.world.record_checkpoint(rid)

    def check_world(self) -> None:
        truth = self.world.truth()
        alloc = self.allocator
        quarantined = alloc._scala_pending_pages | alloc._scala_retired_pages
        assert quarantined == set(truth.quarantined_pages), (
            sorted(quarantined),
            truth.quarantined_pages,
        )
        free = set(alloc._scala_free_pages_cpu)
        assert set(truth.reusable_pages) <= free
        assert not free & set(truth.active_pages)
        assert not free & quarantined
        assert not set(truth.active_pages) & quarantined
        self.max_ranges = max(self.max_ranges, len(truth.ranges))

    def _batch_shared(self, truth) -> int:
        counts: dict[int, int] = {}
        for pages in truth.request_pages.values():
            for page in pages:
                counts[page] = counts.get(page, 0) + 1
        return sum(c - 1 for c in counts.values() if c > 1)

    # -- driver --------------------------------------------------------------

    def _release(self, rid: str) -> SimpleNamespace:
        """The request left the batch: SGLang releases its KV and its row."""
        req = self.reqs.pop(rid)
        req.kv.mark_kv_released()
        self.pool.release(req.kv.req_pool_idx)
        return req

    def run(self, steps: int) -> dict[str, int]:
        kinds: dict[str, int] = {}
        for _ in range(steps):
            kind = random_transition(
                self.world,
                max_active=MAX_ACTIVE,
                page_size=PAGE,
                decode=self.decode_unit,
            )
            kinds[kind] = kinds.get(kind, 0) + 1
            released = [
                self._release(rid)
                for rid in list(self.reqs)
                if rid not in self.world.requests or not self.world.requests[rid].active
            ]
            new = [rid for rid in self.world.order if rid not in self.reqs]
            if kind == "retract":
                # SGLang readmits the retracted request itself; the simulator
                # only gives it a new name.
                (req,), (rid,) = released, new
                req.rid = rid
                self.reqs[rid] = req
                self.readmitted += 1
            if new:
                self.admit_unit(new)
            if kind == "dedup":
                self._apply_dedup()
            if kind != "decode":
                self.decode_unit()
            self.check_world()
        return kinds

    def _apply_dedup(self) -> None:
        """A radix insert found a request's private prefix cached: adopt the tree's pages."""
        for rid in self.world.order:
            state = self.world.requests[rid]
            req = self.reqs[rid]
            if tuple(req.kv.scala_kv_pages) == tuple(state.pages):
                continue
            replaced_len = max(
                i + 1
                for i, (mine, tree) in enumerate(
                    zip(req.kv.scala_kv_pages, state.pages)
                )
                if mine != tree
            )
            replace_request_pages_after_radix_insert(
                req,
                matched_pages=tuple(state.pages[:replaced_len]),
                new_prefix_len=replaced_len * PAGE,
                previous_pages=tuple(req.kv.scala_kv_pages),
                previous_last_slot=req.kv.scala_last_kv_slot,
                page_size=PAGE,
            )
            assert tuple(req.kv.scala_kv_pages) == tuple(state.pages), rid


class TestMembershipProperty(unittest.TestCase):
    def test_seeded_transitions_match_ground_truth(self):
        for seed in (11, 23, 37):
            with self.subTest(seed=seed):
                harness = _Harness(seed)
                kinds = harness.run(1500)
                events = harness.world.events
                # the workload must actually exercise every mechanism
                self.assertGreater(events["prefix_match"], 20, kinds)
                # every cached prefix reached the ledger through the tree path
                self.assertEqual(len(harness.tree.adopted), events["prefix_match"])
                self.assertGreater(events["cow_replace"], 20, kinds)
                self.assertGreater(events["page_reuse"], 100, kinds)
                self.assertGreater(events["retract"], 10, kinds)
                self.assertEqual(harness.readmitted, events["retract"])
                self.assertGreater(events["abort"], 10, kinds)
                self.assertGreater(events["evict"], 20, kinds)
                self.assertGreater(events["checkpoint"], 20, kinds)
                self.assertGreater(events["donate"], 20, kinds)
                self.assertGreater(harness.max_shared, 4)
                self.assertGreater(harness.max_ranges, 8)
                self.assertGreaterEqual(len(harness.batch_sizes), 6)


if __name__ == "__main__":
    unittest.main()
