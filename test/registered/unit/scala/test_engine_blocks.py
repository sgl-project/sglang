# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-family descriptor blocks for recurrent request slots under radix semantics.

Checks the engine-side rules that make Kimi radix caching exact without device
copies: a COW slot streams the donor's canonical rows, fresh slots stream zeros,
checkpoint (ping-pong) slots written by the kernels are written back but never
read, and blocks are rebuilt only when any of those sets change.
"""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.scala.engine import _FamilyBlocks
from sglang.srt.scala.families import Ownership, StateFamily, TensorGeometry, Writeback
from sglang.srt.scala.membership import (
    MembershipLedger,
    MembershipSnapshot,
    set_request_pages,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROW = 4096
LAYERS = 3
SLOTS = 16


def _geometry(seed: int) -> TensorGeometry:
    host = np.arange(LAYERS, dtype=np.int64) * (1 << 24) + seed * (1 << 32)
    arena = np.arange(2, dtype=np.int64) * (1 << 20) + seed * (1 << 40)
    return TensorGeometry(
        host_base=host,
        arena_base=arena,
        row_bytes=ROW,
        rows=SLOTS,
        zero_base=seed * (1 << 48),
        host_tensors=tuple(
            f"host{layer}" for layer in range(LAYERS)
        ),  # endpoint sentinels
        arena_tensors=("arena0", "arena1"),
        zero_rows="zeros",
    )


def _family() -> StateFamily:
    return StateFamily(
        name="kda",
        layer_ids=tuple(range(LAYERS)),
        ownership=Ownership.REQUEST_SLOTS,
        writeback=Writeback.FULL_STATE,
        slot_base=0,
        tensors=(_geometry(1),),
    )


def _snapshot(slots, *, fresh=(), cow=(), tracked=(), version=1, mode="prefill"):
    return MembershipSnapshot(
        mode=mode,
        pages_version=0,
        pages=np.zeros(0, dtype=np.int64),
        rows=np.zeros(0, dtype=np.int64),
        slots_version=version,
        request_slots=np.array(slots, dtype=np.int64),
        fresh_request_slots=tuple(fresh),
        cow_request_slots=tuple(cow),
        tracked_request_slots=tuple(tracked),
    )


class TestPageBlocks(CustomTestCase):
    def test_decode_restores_its_pages_after_a_prefill(self):
        """A prefill's smaller union must not replace a returning decode's H2D.

        This also occurs after eviction when a new request reuses the entire
        old decode union: the last prefill chunk has only its prefix resident,
        while replacing the departed request leaves the decode union unchanged.
        """
        for reuse in (False, True):
            with self.subTest(reuse=reuse):
                ledger = MembershipLedger(page_size=4, track_request_slots=False)
                geometry = _geometry(1)
                family = StateFamily(
                    name="kv",
                    layer_ids=tuple(range(LAYERS)),
                    ownership=Ownership.TOKEN_PAGES,
                    writeback=Writeback.APPEND_ROWS,
                    slot_base=0,
                    tensors=(geometry,),
                    page_size=4,
                )
                blocks = _FamilyBlocks(family)

                def request(pages):
                    req = SimpleNamespace(
                        kv=SimpleNamespace(
                            scala_serial=None,
                            scala_pages_version=0,
                            scala_kv_pages=[],
                            scala_last_kv_slot=None,
                            scala_membership_registered=False,
                        )
                    )
                    set_request_pages(req, pages=pages, last_slot=pages[-1] * 4)
                    return req

                def update(req, *, mode):
                    batch = SimpleNamespace(reqs=[req])
                    pages_of_batch = (
                        ledger._pages_of_prefill_batch
                        if mode == "prefill"
                        else ledger._pages_of_batch
                    )
                    version, pages = pages_of_batch(batch)
                    return blocks.update(
                        MembershipSnapshot(
                            mode=mode,
                            pages_version=version,
                            pages=pages,
                            rows=np.zeros(0, dtype=np.int64),
                            slots_version=0,
                            request_slots=np.zeros(0, dtype=np.int64),
                        )
                    )

                old = request([1, 3])
                update(old, mode="decode")
                prefill = request([1])
                update(prefill, mode="prefill")
                current = request([1, 3]) if reuse else old
                update(current, mode="decode")
                self.assertEqual(
                    blocks.h2d[0, 0].tolist(),
                    [int(geometry.host_base[0]) + page * 4 * ROW for page in (1, 3)],
                )
                self.assertFalse(update(current, mode="decode"))


class TestArenaPageBlocks(unittest.TestCase):
    def _family(self, arena_count):
        geometry = TensorGeometry(
            host_base=np.arange(LAYERS, dtype=np.int64) * (1 << 24),
            arena_base=np.arange(arena_count, dtype=np.int64) * (1 << 20),
            row_bytes=ROW,
            rows=SLOTS,
            zero_base=0,
            host_tensors=tuple(f"host{layer}" for layer in range(LAYERS)),
            arena_tensors=tuple(f"arena{arena}" for arena in range(arena_count)),
            zero_rows=None,
        )
        return StateFamily(
            name="kv",
            layer_ids=tuple(range(LAYERS)),
            ownership=Ownership.TOKEN_PAGES,
            writeback=Writeback.APPEND_ROWS,
            slot_base=0,
            tensors=(geometry,),
            page_size=4,
            arena_count=arena_count,
        )

    def _snapshot(self, pages, rows, version=1):
        return MembershipSnapshot(
            mode="decode",
            pages_version=version,
            pages=np.array(pages, dtype=np.int64),
            rows=np.array(rows, dtype=np.int64),
            slots_version=0,
            request_slots=np.zeros(0, dtype=np.int64),
        )

    def test_aliased_arenas_still_stage_pages(self):
        family = self._family(2)
        blocks = _FamilyBlocks(family)
        blocks.update(self._snapshot([1, 3], []))
        self.assertEqual(blocks.h2d.shape, (LAYERS, 3, 2))
        self.assertEqual(blocks.h2d_bytes, 2 * 4 * ROW * LAYERS)


class TestRequestSlotBlocks(unittest.TestCase):
    def test_cow_fresh_and_checkpoint_slots(self):
        family = _family()
        geometry = family.tensors[0]
        blocks = _FamilyBlocks(family)
        # slots 2 (fresh), 5 (COW from donated slot 9), 7 (resident); slot 11 is a checkpoint
        self.assertTrue(
            blocks.update(
                _snapshot([2, 5, 7], fresh=(2,), cow=((5, 9),), tracked=(11,))
            )
        )
        h2d = blocks.h2d
        self.assertEqual(h2d.shape, (LAYERS, 3, 3))
        for layer in range(LAYERS):
            sources = h2d[layer, 0].tolist()
            destinations = h2d[layer, 1].tolist()
            arena = int(geometry.arena_base[layer % 2])
            host = int(geometry.host_base[layer])
            # canonical run for slot 7, then zero row for slot 2, then donor row 9 for slot 5
            self.assertEqual(
                sources, [host + 7 * ROW, geometry.zero_base + 2 * ROW, host + 9 * ROW]
            )
            self.assertEqual(
                destinations, [arena + 7 * ROW, arena + 2 * ROW, arena + 5 * ROW]
            )
        d2h = blocks.d2h
        self.assertEqual(d2h.shape, (LAYERS, 3, 4))  # 2, 5, 7 and checkpoint 11
        self.assertEqual(
            d2h[0, 0].tolist(),
            [int(geometry.arena_base[0]) + s * ROW for s in (2, 5, 7, 11)],
        )
        self.assertEqual(
            d2h[0, 1].tolist(),
            [int(geometry.host_base[0]) + s * ROW for s in (2, 5, 7, 11)],
        )
        self.assertEqual(blocks.h2d_runs, (1, 1, 1))
        self.assertEqual(blocks.h2d_bytes, 3 * ROW * LAYERS)
        self.assertEqual(blocks.d2h_bytes, 4 * ROW * LAYERS)
        copies = blocks.layer_copies(1)
        self.assertEqual(len(copies.h2d_sources), 3)
        self.assertIs(
            copies.h2d_sources[1], geometry.zero_rows
        )  # zero run reads the pinned zero rows
        self.assertEqual(len(copies.d2h_sources), 4)

    def test_slots_sharing_one_donor_get_separate_batches(self):
        """A native batch may not read one source twice: duplicates ride follow-up batches."""
        family = _family()
        geometry = family.tensors[0]
        blocks = _FamilyBlocks(family)
        blocks.update(_snapshot([2, 5, 6, 8], cow=((5, 9), (6, 9), (8, 12))))
        self.assertEqual(
            blocks.h2d_runs, (1, 0, 2)
        )  # slot 2 canonical; 5<-9 and 8<-12 in the main batch
        self.assertEqual(len(blocks.h2d_extra), 1)
        extra = blocks.h2d_extra[0]
        self.assertEqual(extra.shape, (LAYERS, 3, 1))
        self.assertEqual(int(extra[0, 0, 0]), int(geometry.host_base[0]) + 9 * ROW)
        self.assertEqual(int(extra[0, 1, 0]), int(geometry.arena_base[0]) + 6 * ROW)
        copies = blocks.layer_copies(2)
        self.assertEqual(len(copies.h2d_extra), 1)
        block, sources, destinations = copies.h2d_extra[0]
        self.assertEqual(
            int(block[0, 0]), int(geometry.host_base[2]) + 9 * ROW
        )  # donor row
        self.assertEqual(
            int(block[1, 0]), int(geometry.arena_base[0]) + 6 * ROW
        )  # layer 2 -> arena 0
        self.assertEqual(sources, ["host2"])
        self.assertEqual(destinations, ["arena0"])
        # every main-batch source interval is unique
        self.assertEqual(len(set(blocks.h2d[0, 0].tolist())), blocks.h2d.shape[2])

    def test_blocks_rebuild_only_when_slot_sets_change(self):
        blocks = _FamilyBlocks(_family())
        self.assertTrue(blocks.update(_snapshot([3, 4], version=1)))
        self.assertFalse(blocks.update(_snapshot([3, 4], version=1)))
        self.assertTrue(
            blocks.update(_snapshot([3, 4], version=1, tracked=(8,), mode="decode"))
        )
        self.assertEqual(blocks.d2h.shape[2], 2)  # run (3,4) plus checkpoint 8
        self.assertTrue(blocks.update(_snapshot([3, 4], version=1, mode="decode")))
        self.assertEqual(blocks.d2h.shape[2], 1)
        self.assertTrue(blocks.update(_snapshot([3, 4], version=1, cow=((4, 12),))))
        self.assertEqual(blocks.h2d_runs, (1, 0, 1))
        self.assertTrue(blocks.update(_snapshot([3, 4], version=2)))
        self.assertEqual(blocks.h2d_runs, (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
