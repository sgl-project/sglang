# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA transfer descriptors and decode graph ordering on CPU.

Derived-property tests: the vectorized builder must equal a slow, obviously
correct per-descriptor reference for random fragmented memberships and
multi-tensor families, and the flat layout must match the native ABI contract
(per-job ``[src*c, dst*c, nbytes*c]`` blocks addressed by ``3 * offsets[j]``).
"""

import random
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from sglang.srt.scala.decode_state_machine import (
    SCALA_STATE_CONSUMED,
    SCALA_STATE_READY,
    DecodeGraphStateMachine,
)
from sglang.srt.scala.engine import _FamilyBlocks
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
    check_families,
)
from sglang.srt.scala.kimi import (
    KIMI_ARENA_COUNT,
    KIMI_KDA_SLOT_BASE,
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_LAYER_COUNT,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
    KIMI_MLA_SLOT_BASE,
)
from sglang.srt.scala.membership import (
    MembershipLedger,
    MembershipSnapshot,
    set_request_pages,
)
from sglang.srt.scala.program import TransferProgram, coalesce_rows, family_block
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _geometry(layers, arenas, row_bytes, rows, seed, zero_base=0):
    rng = np.random.default_rng(seed)
    host = np.sort(rng.integers(1 << 20, 1 << 40, size=layers, dtype=np.int64))
    arena = np.sort(rng.integers(1 << 20, 1 << 40, size=arenas, dtype=np.int64))
    return TensorGeometry(
        host_base=host,
        arena_base=arena,
        row_bytes=row_bytes,
        rows=rows,
        zero_base=zero_base,
    )


def _family(name, layer_ids, slot_base, tensors, ownership=Ownership.TOKEN_PAGES):
    writeback = (
        Writeback.APPEND_ROWS
        if ownership is Ownership.TOKEN_PAGES
        else Writeback.FULL_STATE
    )
    return StateFamily(
        name=name,
        layer_ids=tuple(layer_ids),
        ownership=ownership,
        writeback=writeback,
        slot_base=slot_base,
        tensors=tuple(tensors),
        page_size=4,
    )


def _reference_block(family, h2d, run_starts, run_lengths):
    """One descriptor at a time, straight from the definitions."""
    layers = []
    for ordinal in range(family.layer_count):
        arena = ordinal % family.arena_count
        src, dst, size = [], [], []
        for tensor in family.tensors:
            for start, length in zip(run_starts, run_lengths):
                host = int(tensor.host_base[ordinal]) + int(start) * tensor.row_bytes
                dev = int(tensor.arena_base[arena]) + int(start) * tensor.row_bytes
                src.append(host if h2d else dev)
                dst.append(dev if h2d else host)
                size.append(int(length) * tensor.row_bytes)
        layers.append(np.array([src, dst, size], dtype=np.uint64))
    return layers


class TestCoalesceRows(unittest.TestCase):
    def test_fragmented_pages_become_maximal_runs_in_rows(self):
        pages = np.array([1, 2, 3, 7, 9, 10], dtype=np.int64)
        starts, lengths = coalesce_rows(pages, granule=4)
        self.assertEqual(starts.tolist(), [4, 28, 36])
        self.assertEqual(lengths.tolist(), [12, 4, 8])

    def test_exact_rows_never_round_out_and_empty_is_empty(self):
        starts, lengths = coalesce_rows(np.array([5, 6, 9], dtype=np.int64), granule=1)
        self.assertEqual((starts.tolist(), lengths.tolist()), ([5, 9], [2, 1]))
        starts, lengths = coalesce_rows(np.zeros(0, dtype=np.int64), granule=64)
        self.assertEqual((starts.size, lengths.size), (0, 0))

    def test_randomized_runs_cover_exactly_the_selected_rows(self):
        rng = random.Random(7)
        for _ in range(200):
            pages = np.array(
                sorted(rng.sample(range(1, 200), rng.randint(0, 40))), dtype=np.int64
            )
            starts, lengths = coalesce_rows(pages, granule=4)
            covered = set()
            for start, length in zip(starts.tolist(), lengths.tolist()):
                self.assertEqual(start % 4, 0)
                self.assertEqual(length % 4, 0)
                covered.update(range(start, start + length))
            expected = {
                row for page in pages.tolist() for row in range(page * 4, page * 4 + 4)
            }
            self.assertEqual(covered, expected)
            # maximal: consecutive runs are never adjacent
            for left, right in zip(range(len(starts) - 1), range(1, len(starts))):
                self.assertLess(starts[left] + lengths[left], starts[right])


class TestFamilyBlock(unittest.TestCase):
    def test_multi_tensor_block_matches_reference_for_random_memberships(self):
        rng = random.Random(11)
        kv = _family(
            "kv",
            range(8),
            0,
            (_geometry(8, 2, 512, 4096, 1), _geometry(8, 2, 512, 4096, 2)),
        )
        for direction in (True, False):
            for _ in range(50):
                pages = np.array(
                    sorted(rng.sample(range(1, 900), rng.randint(0, 60))),
                    dtype=np.int64,
                )
                starts, lengths = coalesce_rows(pages, granule=4)
                block = family_block(
                    kv, h2d=direction, run_starts=starts, run_lengths=lengths
                )
                expected = _reference_block(kv, direction, starts, lengths)
                self.assertEqual(block.shape, (8, 3, 2 * starts.size))
                for layer in range(8):
                    np.testing.assert_array_equal(block[layer], expected[layer])

    def test_append_rows_are_length_one_runs_with_no_coalescing_across_requests(self):
        kv = _family("kv", range(3), 0, (_geometry(3, 2, 256, 1024, 3),))
        rows = np.array([10, 11, 40], dtype=np.int64)  # 10 and 11 adjacent on purpose
        block = family_block(
            kv, h2d=False, run_starts=rows, run_lengths=np.ones_like(rows)
        )
        self.assertEqual(block.shape[2], 3)
        self.assertEqual(block[0, 2].tolist(), [256, 256, 256])
        self.assertEqual(int(block[0, 1, 1] - block[0, 1, 0]), 256)

    def test_request_slot_family_uses_layer_local_arena_parity(self):
        kda = _family(
            "kda",
            (0, 1, 2, 4, 5),
            2,
            (_geometry(5, 2, 4096, 16, 4), _geometry(5, 2, 8192, 16, 5)),
            ownership=Ownership.REQUEST_SLOTS,
        )
        block = family_block(
            kda,
            h2d=True,
            run_starts=np.array([3], dtype=np.int64),
            run_lengths=np.array([2], dtype=np.int64),
        )
        for ordinal in range(5):
            arena = ordinal % 2
            self.assertEqual(
                int(block[ordinal, 1, 0]),
                int(kda.tensors[0].arena_base[arena]) + 3 * 4096,
            )
        self.assertEqual(kda.slot_of_ordinal(3), 3)
        self.assertEqual(kda.slots, (2, 3))

    def test_zero_source_rows_share_one_pinned_row_for_every_layer(self):
        """Fresh request slots are filled from zeros, never from canonical rows."""
        kda = _family(
            "kda",
            (0, 1, 2),
            0,
            (
                _geometry(3, 2, 4096, 16, 4, zero_base=0xABC000),
                _geometry(3, 2, 8192, 16, 5, zero_base=0xDEF000),
            ),
            ownership=Ownership.REQUEST_SLOTS,
        )
        fresh = np.array([2, 5], dtype=np.int64)
        block = family_block(
            kda,
            h2d=True,
            run_starts=fresh,
            run_lengths=np.ones_like(fresh),
            zero_source=True,
        )
        self.assertEqual(block.shape, (3, 3, 4))
        self.assertEqual(block[:, 0, :2].tolist(), [[0xABC000] * 2] * 3)
        self.assertEqual(block[:, 0, 2:].tolist(), [[0xDEF000] * 2] * 3)
        self.assertEqual(int(block[1, 1, 1] - block[1, 1, 0]), 3 * 4096)
        self.assertEqual(
            int(block[1, 1, 1]), int(kda.tensors[0].arena_base[1]) + 5 * 4096
        )
        self.assertEqual(block[0, 2].tolist(), [4096, 4096, 8192, 8192])
        with self.assertRaises(ValueError):
            family_block(
                kda,
                h2d=False,
                run_starts=fresh,
                run_lengths=np.ones_like(fresh),
                zero_source=True,
            )
        no_zero = _family(
            "kv",
            range(2),
            2,
            (_geometry(2, 2, 64, 8, 6),),
            ownership=Ownership.REQUEST_SLOTS,
        )
        with self.assertRaises(ValueError):
            family_block(
                no_zero,
                h2d=True,
                run_starts=fresh,
                run_lengths=np.ones_like(fresh),
                zero_source=True,
            )

    def test_redirected_source_rows_read_the_donor_canonical_row(self):
        """Radix COW: slot 5 is filled from canonical row 2 of every tensor and layer."""
        kda = _family(
            "kda",
            (0, 1, 2),
            0,
            (_geometry(3, 2, 4096, 16, 4), _geometry(3, 2, 8192, 16, 5)),
            ownership=Ownership.REQUEST_SLOTS,
        )
        dst = np.array([5, 9], dtype=np.int64)
        src = np.array([2, 7], dtype=np.int64)
        block = family_block(
            kda,
            h2d=True,
            run_starts=dst,
            run_lengths=np.ones_like(dst),
            source_rows=src,
        )
        self.assertEqual(block.shape, (3, 3, 4))
        for layer in range(3):
            self.assertEqual(
                block[layer, 0, :2].tolist(),
                [
                    int(kda.tensors[0].host_base[layer]) + 2 * 4096,
                    int(kda.tensors[0].host_base[layer]) + 7 * 4096,
                ],
            )
            self.assertEqual(
                int(block[layer, 1, 0]),
                int(kda.tensors[0].arena_base[layer % 2]) + 5 * 4096,
            )
            self.assertEqual(
                int(block[layer, 0, 3]), int(kda.tensors[1].host_base[layer]) + 7 * 8192
            )
        with self.assertRaises(ValueError):
            family_block(
                kda,
                h2d=False,
                run_starts=dst,
                run_lengths=np.ones_like(dst),
                source_rows=src,
            )
        with self.assertRaises(ValueError):
            family_block(
                kda,
                h2d=True,
                run_starts=dst,
                run_lengths=np.ones_like(dst),
                source_rows=src[:1],
            )


class TestStateFamilyContracts(unittest.TestCase):
    def test_families_must_tile_slots_and_not_share_layers(self):
        kv = _family("kv", range(4), 0, (_geometry(4, 2, 64, 8, 6),))
        other = _family("x", (3, 9), 2, (_geometry(2, 2, 64, 8, 7),))
        with self.assertRaises(ValueError):
            check_families((kv, other))
        good = _family("x", (8, 9), 2, (_geometry(2, 2, 64, 8, 7),))
        self.assertEqual(check_families((kv, good)), (0, 1, 2, 3, 8, 9))
        gap = _family("y", (10,), 4, (_geometry(1, 2, 64, 8, 8),))
        with self.assertRaises(ValueError):
            check_families((kv, gap, gap))  # duplicate name + slots

    def test_ownership_and_writeback_are_coupled(self):
        with self.assertRaises(ValueError):
            StateFamily(
                name="bad",
                layer_ids=(0,),
                ownership=Ownership.TOKEN_PAGES,
                writeback=Writeback.FULL_STATE,
                slot_base=0,
                tensors=(_geometry(1, 2, 64, 8, 9),),
            )


class TestTransferProgram(unittest.TestCase):
    def test_flat_layout_offsets_and_bytes_follow_the_native_abi(self):
        program = TransferProgram(state_slots=(0, 1, 0))
        jobs = [
            np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint64),
            np.zeros((3, 0), dtype=np.uint64),
            np.array([[7], [8], [9]], dtype=np.uint64),
        ]
        program.set_direction(h2d=True, jobs=jobs)
        self.assertEqual(program.h2d_offsets.tolist(), [0, 2, 2, 3])
        self.assertEqual(program.h2d.tolist(), [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(program.h2d_descriptors, 3)
        # job 1 block is addressed at 3 * offsets[1] and has zero descriptors
        self.assertEqual(program.d2h_descriptors, 0)
        self.assertEqual(program.d2h_offsets.tolist(), [0, 0, 0, 0])
        program.set_direction(h2d=False, jobs=[np.zeros((3, 0), dtype=np.uint64)] * 3)
        self.assertEqual(program.d2h.numel(), 0)

    def test_single_family_block_fast_path_matches_the_job_layout(self):
        block = np.arange(3 * 3 * 2, dtype=np.uint64).reshape(3, 3, 2)
        via_jobs = TransferProgram(state_slots=(0, 1, 0))
        via_jobs.set_direction(h2d=True, jobs=[block[layer] for layer in range(3)])
        via_block = TransferProgram(state_slots=(0, 1, 0))
        via_block.set_direction_block(h2d=True, block=block)
        self.assertEqual(via_block.h2d.tolist(), via_jobs.h2d.tolist())
        self.assertEqual(via_block.h2d_offsets.tolist(), via_jobs.h2d_offsets.tolist())
        via_block.set_direction_block(
            h2d=False, block=np.zeros((3, 3, 0), dtype=np.uint64)
        )
        self.assertEqual(via_block.d2h_offsets.tolist(), [0, 0, 0, 0])

    def test_job_count_is_fixed_topology(self):
        program = TransferProgram(state_slots=(0, 1))
        with self.assertRaises(ValueError):
            program.set_direction(h2d=True, jobs=[np.zeros((3, 0), dtype=np.uint64)])
        with self.assertRaises(ValueError):
            TransferProgram(state_slots=())


ROW = 4096
LAYERS = 3
SLOTS = 16


def _block_geometry(seed: int) -> TensorGeometry:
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


def _slot_family() -> StateFamily:
    return StateFamily(
        name="kda",
        layer_ids=tuple(range(LAYERS)),
        ownership=Ownership.REQUEST_SLOTS,
        writeback=Writeback.FULL_STATE,
        slot_base=0,
        tensors=(_block_geometry(1),),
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
                geometry = _block_geometry(1)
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
        family = _slot_family()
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
                sources, [host + 7 * ROW, geometry.zero_base, host + 9 * ROW]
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

        self.assertEqual(copies.h2d_bounds[0][0, 1].item(), geometry.zero_base)
        self.assertEqual(copies.h2d_bounds[0][1, 1].item(), ROW)
        self.assertEqual(copies.d2h_bounds[0][3].tolist(), [geometry.rows * ROW] * 4)

    def test_slots_sharing_one_donor_write_distinct_rows_in_one_batch(self):
        family = _slot_family()
        geometry = family.tensors[0]
        blocks = _FamilyBlocks(family)
        blocks.update(_snapshot([2, 5, 6, 8], cow=((5, 9), (6, 9), (8, 12))))
        self.assertEqual(blocks.h2d_runs, (1, 0, 3))
        self.assertEqual(blocks.h2d.shape, (LAYERS, 3, 4))
        for ordinal in range(LAYERS):
            copies = blocks.layer_copies(ordinal)
            arena = ordinal % family.arena_count
            self.assertEqual(
                copies.h2d[0].tolist(),
                [int(geometry.host_base[ordinal]) + s * ROW for s in (2, 9, 9, 12)],
            )
            self.assertEqual(
                copies.h2d[1].tolist(),
                [int(geometry.arena_base[arena]) + s * ROW for s in (2, 5, 6, 8)],
            )
            self.assertEqual(copies.h2d_sources, [f"host{ordinal}"] * 4)
            self.assertEqual(copies.h2d_destinations, [f"arena{arena}"] * 4)

    def test_blocks_rebuild_only_when_slot_sets_change(self):
        blocks = _FamilyBlocks(_slot_family())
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


def kimi_decode_state_slots():
    """Slot per layer in consumer order: family slot base + ordinal parity."""
    slots = {}
    for base, layer_ids in (
        (KIMI_KDA_SLOT_BASE, KIMI_LINEAR_48B_KDA_LAYER_IDS),
        (KIMI_MLA_SLOT_BASE, KIMI_LINEAR_48B_MLA_LAYER_IDS),
    ):
        for ordinal, layer_id in enumerate(layer_ids):
            slots[layer_id] = base + ordinal % KIMI_ARENA_COUNT
    return tuple(slots[layer] for layer in range(KIMI_LINEAR_48B_LAYER_COUNT))


class CaptureHarness:
    def __init__(self, consumer_slots):
        self.log = []
        self.active_stream = None
        self.next_event = 0
        self.main_stream = self.Stream(self, "main", 101)
        self.state_streams = tuple(
            self.Stream(self, f"state{slot}", 200 + slot)
            for slot in range(max(consumer_slots) + 1)
        )
        self.machine = DecodeGraphStateMachine(
            state=SimpleNamespace(device="cuda"),
            state_streams=self.state_streams,
            consumer_order=tuple(range(len(consumer_slots))),
            consumer_state_slots=consumer_slots,
            state_wait=self.state_wait,
            state_write=self.state_write,
            current_stream=lambda _device: self.main_stream,
            event_factory=self.new_event,
            stream_context=self.use_stream,
        )

    class Stream:
        def __init__(self, harness, name, pointer):
            self.harness = harness
            self.name = name
            self.cuda_stream = pointer

        def wait_event(self, event):
            self.harness.log.append(("wait_event", self.name, event.name))

    class Event:
        def __init__(self, harness, name):
            self.harness = harness
            self.name = name

        def record(self, stream):
            self.harness.log.append(("record", self.name, stream.name))

    def new_event(self):
        event = self.Event(self, f"event{self.next_event}")
        self.next_event += 1
        return event

    @contextmanager
    def use_stream(self, stream):
        prior, self.active_stream = self.active_stream, stream
        try:
            yield
        finally:
            self.active_stream = prior

    def state_wait(self, _state, slot, value):
        self.log.append(("state_wait", self.active_stream.name, slot, value))

    def state_write(self, _state, slot, value):
        self.log.append(("state_write", self.active_stream.name, slot, value))

    def capture(self):
        start = len(self.log)
        for consumer_id in self.machine.consumer_order:
            self.machine.begin_consumer(consumer_id)
            self.log.append(("consume", consumer_id))
            self.machine.end_consumer(consumer_id)
        self.machine.finish_capture()
        return self.log[start:]


def normalized_topology(log):
    event_names = {}

    def normalize(value):
        if isinstance(value, str) and value.startswith("event"):
            if value not in event_names:
                event_names[value] = f"event{len(event_names)}"
            return event_names[value]
        return value

    return [tuple(normalize(value) for value in entry) for entry in log]


class TestDecodeGraphStateMachine(unittest.TestCase):
    def test_dense_two_slot_ready_consumed_and_tail_join_topology(self):
        slots = (0, 1, 0, 1)
        harness = CaptureHarness(slots)
        log = harness.capture()

        ready_positions = [
            index for index, entry in enumerate(log) if entry[0] == "state_wait"
        ]
        consume_positions = [
            index for index, entry in enumerate(log) if entry[0] == "consume"
        ]
        consumed_positions = [
            index for index, entry in enumerate(log) if entry[0] == "state_write"
        ]
        self.assertEqual(len(ready_positions), len(slots))
        self.assertEqual(len(consume_positions), len(slots))
        self.assertEqual(len(consumed_positions), len(slots))
        self.assertEqual(SCALA_STATE_READY, 1)
        self.assertEqual(SCALA_STATE_CONSUMED, 0)
        self.assertEqual(
            [log[position][3] for position in ready_positions],
            [SCALA_STATE_READY] * len(slots),
        )
        self.assertEqual(
            [log[position][3] for position in consumed_positions],
            [SCALA_STATE_CONSUMED] * len(slots),
        )
        for ready, consume, consumed in zip(
            ready_positions, consume_positions, consumed_positions
        ):
            self.assertLess(ready, consume)
            self.assertLess(consume, consumed)

        self.assertEqual(
            log[-4:],
            [
                ("record", "event10", "state0"),
                ("wait_event", "main", "event10"),
                ("record", "event11", "state1"),
                ("wait_event", "main", "event11"),
            ],
        )
        self.assertEqual(len(harness.machine.retained_events), 12)
        self.assertIsNone(harness.machine.main_stream_pointer)

    def test_kimi_four_slot_topology_is_static_across_captures(self):
        slots = kimi_decode_state_slots()
        self.assertEqual(
            slots,
            (
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                0,
                2,
                1,
                0,
                1,
                3,
                0,
                1,
                2,
            ),
        )

        harness = CaptureHarness(slots)
        first = harness.capture()
        second = harness.capture()
        self.assertEqual(normalized_topology(first), normalized_topology(second))

        consumed_order = [entry[1] for entry in first if entry[0] == "consume"]
        self.assertEqual(consumed_order, list(range(27)))
        wait_slots = [entry[2] for entry in first if entry[0] == "state_wait"]
        write_slots = [entry[2] for entry in first if entry[0] == "state_write"]
        wait_values = [entry[3] for entry in first if entry[0] == "state_wait"]
        write_values = [entry[3] for entry in first if entry[0] == "state_write"]
        self.assertEqual(wait_slots, list(slots))
        self.assertEqual(write_slots, list(slots))
        self.assertEqual(wait_values, [SCALA_STATE_READY] * len(slots))
        self.assertEqual(write_values, [SCALA_STATE_CONSUMED] * len(slots))

        tail = first[-8:]
        self.assertEqual(
            [entry[2] for entry in tail if entry[0] == "record"],
            ["state0", "state1", "state2", "state3"],
        )
        self.assertEqual(
            [entry[1] for entry in tail if entry[0] == "wait_event"],
            ["main", "main", "main", "main"],
        )
        self.assertEqual(set(slots), {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
