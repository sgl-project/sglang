# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SCALA transfer-program builder (no GPU, no server).

Derived-property tests: the vectorized builder must equal a slow, obviously
correct per-descriptor reference for random fragmented memberships and
multi-tensor families, and the flat layout must match the native ABI contract
(per-job ``[src*c, dst*c, nbytes*c]`` blocks addressed by ``3 * offsets[j]``).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import random
import unittest

import numpy as np

from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
    check_families,
)
from sglang.srt.scala.program import TransferProgram, coalesce_rows, family_block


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

    def test_zero_source_rows_read_the_device_zero_row_for_every_layer(self):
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
        # fresh slot s reads zero row s: distinct sources within one job
        self.assertEqual(
            block[:, 0, :2].tolist(), [[0xABC000 + 2 * 4096, 0xABC000 + 5 * 4096]] * 3
        )
        self.assertEqual(
            block[:, 0, 2:].tolist(), [[0xDEF000 + 2 * 8192, 0xDEF000 + 5 * 8192]] * 3
        )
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


if __name__ == "__main__":
    unittest.main()
