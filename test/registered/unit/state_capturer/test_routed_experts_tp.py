"""Failure cases for comparing chunked TP route captures."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.routed_experts_tp import assert_tp_routes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRoutedExpertsTP(CustomTestCase):
    def setUp(self):
        super().setUp()
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.directory = Path(workdir.name)

    def _write(self, rank, start, ids, dtype=np.int32):
        positions = np.arange(start, start + len(ids))
        np.savez(
            self.directory / f"tp{rank}-{start}.npz",
            rid="turn2",
            positions=positions,
            forced=positions < 3,
            rows=np.array(ids, dtype=dtype)[:, None, :],
            graph=False,
        )

    def _check(self):
        assert_tp_routes(
            self.directory, "turn2", [("replay", 4, 3)], layers=1, topk=2, experts=8
        )

    def test_slot_swap_in_second_chunk(self):
        for rank in range(2):
            self._write(rank, 0, [[7, 6], [5, 3]])
            self._write(rank, 2, [[2, 4], [1, 7]])
        self._check()
        self._write(1, 2, [[4, 2], [1, 7]])
        with self.assertRaisesRegex(AssertionError, "replay token=2 layer=0 slot=0"):
            self._check()

    def test_missing_rank(self):
        self._write(0, 0, [[7, 6], [5, 3], [2, 4], [1, 7]])
        with self.assertRaisesRegex(AssertionError, "TP1"):
            self._check()

    def test_agreeing_but_incomplete_captures(self):
        for rank in range(2):
            self._write(rank, 0, [[7, 6], [5, 3]])
        with self.assertRaises(AssertionError):
            self._check()

    def test_one_narrowed_chunk(self):
        for rank in range(2):
            self._write(rank, 0, [[7, 6], [5, 3]])
            self._write(rank, 2, [[2, 4], [1, 7]], np.uint8 if rank else np.int32)
        with self.assertRaisesRegex(AssertionError, "uint8"):
            self._check()


if __name__ == "__main__":
    unittest.main()
