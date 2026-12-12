from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.kv_canary.consts import UNBOUND_ROW
from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.srt.kv_canary.storage.api import IdTranslation
from sglang.srt.kv_canary.sweep_plan_builder import resolve_sweep_chunk
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kv_canary.fixtures import DEFAULT_DEVICE
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="extra-a-test-1-gpu-small-amd")


class TestSelfUnitResolveSweepChunk(CustomTestCase):
    """A sweep chunk resolves its rows as a forward's plan resolves a prefix."""

    def setUp(self) -> None:
        self.device = DEFAULT_DEVICE

    def _resolve(self, ids, prev_ids, *, table=None, drop_unbound=False):
        ids = torch.tensor(ids, dtype=torch.int64, device=self.device)
        plan = VerifyPlan.allocate(verify_capacity=8, device=self.device)
        resolve_sweep_chunk(
            plan=plan,
            ids=ids,
            positions=torch.arange(len(ids), dtype=torch.int64, device=self.device),
            prev_ids=torch.tensor(prev_ids, dtype=torch.int64, device=self.device),
            id_translation=(
                None
                if table is None
                else IdTranslation(
                    table=torch.tensor(table, dtype=torch.int64, device=self.device)
                )
            ),
            num_label_rows=16,
            drop_unbound=drop_unbound,
        )
        num_valid = int(plan.verify_num_valid.item())
        return (
            plan.verify_slot_indices[:num_valid].tolist(),
            plan.verify_expected_positions[:num_valid].tolist(),
            plan.verify_prev_slot_indices[:num_valid].tolist(),
        )

    def test_a_row_without_a_label_row_is_reported(self) -> None:
        """A cached id outside the band's label rows is a broken tree value: it
        stays in the plan as unbound, which the verify kernel reports, and the
        row after it is checked without its chain link."""
        rows, positions, prevs = self._resolve([3, 20, 5], [-1, 3, 20])
        self.assertEqual(rows, [3, UNBOUND_ROW, 5])
        self.assertEqual(positions, [0, 1, 2])
        self.assertEqual(prevs, [-1, 3, 0])

    def test_a_window_band_leaves_its_evicted_rows_out(self) -> None:
        """The tree still lists a window's evicted rows. They are expected to
        have no label row, so they leave the plan; the verify kernel no longer
        skips row 0, and an evicted row resolved to 0 would be reported."""
        table = [0] * 8
        table[3], table[5], table[6] = 13, 15, 14  # id 4 evicted
        rows, positions, prevs = self._resolve(
            [3, 4, 5, 6], [-1, 3, 4, 5], table=table, drop_unbound=True
        )
        self.assertEqual(rows, [13, 15, 14])
        self.assertEqual(positions, [0, 2, 3])
        self.assertEqual(prevs, [-1, 0, 15])


if __name__ == "__main__":
    unittest.main()
