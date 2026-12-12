"""TP-split dense DWDP: each rank's shard is its TP slice of the shared experts."""

import unittest

import torch

from sglang.srt.layers.communication.dense_dwdp.layout import UnitLayout
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TP = 4
HIDDEN = 8
# Shared-expert intermediate size; each rank's pieces are whole 128-element blocks.
INTERMEDIATE = 64


def _store_for_rank(rank: int) -> ShardStore:
    layout = UnitLayout(
        [((2 * INTERMEDIATE, HIDDEN), 2), ((HIDDEN, INTERMEDIATE), 0)],
        TP,
    )
    store = ShardStore(
        unit_layers=[0],
        slot_numel=layout.slot_numel,
        num_slots=2,
        dtype=torch.float32,
        device=torch.device("cpu"),
        dummy_load=False,
    )
    store.add_unit(0, layout)
    store.shard = torch.zeros(layout.shard_numel)
    store._unit_offset = [0]
    store.group_rank = rank
    return store


class TestTpSplitShardViews(CustomTestCase):
    def test_shard_views_are_the_tp_shared_expert_slices(self):
        gate_up = torch.randn(2 * INTERMEDIATE, HIDDEN)
        down = torch.randn(HIDDEN, INTERMEDIATE)
        part = INTERMEDIATE // TP
        for rank in range(TP):
            store = _store_for_rank(rank)
            # The checkpoint's gate and up halves load as separate row blocks.
            store.load(0, 0, gate_up[:INTERMEDIATE], row_offset=0)
            store.load(0, 0, gate_up[INTERMEDIATE:], row_offset=INTERMEDIATE)
            store.load(0, 1, down)
            in_view, out_view = store.tp_views(0)
            rows = slice(rank * part, (rank + 1) * part)
            expected_in = torch.cat(
                [gate_up[:INTERMEDIATE][rows], gate_up[INTERMEDIATE:][rows]]
            )
            torch.testing.assert_close(in_view, expected_in, rtol=0, atol=0)
            torch.testing.assert_close(out_view, down[:, rows], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
