"""Pure-TP --dense-dwdp-size: the shard groups, and the shard layout that lets passes
outside sequence parallelism run the TP-sharded shared experts on views of it."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import parallel_hook
from sglang.srt.layers.communication.dense_dwdp.layout import (
    UnitLayout,
    tp_replica_group_layout,
)
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TP = 4
HIDDEN = 8
# Shared-expert intermediate size; each rank's pieces are whole 128-element blocks.
INTERMEDIATE = 64


def _store_for_rank(rank: int, *, out_row_blocks: int) -> ShardStore:
    """A CPU store whose local shard is filled by ``load`` (no peer mapping)."""
    layout = UnitLayout(
        [((2 * INTERMEDIATE, HIDDEN), 2), ((HIDDEN, INTERMEDIATE), out_row_blocks)],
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


class TestPureTpShardGroups(CustomTestCase):
    def test_groups_are_consecutive_tp_ranks(self):
        ranks = list(range(8))
        self.assertEqual(
            tp_replica_group_layout(ranks, 4, 5), ([[0, 1, 2, 3], [4, 5, 6, 7]], 1, 1)
        )
        # N = TP size: one group whose ranks are the TP ranks, as TP views require.
        for tp_rank in ranks:
            self.assertEqual(
                tp_replica_group_layout(ranks, 8, tp_rank), ([ranks], 0, tp_rank)
            )
        with self.assertRaises(ValueError):
            tp_replica_group_layout(ranks, 3, 0)


class TestTpSplitShardViews(CustomTestCase):
    def test_shard_views_are_the_tp_shared_expert_slices(self):
        """With N = TP size each rank's shard must be exactly its TP slice: the
        merged gate_up rows MergedColumnParallelLinear holds and the down_proj
        columns RowParallelLinear holds, so the TP-sharded shared experts can
        run on it with the same weights as --shared-experts-tp-size TP."""
        gate_up = torch.randn(2 * INTERMEDIATE, HIDDEN)
        down = torch.randn(HIDDEN, INTERMEDIATE)
        part = INTERMEDIATE // TP
        for rank in range(TP):
            store = _store_for_rank(rank, out_row_blocks=0)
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

    def test_row_split_out_proj_has_no_tp_views(self):
        with self.assertRaises(ValueError):
            _store_for_rank(0, out_row_blocks=1).tp_views(0)


class TestPureTpDenseDwdpArgs(CustomTestCase):
    def _handle(self, **overrides):
        cfg = dict(
            dense_dwdp_size=8,
            disaggregation_mode="prefill",
            tp_size=8,
            attn_dp_size=1,
            shared_experts_tp_size=1,
            enable_shared_experts_attn_tp=False,
            moe_a2a_backend="megamoe",
            pp_size=1,
            load_format="auto",
            weight_cache_mode="off",
            model_path="/models/kimi-k3",
            cuda_graph_config=None,
        )
        cfg.update(overrides)
        hf_config = SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
        with (
            patch.object(
                parallel_hook, "resolving_view", return_value=SimpleNamespace(**cfg)
            ),
            patch.object(
                parallel_hook,
                "resolved_view",
                return_value=SimpleNamespace(attn_cp_size=1),
            ),
            patch.object(
                parallel_hook,
                "model_config_of",
                return_value=SimpleNamespace(hf_config=hf_config),
            ),
            patch("sglang.srt.configs.model_config.is_kimi_k3", return_value=True),
        ):
            parallel_hook.handle_dense_dwdp(SimpleNamespace())

    def test_pure_tp_needs_replicated_shared_experts(self):
        """Without attention DP only replicated shared experts are sharded, so a
        backend or shared-expert TP that does not replicate them is refused."""
        self._handle()
        self._handle(shared_experts_tp_size=None)
        for overrides in (
            dict(moe_a2a_backend="none"),
            dict(shared_experts_tp_size=8),
            dict(shared_experts_tp_size=None, enable_shared_experts_attn_tp=True),
        ):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                self._handle(**overrides)


if __name__ == "__main__":
    unittest.main()
