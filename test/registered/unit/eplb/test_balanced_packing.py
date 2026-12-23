"""Unit tests for balanced_packing — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.eplb import eplb_algorithms
from sglang.srt.eplb.eplb_algorithms.deepseek import (
    balanced_packing,
    rebalance_experts_tor_hierarchical,
    rebalance_experts_tree_hierarchical,
)
from sglang.test.test_utils import CustomTestCase


class TestBalancedPacking(CustomTestCase):
    """Tests for balanced_packing(weight, num_packs).

    Invariants:
    - Output shapes match input: both [X, n].
    - pack_index values are in [0, num_packs).
    - Each pack receives exactly n // num_packs items per layer.
    - rank_in_pack values are in [0, groups_per_pack).
    - Each (pack, rank) slot is used exactly once per layer.
    - Packs are as weight-balanced as possible (greedy optimality).
    """

    # ------------------------------------------------------------------ helpers

    def _check_shapes(self, weight, pack_index, rank_in_pack):
        self.assertEqual(pack_index.shape, weight.shape)
        self.assertEqual(rank_in_pack.shape, weight.shape)

    def _check_pack_index_range(self, pack_index, num_packs):
        self.assertTrue(torch.all(pack_index >= 0))
        self.assertTrue(torch.all(pack_index < num_packs))

    def _check_items_per_pack(self, pack_index, num_packs, groups_per_pack):
        """Every pack must hold exactly groups_per_pack items in every layer."""
        for layer in range(pack_index.shape[0]):
            counts = torch.bincount(pack_index[layer], minlength=num_packs)
            self.assertTrue(
                torch.all(counts == groups_per_pack),
                f"layer {layer}: pack counts {counts.tolist()} != {groups_per_pack}",
            )

    def _check_rank_in_pack_range(self, rank_in_pack, groups_per_pack):
        self.assertTrue(torch.all(rank_in_pack >= 0))
        self.assertTrue(torch.all(rank_in_pack < groups_per_pack))

    def _check_unique_slots(self, pack_index, rank_in_pack, num_packs, groups_per_pack):
        """Each (pack, rank) slot is occupied exactly once per layer."""
        num_layers = pack_index.shape[0]
        for layer in range(num_layers):
            slots = set(zip(pack_index[layer].tolist(), rank_in_pack[layer].tolist()))
            self.assertEqual(len(slots), num_packs * groups_per_pack)

    # ------------------------------------------------------------------ tests

    def test_unique_pack_rank_slots(self):
        """Each (pack, rank) slot is used exactly once per layer."""
        weight = torch.rand(3, 8)
        num_packs = 4
        pack_index, rank_in_pack = balanced_packing(weight, num_packs=num_packs)
        self._check_unique_slots(pack_index, rank_in_pack, num_packs, groups_per_pack=2)

    def test_balance_property(self):
        """Heavier items are spread across packs to minimize max pack weight."""
        # Weights: [9, 1, 1, 1] with 2 packs → optimal: {9,1} and {1,1}, not {9,1,1} and {1}
        weight = torch.tensor([[9.0, 1.0, 1.0, 1.0]])
        pack_index, _ = balanced_packing(weight, num_packs=2)
        pack_weights = torch.zeros(2)
        for i, p in enumerate(pack_index[0].tolist()):
            pack_weights[p] += weight[0, i]
        # Max pack weight should be 10 (9+1), not 11 (9+1+1)
        self.assertEqual(pack_weights.max().item(), 10.0)

    def test_matches_reference_greedy(self):
        """Identical to the per-layer Python greedy, ties and integer weights included."""
        gen = torch.Generator().manual_seed(0)
        cases = [
            torch.rand(7, 24, generator=gen),
            torch.randint(0, 4, (5, 32), generator=gen).float(),  # many ties
            torch.zeros(3, 16),
            torch.randint(0, 10_000, (4, 48), generator=gen),  # int64 token counts
            torch.rand(40, 416, generator=gen) * 1000,  # 40 layers x 416 experts
        ]
        for weight in cases:
            for num_packs in (2, 4, 8):
                if weight.shape[1] % num_packs:
                    continue
                with self.subTest(shape=tuple(weight.shape), num_packs=num_packs):
                    expected = _reference_balanced_packing(weight, num_packs)
                    actual = balanced_packing(weight, num_packs)
                    self.assertTrue(torch.equal(actual[0], expected[0]))
                    self.assertTrue(torch.equal(actual[1], expected[1]))


class TestTorHierarchicalEplb(CustomTestCase):
    def _assert_valid_mapping(
        self, phy2log, log2phy, logcnt, num_logical, num_replicas
    ):
        num_layers = phy2log.shape[0]
        self.assertEqual(phy2log.shape, (num_layers, num_replicas))
        self.assertEqual(logcnt.shape, (num_layers, num_logical))
        self.assertTrue(torch.all(logcnt >= 1))
        self.assertTrue(torch.all(logcnt.sum(dim=1) == num_replicas))
        for layer in range(num_layers):
            counts = torch.bincount(phy2log[layer], minlength=num_logical)
            self.assertTrue(torch.equal(counts, logcnt[layer]))
            for e in range(num_logical):
                c = int(logcnt[layer, e].item())
                slots = log2phy[layer, e, :c].tolist()
                self.assertEqual(len(set(slots)), c)
                for s in slots:
                    self.assertEqual(int(phy2log[layer, s].item()), e)

    def test_grouped_three_level_tor_node_gpu_packing(self):
        """Grouped experts must stay intact inside nodes while balancing across ToRs."""
        gen = torch.Generator().manual_seed(7)
        # 2 layers, 32 logical experts in 8 groups of 4, 2 ToRs x 2 nodes/ToR x 2 GPUs/node = 8 GPUs.
        w = torch.rand((2, 32), generator=gen) * 100.0
        p2l, l2p, cnt = rebalance_experts_tor_hierarchical(
            weight=w,
            num_replicas=40,
            num_groups=8,
            num_tors=2,
            num_nodes=4,
            num_gpus=8,
        )
        self._assert_valid_mapping(p2l, l2p, cnt, num_logical=32, num_replicas=40)
        # Every expert group of 4 must stay completely within a single node (10 phy slots/node).
        for layer in range(2):
            for g in range(8):
                group_experts = range(g * 4, (g + 1) * 4)
                nodes_touched = set()
                for e in group_experts:
                    for s in l2p[layer, e, : int(cnt[layer, e].item())].tolist():
                        nodes_touched.add(s // 10)
                self.assertEqual(len(nodes_touched), 1)

    def test_ungrouped_per_tor_hot_expert_replication(self):
        """Ungrouped R>0 must replicate hottest experts into every ToR for local hit rate."""
        # 2 layers, 32 logical experts, 40 physical slots (R=8) across 2 ToRs x 2 nodes x 2 GPUs.
        # Top-8 hottest experts (e=0..7) should each have a replica in BOTH ToR 0 and ToR 1.
        w = torch.ones((2, 32), dtype=torch.float32)
        w[:, :8] = 500.0
        p2l, l2p, cnt = eplb_algorithms.rebalance_experts(
            tokens_per_expert=w.unsqueeze(0),
            num_physical_experts=40,
            num_local_physical_experts=5,
            num_groups=None,
            num_nodes=4,
            algorithm=eplb_algorithms.EplbAlgorithm.deepseek_tor_hierarchical,
            num_tors=2,
        )
        self._assert_valid_mapping(p2l, l2p, cnt, num_logical=32, num_replicas=40)
        phy_per_tor = 20
        for layer in range(2):
            tor0_experts = set(p2l[layer, :phy_per_tor].tolist())
            tor1_experts = set(p2l[layer, phy_per_tor:].tolist())
            for hot_e in range(8):
                self.assertIn(hot_e, tor0_experts)
                self.assertIn(hot_e, tor1_experts)
                self.assertEqual(int(cnt[layer, hot_e].item()), 2)

    def test_four_level_tree_hierarchical_tor_nvlink_node_gpu(self):
        """4-level tree EPLB (2 ToRs x 2 NVLink cliques x 2 nodes x 4 GPUs = 32 GPUs)."""
        num_layers, num_logical, num_replicas = 2, 128, 160
        weights = torch.ones((num_layers, num_logical), dtype=torch.float32)
        weights[:, :16] = 200.0
        phy2log, log2phy, logcnt = rebalance_experts_tree_hierarchical(
            weight=weights,
            num_replicas=num_replicas,
            level_fanouts=(2, 2, 2, 4),
        )
        self.assertEqual(tuple(phy2log.shape), (num_layers, num_replicas))
        self.assertEqual(int(logcnt.sum(dim=-1)[0]), num_replicas)
        for layer in range(num_layers):
            tor0 = set(phy2log[layer, :80].tolist())
            tor1 = set(phy2log[layer, 80:].tolist())
            for hot_e in range(16):
                self.assertIn(hot_e, tor0)
                self.assertIn(hot_e, tor1)


def _reference_balanced_packing(weight, num_packs):
    """The original per-layer Python greedy."""
    num_layers, num_groups = weight.shape
    groups_per_pack = num_groups // num_packs
    indices_list = weight.float().sort(-1, descending=True).indices.tolist()
    weight_list = weight.tolist()
    pack_index_list = [[-1] * num_groups for _ in range(num_layers)]
    rank_in_pack_list = [[-1] * num_groups for _ in range(num_layers)]
    for i in range(num_layers):
        pack_weights = [0] * num_packs
        pack_items = [0] * num_packs
        for group in indices_list[i]:
            pack = min(
                (j for j in range(num_packs) if pack_items[j] < groups_per_pack),
                key=pack_weights.__getitem__,
            )
            pack_index_list[i][group] = pack
            rank_in_pack_list[i][group] = pack_items[pack]
            pack_weights[pack] += weight_list[i][group]
            pack_items[pack] += 1
    return (
        torch.tensor(pack_index_list, dtype=torch.int64),
        torch.tensor(rank_in_pack_list, dtype=torch.int64),
    )


if __name__ == "__main__":
    unittest.main()
