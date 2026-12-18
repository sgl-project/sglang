import itertools
import unittest
from collections import Counter

import torch

from sglang.srt.eplb.eplb_algorithms import deepseek, elasticity_aware
from sglang.srt.eplb.locality_matcher import (
    compute_layer_balancedness,
    compute_movement_stats,
    match_expert_placement_min_movement,
    rebuild_logical_to_all_physical_map,
    select_layers_for_rebalance,
    solve_deterministic_max_weight_assignment,
    update_ewma_logical_count,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestEPLBLocalityMatcherAndHysteresis(CustomTestCase):
    def test_hungarian_matches_bruteforce_optimum_and_identity_tiebreak(self):
        rng = torch.Generator().manual_seed(12345)
        for n in (1, 2, 4, 5):
            for _ in range(15):
                mat = torch.randint(0, 6, (n, n), generator=rng).tolist()
                assign = solve_deterministic_max_weight_assignment(mat)
                self.assertEqual(sorted(assign), list(range(n)))

                got_weight = sum(mat[i][assign[i]] for i in range(n))
                got_fixed = sum(1 for i in range(n) if assign[i] == i)

                best_weight = -1
                best_fixed = -1
                for perm in itertools.permutations(range(n)):
                    w = sum(mat[i][perm[i]] for i in range(n))
                    f = sum(1 for i in range(n) if perm[i] == i)
                    if w > best_weight or (w == best_weight and f > best_fixed):
                        best_weight = w
                        best_fixed = f

                self.assertEqual(got_weight, best_weight)
                self.assertEqual(got_fixed, best_fixed)

        # Uniform tie matrix must strictly choose identity permutation.
        tied = [[3] * 6 for _ in range(6)]
        self.assertEqual(
            solve_deterministic_max_weight_assignment(tied), list(range(6))
        )

    def test_multiset_in_place_slot_retention_with_duplicate_replicas(self):
        # Single GPU holding duplicates [3, 3, 7, 1] -> proposed [7, 3, 2, 3].
        # Both replicas of 3 and the replica of 7 must stay in their original slots,
        # converting all same-GPU copies into 0-byte unchanged slots; only slot 3 changes.
        old_p2l = torch.tensor([[3, 3, 7, 1]], dtype=torch.int64)
        new_p2l = torch.tensor([[7, 3, 2, 3]], dtype=torch.int64)

        matched = match_expert_placement_min_movement(
            old_p2l, new_p2l, num_gpus=1, num_nodes=1
        )
        self.assertEqual(matched.tolist(), [[3, 3, 7, 2]])
        self.assertEqual(Counter(matched[0].tolist()), Counter(new_p2l[0].tolist()))

        stats = compute_movement_stats(old_p2l, matched, num_gpus=1, num_nodes=1)
        self.assertEqual(stats.unchanged_slots, 3)
        self.assertEqual(stats.same_gpu_moves, 0)
        self.assertEqual(stats.total_moves, 1)

    def test_two_level_hierarchical_matching_preserves_load_balance_and_cuts_moves(
        self,
    ):
        # 2 nodes, 8 GPUs (4 GPUs/node), 32 logical experts, 40 physical replicas (5/GPU).
        num_layers, num_logical, num_replicas = 8, 32, 40
        num_groups, num_nodes, num_gpus = 4, 2, 8

        rng = torch.Generator().manual_seed(2026)
        base_load = torch.exp(torch.randn(num_layers, num_logical, generator=rng) * 0.8)
        old_p2l, _, _ = deepseek.rebalance_experts(
            weight=base_load,
            num_replicas=num_replicas,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
            enable_hierarchical=True,
        )

        # Slightly drifted window load (realistic serving drift).
        drifted_load = base_load * (
            1.0 + 0.12 * torch.randn(num_layers, num_logical, generator=rng)
        ).clamp(min=0.1)
        raw_new_p2l, _, _ = deepseek.rebalance_experts(
            weight=drifted_load,
            num_replicas=num_replicas,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
            enable_hierarchical=True,
        )

        matched_p2l = match_expert_placement_min_movement(
            old_p2l, raw_new_p2l, num_gpus=num_gpus, num_nodes=num_nodes
        )

        # Exact isomorphism: identical per-layer balancedness and exact node/GPU bag multisets.
        raw_bal = compute_layer_balancedness(
            raw_new_p2l, drifted_load, num_gpus=num_gpus
        )
        matched_bal = compute_layer_balancedness(
            matched_p2l, drifted_load, num_gpus=num_gpus
        )
        for l in range(num_layers):
            self.assertAlmostEqual(raw_bal[l], matched_bal[l], places=12)
            # Node-level multisets must be an exact permutation of raw node bags.
            slots_per_node = num_replicas // num_nodes
            raw_nodes = sorted(
                tuple(
                    sorted(
                        raw_new_p2l[
                            l, n * slots_per_node : (n + 1) * slots_per_node
                        ].tolist()
                    )
                )
                for n in range(num_nodes)
            )
            matched_nodes = sorted(
                tuple(
                    sorted(
                        matched_p2l[
                            l, n * slots_per_node : (n + 1) * slots_per_node
                        ].tolist()
                    )
                )
                for n in range(num_nodes)
            )
            self.assertEqual(raw_nodes, matched_nodes)

        # Deterministic across repeated calls.
        matched_again = match_expert_placement_min_movement(
            old_p2l, raw_new_p2l, num_gpus=num_gpus, num_nodes=num_nodes
        )
        self.assertTrue(torch.equal(matched_p2l, matched_again))

        # Movement must strictly drop compared to stateless raw EPLB, and the only
        # remaining same-GPU moves are unavoidable local clones when a GPU increases
        # its replica count of an already-resident expert (zero slot-permutation churn).
        raw_stats = compute_movement_stats(
            old_p2l, raw_new_p2l, num_gpus=num_gpus, num_nodes=num_nodes
        )
        matched_stats = compute_movement_stats(
            old_p2l, matched_p2l, num_gpus=num_gpus, num_nodes=num_nodes
        )
        slots_per_gpu = num_replicas // num_gpus
        expected_same_gpu_clones = 0
        for l in range(num_layers):
            for g in range(num_gpus):
                old_c = Counter(
                    old_p2l[l, g * slots_per_gpu : (g + 1) * slots_per_gpu].tolist()
                )
                new_c = Counter(
                    matched_p2l[l, g * slots_per_gpu : (g + 1) * slots_per_gpu].tolist()
                )
                for e, cnt in new_c.items():
                    if old_c[e] > 0 and cnt > old_c[e]:
                        expected_same_gpu_clones += cnt - old_c[e]
        self.assertEqual(matched_stats.same_gpu_moves, expected_same_gpu_clones)
        self.assertLess(matched_stats.total_moves, raw_stats.total_moves)
        self.assertLessEqual(matched_stats.cross_node_moves, raw_stats.cross_node_moves)

    def test_rebuild_logical_to_all_physical_map_matches_deepseek_contract(self):
        rng = torch.Generator().manual_seed(77)
        load = torch.rand(4, 16, generator=rng) + 0.1
        p2l, log2phy_orig, logcnt = deepseek.rebalance_experts(
            weight=load,
            num_replicas=20,
            num_groups=2,
            num_nodes=1,
            num_gpus=4,
            enable_hierarchical=False,
        )
        rebuilt = rebuild_logical_to_all_physical_map(p2l, num_logical_experts=16)
        self.assertEqual(rebuilt.shape, log2phy_orig.shape)
        self.assertEqual(rebuilt.dtype, torch.int64)
        for l in range(4):
            for e in range(16):
                expected = sorted(x for x in log2phy_orig[l, e].tolist() if x != -1)
                got = [x for x in rebuilt[l, e].tolist() if x != -1]
                self.assertEqual(got, expected)
                self.assertEqual(len(got), int(logcnt[l, e].item()))

    def test_elasticity_aware_inactive_ranks_stay_fixed_and_excluded_from_log2phy(self):
        # 4 GPUs, GPU 2 is faulted/inactive -> dummy zeros stay on GPU 2 and never enter log2phy.
        active_ranks = torch.tensor([True, True, False, True])
        rng = torch.Generator().manual_seed(99)
        w1 = torch.rand(2, 8, generator=rng) + 0.2
        w2 = w1 * (1.0 + 0.15 * torch.randn(2, 8, generator=rng)).clamp(min=0.1)

        old_p2l, _, _ = elasticity_aware.rebalance_experts(
            weight=w1,
            num_replicas=16,
            num_groups=1,
            num_nodes=1,
            num_gpus=4,
            enable_hierarchical=False,
            active_ranks=active_ranks,
        )
        raw_p2l, raw_log2phy, _ = elasticity_aware.rebalance_experts(
            weight=w2,
            num_replicas=16,
            num_groups=1,
            num_nodes=1,
            num_gpus=4,
            enable_hierarchical=False,
            active_ranks=active_ranks,
        )

        active_flags = [bool(x) for x in active_ranks.tolist()]
        matched_p2l = match_expert_placement_min_movement(
            old_p2l, raw_p2l, num_gpus=4, num_nodes=1, active_ranks=active_flags
        )
        # GPU 2 (slots 8..11) must remain untouched zeros.
        self.assertEqual(matched_p2l[:, 8:12].tolist(), [[0, 0, 0, 0], [0, 0, 0, 0]])

        rebuilt_log2phy = rebuild_logical_to_all_physical_map(
            matched_p2l, num_logical_experts=8, active_ranks=active_flags
        )
        self.assertEqual(rebuilt_log2phy.shape, raw_log2phy.shape)
        # No physical slot from inactive GPU 2 (8..11) may appear in rebuilt_log2phy.
        valid_ids = [x for x in rebuilt_log2phy.flatten().tolist() if x != -1]
        self.assertTrue(all(not (8 <= pid < 12) for pid in valid_ids))

        # Active-only balancedness must be identical to raw elasticity-aware layout.
        raw_bal = compute_layer_balancedness(
            raw_p2l, w2, num_gpus=4, active_ranks=active_flags
        )
        matched_bal = compute_layer_balancedness(
            matched_p2l, w2, num_gpus=4, active_ranks=active_flags
        )
        for l in range(2):
            self.assertAlmostEqual(raw_bal[l], matched_bal[l], places=12)

    def test_per_layer_hysteresis_prunes_balanced_identical_and_low_gain_layers(self):
        # 4 layers (using sparse MoE layer IDs [1, 2, 3] like DeepSeek first_k_dense_replace=1):
        # - layer 1: identical old/new -> skipped even with min_gain=0
        # - layer 2: already balanced (old_bal=1.0 >= target 0.90) -> skipped
        # - layer 3: heavily skewed old_bal=0.50 -> new_bal=1.00 (gain 0.50 >= 0.05) -> selected
        old_p2l = torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ],
            dtype=torch.int64,
        )
        new_p2l = torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 3],  # layer 1 identical
                [1, 0, 3, 2],  # layer 2 swapped but old already balanced
                [
                    0,
                    2,
                    1,
                    3,
                ],  # layer 3 balances hot experts 0 & 1 across GPU 0 and GPU 1
            ],
            dtype=torch.int64,
        )
        counts = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [10.0, 1.0, 1.0, 1.0],
                [5.0, 5.0, 5.0, 5.0],
                [10.0, 10.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        res = select_layers_for_rebalance(
            old_p2l,
            new_p2l,
            counts,
            candidate_layer_ids=[1, 2, 3],
            num_gpus=2,
            min_gain=0.05,
            target_balancedness=0.90,
        )
        self.assertEqual(res.selected_layer_ids, (3,))
        self.assertEqual(res.skipped_layer_ids, (1, 2))
        self.assertAlmostEqual(res.old_balancedness[3], 0.5, places=6)
        self.assertAlmostEqual(res.new_balancedness[3], 1.0, places=6)

        # High min_gain prunes all layers -> empty tuple (caller short-circuits cleanly).
        empty_res = select_layers_for_rebalance(
            old_p2l,
            new_p2l,
            counts,
            candidate_layer_ids=[1, 2, 3],
            num_gpus=2,
            min_gain=0.60,
            target_balancedness=1.0,
        )
        self.assertEqual(empty_res.selected_layer_ids, ())
        self.assertEqual(empty_res.skipped_layer_ids, (1, 2, 3))

    def test_ewma_smoothing_and_validation(self):
        c1 = torch.tensor([[[10.0, 0.0], [2.0, 2.0]]])  # 3D [T=1, L=2, E=2]
        c2 = torch.tensor([[[0.0, 10.0], [2.0, 2.0]]])

        # decay=0 leaves tensor untouched
        state0, out0 = update_ewma_logical_count(None, c1, decay=0.0)
        self.assertIsNone(state0)
        self.assertIs(out0, c1)

        # decay=0.75 smooths spike cleanly
        s1, o1 = update_ewma_logical_count(None, c1, decay=0.75)
        self.assertEqual(o1.shape, (1, 2, 2))
        self.assertTrue(torch.allclose(o1, c1))

        s2, o2 = update_ewma_logical_count(s1, c2, decay=0.75)
        expected = torch.tensor([[[7.5, 2.5], [2.0, 2.0]]])
        self.assertTrue(torch.allclose(o2, expected))

        # Shape change resets state without raising
        c_new = torch.ones((1, 3, 2))
        s3, o3 = update_ewma_logical_count(s2, c_new, decay=0.5)
        self.assertEqual(s3.shape, (3, 2))
        self.assertTrue(torch.allclose(o3, c_new))

        with self.assertRaises(ValueError):
            update_ewma_logical_count(None, c1, decay=-0.1)
        with self.assertRaises(ValueError):
            update_ewma_logical_count(None, c1, decay=1.0)


if __name__ == "__main__":
    unittest.main()
