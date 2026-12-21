import itertools
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.eplb import eplb_algorithms
from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm, deepseek, elasticity_aware
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
)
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

    def test_elastic_ep_shrink_slices_active_ranks_cpu_without_gpu_sync(self):
        # Elastic EP shrink from max_ep_size=8 -> effective_ep_size=4, with
        # rank 2 faulted inside [:4] and mixed bits in retired slots [4:8].
        active_ranks_cpu = torch.tensor([1, 1, 0, 1, 1, 0, 1, 0], dtype=torch.int32)

        class _NoGpuSyncState:
            def __init__(self, cpu_ranks: torch.Tensor):
                self.active_ranks_cpu = cpu_ranks

            @property
            def active_ranks(self):
                raise AssertionError(
                    "must prefer state.active_ranks_cpu without GPU->CPU sync"
                )

        fake_state = _NoGpuSyncState(active_ranks_cpu)
        rng = torch.Generator().manual_seed(202604)
        w1 = torch.rand(2, 8, generator=rng) + 0.2
        w2 = w1 * (1.0 + 0.2 * torch.randn(2, 8, generator=rng)).clamp(min=0.1)

        old_p2l, _, _ = elasticity_aware.rebalance_experts(
            weight=w1,
            num_replicas=16,
            num_groups=1,
            num_nodes=1,
            num_gpus=4,
            enable_hierarchical=False,
            active_ranks=active_ranks_cpu[:4].bool(),
        )

        fake_exec = SimpleNamespace(
            moe=SimpleNamespace(
                ep_num_redundant_experts=24,
                is_ep_offset_joiner=False,
                eplb_algorithm="elasticity_aware",
                ep_dispatch_algorithm="dynamic",
            )
        )
        fake_parallel = SimpleNamespace(
            ep_size=4,
            elastic_ep_initial_size=8,
            max_ep_size=8,
            nnodes=1,
            ep_join_rank_offset=0,
            tp_size=4,
        )
        fake_device = SimpleNamespace(device=torch.device("cpu"))
        fake_mc_loc = ModelConfigForExpertLocation(
            num_layers=2, num_logical_experts=8, num_groups=1
        )

        def _fake_rebalance(
            *,
            tokens_per_expert,
            num_physical_experts,
            num_local_physical_experts,
            num_groups,
            num_nodes,
            algorithm,
        ):
            return elasticity_aware.rebalance_experts(
                weight=tokens_per_expert.sum(dim=0),
                num_replicas=num_physical_experts,
                num_groups=num_groups,
                num_nodes=num_nodes,
                num_gpus=num_physical_experts // num_local_physical_experts,
                enable_hierarchical=False,
                active_ranks=active_ranks_cpu[:4].bool(),
            )

        with (
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=fake_state,
            ),
            mock.patch(
                "sglang.srt.eplb.expert_location.get_device",
                return_value=fake_device,
            ),
            mock.patch(
                "sglang.srt.eplb.expert_location.get_exec",
                return_value=fake_exec,
            ),
            mock.patch(
                "sglang.srt.eplb.expert_location.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch(
                "sglang.srt.eplb.expert_location.ModelConfigForExpertLocation.from_model_config",
                return_value=fake_mc_loc,
            ),
            mock.patch.object(
                eplb_algorithms, "rebalance_experts", side_effect=_fake_rebalance
            ),
        ):
            metadata = ExpertLocationMetadata.init_by_eplb(
                model_config=SimpleNamespace(),
                logical_count=w2,
                use_flat_topology=True,
                previous_physical_to_logical_map=old_p2l,
                enable_locality_matching=True,
            )

            # EPLBManager helper also slices [:num_gpus] from active_ranks_cpu.
            sliced = EPLBManager._active_ranks_for_algorithm(
                EplbAlgorithm.elasticity_aware, num_gpus=4
            )

        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.ep_size, 4)
        self.assertEqual(metadata.physical_to_logical_map.shape, (2, 16))
        self.assertEqual(metadata.logical_to_all_physical_map.shape, (2, 8, 32))
        # Inactive rank 2 (physical slots 8..11) remains untouched zeros and
        # never appears in logical_to_all_physical_map.
        self.assertEqual(
            metadata.physical_to_logical_map[:, 8:12].tolist(),
            [[0, 0, 0, 0], [0, 0, 0, 0]],
        )
        valid_ids = [
            x
            for x in metadata.logical_to_all_physical_map.flatten().tolist()
            if x != -1
        ]
        self.assertTrue(all(not (8 <= pid < 12) for pid in valid_ids))
        self.assertEqual(sliced, [True, True, False, True])

        # Fallback to state.active_ranks when active_ranks_cpu is None still slices.
        fallback_state = SimpleNamespace(
            active_ranks_cpu=None,
            active_ranks=active_ranks_cpu,
        )
        with mock.patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=fallback_state,
        ):
            fallback_sliced = EPLBManager._active_ranks_for_algorithm(
                EplbAlgorithm.elasticity_aware, num_gpus=4
            )
        self.assertEqual(fallback_sliced, [True, True, False, True])

    def test_post_scale_rebalance_bypasses_hysteresis_gate(self):
        fake_recorder = SimpleNamespace(
            recording=True,
            start_record=mock.MagicMock(),
            dump_record=mock.MagicMock(
                return_value={
                    "logical_count": torch.tensor(
                        [
                            [
                                [5.0, 5.0, 5.0, 5.0],
                                [10.0, 10.0, 0.0, 0.0],
                            ]
                        ],
                        dtype=torch.float32,
                    ),
                    "average_utilization_rate_over_window": 0.5,
                }
            ),
        )
        fake_exec = SimpleNamespace(
            moe=SimpleNamespace(
                eplb_rebalance_layers_per_chunk=None,
                eplb_rebalance_num_iterations=10,
                expert_distribution_recorder_buffer_size=5,
                eplb_algorithm="deepseek",
                eplb_min_rebalancing_utilization_threshold=1.0,
            )
        )
        fake_model = SimpleNamespace(
            routed_experts_weights_of_layer={0: [], 1: []},
        )

        with (
            mock.patch("sglang.srt.eplb.eplb_manager.get_exec", return_value=fake_exec),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_global_expert_distribution_recorder",
                return_value=fake_recorder,
            ),
        ):
            mgr = EPLBManager(
                model_config=SimpleNamespace(),
                get_model=lambda: fake_model,
                get_expert_location_updater=lambda: None,
                get_expert_backup_client=lambda: None,
                get_weight_updater=lambda: None,
            )

        old_p2l = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
        new_p2l = torch.tensor([[1, 0, 3, 2], [0, 2, 1, 3]], dtype=torch.int64)
        counts = torch.tensor(
            [[[5.0, 5.0, 5.0, 5.0], [10.0, 10.0, 0.0, 0.0]]],
            dtype=torch.float32,
        )
        old_meta = SimpleNamespace(physical_to_logical_map=old_p2l, ep_size=2)
        new_meta = SimpleNamespace(physical_to_logical_map=new_p2l, ep_size=2)

        with (
            mock.patch("sglang.srt.eplb.eplb_manager.get_exec", return_value=fake_exec),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LAYER_MIN_GAIN.get",
                return_value=0.90,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LAYER_TARGET_BALANCEDNESS.get",
                return_value=0.90,
            ),
        ):
            # Normal rebalance skips both layers because min_gain=0.90 > gain (0.0 and 0.5).
            normal_selected = mgr._select_rebalance_layer_ids(
                old_metadata=old_meta,
                new_metadata=new_meta,
                logical_count=counts,
                candidate_layer_ids=[0, 1],
                enable_locality_matching=True,
                is_post_scale_rebalance=False,
            )
            self.assertEqual(normal_selected, [])

            # Post-scale rebalance bypasses hysteresis and returns every candidate layer.
            post_scale_selected = mgr._select_rebalance_layer_ids(
                old_metadata=old_meta,
                new_metadata=new_meta,
                logical_count=counts,
                candidate_layer_ids=[0, 1],
                enable_locality_matching=True,
                is_post_scale_rebalance=True,
            )
            self.assertEqual(post_scale_selected, [0, 1])

        # End-to-end rebalance() with has_scaled=True applies all layers despite high min_gain.
        scaled_state = SimpleNamespace(
            has_scaled=True,
            pending_ep_size=None,
            scale_phase="serving_shrunk",
        )
        update_calls = []

        def _record_update_chunk(meta, layer_ids, init_lplb_solvers, *, flat):
            update_calls.append((list(layer_ids), flat))

        with (
            mock.patch(
                "sglang.srt.eplb.eplb_manager.ElasticEPStateManager.instance",
                return_value=scaled_state,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.ElasticEPStateManager.is_scale_pending",
                return_value=False,
            ),
            mock.patch("sglang.srt.eplb.eplb_manager.get_exec", return_value=fake_exec),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_global_expert_distribution_recorder",
                return_value=fake_recorder,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_global_expert_location_metadata",
                return_value=old_meta,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LAYER_MIN_GAIN.get",
                return_value=0.95,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_EWMA_DECAY.get",
                return_value=0.0,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LOCALITY_MATCHING.get",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.cohort_vote_via_store",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.live_cohort_size",
                return_value=2,
            ),
            mock.patch(
                "torch.get_device_module",
                return_value=SimpleNamespace(synchronize=lambda: None),
            ),
            mock.patch.object(
                mgr, "_compute_expert_location_metadata", return_value=new_meta
            ),
            mock.patch.object(mgr, "_update_chunk", side_effect=_record_update_chunk),
        ):
            list(mgr.rebalance())

        self.assertEqual(update_calls, [([0, 1], True)])

    def test_fault_recovery_bypasses_hysteresis_and_rejects_regressing_layouts(self):
        # 1. Exact 4-GPU fault scenario: GPU 3 failed, experts 3 & 4 have zero
        # healthy replicas on GPUs 0..2 while active GPUs look 100% balanced.
        old_map = torch.tensor([[0, 1, 1, 2, 2, 0, 3, 4]], dtype=torch.int64)
        new_map = torch.tensor([[0, 3, 1, 2, 2, 4, -1, -1]], dtype=torch.int64)
        counts = torch.tensor([[5, 5, 5, 100, 100]], dtype=torch.int64)
        active = [True, True, True, False]

        res = select_layers_for_rebalance(
            old_map,
            new_map,
            counts,
            candidate_layer_ids=[0],
            num_gpus=4,
            min_gain=0.25,
            target_balancedness=0.95,
            active_ranks=active,
        )
        self.assertEqual(res.selected_layer_ids, (0,))
        self.assertEqual(res.skipped_layer_ids, ())
        self.assertEqual(res.recovery_layer_ids, (0,))
        self.assertEqual(res.invalid_new_layer_ids, ())
        self.assertAlmostEqual(res.old_balancedness[0], 1.0)
        self.assertLess(res.new_balancedness[0], 0.95)

        # 2. Zero-load missing experts must STILL trigger mandatory recovery.
        zero_missing_counts = torch.tensor([[5, 5, 5, 0, 0]], dtype=torch.int64)
        res_zero = select_layers_for_rebalance(
            old_map,
            new_map,
            zero_missing_counts,
            candidate_layer_ids=[0],
            num_gpus=4,
            min_gain=0.5,
            target_balancedness=0.5,
            active_ranks=active,
        )
        self.assertEqual(res_zero.selected_layer_ids, (0,))
        self.assertEqual(res_zero.recovery_layer_ids, (0,))

        # 3. Online GPU recovery: GPU 3 comes back online while old_map still has
        # -1 slots on GPU 3; new_map populates GPU 3 -> bypass hysteresis.
        online_all = [True, True, True, True]
        recovered_map = torch.tensor([[0, 3, 1, 2, 2, 4, 3, 4]], dtype=torch.int64)
        res_online = select_layers_for_rebalance(
            new_map,
            recovered_map,
            counts,
            candidate_layer_ids=[0],
            num_gpus=4,
            min_gain=0.99,
            target_balancedness=0.1,
            active_ranks=online_all,
        )
        self.assertEqual(res_online.selected_layer_ids, (0,))
        self.assertEqual(res_online.recovery_layer_ids, (0,))

        # 4. Broken/regressing new_map that drops an active logical expert must be
        # rejected even when balancedness improves.
        complete_old = torch.tensor([[0, 3, 1, 2, 2, 4, -1, -1]], dtype=torch.int64)
        broken_new = torch.tensor([[0, 1, 1, 2, 2, 0, -1, -1]], dtype=torch.int64)
        res_broken = select_layers_for_rebalance(
            complete_old,
            broken_new,
            counts,
            candidate_layer_ids=[0],
            num_gpus=4,
            min_gain=0.0,
            target_balancedness=1.0,
            active_ranks=active,
        )
        self.assertEqual(res_broken.selected_layer_ids, ())
        self.assertEqual(res_broken.invalid_new_layer_ids, (0,))

    def test_sync_selected_layer_ids_broadcasts_rank0_decision(self):
        # Simulate rank 1 having a locally empty selection while rank 0 selected [0, 2];
        # _sync_selected_layer_ids must align every rank to rank 0's mask.
        rank0_mask = torch.tensor([1, 0, 1], dtype=torch.int8)

        def _fake_broadcast(tensor, src=0):
            self.assertEqual(src, 0)
            tensor.copy_(rank0_mask)

        with (
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=4),
            mock.patch("torch.distributed.broadcast", side_effect=_fake_broadcast),
        ):
            synced = EPLBManager._sync_selected_layer_ids(
                [], [0, 1, 2], device=torch.device("cpu")
            )
        self.assertEqual(synced, [0, 2])

    def test_sync_selected_layer_ids_uses_store_under_elastic_ep_and_tp_group_under_pp(
        self,
    ):
        # 1. Elastic EP shrunk to 2 live ranks (WORLD still 4): MUST use a
        # dedicated TCPStore inbox key (distinct from _EXPERT_MAP_INBOX_KEY)
        # over live_cohort_ranks() and NEVER call dist.broadcast on WORLD.
        fake_state = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 1, 0, 0], dtype=torch.int32)
        )
        vote_calls = []

        class _FakeStore:
            def __init__(self):
                self.data = {"sglang_elastic_ep_expert_map_1": b"unread_expert_map"}

            def set(self, key, val):
                self.data[key] = val

            def get(self, key):
                return self.data[key]

            def delete_key(self, key):
                self.data.pop(key, None)

        fake_store = _FakeStore()

        with (
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=fake_state,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.live_cohort_ranks",
                return_value=[0, 1],
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep._store_or_none",
                return_value=fake_store,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.cohort_vote_via_store",
                side_effect=lambda ok, size, tag: (
                    vote_calls.append((ok, size, tag)) or True
                ),
            ),
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=4),
            mock.patch(
                "torch.distributed.broadcast",
                side_effect=AssertionError("must not broadcast on WORLD after shrink"),
            ),
        ):
            # Source rank 0 publishes the layer mask to rank 1's dedicated key.
            with mock.patch("torch.distributed.get_rank", return_value=0):
                src_synced = EPLBManager._sync_selected_layer_ids(
                    [0, 2], [0, 1, 2], device=torch.device("cpu")
                )
            self.assertEqual(src_synced, [0, 2])
            self.assertIn("sglang_eplb_layer_mask_1", fake_store.data)
            # Expert-map inbox key must remain completely untouched.
            self.assertEqual(
                fake_store.data["sglang_elastic_ep_expert_map_1"], b"unread_expert_map"
            )

            # Peer rank 1 reads and deletes its dedicated layer-mask inbox key.
            with mock.patch("torch.distributed.get_rank", return_value=1):
                dst_synced = EPLBManager._sync_selected_layer_ids(
                    [], [0, 1, 2], device=torch.device("cpu")
                )
        self.assertEqual(dst_synced, [0, 2])
        self.assertNotIn("sglang_eplb_layer_mask_1", fake_store.data)
        self.assertEqual(
            fake_store.data["sglang_elastic_ep_expert_map_1"], b"unread_expert_map"
        )
        self.assertEqual(
            vote_calls,
            [
                (True, 2, "eplb_layer_mask_sync"),
                (True, 2, "eplb_layer_mask_sync"),
            ],
        )

        # 2. Elastic EP shrunk to single survivor (WORLD still 4): short-circuits safely.
        with (
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=fake_state,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.live_cohort_ranks",
                return_value=[0],
            ),
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=4),
            mock.patch(
                "torch.distributed.broadcast",
                side_effect=AssertionError("must not broadcast with 1 live rank"),
            ),
        ):
            self.assertEqual(
                EPLBManager._sync_selected_layer_ids(
                    [2], [0, 1, 2], device=torch.device("cpu")
                ),
                [2],
            )

        # 3. Non-Elastic PP stage 1 (tp_group ranks=[4, 5, 6, 7]): broadcasts over
        # tp_group.cpu_group with src=4 (never global src=0 on WORLD).
        cpu_pg = object()
        fake_parallel = SimpleNamespace(
            tp_group=SimpleNamespace(
                world_size=4,
                ranks=[4, 5, 6, 7],
                cpu_group=cpu_pg,
                device_group=object(),
            )
        )
        bcast_calls = []

        def _fake_pp_broadcast(tensor, src=0, group=None):
            bcast_calls.append((src, group, tuple(tensor.shape)))
            tensor.copy_(torch.tensor([0, 1], dtype=torch.int8))

        with (
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch("torch.distributed.broadcast", side_effect=_fake_pp_broadcast),
        ):
            synced_pp = EPLBManager._sync_selected_layer_ids(
                [], [30, 31], device=torch.device("cpu")
            )
        self.assertEqual(synced_pp, [31])
        self.assertEqual(bcast_calls, [(4, cpu_pg, (2,))])

    def test_auto_algorithm_and_none_health_and_active_ranks_validation(self):
        # 1. Under eplb_algorithm="auto" with an active ElasticEPStateManager,
        # _select_rebalance_layer_ids still reads active_ranks and bypasses hysteresis
        # for fault-recovery layers.
        old_meta = SimpleNamespace(
            ep_size=4,
            physical_to_logical_map=torch.tensor(
                [[0, 1, 1, 2, 2, 0, 3, 4]], dtype=torch.int64
            ),
        )
        new_meta = SimpleNamespace(
            ep_size=4,
            physical_to_logical_map=torch.tensor(
                [[0, 3, 1, 2, 2, 4, -1, -1]], dtype=torch.int64
            ),
        )
        counts = torch.tensor([[5, 5, 5, 100, 100]], dtype=torch.int64)
        fake_state = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 1, 1, 0], dtype=torch.int32)
        )
        with (
            mock.patch(
                "sglang.srt.eplb.eplb_manager.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(eplb_algorithm="auto")
                ),
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LAYER_MIN_GAIN.get",
                return_value=0.25,
            ),
            mock.patch(
                "sglang.srt.eplb.eplb_manager.envs.SGLANG_EPLB_LAYER_TARGET_BALANCEDNESS.get",
                return_value=0.95,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=fake_state,
            ),
            mock.patch.object(
                EPLBManager,
                "_sync_selected_layer_ids",
                side_effect=lambda selected, cands, device: selected,
            ),
        ):
            selected = EPLBManager._select_rebalance_layer_ids(
                old_metadata=old_meta,
                new_metadata=new_meta,
                logical_count=counts,
                candidate_layer_ids=[0],
                enable_locality_matching=True,
                is_post_scale_rebalance=False,
            )
        self.assertEqual(selected, [0])

        # 2. healthy_rank_state() returning None must not raise TypeError.
        with (
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.healthy_rank_state",
                return_value=None,
            ),
        ):
            self.assertIsNone(
                EPLBManager._active_ranks_for_algorithm(
                    EplbAlgorithm.elasticity_aware, num_gpus=4
                )
            )

        # 2b. Short active_ranks_cpu (len < num_gpus) must return None instead
        # of propagating a malformed mask into select_layers_for_rebalance.
        with mock.patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=SimpleNamespace(
                active_ranks_cpu=torch.tensor([1, 1, 1, 1], dtype=torch.int32)
            ),
        ):
            self.assertIsNone(EPLBManager._read_active_ranks_from_state(num_gpus=8))

        # 3. Malformed active_ranks length or indivisible num_physical rejected.
        with self.assertRaises(ValueError):
            select_layers_for_rebalance(
                old_meta.physical_to_logical_map,
                new_meta.physical_to_logical_map,
                counts,
                candidate_layer_ids=[0],
                num_gpus=4,
                active_ranks=[True, True],
            )
        with self.assertRaises(ValueError):
            select_layers_for_rebalance(
                torch.tensor([[0, 1, 2]], dtype=torch.int64),
                torch.tensor([[0, 1, 2]], dtype=torch.int64),
                torch.tensor([[1, 1, 1]], dtype=torch.int64),
                candidate_layer_ids=[0],
                num_gpus=2,
            )


if __name__ == "__main__":
    unittest.main()
