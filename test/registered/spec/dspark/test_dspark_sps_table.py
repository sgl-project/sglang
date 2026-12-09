import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    DSparkVerifyPlanner,
    HostConfidenceBudgetPlanner,
    compute_verify_token_budget,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsCostTable,
    build_sps_table_from_graph_latencies,
    build_uninitialized_sps_table,
    is_uninitialized_sps_table,
    load_sps_table_from_path,
    profile_sps_table,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, round_up_grid
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_table() -> SpsCostTable:
    return SpsCostTable(
        sample_batch_tokens=[8, 16, 32, 64],
        sample_steps_per_sec=[1000.0, 950.0, 500.0, 480.0],
        max_batch_tokens=128,
    )


class TestLoadSpsTableFromPath(CustomTestCase):
    def test_load_from_path_round_trips_table_and_lookup(self):
        table = _make_table()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sps.json"
            path.write_text(table.to_json(), encoding="utf-8")
            loaded = load_sps_table_from_path(str(path))
        self.assertEqual(loaded.sample_batch_tokens, table.sample_batch_tokens)
        self.assertEqual(loaded.sample_steps_per_sec, table.sample_steps_per_sec)
        self.assertEqual(loaded.max_batch_tokens, table.max_batch_tokens)
        for batch_tokens in (1, 8, 31, 64, 200):
            self.assertEqual(loaded.lookup(batch_tokens), table.lookup(batch_tokens))


class TestProfileSpsTable(CustomTestCase):
    def test_profile_sorts_out_of_order_probes(self):
        table = profile_sps_table(
            probes=[(32, 500.0), (8, 1000.0), (16, 950.0)],
        )
        self.assertEqual(table.sample_batch_tokens, [8, 16, 32])
        self.assertEqual(table.sample_steps_per_sec, [1000.0, 950.0, 500.0])


class TestBuildSpsTableFromGraphLatencies(CustomTestCase):
    def test_aligns_floor_lookup_to_round_up_graph_tiers(self):
        tiers = [8, 16, 32, 64]
        tier_latencies_s = {8: 0.010, 16: 0.012, 32: 0.018, 64: 0.030}
        table = build_sps_table_from_graph_latencies(
            tier_latencies_s=tier_latencies_s,
            max_batch_tokens=128,
        )
        self.assertFalse(is_uninitialized_sps_table(table))
        self.assertEqual(table.sample_batch_tokens, [1, 9, 17, 33])
        self.assertEqual(table.max_batch_tokens, 128)
        for num_tokens in range(1, 65):
            expected_tier = round_up_grid(num_tokens, tiers)
            self.assertAlmostEqual(
                table.lookup(num_tokens),
                1.0 / tier_latencies_s[expected_tier],
                places=6,
            )

    def test_enforces_non_decreasing_latency_envelope_and_draft_offset(self):
        table = build_sps_table_from_graph_latencies(
            tier_latencies_s={8: 0.012, 16: 0.011, 32: 0.020},
            draft_latency_s=0.002,
        )
        # Tier 16 is clamped to >= tier 8 (0.012s), plus 0.002s draft offset.
        self.assertAlmostEqual(table.lookup(8), 1.0 / 0.014, places=6)
        self.assertAlmostEqual(table.lookup(16), 1.0 / 0.014, places=6)
        self.assertAlmostEqual(table.lookup(32), 1.0 / 0.022, places=6)

    def test_auto_profiled_table_trims_low_confidence_tail_at_tier_boundary(self):
        cfg = DSparkScheduleConfig(gamma=7)
        # 8 requests * 8 tokens = 64 max tokens; only first 2 drafts have high
        # survival probability, the rest decay sharply.
        survival = torch.tensor(
            [[0.95, 0.90, 0.20, 0.10, 0.05, 0.02, 0.01, 0.005]] * 8,
            dtype=torch.float32,
        )
        flat_table = build_uninitialized_sps_table(max_batch_tokens=64)
        flat_decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=flat_table,
            cfg=cfg,
        )
        auto_table = build_sps_table_from_graph_latencies(
            tier_latencies_s={8: 0.010, 16: 0.011, 32: 0.015, 64: 0.032},
        )
        auto_decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=auto_table,
            cfg=cfg,
        )
        # Flat table verifies all drafts; auto-profiled table trims to a smaller
        # CUDA graph tier (num_reqs + budget == 32).
        self.assertGreater(flat_decision.budget, auto_decision.budget)
        self.assertEqual(8 + auto_decision.budget, 32)

    def test_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_sps_table_from_graph_latencies(tier_latencies_s={})
        with self.assertRaises(ValueError):
            build_sps_table_from_graph_latencies(tier_latencies_s={0: 0.01})
        with self.assertRaises(ValueError):
            build_sps_table_from_graph_latencies(tier_latencies_s={8: 0.0})
        with self.assertRaises(ValueError):
            build_sps_table_from_graph_latencies(
                tier_latencies_s={8: 0.01}, draft_latency_s=-0.001
            )

    def test_planner_install_sps_table_clears_verify_all_and_cache(self):
        planner = object.__new__(DSparkVerifyPlanner)
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner._dynamic_graph_tier = True
        planner._dp_tier_gather_enabled = False
        planner._is_verify_all = True
        planner._uniform_layout_cache = {(8, None): object()}
        planner._budget_planner = HostConfidenceBudgetPlanner(
            sps_table=build_uninitialized_sps_table(max_batch_tokens=64),
            cfg=DSparkScheduleConfig(gamma=7),
            model_runner=SimpleNamespace(),
            relay_lag_steps=0,
        )
        self.assertTrue(planner.is_verify_all)
        self.assertTrue(planner.needs_auto_sps_profile)

        auto_table = build_sps_table_from_graph_latencies(
            tier_latencies_s={8: 0.010, 32: 0.020, 64: 0.040},
        )
        planner.install_sps_table(auto_table)
        self.assertFalse(planner.is_verify_all)
        self.assertFalse(planner.needs_auto_sps_profile)
        self.assertEqual(planner._uniform_layout_cache, {})
        self.assertIs(planner._budget_planner.sps_table, auto_table)

    def test_pinned_graph_tier_disables_auto_sps_profile(self):
        planner = object.__new__(DSparkVerifyPlanner)
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner._dynamic_graph_tier = False
        planner._dp_tier_gather_enabled = False
        planner._is_verify_all = True
        planner._budget_planner = HostConfidenceBudgetPlanner(
            sps_table=build_uninitialized_sps_table(max_batch_tokens=64),
            cfg=DSparkScheduleConfig(gamma=7),
            model_runner=SimpleNamespace(),
            relay_lag_steps=0,
        )
        self.assertTrue(planner.is_verify_all)
        self.assertFalse(planner.needs_auto_sps_profile)

    def test_worker_broadcasts_tier_ids_and_timings_from_rank0(self):
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            DSparkWorkerV2,
        )

        planner = object.__new__(DSparkVerifyPlanner)
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner._dynamic_graph_tier = True
        planner._dp_tier_gather_enabled = False
        planner._is_verify_all = True
        planner._uniform_layout_cache = {}
        planner._budget_planner = HostConfidenceBudgetPlanner(
            sps_table=build_uninitialized_sps_table(max_batch_tokens=64),
            cfg=DSparkScheduleConfig(gamma=7),
            model_runner=SimpleNamespace(),
            relay_lag_steps=0,
        )

        # Simulate a non-zero rank whose local runner dropped all tiers
        # (e.g. zero-duration samples): it must still enter broadcast_object
        # and install rank 0's (tier_id, latency_s) pairs.
        rank0_items = [(8, 0.010), (32, 0.020), (64, 0.040)]
        broadcast_calls = []

        class _FakeTpGroup:
            rank_in_group = 1
            world_size = 2

            def broadcast_object(self, obj, src=0):
                broadcast_calls.append((obj, src))
                return rank0_items

        worker = object.__new__(DSparkWorkerV2)
        worker._verify_planner = planner
        worker._simulate_acc_len = -1.0
        worker.verify_num_draft_tokens = 8
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(ragged_tier_latencies_s={})
            )
        )

        with (
            patch(
                "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_parallel",
                return_value=SimpleNamespace(tp_group=_FakeTpGroup(), tp_rank=1),
            ),
            patch(
                "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_schedule",
                return_value=SimpleNamespace(max_running_requests=8),
            ),
        ):
            worker._maybe_install_auto_profiled_sps_table()

        self.assertEqual(broadcast_calls, [([], 0)])
        self.assertFalse(planner.is_verify_all)
        self.assertEqual(
            planner._budget_planner.sps_table.sample_batch_tokens, [1, 9, 33]
        )
        self.assertAlmostEqual(
            planner._budget_planner.sps_table.lookup(32), 50.0, places=6
        )


    def test_non_dspark_algorithm_disables_auto_sps_profile(self):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        planner = object.__new__(DSparkVerifyPlanner)
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner._dynamic_graph_tier = True
        planner._dp_tier_gather_enabled = False
        planner._is_verify_all = True
        planner._budget_planner = HostConfidenceBudgetPlanner(
            sps_table=build_uninitialized_sps_table(max_batch_tokens=64),
            cfg=DSparkScheduleConfig(gamma=7),
            model_runner=SimpleNamespace(),
            relay_lag_steps=0,
        )
        planner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_dspark=lambda: False)
        )
        self.assertFalse(planner.needs_auto_sps_profile)

        planner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True)
        )
        self.assertTrue(planner.needs_auto_sps_profile)

        runner = object.__new__(DecodeCudaGraphRunner)
        runner.ragged_verify_mode = True
        runner._pending_ragged_profile_tiers = {}
        runner.model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_dspark=lambda: False)
        )
        with (
            patch(
                "sglang.srt.model_executor.runner.decode_cuda_graph_runner.is_cuda_alike",
                return_value=True,
            ),
            patch(
                "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_spec",
                return_value=SimpleNamespace(speculative_dspark_sps_table_path=None),
            ),
        ):
            self.assertFalse(
                runner._should_profile_ragged_tier(num_tokens=32, variant_label=None)
            )
            runner.model_runner = SimpleNamespace(
                spec_algorithm=SimpleNamespace(is_dspark=lambda: True)
            )
            self.assertTrue(
                runner._should_profile_ragged_tier(num_tokens=32, variant_label=None)
            )


if __name__ == "__main__":
    unittest.main()
