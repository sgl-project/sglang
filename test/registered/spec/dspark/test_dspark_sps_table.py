import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.benchmark.dspark_sps_profiler import build_table_from_summaries
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    DSparkVerifyPlanner,
    HostConfidenceBudgetPlanner,
    compute_verify_token_budget,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsAdditiveCostTable,
    SpsCostTable,
    build_additive_sps_table_from_graph_latencies,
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

    def test_additive_fit_preserves_verify_cost_in_single_bin_sweep(self):
        """A small sweep still prices larger verify budgets higher."""
        # postprocess_round's M: nearly every (bs, frac) cell has its own.
        cells = [
            (bs, bs + int(frac * bs * 7)) for bs in (1, 2, 4) for frac in (0.25, 0.5, 1)
        ]
        summaries = [
            dict(
                batch_size_per_rank=bs,
                batch_tokens=batch_tokens,
                steps_per_sec=1 / (0.01 + 0.001 * bs + 0.0001 * batch_tokens),
            )
            for bs, batch_tokens in cells
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        for bs in (1, 2, 4):
            for budget in (1, 9, 18, 28):
                self.assertAlmostEqual(
                    table.step_time(num_reqs=bs, budget=budget),
                    0.01 + 0.001 * bs + 0.0001 * (bs + budget),
                )

    def test_additive_fit_keeps_one_bin_without_a_budget_sweep(self):
        """One M per batch size leaves the slope and the batch cost tied."""
        summaries = [
            dict(batch_size_per_rank=bs, batch_tokens=8 * bs, steps_per_sec=100 / bs)
            for bs in (1, 2, 3, 4)
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        self.assertEqual(table.m_probes, [0])

    def test_additive_fit_keeps_coarse_bins_for_wide_sweep(self):
        summaries = [
            dict(batch_size_per_rank=bs, batch_tokens=verify_tokens, steps_per_sec=100)
            for bs in (3, 4)
            for verify_tokens in (8, 16, 72, 80)
        ]
        table = build_table_from_summaries(
            summaries=summaries, max_batch_tokens=None, offdiag=True
        )
        self.assertEqual(table.m_probes, [0, 64])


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

    def test_dp_tier_gather_requires_graph_tier_alignment_for_auto_sps_profile(self):
        planner = object.__new__(DSparkVerifyPlanner)
        planner._ragged_verify_mode = RaggedVerifyMode.COMPACT
        planner._dynamic_graph_tier = False
        planner._dp_tier_gather_enabled = True
        planner._align_verify_tokens_to_graph_tier = False
        planner._is_verify_all = True
        planner._budget_planner = HostConfidenceBudgetPlanner(
            sps_table=build_uninitialized_sps_table(max_batch_tokens=64),
            cfg=DSparkScheduleConfig(gamma=7),
            model_runner=SimpleNamespace(),
            relay_lag_steps=0,
        )
        self.assertFalse(planner.needs_auto_sps_profile)

        planner._align_verify_tokens_to_graph_tier = True
        self.assertTrue(planner.needs_auto_sps_profile)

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
        # and install rank 0's (tier_id, latency_s) and draft (bs, latency_s) pairs.
        rank0_payload = (
            [(8, 0.010), (32, 0.020), (64, 0.040)],
            [(1, 0.002), (4, 0.003)],
        )
        broadcast_calls = []

        class _FakeTpGroup:
            rank_in_group = 1
            world_size = 2

            def broadcast_object(self, obj, src=0):
                broadcast_calls.append((obj, src))
                return rank0_payload

        worker = object.__new__(DSparkWorkerV2)
        worker._verify_planner = planner
        worker._simulate_acc_len = -1.0
        worker.verify_num_draft_tokens = 8
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(ragged_tier_latencies_s={})
            )
        )
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(dspark_draft_bs_latencies_s={})
        )

        with patch(
            "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_parallel",
            return_value=SimpleNamespace(tp_group=_FakeTpGroup(), tp_rank=1),
        ):
            worker._maybe_install_auto_profiled_sps_table()

        self.assertEqual(broadcast_calls, [(([], []), 0)])
        self.assertFalse(planner.is_verify_all)
        self.assertIsInstance(planner._budget_planner.sps_table, SpsAdditiveCostTable)
        self.assertAlmostEqual(
            planner._budget_planner.sps_table.step_time(num_reqs=2, budget=30),
            0.023,
            places=6,
        )

    def test_additive_auto_profile_includes_draft_time_in_tier_choice(self):
        cfg = DSparkScheduleConfig(gamma=7)
        survival = torch.full((2, 7), 0.9, dtype=torch.float32)
        target_only = build_sps_table_from_graph_latencies(
            tier_latencies_s={8: 0.001, 16: 0.002},
        )
        with_draft = build_additive_sps_table_from_graph_latencies(
            tier_latencies_s={8: 0.001, 16: 0.002},
            draft_bs_latencies_s={1: 0.0002, 2: 0.00025},
        )
        target_only_decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=target_only,
            cfg=cfg,
        )
        with_draft_decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=with_draft,
            cfg=cfg,
        )
        # Without draft time, tier 8 beats tier 16 (7400 vs 7300 tok/s);
        # with 0.25 ms draft time, verify-all tier 16 wins (~6489 vs 5920 tok/s).
        self.assertEqual(2 + target_only_decision.budget, 8)
        self.assertEqual(2 + with_draft_decision.budget, 16)

    def test_missing_draft_timings_keeps_verify_all_fallback(self):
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

        class _FakeTpGroup:
            rank_in_group = 0
            world_size = 1

            def broadcast_object(self, obj, src=0):
                return obj

        worker = object.__new__(DSparkWorkerV2)
        worker._verify_planner = planner
        worker._simulate_acc_len = -1.0
        worker.verify_num_draft_tokens = 8
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(
                    ragged_tier_latencies_s={8: 0.010, 32: 0.020}
                )
            )
        )
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=None
        )

        with patch(
            "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_parallel",
            return_value=SimpleNamespace(tp_group=_FakeTpGroup(), tp_rank=0),
        ):
            worker._maybe_install_auto_profiled_sps_table()

        self.assertTrue(planner.is_verify_all)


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
