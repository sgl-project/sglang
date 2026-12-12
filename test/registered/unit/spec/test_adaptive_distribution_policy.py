import argparse
import json
import tempfile
import unittest

import msgspec.structs

from sglang.srt.arg_groups.field_order import POSITIONAL_FIELD_ORDER
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_distribution_policy import (
    DistributionAdaptiveSpecPolicy,
    DistributionAdaptiveStepSlot,
    _linear_quantile,
)
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    create_adaptive_spec_policy,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_state(steps: int) -> SpecRuntimeState:
    return SpecRuntimeState(
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
        draft_attn_backend=None,
        cuda_graph_runner=None,
        target_attn_backend=None,
        target_graph_runner=None,
        draft_extend_attn_backend=None,
        cuda_graph_runner_for_draft_extend=None,
    )


class _FakeWorker:
    def __init__(self, initial_steps: int = 5):
        self.speculative_num_steps = initial_steps
        self.applied_steps: list[int] = []

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState:
        return _make_state(speculative_num_steps)

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        self.speculative_num_steps = state.speculative_num_steps
        self.applied_steps.append(state.speculative_num_steps)


class TestDistributionStatsAndValidation(unittest.TestCase):
    def test_linear_quantile_and_rolling_window_bounds(self):
        self.assertEqual(_linear_quantile([4], 0.5), 4.0)
        self.assertEqual(_linear_quantile([0, 1, 5, 5], 0.5), 3.0)
        self.assertAlmostEqual(_linear_quantile([0, 1, 2, 3, 4], 0.25), 1.0)
        self.assertAlmostEqual(_linear_quantile([0, 1, 2, 3, 4], 0.90), 3.6)

        slot = DistributionAdaptiveStepSlot(
            initial_steps=5,
            cfg={
                "candidate_steps": [1, 3, 5, 7],
                "window_batches": 2,
                "warmup_batches": 100,
            },
        )
        self.assertIsNone(slot.get_distribution_stats())

        slot.update([0, 0, 5, 5])
        slot.update([1, 1, 5, 5])
        slot.update([-2, 5, 5, 5])  # Evicts first batch; negative clamped to 0.
        stats = slot.get_distribution_stats()
        self.assertIsNotNone(stats)
        # Active window has [1, 1, 5, 5] + [0, 5, 5, 5] => sorted [0, 1, 1, 5, 5, 5, 5, 5]
        self.assertEqual(stats.sample_count, 8)
        self.assertAlmostEqual(stats.mean, 27 / 8)
        self.assertAlmostEqual(stats.p50, 5.0)
        self.assertAlmostEqual(stats.p90, 5.0)
        # Samples wasting >= 75% of 5 drafts are <= 1: [0, 1, 1] -> 3 / 8
        self.assertAlmostEqual(stats.tail_waste_ratio, 3 / 8)
        self.assertAlmostEqual(stats.wasted_draft_ratio, (40 - 27) / 40)

    def test_empty_batches_do_not_consume_warmup_or_modify_window(self):
        slot = DistributionAdaptiveStepSlot(
            initial_steps=5,
            cfg={
                "candidate_steps": [1, 3, 5],
                "warmup_batches": 1,
                "update_interval": 1,
            },
        )
        self.assertFalse(slot.update([]))
        self.assertIsNone(slot.get_distribution_stats())
        self.assertFalse(slot.update([0, 0]))  # Consumes warmup batch 1
        self.assertEqual(slot.current_steps, 5)
        self.assertTrue(slot.update([0, 0]))  # Recompute triggers drop
        self.assertEqual(slot.current_steps, 1)

    def test_invalid_distribution_config_raises(self):
        base = {"candidate_steps": [1, 3, 5]}
        invalid_overrides = [
            {"window_batches": 0},
            {"window_batches": True},
            {"target_quantile": -0.1},
            {"target_quantile": 1.1},
            {"target_quantile": float("nan")},
            {"tail_waste_threshold": 0.0},
            {"max_tail_waste_ratio": 0.0},
            {"max_tail_waste_ratio": 0.3, "max_upshift_tail_waste_ratio": 0.5},
            {"tail_waste_cooldown_updates": -1},
            {"update_interval": 0},
            {"warmup_batches": -1},
            {"ceiling_coeff": -1.0},
        ]
        for override in invalid_overrides:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    DistributionAdaptiveStepSlot(3, {**base, **override})


class TestDistributionAdaptiveStepSlot(unittest.TestCase):
    def test_warmup_interval_hysteresis_and_ceiling(self):
        slot = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={
                "candidate_steps": [1, 3, 7],
                "warmup_batches": 1,
                "update_interval": 2,
                "up_hysteresis": 0.75,
                "down_hysteresis": -0.75,
                "window_batches": 1,
            },
        )
        self.assertFalse(slot.update([3, 3]))  # warmup
        self.assertFalse(slot.update([3, 3]))  # interval 1/2
        # rise_threshold = 3 - 0.5 + 0.75 = 3.25 -> 3.0 does not upshift
        self.assertFalse(slot.update([3, 3]))
        self.assertEqual(slot.current_steps, 3)

        self.assertFalse(slot.update([4, 4]))  # interval 1/2
        self.assertTrue(slot.update([4, 4]))  # 4.0 > 3.25 -> upshift to 7
        self.assertEqual(slot.current_steps, 7)
        # Window cleared on switch
        self.assertIsNone(slot.get_distribution_stats())

        # drop_threshold = 3 - 0.5 - 0.75 = 1.75 -> 2.0 stays at 7 (waste=5/7=0.714<0.75)
        self.assertFalse(slot.update([2, 2]))
        self.assertFalse(slot.update([2, 2]))
        self.assertEqual(slot.current_steps, 7)

        # Ceiling coeff caps downward even if drop_threshold alone would hold
        capped = DistributionAdaptiveStepSlot(
            initial_steps=7,
            cfg={
                "candidate_steps": [1, 3, 7],
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -3.0,
                "ceiling_coeff": 1.0,
                "max_tail_waste_ratio": 1.0,
            },
        )
        self.assertTrue(capped.update([2, 2]))
        self.assertEqual(capped.current_steps, 1)

    def test_hard_majority_mixed_batch_downshifts_where_ema_stays_stuck(self):
        # 60% hard (accept <= 1), 40% easy (accept up to 7): mean at K=5 is 2.50 > 2.25.
        true_accepts = [0, 1, 1, 1, 1, 1, 7, 7, 7, 7]
        cfg = {
            "candidate_steps": [1, 3, 5, 7],
            "ema_alpha": 0.5,
            "warmup_batches": 0,
            "update_interval": 1,
            "down_hysteresis": -0.25,
            "up_hysteresis": 0.0,
        }
        ema_slot = AdaptiveStepSlot(initial_steps=5, cfg=cfg)
        dist_slot = DistributionAdaptiveStepSlot(initial_steps=5, cfg=cfg)

        for _ in range(20):
            ema_slot.update([min(v, ema_slot.current_steps) for v in true_accepts])
            dist_slot.update([min(v, dist_slot.current_steps) for v in true_accepts])

        # Batch-mean EMA remains stuck at K=5; distribution policy drops to K=3.
        self.assertEqual(ema_slot.current_steps, 5)
        self.assertEqual(dist_slot.current_steps, 3)

    def test_easy_majority_mixed_batch_upshifts_where_ema_stays_stuck(self):
        # 80% easy (accept=7), 20% hard (accept=0): mean at K=5 is 4.0 <= 4.5.
        true_accepts = [0, 0, 7, 7, 7, 7, 7, 7, 7, 7]
        cfg = {
            "candidate_steps": [1, 3, 5, 7],
            "ema_alpha": 0.5,
            "warmup_batches": 0,
            "update_interval": 1,
            "up_hysteresis": 0.0,
        }
        ema_slot = AdaptiveStepSlot(initial_steps=5, cfg=cfg)
        dist_slot = DistributionAdaptiveStepSlot(initial_steps=5, cfg=cfg)

        for _ in range(20):
            ema_slot.update([min(v, ema_slot.current_steps) for v in true_accepts])
            dist_slot.update([min(v, dist_slot.current_steps) for v in true_accepts])

        self.assertEqual(ema_slot.current_steps, 5)
        self.assertEqual(dist_slot.current_steps, 7)

    def test_bimodal_50_50_tail_waste_guard_downshifts_without_oscillation(self):
        # 50% zero-accept + 50% full-accept: p50=2.5 at K=5, but 50% waste 100%.
        true_accepts = [0, 0, 0, 0, 7, 7, 7, 7]
        slot = DistributionAdaptiveStepSlot(
            initial_steps=7,
            cfg={
                "candidate_steps": [1, 3, 5, 7],
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.25,
                "window_batches": 4,
            },
        )
        history = []
        for _ in range(30):
            slot.update([min(v, slot.current_steps) for v in true_accepts])
            history.append(slot.current_steps)

        # Monotonically steps down 7 -> 5 -> 3 -> 1 and remains stable at 1.
        self.assertEqual(history[:4], [5, 3, 1, 1])
        self.assertTrue(all(step == 1 for step in history[2:]))

    def test_tail_waste_cooldown_limits_chatter_on_boundary(self):
        # Adversarial threshold (0.60) where a=1 at K=3 triggers waste downshift to K=1,
        # while at K=1 a=1 wants to upshift; cooldown holds off immediate bouncing.
        true_accepts = [0, 1, 1, 1, 1, 1, 7, 7, 7, 7]
        slot = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={
                "candidate_steps": [1, 3],
                "warmup_batches": 0,
                "update_interval": 1,
                "tail_waste_threshold": 0.60,
                "max_tail_waste_ratio": 0.50,
                "tail_waste_cooldown_updates": 2,
                "window_batches": 1,
            },
        )
        steps = []
        for _ in range(5):
            slot.update([min(v, slot.current_steps) for v in true_accepts])
            steps.append(slot.current_steps)
        # Drop 3->1 on batch 1, hold K=1 during 2 cooldown intervals, then probe 3.
        self.assertEqual(steps, [1, 1, 1, 3, 1])

    def test_homogeneous_workloads_match_ema_decisions(self):
        cfg = {
            "candidate_steps": [1, 3, 5, 7],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
            "window_batches": 1,
        }
        for true_val in (0, 2, 4, 7):
            with self.subTest(true_val=true_val):
                ema = AdaptiveStepSlot(initial_steps=3, cfg=cfg)
                dist = DistributionAdaptiveStepSlot(initial_steps=3, cfg=cfg)
                for _ in range(10):
                    ema.update([min(true_val, ema.current_steps)] * 4)
                    dist.update([min(true_val, dist.current_steps)] * 4)
                self.assertEqual(dist.current_steps, ema.current_steps)

    def test_zero_step_drop_probe_and_single_candidate_slots(self):
        slot = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={
                "candidate_steps": [0, 3],
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
            },
        )
        self.assertTrue(slot.update([0, 0, 0, 0]))
        self.assertEqual(slot.current_steps, 0)
        # Nospec interval ignores zero samples and probes smallest positive step (3).
        self.assertTrue(slot.update([0, 0, 0, 0]))
        self.assertEqual(slot.current_steps, 3)

        locked_zero = DistributionAdaptiveStepSlot(
            initial_steps=0,
            cfg={"candidate_steps": [0], "warmup_batches": 0, "update_interval": 1},
        )
        self.assertFalse(locked_zero.update([0, 0]))
        self.assertEqual(locked_zero.current_steps, 0)

    def test_zero_upshift_tail_waste_guard_and_default_clamping(self):
        # max_upshift_tail_waste_ratio=0.0 blocks upshift when any request wastes heavily,
        # but allows upshift when tail_waste_ratio == 0.0.
        strict = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={
                "candidate_steps": [1, 3, 7],
                "warmup_batches": 0,
                "update_interval": 1,
                "window_batches": 1,
                "max_upshift_tail_waste_ratio": 0.0,
            },
        )
        self.assertFalse(strict.update([0, 3, 3, 3, 3]))
        self.assertEqual(strict.current_steps, 3)
        self.assertTrue(strict.update([3, 3, 3, 3, 3]))
        self.assertEqual(strict.current_steps, 7)

        # Lowering max_tail_waste_ratio below 0.25 clamps default upshift guard cleanly.
        tight = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={"candidate_steps": [1, 3, 7], "max_tail_waste_ratio": 0.20},
        )
        self.assertAlmostEqual(tight.max_upshift_tail_waste_ratio, 0.20)

    def test_quantile_downshift_with_high_tail_waste_engages_cooldown_and_blocks_30pct_ping_pong(
        self,
    ):
        # Regression from live A100 EAGLE3 mixed-workload trace:
        # 1) A quantile-driven drop (q=0.0) that also has tail_waste=0.60 >= 0.45 must
        #    engage tail_waste_cooldown_updates (not skip cooldown).
        slot = DistributionAdaptiveStepSlot(
            initial_steps=3,
            cfg={
                "candidate_steps": [1, 3, 5, 7],
                "warmup_batches": 0,
                "update_interval": 1,
                "window_batches": 1,
                "tail_waste_cooldown_updates": 2,
            },
        )
        self.assertTrue(slot.update([0, 0, 0, 1, 1]))  # q=0.0, tail_waste=0.60 -> 3->1
        self.assertEqual(slot.current_steps, 1)
        # Even with 0% waste ([1,1,1,1,1]), cooldown holds K=1 for 2 update intervals.
        self.assertFalse(slot.update([1, 1, 1, 1, 1]))
        self.assertFalse(slot.update([1, 1, 1, 1, 1]))
        self.assertTrue(slot.update([1, 1, 1, 1, 1]))
        self.assertEqual(slot.current_steps, 3)

        # 2) At K=1, 30% zero-accept requests (tail_waste=0.30 > default 0.25) must NOT
        #    upshift into K=3 (which would bounce right back at ~80% waste).
        steady = DistributionAdaptiveStepSlot(
            initial_steps=1,
            cfg={
                "candidate_steps": [1, 3, 5, 7],
                "warmup_batches": 0,
                "update_interval": 1,
                "window_batches": 2,
            },
        )
        for _ in range(10):
            self.assertFalse(steady.update([0, 0, 0, 1, 1, 1, 1, 1, 1, 1]))
            self.assertEqual(steady.current_steps, 1)


class TestDistributionPolicyRoutingControllerAndCLI(unittest.TestCase):
    def test_bs_routing_isolation_and_per_slot_overrides(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "policy": "distribution",
                    "target_quantile": 0.5,
                    "warmup_batches": 100,
                    "1": {"candidate_steps": [1, 3, 5, 7]},
                    "8": {
                        "candidate_steps": [0, 1, 3],
                        "target_quantile": 0.25,
                        "max_tail_waste_ratio": 0.35,
                    },
                },
                f,
            )
            f.flush()
            policy = DistributionAdaptiveSpecPolicy(initial_steps=3, cfg_path=f.name)
        self.assertAlmostEqual(policy._slots[1].target_quantile, 0.5)
        self.assertAlmostEqual(policy._slots[8].target_quantile, 0.25)
        self.assertAlmostEqual(policy._slots[8].max_tail_waste_ratio, 0.35)

        policy.on_verify_complete([0, 3, 3, 3], batch_size=2)
        self.assertIsNotNone(policy.get_distribution_stats(batch_size=2))
        self.assertIsNone(policy.get_distribution_stats(batch_size=8))

    def test_bs_routing_and_cuda_graph_bs_pruning(self):
        policy = DistributionAdaptiveSpecPolicy(initial_steps=3)
        self.assertEqual(policy.candidate_steps, [0, 1, 3, 5, 7])
        policy.set_cuda_graph_bs([4, 8, 16, 32])
        self.assertEqual(policy.cuda_graph_bs_for_step(5), [4])
        self.assertEqual(policy.cuda_graph_bs_for_step(3), [4, 8, 16])
        self.assertEqual(policy.cuda_graph_bs_for_step(1), [4, 8, 16, 32])

        # bs=5 pads to graph BS 8 -> slot "8" ([0, 1, 3])
        self.assertEqual(policy.get_steps_for_batch(5), 3)
        self.assertEqual(policy.get_steps_for_batch(64), 0)

    def test_adaptive_controller_integration_on_mixed_batches(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "policy": "distribution",
                    "warmup_batches": 0,
                    "update_interval": 1,
                    "1": {"candidate_steps": [1, 3, 5, 7]},
                },
                f,
            )
            f.flush()
            policy = create_adaptive_spec_policy(initial_steps=5, cfg_path=f.name)
        self.assertIsInstance(policy, DistributionAdaptiveSpecPolicy)

        worker = _FakeWorker(initial_steps=5)
        controller = AdaptiveController(worker, policy)
        controller.init_states(cuda_graph_bs=[1, 4, 8])
        self.assertEqual(worker.applied_steps, [5])

        # Mixed batch with 60% hard (accept <= 1) and 40% easy (accept 5): drops 5 -> 3
        controller.on_verify_complete([0, 1, 1, 1, 1, 1, 5, 5, 5, 5], batch_size=4)
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(worker.applied_steps, [5, 3])

    def test_factory_policy_selection_and_cli_precedence(self):
        self.assertIsInstance(
            create_adaptive_spec_policy(initial_steps=3), AdaptiveSpeculativeParams
        )
        self.assertNotIsInstance(
            create_adaptive_spec_policy(initial_steps=3), DistributionAdaptiveSpecPolicy
        )
        self.assertIsInstance(
            create_adaptive_spec_policy(initial_steps=3, policy="distribution"),
            DistributionAdaptiveSpecPolicy,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"policy": "distribution", "1": {"candidate_steps": [1, 3]}}, f)
            f.flush()
            self.assertIsInstance(
                create_adaptive_spec_policy(initial_steps=3, cfg_path=f.name),
                DistributionAdaptiveSpecPolicy,
            )
            # Explicit CLI policy="ema" overrides config JSON "policy": "distribution".
            overridden = create_adaptive_spec_policy(
                initial_steps=3, cfg_path=f.name, policy="ema"
            )
            self.assertNotIsInstance(overridden, DistributionAdaptiveSpecPolicy)

        with self.assertRaises(ValueError):
            create_adaptive_spec_policy(initial_steps=3, policy="unknown")

        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"policy": "bogus", "1": {"candidate_steps": [1, 3]}}, f)
            f.flush()
            with self.assertRaises(ValueError):
                create_adaptive_spec_policy(initial_steps=3, cfg_path=f.name)

    def test_server_args_cli_wiring_and_field_order(self):
        self.assertEqual(
            tuple(field.name for field in msgspec.structs.fields(ServerArgs)),
            POSITIONAL_FIELD_ORDER,
        )
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        default_args = parser.parse_args(["--model-path", "dummy"])
        self.assertIsNone(default_args.speculative_adaptive_policy)

        dist_args = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--speculative-adaptive",
                "--speculative-adaptive-policy",
                "distribution",
            ]
        )
        self.assertTrue(dist_args.speculative_adaptive)
        self.assertEqual(dist_args.speculative_adaptive_policy, "distribution")

        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["--model-path", "dummy", "--speculative-adaptive-policy", "invalid"]
            )


if __name__ == "__main__":
    unittest.main()
