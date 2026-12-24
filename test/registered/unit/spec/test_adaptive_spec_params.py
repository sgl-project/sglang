import json
import tempfile
import unittest

from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    AdaptiveStepSlot,
    resolve_candidate_steps_from_config,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")


class TestAdaptiveStepSlot(CustomTestCase):
    def _make_params_from_config(self, initial_steps: int, config: dict):
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=config)

    def test_initial_steps_snaps_to_middle_when_missing(self):
        params = self._make_params_from_config(2, {"candidate_steps": [1, 3, 7]})

        self.assertEqual(params.candidate_steps, [1, 3, 7])
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

    def test_update_respects_warmup_and_interval(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 2,
            },
        )

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_empty_batches_do_not_consume_warmup_or_shift_steps(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 1,
                "update_interval": 1,
            },
        )

        self.assertFalse(params.update([]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.0)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_update_scales_up_across_candidates(self):
        params = self._make_params_from_config(
            1,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_update_can_scale_down_across_candidates_in_one_recompute(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)

    def test_exact_rise_threshold_does_not_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
            },
        )

        self.assertFalse(params.update([2, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 2.5)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 7)

    def test_exact_drop_threshold_does_downshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
                "up_hysteresis": 0.5,
            },
        )

        self.assertTrue(params.update([0, 1]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.5)

    def test_hysteresis_can_prevent_premature_upshift(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.75,
            },
        )

        self.assertFalse(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)

    def test_down_hysteresis_can_prevent_premature_downshift(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": -0.75,
            },
        )

        self.assertFalse(params.update([2, 2]))
        self.assertEqual(params.current_steps, 7)

        self.assertTrue(params.update([1, 1]))
        self.assertEqual(params.current_steps, 3)

    def test_multi_batch_sequence_can_ramp_up_then_back_down(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 0.5,
                "warmup_batches": 0,
                "update_interval": 1,
                "up_hysteresis": 0.0,
                "down_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([4, 4]))
        self.assertEqual(params.current_steps, 7)
        self.assertEqual(params.ema_accept_len, 3.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 1.5)

        self.assertFalse(params.update([0, 0]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.75)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 1)
        self.assertEqual(params.ema_accept_len, 0.375)

    def test_zero_step_mixed_slot_drops_probes_and_rechecks(self):
        params = self._make_params_from_config(
            3,
            {
                "candidate_steps": [0, 3],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "down_hysteresis": 0.0,
            },
        )

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([3, 3]))
        self.assertEqual(params.current_steps, 3)
        self.assertEqual(params.ema_accept_len, 0.0)

        self.assertTrue(params.update([0, 0]))
        self.assertEqual(params.current_steps, 0)
        self.assertEqual(params.ema_accept_len, 0.0)

    def test_ceiling_coeff_caps_steps(self):
        params = self._make_params_from_config(
            7,
            {
                "candidate_steps": [1, 3, 7],
                "ema_alpha": 1.0,
                "warmup_batches": 0,
                "update_interval": 1,
                "ceiling_coeff": 1.0,
            },
        )
        # Force low ema to trigger ceiling
        params.ema_accept_len = 1.0
        self.assertTrue(params.update([1, 1]))
        # ceiling = ceil(1.0 * 1.0) = 1, target capped to 1
        self.assertEqual(params.current_steps, 1)


class TestAdaptiveSpeculativeParams(CustomTestCase):
    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5], "up_hysteresis": 0.3},
                    "32": {"candidate_steps": [1, 2]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=5, cfg_path=f.name)
        self.assertEqual(params._bs_list, [1, 32])
        # Slots are built straight from the config; the launch flag never pollutes
        # them. initial_steps just selects the smallest slot's starting step.
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[1].up_hysteresis, 0.3)
        self.assertEqual(params._slots[32].candidate_steps, [1, 2])

    def test_launch_flag_not_injected_into_slots(self):
        # initial_steps lives only in a larger slot. It must NOT be merged into
        # any other slot's candidates: slots come straight from the config.
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [1, 3, 7]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=7, cfg_path=f.name)
        self.assertEqual(params._slots[1].candidate_steps, [1, 5])
        self.assertEqual(params._slots[8].candidate_steps, [1, 3, 7])
        # The slot that does not own initial_steps starts at its own median.
        self.assertEqual(params._slots[1].current_steps, 5)
        self.assertEqual(params._slots[8].current_steps, 7)

    def test_invalid_config_raises(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"not_a_bs": "bad"}, f)
            f.flush()
            with self.assertRaises(ValueError):
                AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)

    def test_entry_hysteresis_overrides_global(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "up_hysteresis": 0.5,
                    "1": {"candidate_steps": [1, 3], "up_hysteresis": 0.1},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=f.name)
        self.assertEqual(params._slots[1].up_hysteresis, 0.1)


class TestBatchSizeRouting(CustomTestCase):
    """BS-aware routing: batch size selects the slot, CUDA-graph BS pads first."""

    def _params(self):
        # Slots: bs=1 -> [1,3,5,7], bs=8 -> [0,1,3], bs=32 -> [0,1].
        return AdaptiveSpeculativeParams(initial_steps=3)

    def test_routes_to_floor_slot_without_cuda_graph(self):
        params = self._params()
        # A batch maps to the largest slot BS <= batch (floor), capped at the top slot.
        self.assertEqual(params._route(1).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(7).candidate_steps, [1, 3, 5, 7])
        self.assertEqual(params._route(8).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(31).candidate_steps, [0, 1, 3])
        self.assertEqual(params._route(32).candidate_steps, [0, 1])
        self.assertEqual(params._route(1000).candidate_steps, [0])

    def test_cuda_graph_bs_pads_batch_up_before_routing(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # bs=5 pads up to the captured graph BS 8 -> slot bs=8.
        self.assertEqual(params._route(5).candidate_steps, [0, 1, 3])
        # bs=17 pads up to 32 -> slot bs=32.
        self.assertEqual(params._route(17).candidate_steps, [0, 1])
        # A batch larger than every captured BS keeps its own value -> top slot.
        self.assertEqual(params._route(100).candidate_steps, [0])

    def test_cuda_graph_bs_for_step_prunes_unreachable_graphs(self):
        params = self._params()
        params.set_cuda_graph_bs([4, 8, 16, 32])
        # step=1 is reachable from every slot.
        self.assertEqual(params.cuda_graph_bs_for_step(1), [4, 8, 16, 32])
        # step=3 lives in the bs=1 and bs=8 slots: graphs 4,8,16 floor into them.
        self.assertEqual(params.cuda_graph_bs_for_step(3), [4, 8, 16])
        # step=5 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(5), [4])
        # step=7 lives only in the bs=1 slot: only graph BS 4 floors into it.
        self.assertEqual(params.cuda_graph_bs_for_step(7), [4])

    def test_cuda_graph_bs_for_step_returns_none_when_disabled(self):
        params = self._params()
        self.assertIsNone(params.cuda_graph_bs_for_step(7))
        params.set_cuda_graph_bs(None)
        self.assertIsNone(params.cuda_graph_bs_for_step(7))

    def test_observe_verify_feeds_the_routed_slot(self):
        params = self._params()
        # Drive the bs=1 slot up with perfect acceptance; the bs=32 slot is
        # untouched and stays at its single candidate step.
        for _ in range(40):
            params.on_verify_complete([7, 7, 7], batch_size=1)
        self.assertGreater(params.get_steps_for_batch(1), 1)
        self.assertEqual(params.get_steps_for_batch(32), 1)


class TestResolveCandidateSteps(CustomTestCase):
    def test_default_config(self):
        steps = resolve_candidate_steps_from_config()
        self.assertEqual(steps, [0, 1, 3, 5, 7])

    def test_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump({"1": {"candidate_steps": [2, 4]}}, f)
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [2, 4])

    def test_unions_and_dedups_across_slots(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "1": {"candidate_steps": [1, 5]},
                    "8": {"candidate_steps": [3, 5, 7]},
                },
                f,
            )
            f.flush()
            steps = resolve_candidate_steps_from_config(cfg_path=f.name)
        self.assertEqual(steps, [1, 3, 5, 7])


class TestZeroStepBackoff(CustomTestCase):
    def _make_slot(self, initial_steps: int, **overrides):
        cfg = {
            "candidate_steps": [0, 1, 3],
            "ema_alpha": 1.0,
            "warmup_batches": 0,
            "update_interval": 1,
            "down_hysteresis": 0.0,
            **overrides,
        }
        return AdaptiveStepSlot(initial_steps=initial_steps, cfg=cfg)

    def test_consecutive_failed_probes_back_off_exponentially_and_cap(self):
        slot = self._make_slot(
            3,
            zero_step_backoff_factor=2,
            zero_step_max_backoff_intervals=4,
        )

        # Initial drop to step=0 waits 1 interval before first probe.
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 0)
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 1)

        # First failed probe doubles wait to 2 intervals.
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 0)
        self.assertFalse(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 0)
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 1)

        # Second failed probe doubles wait to 4 intervals (cap).
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 0)
        for _ in range(3):
            self.assertFalse(slot.update([0, 0]))
            self.assertEqual(slot.current_steps, 0)
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 1)

        # Third failed probe stays capped at 4 intervals.
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 0)
        for _ in range(3):
            self.assertFalse(slot.update([0, 0]))
            self.assertEqual(slot.current_steps, 0)
        self.assertTrue(slot.update([0, 0]))
        self.assertEqual(slot.current_steps, 1)

    def test_successful_probe_resets_backoff(self):
        slot = self._make_slot(
            3,
            zero_step_backoff_factor=2,
            zero_step_max_backoff_intervals=4,
        )

        # Drive backoff up to the cap (4).
        self.assertTrue(slot.update([0, 0]))  # 3 -> 0
        self.assertTrue(slot.update([0, 0]))  # 0 -> 1 (wait 1)
        self.assertTrue(slot.update([0, 0]))  # 1 -> 0 (backoff=2)
        self.assertFalse(slot.update([0, 0]))
        self.assertTrue(slot.update([0, 0]))  # 0 -> 1 (wait 2)
        self.assertTrue(slot.update([0, 0]))  # 1 -> 0 (backoff=4)
        for _ in range(3):
            self.assertFalse(slot.update([0, 0]))
        self.assertTrue(slot.update([0, 0]))  # 0 -> 1 (wait 4)

        # Probe succeeds and stays above 0 -> backoff resets to 1.
        self.assertTrue(slot.update([3, 3]))  # 1 -> 3
        self.assertEqual(slot._zero_step_backoff_intervals, 1)

        # Next drop to 0 probes immediately after 1 interval again.
        self.assertTrue(slot.update([0, 0]))  # 3 -> 0
        self.assertTrue(slot.update([0, 0]))  # 0 -> 1 (wait 1)
        self.assertEqual(slot.current_steps, 1)

    def test_backoff_factor_one_disables_backoff(self):
        slot = self._make_slot(3, zero_step_backoff_factor=1)

        self.assertTrue(slot.update([0, 0]))  # 3 -> 0
        for _ in range(4):
            self.assertTrue(slot.update([0, 0]))  # 0 -> 1
            self.assertEqual(slot.current_steps, 1)
            self.assertTrue(slot.update([0, 0]))  # 1 -> 0
            self.assertEqual(slot.current_steps, 0)

    def test_pure_zero_step_slot_never_probes(self):
        slot = self._make_slot(0, candidate_steps=[0])

        for _ in range(10):
            self.assertFalse(slot.update([3, 3]))
            self.assertEqual(slot.current_steps, 0)

    def test_sustained_low_acceptance_reduces_wasted_probe_batches_and_recovers(self):
        slot = self._make_slot(
            3,
            candidate_steps=[0, 1, 3],
            ema_alpha=0.2,
            warmup_batches=10,
            update_interval=5,
        )

        # Warmup under low acceptance.
        for _ in range(10):
            slot.update([0, 0])

        wasted_batches = 0
        for _ in range(1000):
            slot.update([0, 0])
            if slot.current_steps > 0:
                wasted_batches += 1

        self.assertLess(wasted_batches, 100)

        # Once acceptance recovers, slot returns to step=3 within <= 120 batches.
        recovered_in = None
        for idx in range(1, 121):
            slot.update([3, 3])
            if slot.current_steps == 3:
                recovered_in = idx
                break
        self.assertIsNotNone(recovered_in)

    def test_invalid_backoff_config_raises(self):
        for bad_factor in (0.5, 0, True):
            with self.subTest(zero_step_backoff_factor=bad_factor):
                with self.assertRaises(ValueError):
                    self._make_slot(3, zero_step_backoff_factor=bad_factor)

        for bad_max in (0, -1, 1.5, False):
            with self.subTest(zero_step_max_backoff_intervals=bad_max):
                with self.assertRaises(ValueError):
                    self._make_slot(3, zero_step_max_backoff_intervals=bad_max)

    def test_global_and_slot_backoff_config_override(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(
                {
                    "zero_step_backoff_factor": 3,
                    "zero_step_max_backoff_intervals": 9,
                    "8": {
                        "candidate_steps": [0, 1, 3],
                        "zero_step_backoff_factor": 4,
                    },
                    "32": {"candidate_steps": [0, 1]},
                },
                f,
            )
            f.flush()
            params = AdaptiveSpeculativeParams(initial_steps=1, cfg_path=f.name)

        self.assertEqual(params._slots[8].zero_step_backoff_factor, 4)
        self.assertEqual(params._slots[8].zero_step_max_backoff_intervals, 9)
        self.assertEqual(params._slots[32].zero_step_backoff_factor, 3)
        self.assertEqual(params._slots[32].zero_step_max_backoff_intervals, 9)


if __name__ == "__main__":
    unittest.main()
