"""CPU checks for the opt-in NPU EPLB interval policy."""

import unittest
from types import SimpleNamespace

import torch
from pydantic import TypeAdapter

from sglang.srt.hardware_backend.npu.eplb_interval.replay import (
    IntervalReplay,
    ShadowLayout,
)
from sglang.srt.hardware_backend.npu.eplb_interval.timing import (
    INSUFFICIENT_COVERAGE,
    P95_REGRESSION,
    RETAINED,
    IntervalTrial,
    TimingWindow,
)
from sglang.srt.hardware_backend.npu.eplb_interval.window import IntervalWindow
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEplbInterval(unittest.TestCase):
    def test_window_tracks_logical_ids_across_layout_changes(self):
        slots = torch.tensor([[0, 1, 0]])
        metadata = SimpleNamespace(
            num_layers=1, num_logical_experts=2, physical_to_logical_map=slots
        )
        window = IntervalWindow(metadata, 3, "cpu")
        window.append(torch.tensor([[0, 0, 1]]))
        window.append(torch.tensor([[2, 1, 3]]))
        slots.copy_(torch.tensor([[1, 0, 1]]))
        window.append(torch.tensor([[2, 1, 3]]))
        window.append(torch.tensor([[0, 2, 1]]))

        expected = torch.tensor([[[5, 1]], [[1, 5]], [[2, 1]]], dtype=torch.int32)
        samples = window.sample_recent(3, 3)
        torch.testing.assert_close(samples, expected)
        samples.zero_()  # Reductions on a snapshot must not change the live ring.
        torch.testing.assert_close(window.sum_steps(), expected.sum(0))
        torch.testing.assert_close(
            window.accumulate_samples([1, 2, 3], None), expected.sum(0)
        )

    def test_stratified_samples_stay_in_order_across_wrap(self):
        metadata = SimpleNamespace(
            num_layers=1,
            num_logical_experts=1,
            physical_to_logical_map=torch.tensor([[0]]),
        )
        window = IntervalWindow(metadata, 16, "cpu")
        for step in range(21):
            window.append(torch.tensor([[step]]))
        samples = window.sample_recent(16, 8, seed=42)
        # The live rows start at step 5. Each pair contributes one sample.
        self.assertEqual(((samples.flatten() - 5) // 2).tolist(), list(range(8)))

    def test_replay_prefers_fewer_checks_only_with_traffic(self):
        slots = torch.tensor([[0, 1, 2, 3]])
        layout = ShadowLayout.from_slots(slots, slots, 2)
        for load, expected in [(1, 8), (0, None)]:
            replay = IntervalReplay(4, 2, layout, 2, 16)
            while replay.step < 2 * replay.span:
                steps = replay.next_block()
                rows = torch.full((steps, 1, 4), load)
                replay.observe(rows, steps, None, lambda: layout)
            target, _, _ = replay.result()
            self.assertEqual(target, expected)

    def test_local_replica_permutation_needs_no_imports(self):
        slots = torch.tensor([[0, 0, 1, 2, 3, 3]], dtype=torch.int32)
        layout = ShadowLayout.from_slots(slots, torch.tensor([[0, 2, 3, 4]]), 3)
        replay = IntervalReplay(4, 2, layout, 2, 16)
        shuffled = torch.tensor([[1, 0, 0, 3, 3, 2]])
        imported = torch.tensor([[2, 2, 0, 0, 1, 1]])
        self.assertEqual(replay._slot_changes(slots, shuffled), (4, 0))
        self.assertEqual(replay._slot_changes(slots, imported), (6, 5))

    def test_lower_check_cost_cannot_hide_a_tail_regression(self):
        baseline = TimingWindow({"decode": [10.0] * 40})
        trial = IntervalTrial(
            previous=64,
            baseline=baseline,
            baseline_tax=2.0,
            first_check=1,
            recorder_generation=0,
            routing_counts=None,
        )
        for rows, overlap, expected in [
            ([10.0] * 40, 1.0, RETAINED),
            ([10.0] * 37 + [11.0] * 3, 1.0, P95_REGRESSION),
            ([10.0] * 20, 1.0, INSUFFICIENT_COVERAGE),
            ([10.0] * 40, 0.5, "routing mix changed"),
        ]:
            with self.subTest(expected=expected):
                keep, details = trial.decide(
                    TimingWindow({"decode": rows}), 1.0, overlap
                )
                self.assertEqual(details["outcome"], expected)
                self.assertEqual(keep, expected == RETAINED)

    def test_control_request_preserves_numeric_resets(self):
        request = TypeAdapter(SetInternalStateReq)
        reset = request.validate_json(
            b'{"server_args":{"max_running_requests_cap":null}}'
        )
        self.assertIsNone(reset.server_args["max_running_requests_cap"])
        pin = request.validate_json(
            b'{"eplb_interval":{"policy":"fixed","interval":64}}'
        )
        self.assertEqual(pin.server_args, {})
        self.assertEqual(pin.eplb_interval.interval, 64)


if __name__ == "__main__":
    unittest.main()
