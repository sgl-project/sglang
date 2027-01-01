import unittest
from types import SimpleNamespace

from sglang.srt.managers.schedule_batch import decode_retraction_order
from sglang.srt.managers.scheduler_components.retraction_shadow import (
    Candidate,
    PressureSnapshot,
    choose_candidate,
    logger,
    summarize,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _req(output_len: int, input_len: int = 8, priority=None):
    return SimpleNamespace(
        output_ids=[0] * output_len,
        origin_input_ids=[0] * input_len,
        priority=priority,
    )


def _args(policy: str = "length", low_first: bool = False):
    """The retraction order reads the schedule bag, so the policy has to be
    published rather than handed in."""
    return ServerArgs(
        model_path="dummy",
        retraction_policy=policy,
        schedule_low_priority_values_first=low_first,
    )


def _order(reqs, args):
    publish(args, role="test")
    try:
        return decode_retraction_order(reqs)
    finally:
        reset_context()


class TestRetractionOrder(CustomTestCase):
    """The retraction loop pops from the END of the returned list, so the
    last index is the first request retracted."""

    def test_priority_policy_low_values_first(self):
        # Low value = more important; None sorts as least important.
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0, 2])

    def test_priority_policy_high_values_first(self):
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=False)), [0, 1, 2])

    def test_priority_ties_fall_back_to_length(self):
        reqs = [_req(1, priority=1), _req(5, priority=1)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0])


class TestRetractionShadow(CustomTestCase):
    def test_switch_respects_priority_and_includes_avoided_page(self):
        baseline = Candidate(2, 0, 16, 16, 16, True)
        protected = Candidate(0, 48, 0, 47, 0, False)
        alternative = Candidate(1, 16, 16, 32, 16, True)
        candidates = [baseline, protected, alternative]
        self.assertIs(choose_candidate(candidates, 16), baseline)
        self.assertIs(choose_candidate(candidates, 32), alternative)
        self.assertIs(choose_candidate(candidates, 48), baseline)

    def test_replay_uses_committed_suffix_of_requeued_victims(self):
        snapshot = PressureSnapshot(
            free_tokens=0,
            deficit=32,
            candidates=[
                Candidate(2, 16, 0, 19, 16, True),
                Candidate(0, 16, 16, 32, 16, True),
                Candidate(1, 0, 16, 64, 64, True),
            ],
        )
        with self.assertLogs(logger, level="INFO") as logs:
            snapshot.report([1], abort_count=0, final_free_tokens=32)
        summary = summarize(logs.output)
        self.assertEqual(summary["actual_suffix_token_proxy_on_switches"], 19)
        self.assertEqual(summary["proposed_suffix_token_proxy_on_switches"], 16)
        self.assertEqual(summary["potential_victims_saved"], 1)

    def test_abort_is_counted_but_excluded_from_replay_comparison(self):
        """An OOM abort ends the last request without replaying its suffix."""
        snapshot = PressureSnapshot(
            free_tokens=0,
            deficit=32,
            candidates=[
                Candidate(1, 0, 16, 16, 16, True),
                Candidate(0, 16, 16, 128, 112, True),
            ],
        )
        with self.assertLogs(logger, level="INFO") as logs:
            snapshot.report([], abort_count=1, final_free_tokens=128)
        summary = summarize(logs.output)
        self.assertEqual(summary["actual_victims"], 2)
        self.assertEqual(summary["actual_aborts"], 1)
        self.assertEqual(summary["proposed_switches"], 1)
        self.assertEqual(summary["switches_with_aborts"], 1)
        self.assertEqual(summary["actual_suffix_token_proxy_on_switches"], 0)
        self.assertEqual(summary["proposed_suffix_token_proxy_on_switches"], 0)
        self.assertEqual(summary["potential_victims_saved"], 0)


if __name__ == "__main__":
    unittest.main()
