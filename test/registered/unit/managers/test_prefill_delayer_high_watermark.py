import time
import unittest
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
    _NegotiateOutput,
    _record_single_pass_result,
    _State,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestPrefillDelayerHighWatermark(CustomTestCase):
    def test_peak_expires_after_recent_attempt_window(self):
        tracker = RecentPrefillBatchSizeTracker(window_size=4)

        self.assertEqual(tracker.observe_attempt(100), 100)
        for attempted_prefill_bs in [2, 1, 2]:
            self.assertEqual(tracker.observe_attempt(attempted_prefill_bs), 100)

        self.assertEqual(tracker.observe_attempt(2), 2)

    def test_rejected_non_empty_attempt_advances_window(self):
        """A delayed non-empty attempt still counts toward the window, so an
        old peak expires while prefill keeps being delayed."""
        tracker = RecentPrefillBatchSizeTracker(window_size=4)
        tracker.observe_attempt(10)

        delayer = MagicMock()
        delayer.attn_dp_enabled = True
        delayer.num_dp_ranks = 1
        delayer._metrics_collector = None
        delayer._debug_log_enabled = False
        delayer.coalesce = False
        delayer._negotiate_should_allow_prefill.return_value = _NegotiateOutput(
            next_state=None,
            input_estimation="all",
            output_allow=False,
            output_reason="delay",
            num_prefillable=1,
            num_token_watermark_force_allow=0,
        )

        for _ in range(4):
            executor = PrefillDelayerSinglePassExecutor(delayer, token_usage=0.9)
            executor.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=15,
                max_prefill_bs=tracker.max_prefill_bs,
                max_running_requests=20,
                waiting_queue_len=2,
            )
            tracker.observe_attempt(executor.finalize(actual_prefill_bs=0))

        self.assertLess(tracker.max_prefill_bs, 10)


def _delayer(**fields):
    """A non-coalescing delayer whose gather the test states."""
    delayer = PrefillDelayer.__new__(PrefillDelayer)
    delayer.__dict__.update(
        _max_delay_passes=100,
        _token_usage_low_watermark=None,
        _queue_min_ratio=0.5,
        _max_delay_ms=500,
        _queue_trigger_enabled=True,
        _prefill_max_requests=4,
        _metrics_collector=None,
        _debug_log_enabled=False,
        _curr_state=None,
        attn_dp_enabled=False,
        num_dp_ranks=1,
        skip_first_delayer=False,
        coalesce=False,
    )
    delayer.__dict__.update(fields)
    return delayer


class TestPrefillDelayerDecision(CustomTestCase):
    def test_queue_timeout_follows_gathered_flag(self):
        """Every rank decides on the gathered timeout flag, not its own clock,
        so ranks whose clocks disagree still decide alike."""
        delayer = _delayer()
        for local_expired in (False, True):
            for gathered_expired in (False, True):
                with self.subTest(
                    local_expired=local_expired, gathered_expired=gathered_expired
                ):
                    delayer._gather_info = MagicMock(
                        return_value=torch.tensor(
                            [[1, 0, 8, 4, 1, int(gathered_expired), 0]]
                        )
                    )
                    start_time = float("-inf") if local_expired else time.perf_counter()
                    out = delayer._negotiate_should_allow_prefill_pure(
                        prev_state=_State(delayed_count=1, start_time=start_time),
                        local_prefillable=True,
                        token_usage=0.8,
                        running_batch=8,
                        max_prefill_bs=4,
                        max_running_requests=128,
                        waiting_queue_len=1,
                    )
                    self.assertEqual(out.output_allow, gathered_expired)

    def test_every_delay_ends_within_max_delay_passes(self):
        """Whether some ranks cannot prefill or the decode batch leaves too few
        slots, prefill is allowed within max_delay_passes passes."""
        max_delay_passes = 3
        for case, gathered in (
            (
                "some ranks not prefillable",
                [[1, 0, 8, 4, 1, 0, 0], [0, 0, 8, 4, 1, 0, 0]],
            ),
            ("too few free slots", [[1, 0, 8, 4, 8, 0, 0]]),
        ):
            with self.subTest(case):
                delayer = _delayer(
                    _max_delay_passes=max_delay_passes,
                    _queue_trigger_enabled=False,
                    _gather_info=MagicMock(return_value=torch.tensor(gathered)),
                )
                for passes in range(1, max_delay_passes + 1):
                    executor = PrefillDelayerSinglePassExecutor(
                        delayer, token_usage=0.8
                    )
                    allowed = executor.negotiate_should_allow_prefill(
                        local_prefillable=True,
                        running_batch=8,
                        max_prefill_bs=4,
                        max_running_requests=8,
                        waiting_queue_len=8,
                    )
                    executor.finalize(actual_prefill_bs=int(allowed))
                    if allowed:
                        break
                self.assertTrue(allowed, f"still delayed after {passes} passes")

    def test_chunked_continuation_releases_mixed_delay_only(self):
        """A continuing chunk overrides a mixed-prefillability delay so peers
        piggyback, while wait_timeout/token_watermark keep precedence and the
        all-prefillable branch keeps its existing anti-fragmentation verdicts."""
        # Mixed with continuing chunk releases before max_delay_passes and resets state.
        delayer = _delayer(
            _max_delay_passes=4,
            _queue_trigger_enabled=False,
            attn_dp_enabled=True,
            num_dp_ranks=2,
            _gather_info=MagicMock(
                return_value=torch.tensor(
                    [[1, 0, 4, 4, 1, 0, 1], [0, 0, 4, 4, 0, 0, 0]]
                )
            ),
        )
        out = delayer._negotiate_should_allow_prefill_pure(
            prev_state=_State(delayed_count=2, start_time=time.perf_counter()),
            local_prefillable=True,
            token_usage=0.8,
            running_batch=4,
            max_prefill_bs=4,
            max_running_requests=128,
            waiting_queue_len=1,
            is_chunked_continuation=True,
        )
        self.assertTrue(out.output_allow)
        self.assertEqual(out.output_reason, "chunked_continuation")
        self.assertIsNone(out.next_state)
        self.assertEqual(out.wait_forward_passes, 2)
        _record_single_pass_result(
            actual_execution=True,
            output=out,
            metrics_collector=None,
            debug_log_enabled=True,
        )

        # Mixed without continuing chunk still delays.
        delayer._gather_info = MagicMock(
            return_value=torch.tensor([[1, 0, 4, 4, 1, 0, 0], [0, 0, 4, 4, 0, 0, 0]])
        )
        out = delayer._negotiate_should_allow_prefill_pure(
            prev_state=None,
            local_prefillable=True,
            token_usage=0.8,
            running_batch=4,
            max_prefill_bs=4,
            max_running_requests=128,
            waiting_queue_len=1,
        )
        self.assertFalse(out.output_allow)
        self.assertEqual(out.output_reason, "delay")

        # wait_timeout and token_watermark retain precedence over chunked_continuation.
        for name, gathered, prev_state, expected_reason in (
            (
                "wait_timeout_precedence",
                [[1, 0, 4, 4, 1, 0, 1], [0, 0, 4, 4, 0, 0, 0]],
                _State(delayed_count=3, start_time=time.perf_counter()),
                "wait_timeout",
            ),
            (
                "token_watermark_precedence",
                [[1, 1, 4, 4, 1, 0, 1], [0, 0, 4, 4, 0, 0, 0]],
                None,
                "token_watermark",
            ),
        ):
            with self.subTest(case=name):
                delayer._gather_info = MagicMock(return_value=torch.tensor(gathered))
                out = delayer._negotiate_should_allow_prefill_pure(
                    prev_state=prev_state,
                    local_prefillable=True,
                    token_usage=0.8,
                    running_batch=4,
                    max_prefill_bs=4,
                    max_running_requests=128,
                    waiting_queue_len=1,
                    is_chunked_continuation=True,
                )
                self.assertTrue(out.output_allow)
                self.assertEqual(out.output_reason, expected_reason)

        # "all" branch is untouched: slot_condition still delays, unconstrained stays no_wait.
        for name, running_batch, max_running, expected_allow, expected_reason in (
            ("all_slot_delay_preserved", 8, 8, False, "delay"),
            ("all_no_wait_preserved", 4, 128, True, "no_wait"),
        ):
            with self.subTest(case=name):
                delayer._gather_info = MagicMock(
                    return_value=torch.tensor(
                        [
                            [1, 0, running_batch, 4, 4, 0, 1],
                            [1, 0, running_batch, 4, 4, 0, 0],
                        ]
                    )
                )
                out = delayer._negotiate_should_allow_prefill_pure(
                    prev_state=None,
                    local_prefillable=True,
                    token_usage=0.8,
                    running_batch=running_batch,
                    max_prefill_bs=4,
                    max_running_requests=max_running,
                    waiting_queue_len=4,
                    is_chunked_continuation=True,
                )
                self.assertEqual(out.output_allow, expected_allow)
                self.assertEqual(out.output_reason, expected_reason)


if __name__ == "__main__":
    unittest.main()
