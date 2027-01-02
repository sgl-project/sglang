import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
    _NegotiateOutput,
    _State,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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


def _delayer(*, max_delay_passes=100, queue_min_ratio=0.5):
    """A non-coalescing delayer whose gather the test states."""
    group = SimpleNamespace(cpu_group=None, device_group=None, device="cpu")
    with (
        published_topology(
            prefill_delayer_queue_min_ratio=queue_min_ratio,
            prefill_delayer_max_delay_ms=500,
            prefill_max_requests=4,
        ),
        get_parallel().override(tp_group=group),
    ):
        delayer = PrefillDelayer(
            max_delay_passes=max_delay_passes,
            token_usage_low_watermark=None,
            debug_log_enabled=False,
        )
    delayer.skip_first_delayer = False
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
                            [[1, 0, 8, 4, 1, int(gathered_expired)]]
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
            ("some ranks not prefillable", [[1, 0, 8, 4, 1, 0], [0, 0, 8, 4, 1, 0]]),
            ("too few free slots", [[1, 0, 8, 4, 8, 0]]),
        ):
            with self.subTest(case):
                delayer = _delayer(
                    max_delay_passes=max_delay_passes, queue_min_ratio=None
                )
                delayer._gather_info = MagicMock(return_value=torch.tensor(gathered))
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


if __name__ == "__main__":
    unittest.main()
