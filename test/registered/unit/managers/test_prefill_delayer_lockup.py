"""PrefillDelayer under DP attention must not latch into permanent delay.

Two DP ranks share one delayer negotiation. When the waiting queue exceeds a
rank's free request slots, a rejected prefill attempt is estimated at that
rank's free slots. If the less-loaded rank records such an estimate, the
"all" branch's slot condition (free slots of the busiest rank < max recent
prefill batch) holds on every later pass, every delayed pass records the same
estimate again, and max_delay_passes only lets one pass in 30 through.
"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_RANKS = 2
MAX_RUNNING_REQUESTS = 512  # per rank under DP attention
MAX_DELAY_PASSES = 30


class _FakeDpGroup:
    """Lockstep all-gather across NUM_RANKS threads."""

    def __init__(self):
        self._rows = [None] * NUM_RANKS
        self._barrier = threading.Barrier(NUM_RANKS)

    def all_gather_single(self, output, local, group):
        # Each rank's delayer carries its rank as its gather group.
        rank = group
        self._rows[rank] = local.clone()
        self._barrier.wait()
        output.view(NUM_RANKS, -1).copy_(torch.stack(self._rows))
        self._barrier.wait()


def _make_delayer(rank, cap_rejected_estimate):
    group = SimpleNamespace(cpu_group=rank, device_group=rank, device="cpu")
    with (
        published_topology(tp_size=NUM_RANKS, attn_dp_size=NUM_RANKS),
        get_parallel().override(tp_group=group),
        envs.SGLANG_PREFILL_DELAYER_CAP_REJECTED_ESTIMATE.override(
            cap_rejected_estimate
        ),
    ):
        delayer = PrefillDelayer(
            max_delay_passes=MAX_DELAY_PASSES,
            token_usage_low_watermark=None,
            debug_log_enabled=False,
        )
    delayer.skip_first_delayer = False
    return delayer


def _simulate(cap_rejected_estimate, num_passes=90):
    """Two ranks, running (128, 136), queue 535 > free slots on both.

    Each rank's window holds 16 real admissions of one long request (the
    chunk budget admits one at a time). Pass 0 is a "mixed" pass: only the
    less-loaded rank 0 is prefillable. Every later pass both ranks are
    prefillable. Each pass one request finishes per rank, and an allowed pass
    admits one request, as in the scheduler. Returns the per-pass outcomes
    and the running counts.
    """
    dp_group = _FakeDpGroup()
    running = [128, 136]
    queue = [535, 535]
    outcomes = [[None] * num_passes for _ in range(NUM_RANKS)]
    errors = []
    # Topology and environment overrides are process-wide, so construct serially.
    delayers = [_make_delayer(rank, cap_rejected_estimate) for rank in range(NUM_RANKS)]

    def rank_main(rank):
        try:
            delayer = delayers[rank]
            tracker = RecentPrefillBatchSizeTracker(window_size=16)
            for _ in range(16):
                tracker.observe_attempt(1)
            max_prefill_bs = tracker.max_prefill_bs
            for step in range(num_passes):
                prefillable = step > 0 or rank == 0
                executor = PrefillDelayerSinglePassExecutor(delayer, token_usage=0.9)
                admitted = 0
                if prefillable and executor.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=running[rank],
                    max_prefill_bs=max_prefill_bs,
                    max_running_requests=MAX_RUNNING_REQUESTS,
                    waiting_queue_len=queue[rank],
                ):
                    admitted = 1
                # Mirrors Scheduler.get_new_batch_prefill.
                observed = executor.finalize(actual_prefill_bs=admitted)
                if observed > 0:
                    max_prefill_bs = tracker.observe_attempt(observed)
                outcomes[rank][step] = executor._result.output_reason
                running[rank] += admitted - 1
        except BaseException as e:  # surface failures from worker threads
            errors.append(e)
            dp_group._barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(2)]
    with patch(
        "sglang.srt.managers.prefill_delayer.all_gather_single",
        side_effect=dp_group.all_gather_single,
    ):
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
    if errors:
        raise errors[0]
    assert not any(t.is_alive() for t in threads), "a rank thread did not finish"
    # The negotiation is collective: both ranks must agree on every pass.
    assert outcomes[0] == outcomes[1], (outcomes[0], outcomes[1])
    return outcomes[0], running


class TestPrefillDelayerDpLockup(CustomTestCase):
    def test_uncapped_estimate_latches_delay(self):
        # Pre-fix behaviour, kept reachable through
        # SGLANG_PREFILL_DELAYER_CAP_REJECTED_ESTIMATE=0.
        outcomes, running = _simulate(cap_rejected_estimate=False)

        self.assertEqual(outcomes[0], "delay")  # the "mixed" trigger
        later = outcomes[1:]
        self.assertNotIn("no_wait", later)
        self.assertNotIn("wait_success", later)
        # Only one pass in max_delay_passes is let through.
        self.assertEqual(later.count("wait_timeout"), 3)
        self.assertEqual(later.count("delay"), len(later) - 3)
        # Running requests per rank drain while the queue stays full.
        self.assertLess(running[0], 128 - 80)
        self.assertLess(running[1], 136 - 80)

    def test_capped_estimate_releases_after_trigger(self):
        outcomes, running = _simulate(cap_rejected_estimate=True)

        self.assertEqual(outcomes[0], "delay")  # the "mixed" trigger
        self.assertEqual(outcomes[1], "wait_success")
        self.assertEqual(set(outcomes[2:]), {"no_wait"})
        # Only the trigger pass held back the one admission per rank.
        self.assertEqual(running, [127, 135])


class TestRejectedEstimateCap(CustomTestCase):
    def _executor(self, cap_rejected_estimate, *, peer_prefillable=False):
        delayer = _make_delayer(0, cap_rejected_estimate)
        # A mixed vote delays the batch; two prefillable ranks allow it.
        delayer._gather_info = MagicMock(
            return_value=torch.tensor(
                [[1, 0, 0, 0, 0, 0], [int(peer_prefillable), 0, 0, 0, 0, 0]]
            )
        )
        return PrefillDelayerSinglePassExecutor(delayer, token_usage=0.9)

    def _rejected(self, cap, *, max_prefill_bs, running_batch, waiting_queue_len):
        executor = self._executor(cap)
        self.assertFalse(
            executor.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=running_batch,
                max_prefill_bs=max_prefill_bs,
                max_running_requests=MAX_RUNNING_REQUESTS,
                waiting_queue_len=waiting_queue_len,
            )
        )
        return executor.finalize(actual_prefill_bs=0)

    def test_estimate_at_or_below_high_watermark_is_unchanged(self):
        for cap in (False, True):
            with self.subTest(cap=cap):
                # Queue-limited: two queued requests age out a BS=10 peak.
                self.assertEqual(
                    self._rejected(
                        cap, max_prefill_bs=10, running_batch=15, waiting_queue_len=2
                    ),
                    2,
                )
                # Slot-limited: 4 free slots, peak 4.
                self.assertEqual(
                    self._rejected(
                        cap, max_prefill_bs=4, running_batch=508, waiting_queue_len=9
                    ),
                    4,
                )

    def test_rejected_estimate_never_raises_high_watermark(self):
        args = dict(max_prefill_bs=3, running_batch=128, waiting_queue_len=535)
        self.assertEqual(self._rejected(False, **args), 384)
        self.assertEqual(self._rejected(True, **args), 3)
        # With no recent prefill there is nothing to age out: record nothing.
        args["max_prefill_bs"] = 0
        self.assertEqual(self._rejected(True, **args), 0)

    def test_admitted_batch_is_recorded_as_is(self):
        executor = self._executor(True, peer_prefillable=True)
        executor.negotiate_should_allow_prefill(
            local_prefillable=True,
            running_batch=128,
            max_prefill_bs=3,
            max_running_requests=MAX_RUNNING_REQUESTS,
            waiting_queue_len=535,
        )
        self.assertEqual(executor.finalize(actual_prefill_bs=40), 40)


if __name__ == "__main__":
    unittest.main()
