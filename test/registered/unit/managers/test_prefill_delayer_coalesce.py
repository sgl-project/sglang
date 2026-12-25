import unittest
from dataclasses import replace
from functools import partial

from sglang.srt.managers.prefill_delayer import (
    CoalesceParams,
    CoalesceState,
    decide_coalesce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

P = CoalesceParams(dp_size=2, chunk=16384, interval=10, stall_ticks=3, ttft_ticks=8)
DISAGG = replace(P, coalesce_disagg_prefill=True)


def tick(
    state,
    armed=False,
    prefillable=(1, 1),
    running=(30, 30),
    pending=(16384, 16384),
    queue=(5, 5),
    partial=(0, 0),
    kv_high=(0, 0),
    params=P,
):
    return decide_coalesce(
        state,
        params,
        armed=armed,
        prefillable=prefillable,
        running=running,
        pending=pending,
        queue=queue,
        partial=partial,
        kv_high=kv_high,
    )


class TestPrefillDelayerCoalesce(CustomTestCase):
    def test_fires_at_once_when_nothing_is_worth_waiting_for(self):
        for case in (
            dict(prefillable=(0, 0), pending=(0, 0)),  # nothing to prefill
            dict(running=(0, 0)),  # no decode to protect
            dict(),  # every rank has a full chunk
            dict(prefillable=(1, 0), pending=(100, 0), kv_high=(1, 0)),  # KV high
        ):
            with self.subTest(case=case):
                _, allow, _ = tick(CoalesceState(), **case)
                self.assertTrue(allow)

    def test_every_hold_ends_within_the_ttft_bound(self):
        bound = P.interval + P.ttft_ticks + 1
        for case in (
            dict(armed=True),  # decode interval
            dict(prefillable=(1, 0), pending=(16384, 0)),  # unaligned, peer decodes
            dict(pending=(2000, 2000)),  # underfilled
            dict(prefillable=(1, 0), pending=(16384, 0), partial=(1, 0)),
        ):
            with self.subTest(case=case):
                state = CoalesceState()
                for passes in range(1, bound + 1):
                    state, allow, _ = tick(state, **case)
                    case.pop("armed", None)
                    if allow:
                        break
                self.assertTrue(allow, f"still holding after {passes} passes")


single_tick = partial(
    tick,
    params=replace(DISAGG, dp_size=1),
    prefillable=(1,),
    running=(0,),
    pending=(100,),
    queue=(1,),
    partial=(0,),
    kv_high=(0,),
)
unaligned_tick = partial(
    tick,
    params=DISAGG,
    prefillable=(1, 0),
    running=(0, 0),
    pending=(100, 0),
    queue=(1, 0),
)


class TestDisaggPrefillCoalesce(CustomTestCase):
    """Queued bursts can wait without decode, but prefill must still make progress."""

    def test_stall_releases_underfilled_or_unaligned_work(self):
        for step, hold, release in (
            (single_tick, "fill_wait", "stall"),
            (unaligned_tick, "align", "stall_unaligned"),
        ):
            with self.subTest(hold=hold):
                state = CoalesceState()
                for _ in range(P.stall_ticks):
                    state, allow, reason = step(state)
                    self.assertEqual((allow, reason), (False, hold))
                _, allow, reason = step(state)
                self.assertEqual((allow, reason), (True, release))

    def test_arrival_fills_held_chunk(self):
        state, allow, reason = single_tick(CoalesceState())
        self.assertEqual((allow, reason), (False, "fill_wait"))
        _, allow, reason = single_tick(state, pending=(P.chunk,), queue=(2,))
        self.assertEqual((allow, reason), (True, "fill"))

    def test_growth_cannot_extend_ttft_bound(self):
        state = CoalesceState()
        for i in range(1, P.ttft_ticks + 2):
            state, allow, reason = single_tick(state, pending=(i * 100,), queue=(i,))
            expected = (False, "fill_wait") if i <= P.ttft_ticks else (True, "ttft")
            self.assertEqual((allow, reason), expected)

    def test_continuation_skips_alignment(self):
        _, allow, reason = unaligned_tick(CoalesceState(), partial=(1, 0))
        self.assertEqual((allow, reason), (True, "partial"))

    def test_only_queued_disagg_work_without_pressure_can_wait(self):
        for case, expected in (
            (dict(params=replace(P, dp_size=1)), "no_decode"),
            (dict(queue=(0,)), "no_decode"),
            (dict(kv_high=(1,)), "kv_high"),
        ):
            with self.subTest(case=case):
                _, allow, reason = single_tick(CoalesceState(), **case)
                self.assertEqual((allow, reason), (True, expected))


if __name__ == "__main__":
    unittest.main()
