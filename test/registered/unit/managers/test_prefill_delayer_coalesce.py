import unittest

from sglang.srt.managers.prefill_delayer import (
    CoalesceParams,
    CoalesceState,
    decide_coalesce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

P = CoalesceParams(dp_size=2, chunk=16384, interval=10, stall_ticks=3, ttft_ticks=8)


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


if __name__ == "__main__":
    unittest.main()
