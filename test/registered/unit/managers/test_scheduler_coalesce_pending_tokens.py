"""The coalesce mode of the prefill delayer counts a waiting request by its
uncached tokens, whether or not the schedule policy matched the waiting queue."""

import unittest
from array import array
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.prefill_delayer import CoalesceParams
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

CACHED = 4096
UNCACHED = 100


class TestCoalescePendingTokens(CustomTestCase):
    def setUp(self):
        # Ranking reads the disaggregation and memory config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _pending_tokens(self, policy):
        prefix = list(range(CACHED))
        tree_cache = RadixCache.create_simulated()
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", prefix))))
        planner = SchedulePlanner(
            policy=policy,
            tree_cache=tree_cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        queue = [
            Req(
                f"r{i}",
                "",
                array("q", prefix + [CACHED + i] * UNCACHED),
                SamplingParams(),
            )
            for i in range(3)
        ]
        scheduler = SimpleNamespace(
            tree_cache=tree_cache,
            chunked_req=None,
            waiting_queue=planner.calc_priority(queue),
            prefill_delayer=SimpleNamespace(
                _coalesce_params=CoalesceParams(dp_size=2, chunk=16384, interval=10)
            ),
        )
        return Scheduler._coalesce_pending_tokens(scheduler)

    def test_a_cached_prefix_is_not_pending(self):
        # fcfs and lof rank the waiting queue without matching it; lpm matches it.
        for policy in ("fcfs", "lof", "lpm"):
            with self.subTest(policy=policy):
                self.assertEqual(self._pending_tokens(policy), 3 * UNCACHED)


if __name__ == "__main__":
    unittest.main()
