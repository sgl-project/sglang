"""Unit tests for waiting-queue enqueue prefix matching used by /v1/loads."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(rid: str, token_ids: list[int]) -> Req:
    return Req(rid, "", array("q", token_ids), SamplingParams())


def _make_load_inquirer(
    waiting_queue: IndexedReqList, policy: SchedulePolicy
) -> SchedulerLoadInquirer:
    return SchedulerLoadInquirer(
        disaggregation_mode=DisaggregationMode.NULL,
        max_total_num_tokens=4096,
        max_running_requests=16,
        pool_stats_observer=None,
        tp_worker=None,
        token_to_kv_pool_allocator=None,
        spec_algorithm=None,
        get_running_batch=None,
        get_waiting_queue=lambda: waiting_queue,
        waiting_queue_prefix_matched=lambda: policy.waiting_queue_prefix_matched(
            list(waiting_queue)
        ),
        get_recent_cache_hit_rate=lambda: 0.0,
        get_stats=None,
        get_chunked_req=lambda: None,
        get_request_lists=None,
        get_disagg_decode_prealloc_queue=None,
        get_spec_total_num_accept_tokens=None,
        get_spec_total_num_forward_ct=None,
        get_total_prefill_uncached_tokens=None,
        get_total_prefill_busy_us=None,
        get_decode_moment_totals=None,
    )


class TestSchedulerEnqueuePrefixMatch(CustomTestCase):
    PREFIX = list(range(1, 81))
    PROMPT = PREFIX + list(range(1000, 1020))

    def _build_scheduler(
        self,
        *,
        policy_name: str = "hrrn",
        disable_cache: bool = False,
        enable_hicache_storage: bool = False,
        enable_lmcache: bool = False,
        enable_unified_cache_external_linker: bool = False,
        tree_cache=None,
    ):
        if tree_cache is None:
            tree_cache = RadixCache.create_simulated(disable=disable_cache)
            if not disable_cache:
                tree_cache.insert(
                    InsertParams(key=RadixKey(token_ids=array("q", self.PREFIX)))
                )
        policy = SchedulePolicy(
            policy=policy_name,
            tree_cache=tree_cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        waiting_queue = IndexedReqList(ListKind.WAITING)
        sched = SimpleNamespace(
            invariant_checker=SimpleNamespace(expect_output=lambda _r: None),
            _set_or_validate_priority=lambda _r: True,
            disaggregation_mode=DisaggregationMode.NULL,
            _abort_on_queued_limit=lambda _r: False,
            _prefetch_kvcache=lambda _r: None,
            uocr_runtime=None,
            waiting_queue=waiting_queue,
            processed_tokens_counter=4200,
            tree_cache=tree_cache,
            policy=policy,
            enable_hicache_storage=enable_hicache_storage,
            enable_lmcache=enable_lmcache,
            enable_unified_cache_external_linker=enable_unified_cache_external_linker,
        )
        return sched, policy, waiting_queue

    def test_cache_aware_policy_matches_on_enqueue_for_loads(self):
        for policy_name in ("hrrn", "lpm", "shortest-prefill-first", "uniboost"):
            with self.subTest(policy=policy_name):
                sched, policy, waiting = self._build_scheduler(policy_name=policy_name)
                req = _make_req("warm-1", self.PROMPT)
                Scheduler._add_request_to_queue(sched, req)

                self.assertEqual(req.arrival_processed_tokens, 4200)
                self.assertEqual(req.num_matched_prefix_tokens, len(self.PREFIX))
                inquirer = _make_load_inquirer(waiting, policy)
                self.assertEqual(
                    inquirer.get_num_waiting_uncached_tokens(),
                    len(self.PROMPT) - len(self.PREFIX),
                )

    def test_fcfs_matches_only_when_fast_prefix_match_is_supported(self):
        # Standard Python radix cache under FCFS skips enqueue matching.
        sched, _, _ = self._build_scheduler(policy_name="fcfs")
        req = _make_req("fcfs-slow", self.PROMPT)
        Scheduler._add_request_to_queue(sched, req)
        self.assertEqual(req.num_matched_prefix_tokens, 0)

        # Fast-match cache reports exact waiting uncached tokens even under FCFS.
        sched_fast, policy_fast, waiting_fast = self._build_scheduler(
            policy_name="fcfs"
        )
        req_fast = _make_req("fcfs-fast", self.PROMPT)
        with patch.object(
            sched_fast.tree_cache, "supports_fast_match_prefix", return_value=True
        ):
            Scheduler._add_request_to_queue(sched_fast, req_fast)
            self.assertEqual(req_fast.num_matched_prefix_tokens, len(self.PREFIX))
            inquirer = _make_load_inquirer(waiting_fast, policy_fast)
            self.assertEqual(
                inquirer.get_num_waiting_uncached_tokens(),
                len(self.PROMPT) - len(self.PREFIX),
            )

    def test_skips_enqueue_match_when_disabled_or_external_prefetch_enabled(self):
        for kwargs in (
            dict(disable_cache=True),
            dict(enable_hicache_storage=True),
            dict(enable_lmcache=True),
            dict(enable_unified_cache_external_linker=True),
        ):
            with self.subTest(**kwargs):
                sched, _, _ = self._build_scheduler(**kwargs)
                req = _make_req("skip-1", self.PROMPT)
                Scheduler._add_request_to_queue(sched, req)
                self.assertEqual(req.num_matched_prefix_tokens, 0)

        # Short-circuiting external prefetch must not inspect tree_cache.
        sched, _, _ = self._build_scheduler(
            enable_hicache_storage=True,
            tree_cache=MagicMock(spec=["finish"], disable=False),
        )
        req = _make_req("skip-spec", self.PROMPT)
        Scheduler._add_request_to_queue(sched, req)
        self.assertEqual(req.num_matched_prefix_tokens, 0)

    def test_retracted_request_rematches_prefix_on_reenqueue(self):
        sched, policy, waiting = self._build_scheduler(policy_name="hrrn")
        req = _make_req("retracted-1", self.PROMPT)
        req.num_matched_prefix_tokens = 0
        Scheduler._add_request_to_queue(sched, req, is_retracted=True)
        self.assertEqual(req.num_matched_prefix_tokens, len(self.PREFIX))
        inquirer = _make_load_inquirer(waiting, policy)
        self.assertEqual(
            inquirer.get_num_waiting_uncached_tokens(),
            len(self.PROMPT) - len(self.PREFIX),
        )


if __name__ == "__main__":
    unittest.main()
