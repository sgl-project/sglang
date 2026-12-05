import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_disagg
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, decode_queue
from sglang.test.test_utils import enter_scope, published_topology

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestSchedulerLoadInquirer(unittest.TestCase):
    def setUp(self):
        enter_scope(self, published_topology())

    def make_inquirer(
        self,
        waiting_queue_prefix_matched=True,
        storage_span=None,
        disaggregation_mode=DisaggregationMode.NULL,
    ):
        waiting_req = SimpleNamespace(
            seqlen=100,
            num_matched_prefix_tokens=20,
            cache_request_handle=CacheRequestHandle("waiting", 0),
        )
        chunked_req = SimpleNamespace(
            seqlen=50, prefix_len=10, kv=SimpleNamespace(kv_allocated_len=10)
        )
        enter_scope(
            self, get_disagg().override(disaggregation_mode=disaggregation_mode.value)
        )
        return SchedulerLoadInquirer(
            max_total_num_tokens=1000,
            max_running_requests=10,
            pool_stats_observer=None,
            tp_worker=None,
            token_to_kv_pool_allocator=None,
            spec_algorithm=None,
            get_running_batch=None,
            get_waiting_queue=lambda: [waiting_req],
            waiting_queue_prefix_matched=lambda: waiting_queue_prefix_matched,
            get_chunked_req=lambda: chunked_req,
            get_recent_cache_hit_rate=lambda: 0.75,
            get_stats=None,
            get_request_lists=None,
            get_disagg_decode_prealloc_queue=None,
            get_spec_total_num_accept_tokens=None,
            get_spec_total_num_forward_ct=None,
            get_total_prefill_uncached_tokens=None,
            get_total_prefill_busy_us=None,
            get_decode_moment_totals=None,
            get_waiting_storage_span=Mock(return_value=storage_span),
        )

    def test_waiting_tokens_are_estimated_when_prefix_matching_is_skipped(self):
        inquirer = self.make_inquirer(waiting_queue_prefix_matched=False)

        self.assertEqual(
            SchedulerLoadInquirer.get_num_waiting_uncached_tokens(inquirer),
            65,
        )

    def test_waiting_tokens_use_exact_match_when_prefix_matching_is_done(self):
        inquirer = self.make_inquirer(waiting_queue_prefix_matched=True)

        self.assertEqual(
            SchedulerLoadInquirer.get_num_waiting_uncached_tokens(inquirer),
            120,
        )

    def test_storage_exclusion_is_clipped_to_uncached_prompt(self):
        for span, expected in (
            (None, 120),
            ((0, 10), 120),
            ((0, 40), 100),
            ((20, 80), 60),
            ((60, 120), 80),
            ((20, 120), 40),
            ((20, 20), 120),
            ((100, 120), 120),
        ):
            with self.subTest(span=span):
                inquirer = self.make_inquirer(storage_span=span)
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), expected)
                inquirer.get_waiting_storage_span.assert_called_once_with(
                    CacheRequestHandle("waiting", 0)
                )

    def decode_loads(self, host_pool_blocked=False, input_arrived=True):
        ready, pending = FakeReq(seqlen=30), FakeReq(seqlen=70)
        prealloc = decode_queue(
            ListKind.PD_PREALLOC,
            [
                DecodeRequest(
                    req=ready, kv_receiver=None, waiting_for_input=input_arrived
                ),
                DecodeRequest(req=pending, kv_receiver=None),
            ],
        )
        inquirer = replace(
            self.make_inquirer(disaggregation_mode=DisaggregationMode.DECODE),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (0, 0.0)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_stats=SchedulerStats,
            get_disagg_decode_prealloc_queue=lambda: SimpleNamespace(
                queue=prealloc,
                host_pool_blocked=host_pool_blocked,
                transfer_queue=SimpleNamespace(num_host_staged_landed=2),
            ),
            get_request_lists=lambda: {
                ListKind.WAITING: [],
                ListKind.PD_PREALLOC: prealloc,
                ListKind.PD_RECEIVING: decode_queue(ListKind.PD_RECEIVING),
                ListKind.PD_RETRACTED: IndexedReqList(ListKind.PD_RETRACTED),
            },
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(f"{module}.get_parallel", return_value=SimpleNamespace(dp_rank=0)),
        ):
            return inquirer.get_loads()

    def test_decode_loads_count_prealloc_requests_waiting_for_input(self):
        """A preallocated request whose input has arrived is ready, with its tokens."""
        loads = self.decode_loads()
        self.assertEqual(loads.disaggregation.decode_prealloc_queue_reqs, 2)
        self.assertEqual(loads.queues.prealloc_ready, 1)
        self.assertEqual(loads.num_prealloc_ready_tokens, 30)
        self.assertEqual(loads.disaggregation.decode_host_pool_blocked, 0)
        self.assertEqual(loads.disaggregation.decode_host_staged_landed_reqs, 2)

    def test_decode_loads_report_a_full_host_pool_holding_a_ready_request(self):
        loads = self.decode_loads(host_pool_blocked=True)
        self.assertEqual(loads.disaggregation.decode_host_pool_blocked, 1)

    def get_loads_with_used_tokens(self, inquirer, num_used_tokens):
        inquirer = replace(
            inquirer,
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (num_used_tokens, 0.0)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_stats=SchedulerStats,
            get_request_lists=lambda: {},
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(f"{module}.get_parallel", return_value=SimpleNamespace(dp_rank=0)),
        ):
            return inquirer.get_loads()

    def test_total_tokens_count_the_rest_of_a_chunked_prefill(self):
        """The unprefilled part of the chunked request counts toward the DP load."""
        loads = self.get_loads_with_used_tokens(self.make_inquirer(), 200)

        # 200 KV tokens in use + 100 waiting + (50 - 10) still to prefill.
        self.assertEqual(loads.num_total_tokens, 340)
        self.assertEqual(loads.num_active_tokens, 340)

    def test_total_tokens_count_a_just_run_chunk_once(self):
        """A chunk already allocated in the KV pool is not counted again as unprefilled,
        though prefix_len only reaches it on the next scheduling pass."""
        chunked_req = SimpleNamespace(
            seqlen=16384, prefix_len=0, kv=SimpleNamespace(kv_allocated_len=4096)
        )
        inquirer = replace(
            self.make_inquirer(),
            get_waiting_queue=lambda: [],
            get_chunked_req=lambda: chunked_req,
        )
        loads = self.get_loads_with_used_tokens(inquirer, 4096)

        self.assertEqual(loads.num_total_tokens, 16384)

    def test_storage_exclusion_requires_per_request_matching(self):
        for prefix_matched, expected in ((True, 60), (False, 65)):
            with self.subTest(prefix_matched=prefix_matched):
                inquirer = self.make_inquirer(
                    waiting_queue_prefix_matched=prefix_matched,
                    storage_span=(20, 80),
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), expected)
                if not prefix_matched:
                    inquirer.get_waiting_storage_span.assert_not_called()

    def test_storage_exclusion_does_not_change_decode(self):
        for prefix_matched in (False, True):
            with self.subTest(prefix_matched=prefix_matched):
                inquirer = self.make_inquirer(
                    waiting_queue_prefix_matched=prefix_matched,
                    storage_span=(20, 100),
                    disaggregation_mode=DisaggregationMode.DECODE,
                )
                self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 0)
                inquirer.get_waiting_storage_span.assert_not_called()

    def test_num_resident_tokens_sums_running_waiting_and_chunked_requests(self):
        inquirer = replace(
            self.make_inquirer(),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (200, 0.2)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(
                reqs=[FakeReq(seqlen=4096), FakeReq(seqlen=8192)]
            ),
            get_stats=SchedulerStats,
            get_request_lists=lambda: {},
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(f"{module}.get_parallel", return_value=SimpleNamespace(dp_rank=0)),
        ):
            loads = inquirer.get_loads()

        # running (4096 + 8192) + waiting (100) + chunked (50)
        self.assertEqual(loads.num_resident_tokens, 12438)
        self.assertEqual(loads.to_dict({"core"})["num_resident_tokens"], 12438)

    def test_decode_loads_num_resident_tokens_includes_pd_queues(self):
        loads = self.decode_loads()
        # waiting (100) + prealloc (30 + 70) + chunked (50)
        self.assertEqual(loads.num_resident_tokens, 250)

    def test_prefill_loads_num_resident_tokens_includes_room_waiters_and_sending(self):
        bootstrap = IndexedReqList(ListKind.PD_BOOTSTRAP)
        move([FakeReq(seqlen=1000)], bootstrap)
        room_waiters = IndexedReqList(
            ListKind.PD_ROOM_WAITERS, req_of=lambda item: item[0]
        )
        move([(FakeReq(seqlen=2000),)], room_waiters)
        sending = IndexedReqList(ListKind.PD_SENDING)
        move([FakeReq(seqlen=4000)], sending)

        inquirer = replace(
            self.make_inquirer(disaggregation_mode=DisaggregationMode.PREFILL),
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_kv_token_stats=lambda: (4000, 0.4)
                )
            ),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            get_running_batch=lambda: SimpleNamespace(reqs=[FakeReq(seqlen=500)]),
            get_stats=SchedulerStats,
            get_request_lists=lambda: {
                ListKind.WAITING: [],
                ListKind.PD_BOOTSTRAP: bootstrap,
                ListKind.PD_ROOM_WAITERS: room_waiters,
                ListKind.PD_SENDING: sending,
            },
            get_total_prefill_uncached_tokens=lambda: 0,
            get_total_prefill_busy_us=lambda: 0,
            get_decode_moment_totals=lambda: (0,),
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(f"{module}.get_parallel", return_value=SimpleNamespace(dp_rank=0)),
        ):
            loads = inquirer.get_loads()

        # running (500) + waiting (100) + bootstrap (1000) + room_waiters (2000)
        # + sending (4000) + chunked (50)
        self.assertEqual(loads.num_resident_tokens, 7650)
        # PD_ROOM_WAITERS and PD_SENDING do not inflate num_waiting_reqs.
        self.assertEqual(loads.num_waiting_reqs, 2)


if __name__ == "__main__":
    unittest.main()
