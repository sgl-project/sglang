import unittest
from array import array
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.scheduler_components.load_inquirer import (
    SchedulerLoadInquirer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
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
            get_max_running_requests=lambda: 10,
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
            get_disagg_prefill_bootstrap_queue=None,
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
            SchedulerLoadInquirer.get_input_token_load(inquirer),
            65,
        )

    def test_waiting_tokens_use_exact_match_when_prefix_matching_is_done(self):
        inquirer = self.make_inquirer(waiting_queue_prefix_matched=True)

        self.assertEqual(
            SchedulerLoadInquirer.get_input_token_load(inquirer),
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
                self.assertEqual(inquirer.get_input_token_load(), expected)
                inquirer.get_waiting_storage_span.assert_called_once_with(
                    CacheRequestHandle("waiting", 0)
                )

    def get_full_loads(
        self,
        prealloc=(),
        host_pool_blocked=False,
        disaggregation_mode=DisaggregationMode.DECODE,
        **overrides,
    ):
        """An inquirer's whole snapshot (decode by default), with ``prealloc`` queued."""
        prealloc = decode_queue(ListKind.PD_PREALLOC, list(prealloc))
        inquirer = replace(
            self.make_inquirer(disaggregation_mode=disaggregation_mode),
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
            **{
                "get_request_lists": lambda: {
                    ListKind.WAITING: [],
                    ListKind.PD_PREALLOC: prealloc,
                    ListKind.PD_RECEIVING: decode_queue(ListKind.PD_RECEIVING),
                    ListKind.PD_RETRACTED: IndexedReqList(ListKind.PD_RETRACTED),
                },
                "get_total_prefill_uncached_tokens": lambda: 0,
                "get_total_prefill_busy_us": lambda: 0,
                "get_decode_moment_totals": lambda: (0,),
                **overrides,
            },
        )
        module = "sglang.srt.managers.scheduler_components.load_inquirer"
        with (
            patch(
                f"{module}.get_lora", return_value=SimpleNamespace(enable_lora=False)
            ),
            patch(f"{module}.get_parallel", return_value=SimpleNamespace(dp_rank=0)),
        ):
            return inquirer.get_loads()

    def test_prefill_loads_report_reserved_bootstrap_requests(self):
        """Prefill reports the bootstrap requests decode reserved KV for that
        wait on a metadata buffer, apart from the whole bootstrap queue."""
        bootstrap = IndexedReqList(ListKind.PD_BOOTSTRAP)
        move(
            [
                FakeReq(
                    seqlen=seqlen,
                    num_matched_prefix_tokens=0,
                    cache_request_handle=CacheRequestHandle("bootstrap", i),
                )
                for i, seqlen in enumerate((10, 20, 30))
            ],
            bootstrap,
        )
        loads = self.get_full_loads(
            disaggregation_mode=DisaggregationMode.PREFILL,
            get_request_lists=lambda: {
                ListKind.WAITING: [],
                ListKind.PD_BOOTSTRAP: bootstrap,
                ListKind.PD_ROOM_WAITERS: [],
                ListKind.PD_SENDING: [],
            },
            get_disagg_prefill_bootstrap_queue=lambda: SimpleNamespace(
                num_reserved_reqs=2
            ),
        )
        self.assertEqual(loads.disaggregation.mode, "prefill")
        self.assertEqual(loads.disaggregation.prefill_bootstrap_queue_reqs, 3)
        self.assertEqual(loads.disaggregation.prefill_bootstrap_reserved_reqs, 2)

    def decode_loads(self, host_pool_blocked=False, input_arrived=True):
        ready, pending = FakeReq(seqlen=30), FakeReq(seqlen=70)
        return self.get_full_loads(
            prealloc=[
                DecodeRequest(
                    req=ready, kv_receiver=None, waiting_for_input=input_arrived
                ),
                DecodeRequest(req=pending, kv_receiver=None),
            ],
            host_pool_blocked=host_pool_blocked,
        )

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

    def test_gang_moments_are_reported_by_the_gang_leader_once_it_stepped(self):
        """Only attention-DP rank 0 keeps gang moments, and like the rank's
        own moments they are absent until the first counted step."""
        for gang, expected in (
            ([2.0, 32.0, 62500.0, 544.0, 1e6], [2.0, 32.0, 62500.0, 544.0, 1e6]),
            ([0.0] * 5, None),
            (None, None),
        ):
            with self.subTest(gang=gang):
                loads = self.get_full_loads(
                    get_decode_moment_gang_totals=lambda gang=gang: gang
                )
                self.assertEqual(loads.decode_moments_gang, expected)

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
                self.assertEqual(inquirer.get_input_token_load(), expected)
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
                self.assertEqual(inquirer.get_input_token_load(), 0)
                inquirer.get_waiting_storage_span.assert_not_called()

    def test_pd_prefill_bootstrap_queue_uncached_token_estimation(self):
        matched_handle = CacheRequestHandle("boot_matched", 0)
        storage_handle = CacheRequestHandle("boot_storage", 0)
        unmatched_handle = CacheRequestHandle("boot_unmatched", 0)
        bootstrap_reqs = [
            # Prefetch matched prefix tokens directly.
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=150,
                cache_request_handle=matched_handle,
            ),
            # Prefetch confirmed a storage span without L1 match.
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=0,
                cache_request_handle=storage_handle,
            ),
            # No storage/linker prefetch: falls back to recent cache miss rate (0.25).
            SimpleNamespace(
                seqlen=200,
                num_matched_prefix_tokens=0,
                cache_request_handle=unmatched_handle,
            ),
        ]
        spans = {storage_handle: (0, 120)}
        inquirer = replace(
            self.make_inquirer(
                waiting_queue_prefix_matched=True,
                disaggregation_mode=DisaggregationMode.PREFILL,
            ),
            get_waiting_queue=lambda: [],
            get_chunked_req=lambda: None,
            get_request_lists=lambda: {ListKind.PD_BOOTSTRAP: bootstrap_reqs},
            get_waiting_storage_span=lambda handle: spans.get(handle),
        )
        # (200 - 150) + (200 - 120) + int(200 * 0.25) = 50 + 80 + 50 = 180.
        self.assertEqual(inquirer.get_num_waiting_uncached_tokens(), 180)

    def test_loads_report_the_requests_taken_in_from_the_frontend(self):
        """The snapshot carries the generation requests, and their input tokens
        (or embedding rows), that a TokenizerManager counts as sent to this
        rank: behind the DP controller, the ones naming a rank; batches by
        request; never control messages. A snapshot without a receiver
        reports none. It also carries the windowed hit rate the frontend
        scales those tokens by, unrounded, apart from the per-report one."""

        def generation(num_tokens, routed_dp_rank=None, embeds=False):
            return TokenizedGenerateReqInput(
                rid=f"r{num_tokens}",
                input_text="",
                input_ids=None if embeds else array("q", range(num_tokens)),
                input_embeds=[[0.5]] * num_tokens if embeds else None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(max_new_tokens=1),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                routed_dp_rank=routed_dp_rank,
            )

        recv_reqs = [
            generation(3),
            generation(5, routed_dp_rank=1),
            BatchTokenizedGenerateReqInput(
                batch=[generation(7, routed_dp_rank=1), generation(11)]
            ),
            generation(13, routed_dp_rank=1, embeds=True),
            AbortReq(rid="r3"),
        ]
        module = "sglang.srt.managers.scheduler_components.request_receiver"
        for num_dp_ranks, expected in [(2, (3, 25)), (1, (5, 39))]:
            receiver = SimpleNamespace(received=IntakeCounter())
            with patch(
                f"{module}.get_parallel",
                return_value=SimpleNamespace(num_dp_ranks=num_dp_ranks),
            ):
                SchedulerRequestReceiver._count_received(receiver, recv_reqs)
            loads = self.get_full_loads(get_received=lambda: receiver.received)
            self.assertEqual(
                (loads.total_received_reqs, loads.total_received_tokens),
                expected,
                f"num_dp_ranks={num_dp_ranks}",
            )
            self.assertEqual(
                (loads.num_unreceived_reqs, loads.num_unreceived_uncached_tokens),
                (0, 0),
            )
        loads = self.get_full_loads(get_recent_cache_hit_rate=lambda: 0.123456)
        self.assertEqual(
            (loads.total_received_reqs, loads.total_received_tokens), (0, 0)
        )
        self.assertEqual(
            (loads.cache_hit_rate, loads.recent_cache_hit_rate), (0.0, 0.123456)
        )

    def test_output_token_load_counts_total_generation_including_decoded(self):
        """The 25 tokens `running` has already emitted stay in its score: the
        load is the request's whole estimated generation, not what is left, so
        it matches what the DP controller charged the rank at dispatch."""
        running = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=100),
            output_ids=list(range(25)),
        )
        waiting = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=40),
            output_ids=[],
        )
        inquirer = SimpleNamespace(
            get_running_batch=lambda: SimpleNamespace(reqs=[running]),
            get_waiting_queue=lambda: [waiting],
            get_chunked_req=lambda: None,
        )

        self.assertEqual(
            SchedulerLoadInquirer.get_output_token_load(inquirer),
            140,
        )

    def test_output_token_load_clamps_unbounded_request_to_ceiling(self):
        """A `max_new_tokens=None` request is resolved scheduler-side to a
        context-sized cap; scoring it at face value would let one request swamp
        the rank's decode score, so it is clamped to
        `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`."""
        unbounded = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=131_000),
            output_ids=[],
        )
        short = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=40),
            output_ids=[],
        )
        inquirer = SimpleNamespace(
            get_running_batch=lambda: SimpleNamespace(reqs=[unbounded]),
            get_waiting_queue=lambda: [short],
            get_chunked_req=lambda: None,
        )

        with envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.override(4096):
            self.assertEqual(
                SchedulerLoadInquirer.get_output_token_load(inquirer),
                4096 + 40,
            )

    def test_output_token_load_includes_chunked_req(self):
        chunked = SimpleNamespace(
            sampling_params=SimpleNamespace(max_new_tokens=30),
            output_ids=[],
        )
        inquirer = SimpleNamespace(
            get_running_batch=lambda: SimpleNamespace(reqs=[]),
            get_waiting_queue=lambda: [],
            get_chunked_req=lambda: chunked,
        )

        self.assertEqual(SchedulerLoadInquirer.get_output_token_load(inquirer), 30)


if __name__ == "__main__":
    unittest.main()
