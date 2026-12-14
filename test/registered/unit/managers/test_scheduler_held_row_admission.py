"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
a parked chunked request lets no one be admitted ahead of it, and one prefill batch never mixes
bidirectional and input-embeds requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    SchedulePlanner,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False

    def __init__(
        self,
        holds_row,
        rid=None,
        input_len=0,
        prefix_len=0,
        input_embeds=None,
        bidir_prefix_len=-1,
    ):
        self.rid = rid
        self.origin_input_ids = [0] * input_len
        self.output_ids = []
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.num_matched_prefix_tokens = prefix_len
        self.prefix_len = prefix_len
        self.arrival_processed_tokens = 0
        self.cache_request_handle = None
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv = SimpleNamespace(holds_kv=holds_row)
        self.beam_group = None
        self.token_indices_to_pool = None
        self.input_embeds = input_embeds
        self.bidir_prefix_len = bidir_prefix_len

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)

    def init_next_round_input(self, tree_cache=None, **_):
        pass


class _Adder(PrefillAdder):
    """Admits whatever the gate lets through; the final chunk joins first."""

    def __init__(self, *args, **kwargs):
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0

    def add_chunked_req(self, req, truncation_align_size=None):
        self.can_run_list.append(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def committed_chunk_probe(self, chunked_req):
        return lambda req: True

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _SharingAdder(_Adder):
    """The chunked request runs a mid-prefill chunk that leaves 1024 tokens of the
    pass; as in PrefillAdder, a request that would start a second chunked prefill
    beside it ends admission."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rem_chunk_tokens = 1024

    def add_chunked_req(self, req, truncation_align_size=None):
        self.can_run_list.append(req)
        return req

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        if len(req.origin_input_ids) > self.rem_chunk_tokens:
            return AddReqResult.OTHER
        self.rem_chunk_tokens -= len(req.origin_input_ids)
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _ParkingAdder(_Adder):
    """The chunked request finds no budget and stays out of the batch."""

    def add_chunked_req(self, req, truncation_align_size=None):
        return req


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, running, final_chunk, waiting, adder_class=_Adder):
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.schedule_planner.continuing_chunk_limit.return_value = None
        s.schedule_planner.fits_shared_chunk.return_value = True
        s.schedule_planner.needs_consensus_clock = False
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.page_size = 1
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = NUM_ROWS
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.spec_algorithm = None
        # The final chunk and the running requests hold rows; one row is free.
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - len(running) - 1
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def _admitted(self, disaggregation_mode):
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        final_chunk = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(running, final_chunk, [waiting])

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS,
                disaggregation_mode=disaggregation_mode.value,
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
        return (
            built.exception.args[0],
            running_batch.batch_is_full,
            final_chunk,
            waiting,
        )

    def test_final_chunk_leaves_the_free_row_to_a_waiting_request(self):
        for mode in (DisaggregationMode.NULL, DisaggregationMode.PREFILL):
            with self.subTest(mode=mode):
                can_run_list, batch_is_full, final_chunk, waiting = self._admitted(mode)
                self.assertEqual(can_run_list, [final_chunk, waiting])
                self.assertFalse(batch_is_full)

    def _shared_pass(self, waiting, *, adder_class=_SharingAdder, page_size=1):
        """Run one pass beside a continuing chunk under chunk sharing; return the
        chunk, the batch built, and a spy on the join check."""
        running = [_Req(holds_row=True), _Req(holds_row=True)]
        chunk = _Req(holds_row=True)
        s = self._scheduler(running, chunk, waiting, adder_class)
        s.page_size = page_size
        s.schedule_planner = SchedulePlanner(
            "fcfs",
            RadixCache.create_simulated(),
            False,
            False,
            False,
            prefill_chunk_share_min_tokens=1024,
        )
        s.schedule_planner.calc_priority = lambda waiting, *args, **kwargs: list(
            waiting
        )
        s.schedule_planner.continuing_chunk_limit = Mock(return_value=3072)

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            patch.object(
                s.schedule_planner,
                "fits_shared_chunk",
                wraps=s.schedule_planner.fits_shared_chunk,
            ) as fits,
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=running),
                )
        return s, chunk, built.exception.args[0], fits

    def test_chunk_share_passes_over_a_request_too_long_to_join(self):
        """Under chunk sharing, a request too long for what the continuing chunk
        leaves keeps its queue place and no longer blocks a shorter one behind it."""
        cold = _Req(holds_row=False, input_len=200000)
        turn = _Req(holds_row=False, input_len=500)
        s, chunk, built, _ = self._shared_pass([cold, turn])
        self.assertEqual(built, [chunk, turn])
        self.assertEqual(list(s.waiting_queue), [cold])

    def test_chunk_share_pass_over_is_bounded(self):
        """The pass-over ends where no later request can join: under a page left
        in the pass, or past the requests the chunk cap reserved room for, so a
        capped pass does not walk a long waiting queue."""

        class _UnderAPageAdder(_SharingAdder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = 32

        def cold():
            return _Req(holds_row=False, input_len=200000)

        turn = _Req(holds_row=False, input_len=500)
        window = WAITING_QUEUE_PREFIX_MATCH_MAX
        for name, waiting, kwargs, checks in [
            (
                "past the scan window",
                [*(cold() for _ in range(window)), turn],
                {},
                window,
            ),
            (
                "under a page left",
                [cold(), cold(), turn],
                dict(adder_class=_UnderAPageAdder, page_size=64),
                1,
            ),
        ]:
            with self.subTest(name):
                s, chunk, built, fits = self._shared_pass(waiting, **kwargs)
                self.assertEqual(built, [chunk])
                self.assertEqual(fits.call_count, checks)
                self.assertEqual(list(s.waiting_queue), waiting)

    def test_chunk_cap_counts_only_requests_that_can_join(self):
        """The continuing chunk is capped for at most as many waiting requests
        as admission can still add: none once the rows are full or the KV budget
        admits no one, so such a pass is not capped for nothing."""

        class _NoTokenAdder(_Adder):
            def budget_state(self):
                return AddReqResult.NO_TOKEN

        for num_running, adder_class, expected in [
            (2, _Adder, 1),
            (3, _Adder, 0),
            (2, _NoTokenAdder, 0),
        ]:
            with self.subTest(running=num_running, adder=adder_class.__name__):
                running = [_Req(holds_row=True) for _ in range(num_running)]
                s = self._scheduler(
                    running, _Req(holds_row=True), [_Req(False)], adder_class
                )
                with (
                    get_context().override_server_args(
                        pp_max_micro_batch_size=NUM_ROWS
                    ),
                    patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    try:
                        s._get_new_batch_prefill_raw(
                            prefill_delayer_single_pass=None,
                            running_batch=ScheduleBatch(reqs=running),
                        )
                    except _BatchBuilt:
                        pass
                kwargs = s.schedule_planner.continuing_chunk_limit.call_args.kwargs
                self.assertEqual(kwargs["join_slots"], expected)
                # The KV check is the adder's, bound to the continuing chunk.
                self.assertTrue(kwargs["kv_admits"](_Req(holds_row=False)))

    def test_parked_chunk_admits_no_waiting_request(self):
        running = [_Req(holds_row=True)]
        parked = _Req(holds_row=True)
        waiting = _Req(holds_row=False)
        running_batch = ScheduleBatch(reqs=running)
        s = self._scheduler(running, parked, [waiting], _ParkingAdder)
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            new_batch, _ = s._get_new_batch_prefill_raw(
                prefill_delayer_single_pass=None, running_batch=running_batch
            )
        self.assertIsNone(new_batch)
        self.assertIs(s.chunked_req, parked)
        self.assertEqual(list(s.waiting_queue), [waiting])

    def test_bidir_and_input_embeds_requests_stay_in_separate_prefill_batches(self):
        for first_embeds in (True, False):
            with self.subTest(first_embeds=first_embeds):
                first = _Req(
                    holds_row=False,
                    rid="first",
                    input_len=0 if first_embeds else 4,
                    input_embeds=[[0.1, 0.2]] if first_embeds else None,
                    bidir_prefix_len=-1 if first_embeds else 2,
                )
                second = _Req(
                    holds_row=False,
                    rid="second",
                    input_len=4 if first_embeds else 0,
                    input_embeds=None if first_embeds else [[0.3, 0.4]],
                    bidir_prefix_len=2 if first_embeds else -1,
                )
                third = _Req(
                    holds_row=False,
                    rid="third",
                    input_len=0 if first_embeds else 4,
                    input_embeds=[[0.5, 0.6]] if first_embeds else None,
                    bidir_prefix_len=-1 if first_embeds else 2,
                )
                s = self._scheduler(
                    running=[],
                    final_chunk=first,
                    waiting=[second, third],
                )
                move(items=[first], dst=s.waiting_queue, at=0)

                def capture(can_run_list, *_args, **_kwargs):
                    raise _BatchBuilt([r.rid for r in can_run_list])

                with (
                    get_context().override_server_args(
                        pp_max_micro_batch_size=NUM_ROWS
                    ),
                    patch.object(ScheduleBatch, "init_new", side_effect=capture),
                    patch("sglang.srt.managers.scheduler.set_time_batch"),
                ):
                    with self.assertRaises(_BatchBuilt) as built:
                        s._get_new_batch_prefill_raw(
                            prefill_delayer_single_pass=None,
                            running_batch=ScheduleBatch(reqs=[]),
                        )
                self.assertEqual(built.exception.args[0], ["first", "third"])


if __name__ == "__main__":
    unittest.main()
