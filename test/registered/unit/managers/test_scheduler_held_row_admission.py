"""Prefill admission groups requests by input format and multi-item scoring mode."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import RetractionAction
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    PrefillOutcome,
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
    session = None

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
        self.counted_reqs = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = 0
        self.chunked_req_waits = False

    def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
        self._admit(req)
        return None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size, *, match):
        match.keep()
        self._admit(req)
        return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)


class _BatchBuilt(Exception):
    pass


class TestHeldRowAdmission(CustomTestCase):
    def _scheduler(self, running, final_chunk, waiting, adder_class=_Adder):
        s = Scheduler.__new__(Scheduler)
        s.device = "cpu"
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
        s.schedule_planner.next_chunk_tokens.return_value = 8192
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: adder_class
        s.page_size = 1
        s.tree_cache = RadixCache.create_simulated()
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.tree_cache.token_to_kv_pool_allocator = s.token_to_kv_pool_allocator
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

    def test_prefill_keeps_input_embeds_separate_from_token_ids(self):
        for first_embeds, bidir_len, resumed in (
            (True, 2, False),
            (False, 2, False),
            (True, -1, False),
            (False, -1, True),
        ):
            with self.subTest(
                first_embeds=first_embeds, bidir_len=bidir_len, resumed=resumed
            ):

                def request(rid, embeds):
                    return _Req(
                        holds_row=resumed and rid == "first",
                        rid=rid,
                        input_len=2 if embeds else 3,
                        input_embeds=[[0.1, 0.2]] * 2 if embeds else None,
                        bidir_prefix_len=-1 if embeds else bidir_len,
                    )

                first = request("first", first_embeds)
                second = request("second", not first_embeds)
                third = request("third", first_embeds)
                self._assert_separate_batches(first, second, third, resumed=resumed)

    def test_mis_delimiters_required_on_all_or_no_prefill_rows(self):
        for first_mis in (True, False):
            with self.subTest(first_mis=first_mis):
                first = _Req(holds_row=False, rid="first", input_len=4)
                second = _Req(holds_row=False, rid="second", input_len=4)
                third = _Req(holds_row=False, rid="third", input_len=4)
                first.multi_item_delimiter_indices = [1, 3] if first_mis else None
                second.multi_item_delimiter_indices = None if first_mis else [1, 3]
                third.multi_item_delimiter_indices = first.multi_item_delimiter_indices
                self._assert_separate_batches(first, second, third, enable_mis=True)

    def _assert_separate_batches(
        self, first, second, third, *, enable_mis=False, resumed=False
    ):
        s = self._scheduler(
            running=[],
            final_chunk=first,
            waiting=[second, third],
        )
        if not resumed:
            move(items=[first], dst=s.waiting_queue, at=0)

        def capture(can_run_list, *_args, **_kwargs):
            raise _BatchBuilt([r.rid for r in can_run_list])

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS, enable_mis=enable_mis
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
        self.assertEqual(list(s.waiting_queue), [second])


class TestPriorityPrefetchAdmission(CustomTestCase):
    def setUp(self):
        self.victim = _Req(True, "running", 3)
        self.first = _Req(False, "first", 3)
        self.second = _Req(False, "second", 3)
        for req, priority in ((self.victim, 0), (self.first, 2), (self.second, 1)):
            req.priority = priority
            req.cache_request_handle = req.rid
            req.finished = lambda: False
            req.reprefill_action = lambda: RetractionAction.KEEP_OUTPUT
            req.sampling_params = SimpleNamespace(max_new_tokens=8, ignore_eos=True)
            req.time_stats = Mock(wait_queue_entry_time=0.0)

        self.scheduler = Scheduler.__new__(Scheduler)
        self.scheduler.enable_hicache_storage = True
        self.scheduler.enable_lmcache = False
        self.scheduler.enable_unified_cache_external_linker = False
        self.scheduler.enable_priority_preemption = True
        self.scheduler.schedule_planner = SimpleNamespace(bounded_lpm_active=False)
        self.scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        move([self.first, self.second], self.scheduler.waiting_queue)
        self.scheduler.req_to_token_pool = SimpleNamespace(available_size=lambda: 4)
        self.scheduler.beam_coordinator = Mock(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        self.scheduler.truncation_align_size = None
        self.scheduler.max_running_requests = NUM_ROWS
        self.scheduler._prepare_matched_prefetch = lambda req: True
        self.scheduler.request_retirer = Mock()
        self.scheduler.request_retirer.retract.return_value = True

        self.ready = set()
        self.spans = {}
        self.scheduler.tree_cache = SimpleNamespace(
            check_prefetch_progress=Mock(side_effect=self.ready.__contains__),
            pop_prefetch_loaded_span=Mock(side_effect=self.spans.pop),
        )
        self.running = ScheduleBatch(reqs=[self.victim])
        self.scheduler.running_batch = self.running
        self.adder = _Adder()
        self.adder.running_batch = self.running
        self.adder.priority_scheduling_preemption_threshold = 0
        self.adder.memory_budget.remaining_total = 5
        self.adder.memory_budget.total_offset = 8
        self.adder.memory_budget.request_slot_reserve = lambda req: 0
        self.scan = SimpleNamespace(match=lambda req: nullcontext(Mock()))

    def _scan(self):
        with get_context().override_server_args(
            pp_max_micro_batch_size=1, schedule_low_priority_values_first=False
        ):
            self.scheduler._scan_waiting_queue(
                self.adder, self.running, self.scan, 0, None
            )

    def _assert_kept_running(self):
        self.assertEqual(self.running.reqs, [self.victim])
        self.assertEqual(list(self.scheduler.waiting_queue), [self.first, self.second])
        self.assertEqual(self.adder.can_run_list, [])
        self.assertEqual(self.adder.preempt_list, [])
        self.assertEqual(self.adder.memory_budget.total_offset, 8)
        self.scheduler.request_retirer.retract.assert_not_called()
        self.scheduler.tree_cache.pop_prefetch_loaded_span.assert_not_called()

    def test_pending_prefetch_keeps_decode_running_until_a_candidate_is_ready(self):
        self._scan()
        self._assert_kept_running()

        self.ready.add(self.second.rid)
        self.spans[self.second.rid] = (2, 1)
        self._scan()
        self.assertEqual(self.adder.can_run_list, [self.second])
        self.assertEqual(self.adder.preempt_list, [self.victim])
        self.assertEqual(self.running.reqs, [])

    def test_prefetch_completion_rechecks_budget_before_releasing_or_consuming(self):
        def complete(rid):
            self.assertEqual(rid, self.first.rid)
            self.adder.memory_budget.remaining_total = 2
            self.ready.add(rid)
            self.spans[rid] = (2, 1)
            self.scheduler.tree_cache.check_prefetch_progress.side_effect = (
                self.ready.__contains__
            )
            return True

        self.scheduler.tree_cache.check_prefetch_progress.side_effect = complete
        self._scan()
        self._assert_kept_running()
        self.assertEqual(self.spans, {self.first.rid: (2, 1)})

        self.adder.memory_budget.remaining_total = 5
        self._scan()
        self.assertEqual(self.adder.can_run_list, [self.first])
        self.assertEqual(self.adder.preempt_list, [self.victim])
        self.assertEqual(self.spans, {})
        self.assertEqual(
            (self.first.storage_hit_length, self.first.storage_hit_start), (2, 1)
        )
        self.scheduler.tree_cache.pop_prefetch_loaded_span.assert_called_once_with(
            self.first.rid
        )

    def test_priority_preemption_without_storage_prefetch(self):
        self.scheduler.enable_hicache_storage = False
        self._scan()
        self.assertEqual(self.adder.can_run_list, [self.first])
        self.assertEqual(self.adder.preempt_list, [self.victim])
        self.scheduler.tree_cache.check_prefetch_progress.assert_not_called()


if __name__ == "__main__":
    unittest.main()
