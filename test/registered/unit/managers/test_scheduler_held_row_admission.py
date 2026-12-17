"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
a parked chunked request lets no one be admitted ahead of it, and one prefill batch never mixes
bidirectional and input-embeds requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch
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
from sglang.srt.managers.utils import complete_mm_embedding_validations
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False
    mm_embedding_validation_count = 0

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

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self._admit(req)
        return AddReqResult.CONTINUE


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
        s.schedule_planner.next_chunk_tokens.return_value = 8192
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

    def _pending_chunk(self):
        req = _Req(holds_row=True, rid="chunk-owner", input_len=16)
        req.mm_embedding_validation_count = 1
        req.extend_end = 8

        def advance():
            req.prefix_len = 8
            req.extend_end = 16

        req.init_next_round_input = Mock(side_effect=advance)
        return req

    def test_pending_validation_parks_owner_before_init_and_admission(self):
        req = self._pending_chunk()
        queued = [_Req(False, rid=f"queued-{i}") for i in range(2)]
        scheduler = self._scheduler([], req, queued)
        scheduler.enable_priority_preemption = True
        running = ScheduleBatch(reqs=[], batch_is_full=True)
        original_span = (req.prefix_len, req.extend_end)

        with (
            patch.object(scheduler.schedule_planner, "calc_priority") as calc_priority,
            patch.object(scheduler, "get_num_allocatable_reqs") as allocatable,
            patch.object(scheduler, "get_prefill_adder_class") as adder_class,
        ):
            for _ in range(3):
                batch, returned = scheduler._get_new_batch_prefill_raw(None, running)
                self.assertIsNone(batch)
                self.assertIs(returned, running)

        self.assertIs(scheduler.chunked_req, req)
        self.assertEqual((req.prefix_len, req.extend_end), original_span)
        self.assertIs(req.owner_list, scheduler.chunked_reqs)
        self.assertEqual(req.mm_embedding_validation_count, 1)
        self.assertEqual(list(scheduler.waiting_queue), queued)
        self.assertFalse(running.batch_is_full)
        req.init_next_round_input.assert_not_called()
        allocatable.assert_not_called()
        adder_class.assert_not_called()
        calc_priority.assert_not_called()

    def test_completed_validation_advances_next_chunk_once(self):
        req = self._pending_chunk()
        adder = _Adder()

        def advance_chunk(owner, chunk_tokens, truncation_align_size):
            adder.can_run_list.append(owner)
            return owner

        adder.add_chunked_req = Mock(side_effect=advance_chunk)
        scheduler = self._scheduler([], req, [], adder_class=Mock(return_value=adder))
        running = ScheduleBatch(reqs=[])
        complete_mm_embedding_validations([req], torch.tensor([[1, 0, 0, 0]]))
        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt):
                scheduler._get_new_batch_prefill_raw(None, running)
            req.mm_embedding_validation_count = 1
            parked_batch, _ = scheduler._get_new_batch_prefill_raw(None, running)

        self.assertEqual(adder.can_run_list, [req])
        self.assertIsNone(parked_batch)
        self.assertIs(scheduler.chunked_req, req)
        self.assertEqual((req.prefix_len, req.extend_end), (8, 16))
        self.assertIs(req.owner_list, scheduler.chunked_reqs)
        req.init_next_round_input.assert_called_once_with()
        adder.add_chunked_req.assert_called_once_with(
            req,
            scheduler.schedule_planner.next_chunk_tokens.return_value,
            scheduler.truncation_align_size,
        )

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
