"""Prefill admission groups requests by input format and multi-item scoring mode."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.inflight_prompt_cache import InflightPromptCache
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
        self.remaining_mm_patches = None
        self.rem_chunk_tokens = 0
        self.chunked_req_waits = False
        self._chunked_hold = None

    def add_chunked_req(
        self, req, chunk_tokens, truncation_align_size=None, *, expandable=False
    ):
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
        s.inflight_prompt_cache = None
        s.device = "cpu"
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        if final_chunk is not None:
            move([final_chunk], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.schedule_planner.plan_chunked_req.return_value = (8192, None)
        s.schedule_planner.needs_consensus_clock = False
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
        # Account for the rows held by running requests and any final chunk.
        held_rows = len(running) + int(final_chunk is not None)
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: NUM_ROWS - held_rows
        )
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        return s

    def test_identical_prompt_waits_for_first_prefill_checkpoint(self):
        """Identical waiting prompts must not both enter the first prefill batch."""
        first = _Req(holds_row=False, rid="leader", input_len=1024)
        second = _Req(holds_row=False, rid="follower", input_len=1024)
        third = _Req(holds_row=False, rid="third", input_len=1024)
        for req in (first, second, third):
            req.origin_input_ids = array("q", req.origin_input_ids)
            req._compute_max_prefix_len = lambda length: length - 1
            req.input_embeds = None
            req.multimodal_inputs = None
            req.extra_key = None
            req.cache_salt = None
            req.skip_radix_cache_insert = False
            req.return_logprob = False
            req.session = None
            req.positional_embed_overrides = None
            req.is_retracted = False
            req.finished = lambda: False

        s = self._scheduler([], None, [first, second, third])
        s.page_size = 64
        s.schedule_planner.bounded_lpm_active = True
        s.tree_cache.window_reprefill_tail_tokens = lambda req: 0
        s.inflight_prompt_cache = InflightPromptCache(s.tree_cache, s.page_size)
        s.tree_cache.supports_prefix_sharing = lambda: True
        s.tree_cache.supports_mamba = lambda: False

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS,
                disaggregation_mode=DisaggregationMode.NULL.value,
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
            self.assertEqual(built.exception.args[0], [first])
            self.assertEqual(list(s.waiting_queue), [second, third])
            self.assertEqual(
                s.schedule_planner.mark_admission_skipped.call_args_list,
                [call(second), call(third)],
            )

            # The first request's successful checkpoint makes its KV visible.
            first.prefix_len = len(first.origin_input_ids)
            second.prefix_len = third.prefix_len = 960
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
            self.assertEqual(built.exception.args[0], [second, third])

    def test_unadmitted_request_is_not_registered(self):
        class RejectAdder(_Adder):
            def add_one_req(self, req, has_chunked_req, truncation_align_size, *, match):
                if self.can_run_list:
                    return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.OTHER)
                return super().add_one_req(
                    req, has_chunked_req, truncation_align_size, match=match
                )

        first = _Req(holds_row=False, rid="first", input_len=64)
        queued = _Req(holds_row=False, rid="queued", input_len=64)
        queued.kv.holds_mamba = False
        s = self._scheduler([], None, [first, queued], RejectAdder)
        s.tree_cache.supports_prefix_sharing = lambda: True
        s.tree_cache.supports_mamba = lambda: False
        s.inflight_prompt_cache = Mock(should_wait=lambda req: False)

        with (
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS,
                disaggregation_mode=DisaggregationMode.NULL.value,
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=_BatchBuilt),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
            self.assertRaises(_BatchBuilt),
        ):
            s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))

        self.assertEqual(list(s.waiting_queue), [queued])
        s.inflight_prompt_cache.admit.assert_called_once_with(first, is_chunked=False)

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


if __name__ == "__main__":
    unittest.main()
