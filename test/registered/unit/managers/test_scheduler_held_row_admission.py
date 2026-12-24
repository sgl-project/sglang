"""A request that already holds a req_to_token row is not counted twice at admission (#38118, #35537),
a parked chunked request lets no one be admitted ahead of it, and one prefill batch never mixes
bidirectional and input-embeds requests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

NUM_ROWS = 4


class _Req:
    owner_list = None
    pp_linker_verdict_pending = False
    m31_draft_restore_tokens = 0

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
        s._pd_prefetch_reserved = {}
        s._pd_prefetch_pending_rids = set()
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

    def test_interrupted_chunk_keeps_its_row_until_the_second_finishes(self):
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )
        from sglang.srt.managers.scheduler_components.pp_chunk_pair import PPChunkPair

        step = 8192
        charges = []

        class _PairAdder(_Adder):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rem_chunk_tokens = step

            def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
                charges.append((req.rid, chunk_tokens))
                if not chunk_tokens:
                    self.counted_reqs.append(req)
                    return req
                self._admit(req)
                return req if req.rid == "long" else None

            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                if has_chunked_req:
                    return AddReqResult.OTHER
                self._admit(req)
                self.new_chunked_req = req
                return AddReqResult.CONTINUE

        long = _Req(True, "long", 16 * step, 2 * step)
        mid = _Req(False, "mid", 12 * step, 10 * step)
        for req in (long, mid):
            req.pending_bootstrap = True
            req.session = req.multimodal_inputs = None
            req.extend_end = req.external_cache_hit_length = req.prefix_len
            req.host_hit_length = 0
            req.return_logprob = False
            req.is_dllm = lambda: False

        s = self._scheduler([], long, [mid], _PairAdder)
        s.pp_chunk_pair = PPChunkPair()
        s.schedule_planner.ranker = ShortestPrefillFirstRanker(None, 0.2)

        def capture(can_run_list, *_args, chunked_req, **_kwargs):
            raise _BatchBuilt([r.rid for r in can_run_list], chunked_req)

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            get_parallel().override(pp_rank=0),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            for users, partial in ((["mid"], mid), (["mid"], None), (["long"], long)):
                with self.assertRaises(_BatchBuilt) as built:
                    s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
                self.assertEqual(built.exception.args, (users, partial))
                self.assertIs(long.owner_list, s.chunked_reqs)
                if partial is mid:
                    mid.kv.holds_kv = True
                    self.assertEqual(list(s.chunked_reqs), [mid, long])
        self.assertEqual(s.pp_chunk_pair.interruptions, 1)
        self.assertEqual(
            charges, [("long", 0), ("long", 0), ("mid", step), ("long", step)]
        )
        self.assertIs(mid.owner_list, s.prefill_launched_reqs)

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
