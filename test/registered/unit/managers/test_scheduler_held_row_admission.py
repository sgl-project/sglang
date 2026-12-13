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
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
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
        self.kv = SimpleNamespace(holds_kv=holds_row, holds_mamba=False)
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

    def add_chunked_req(self, req, *, commit_unfinished: bool = False):
        self.can_run_list.insert(0, req)
        return None

    def hold_chunked_req(self, req):
        return False

    def release_chunked_req_hold(self):
        pass

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.can_run_list.append(req)
        return AddReqResult.CONTINUE


class _ParkingAdder(_Adder):
    """The chunked request finds no budget and stays out of the batch."""

    def add_chunked_req(self, req, *, commit_unfinished: bool = False):
        return req


class _HoldFirstAdder(_Adder):
    """Models Hold-First admission through Scheduler._get_new_batch_prefill_raw."""

    def __init__(self, *args, chunk_finishes, ahead_fails_no_token=False, **kwargs):
        super().__init__()
        self.chunk_finishes = chunk_finishes
        self.ahead_fails_no_token = ahead_fails_no_token
        self.held = False
        self.events = []

    def hold_chunked_req(self, req):
        self.held = True
        self.events.append(("hold", req.rid))
        return True

    def release_chunked_req_hold(self):
        self.held = False
        self.events.append(("release",))

    def add_chunked_req(self, req, *, commit_unfinished: bool = False):
        self.events.append(("chunk", req.rid, commit_unfinished))
        self.can_run_list.insert(0, req)
        return None if self.chunk_finishes else req

    def batch_is_full_after_rejection(self, req):
        return True

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self.events.append(("one", req.rid, has_chunked_req))
        if self.ahead_fails_no_token and has_chunked_req:
            return AddReqResult.NO_TOKEN
        self.can_run_list.append(req)
        if not has_chunked_req:
            self.new_chunked_req = req
            return AddReqResult.OTHER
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

    def test_spf_hold_first_admits_ahead_finishes_chunk_and_starts_behind(self):
        """Case 3 end-to-end in Scheduler._get_new_batch_prefill_raw:
        ahead A runs first, L finishes and clears self.chunked_req, then behind D
        starts chunking with has_chunked_req=False — each candidate visited once."""
        policy = SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        chunk = _Req(holds_row=True, rid="L", input_len=8000)
        short = _Req(holds_row=False, rid="A", input_len=3000)
        long_behind = _Req(holds_row=False, rid="D", input_len=60000)
        d_inits = []
        long_behind.init_next_round_input = lambda *a, **kw: d_inits.append(1)

        s = self._scheduler([], chunk, [long_behind, short])
        s.schedule_planner = policy
        adders = []

        def make_adder(*args, **kwargs):
            adders.append(_HoldFirstAdder(chunk_finishes=True, *args, **kwargs))
            return adders[-1]

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            patch.object(policy, "_compute_prefix_matches", return_value=set()),
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )

        self.assertEqual([r.rid for r in built.exception.args[0]], ["L", "A", "D"])
        self.assertEqual(len(d_inits), 1)
        self.assertIs(s.chunked_req, long_behind)
        self.assertEqual(
            adders[0].events,
            [
                ("hold", "L"),
                ("one", "A", True),
                ("release",),
                ("chunk", "L", True),
                ("one", "D", False),
            ],
        )

    def test_spf_hold_first_skips_behind_when_ahead_hits_no_token(self):
        """Case 3c: when ahead A hits NO_TOKEN, L still commits and finishes,
        and behind D is not admitted over A."""
        policy = SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        chunk = _Req(holds_row=True, rid="L", input_len=8000)
        short = _Req(holds_row=False, rid="A", input_len=3000)
        long_behind = _Req(holds_row=False, rid="D", input_len=60000)

        s = self._scheduler([], chunk, [long_behind, short])
        s.schedule_planner = policy
        adders = []

        def make_adder(*args, **kwargs):
            adders.append(
                _HoldFirstAdder(
                    chunk_finishes=True, ahead_fails_no_token=True, *args, **kwargs
                )
            )
            return adders[-1]

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            patch.object(policy, "_compute_prefix_matches", return_value=set()),
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )

        self.assertEqual([r.rid for r in built.exception.args[0]], ["L"])
        self.assertIsNone(s.chunked_req)
        self.assertEqual(
            adders[0].events,
            [
                ("hold", "L"),
                ("one", "A", True),
                ("release",),
                ("chunk", "L", True),
            ],
        )

    def test_spf_hold_first_parked_chunk_sets_prefill_admission_no_token(self):
        """When the held continuation parks at final add_chunked_req after an
        ahead waiter stopped at OTHER (e.g. prefill_max_requests), PD prefill
        still marks prefill_admission_no_token and omits the parked chunk from
        the batch."""
        policy = SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        chunk = _Req(holds_row=True, rid="L", input_len=8000)
        short = _Req(holds_row=False, rid="A", input_len=3000)
        long_behind = _Req(holds_row=False, rid="D", input_len=60000)

        class _ParkAfterHoldAdder(_HoldFirstAdder):
            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                self.events.append(("one", req.rid, has_chunked_req))
                self.can_run_list.append(req)
                return AddReqResult.OTHER

            def add_chunked_req(self, req, *, commit_unfinished: bool = False):
                self.events.append(("chunk", req.rid, commit_unfinished))
                # Park without inserting req into can_run_list.
                return req

        s = self._scheduler([], chunk, [long_behind, short])
        s.schedule_planner = policy
        s.prefill_admission_no_token = False
        s.has_bootstrapped_parked_chunk = lambda: True
        adders = []
        captured = {}

        def make_adder(*args, **kwargs):
            adders.append(_ParkAfterHoldAdder(chunk_finishes=False, *args, **kwargs))
            return adders[-1]

        def capture(can_run_list, *args, chunked_req=None, **kwargs):
            captured["chunked_req"] = chunked_req
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            patch.object(policy, "_compute_prefix_matches", return_value=set()),
            get_context().override_server_args(
                pp_max_micro_batch_size=NUM_ROWS,
                disaggregation_mode=DisaggregationMode.PREFILL.value,
            ),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )

        self.assertTrue(s.prefill_admission_no_token)
        self.assertEqual([r.rid for r in built.exception.args[0]], ["A"])
        self.assertIsNone(captured["chunked_req"])
        self.assertIs(s.chunked_req, chunk)
        self.assertEqual(
            adders[0].events,
            [
                ("hold", "L"),
                ("one", "A", True),
                ("release",),
                ("chunk", "L", True),
            ],
        )

    def test_spf_hold_first_resumes_unvisited_ahead_waiter_before_behind(self):
        """If the first ahead waiter returns OTHER without joining (e.g. lost
        host hit), remaining unvisited ahead waiters run before behind_candidates."""
        policy = SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        chunk = _Req(holds_row=True, rid="L", input_len=8000)
        ahead_lost = _Req(holds_row=False, rid="A1", input_len=64)
        ahead_tiny = _Req(holds_row=False, rid="A2", input_len=128)
        long_behind = _Req(holds_row=False, rid="D", input_len=60000)

        class _FirstAheadOtherAdder(_HoldFirstAdder):
            def add_one_req(self, req, has_chunked_req, truncation_align_size):
                self.events.append(("one", req.rid, has_chunked_req))
                if req.rid == "A1":
                    return AddReqResult.OTHER
                self.can_run_list.append(req)
                if req.rid == "D":
                    self.new_chunked_req = req
                    return AddReqResult.OTHER
                return AddReqResult.CONTINUE

        s = self._scheduler([], chunk, [long_behind, ahead_tiny, ahead_lost])
        s.schedule_planner = policy
        s._drop_unadmitted_match = Mock()
        adders = []

        def make_adder(*args, **kwargs):
            adders.append(_FirstAheadOtherAdder(chunk_finishes=True, *args, **kwargs))
            return adders[-1]

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        s.get_prefill_adder_class = lambda: make_adder
        with (
            patch.object(policy, "_compute_prefix_matches", return_value=set()),
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )

        self.assertEqual([r.rid for r in built.exception.args[0]], ["L", "A2", "D"])
        self.assertIs(s.chunked_req, long_behind)
        self.assertEqual(
            adders[0].events,
            [
                ("hold", "L"),
                ("one", "A1", True),
                ("release",),
                ("chunk", "L", True),
                ("one", "A2", False),
                ("one", "D", False),
            ],
        )

    def test_bounded_lpm_generator_exhausts_without_len(self):
        """Admitting the last bounded-LPM generator candidate with budget left
        must not call len() on the candidate generator."""
        first = _Req(holds_row=False, rid="B1", input_len=64)
        second = _Req(holds_row=False, rid="B2", input_len=64)
        s = self._scheduler([], _Req(holds_row=True, rid="C"), [first, second])
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: NUM_ROWS)
        s.schedule_planner = Mock(
            bounded_lpm_active=True,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: (req for req in list(waiting)),
            allows_admission=lambda req: True,
            mark_admission_skipped=lambda req: None,
        )

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=NUM_ROWS),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_BatchBuilt) as built:
                s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )

        self.assertEqual([r.rid for r in built.exception.args[0]], ["B1", "B2"])


if __name__ == "__main__":
    unittest.main()
