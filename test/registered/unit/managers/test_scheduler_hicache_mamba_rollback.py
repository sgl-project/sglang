"""Rollback deferred Mamba COW state and slot when admission defers."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.dllm.admission import DllmAdmission
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillOutcome,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.prefill_match import PendingStateInit, take_pending_state_init
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSchedulerHiCacheMambaRollback(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _build_fixture(
        self,
        *,
        trigger: str,
        session: Session | None = None,
        active_session_slot: SessionSlot | None = None,
    ):
        free_mamba_slots = [10, 11, 12]

        class _FakeMambaAlloc:
            def alloc(self, n):
                if len(free_mamba_slots) < n:
                    return None
                slots = free_mamba_slots[:n]
                del free_mamba_slots[:n]
                return torch.tensor(slots, dtype=torch.int64)

            def free(self, idxs):
                free_mamba_slots.extend(idxs.reshape(-1).tolist())

            def alloc_group_begin(self, count=0):
                pass

            def alloc_group_end(self):
                pass

        mamba_alloc = _FakeMambaAlloc()
        req_to_token_pool = SimpleNamespace(
            available_size=lambda: 16,
            mamba_allocator=mamba_alloc,
        )
        token_to_kv_pool_allocator = SimpleNamespace(
            available_size=lambda: 10000,
            state_slots=mamba_alloc,
            state=StateStorage.empty("mamba"),
            storage=None,
            pools_share_memory=False,
        )
        storage = StaticKVStorage(req_to_token_pool, token_to_kv_pool_allocator)
        token_to_kv_pool_allocator.storage = storage

        node_mamba_values = {1: torch.tensor([7], dtype=torch.int64), 0: None}
        mamba_comp = MambaComponent.__new__(MambaComponent)
        mamba_comp.component_type = ComponentType.MAMBA
        mamba_comp.tree_core = SimpleNamespace(
            get_component_device_value=lambda node, ct: node_mamba_values[node]
        )
        mamba_comp._state = lambda: (storage, "mamba")

        current_match_node = [1]
        req = Req(
            rid="req_mamba_defer",
            origin_input_text="",
            origin_input_ids=array("q", [1] * 256),
            sampling_params=SamplingParams(),
            session=session,
        )

        fake_adder = SimpleNamespace(
            chunked_req_waits=False,
            can_run_list=[],
            counted_reqs=[],
            preempt_list=[],
            memory_budget=SimpleNamespace(has_state_slots=False),
            budget_state=lambda: AddReqResult.CONTINUE,
            should_defer=Mock(return_value=(trigger == "should_defer")),
            batch_is_full_after_no_token=Mock(return_value=True),
            add_one_req=Mock(
                return_value=PrefillOutcome(
                    admitted=False, scan_verdict=AddReqResult.NO_TOKEN
                )
            ),
        )

        class _WaitingQueue(list):
            def reorder(self, order=None):
                if order is not None:
                    self[:] = list(order)

            def tracked_items(self):
                return None

        sched = Scheduler.__new__(Scheduler)
        sched.running_batch = SimpleNamespace(
            is_empty=lambda: True,
            reqs=[],
            batch_is_full=False,
        )
        sched.waiting_queue = _WaitingQueue([req])
        sched.chunked_reqs = []
        sched.disagg_prefill_bootstrap_queue = None
        sched.disagg_prefill_transfer_queue = []
        sched._ack_waiting_health_checks = Mock()
        sched._maybe_log_schedule_decision = Mock()
        sched.page_size = 128
        sched.enable_hierarchical_cache = True
        sched.enable_hicache_storage = True
        sched.enable_lmcache = False
        sched.enable_unified_cache_external_linker = False
        sched.enable_lora = False
        sched.enable_overlap = False
        sched.enable_priority_preemption = False
        sched.priority_scheduling_preemption_threshold = 10
        sched.max_running_requests = 16
        sched.max_prefill_bs = 16
        sched.max_prefill_tokens = 16384
        sched.chunked_prefill_size = 8192
        sched.truncation_align_size = 1
        sched.is_mixed_chunk = False
        sched.is_hybrid = True
        sched.is_hybrid_swa = False
        sched.is_hybrid_gdn = False
        sched.prefill_delayer = None
        sched.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        sched.enable_kv_cache_events = False
        sched.enable_metrics = False
        sched.min_free_slots_delayer = None
        sched.dynamic_chunk_sizer = None
        sched.processed_tokens_counter = 0
        sched.dllm_config = None
        sched.lora_drainer = None
        sched.prefill_admission_no_token = False
        sched.new_token_ratio_tracker = SimpleNamespace(current=0.7)
        sched.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        sched.schedule_planner = SimpleNamespace(
            calc_priority=Mock(return_value=None),
            poll_storage_prefetches=Mock(),
            bounded_lpm_active=False,
            mark_admission_skipped=Mock(),
        )
        sched.req_to_token_pool = req_to_token_pool
        sched.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        sched.get_num_allocatable_reqs = lambda *a, **kw: 16
        self.adder = fake_adder
        sched.get_prefill_adder_class = lambda: lambda *a, **kw: fake_adder

        buffer_pipeline = SimpleNamespace(
            prepare_staged_prefetch=Mock(
                return_value=(False if trigger == "staged_shrunk" else True)
            ),
            has_staged=Mock(return_value=False),
        )
        tree_cache = RadixCache.create_simulated(page_size=128)
        tree_cache.req_to_token_pool = req_to_token_pool
        tree_cache.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        tree_cache.buffer_pipeline = buffer_pipeline
        tree_cache.check_prefetch_progress = Mock(return_value=True)
        tree_cache.pop_prefetch_loaded_span = Mock(return_value=(0, 0))
        tree_cache.free_kv_row = Mock()
        tree_cache.session_windows_cover = lambda *args: True
        streaming_session = StreamingSession(tree_cache)
        if session is not None and active_session_slot is not None:
            streaming_session.slots[session.session_id] = active_session_slot
        tree_cache.session = streaming_session
        sched.tree_cache = tree_cache
        sched._prefetch_after_device_hit_loss = Mock(
            return_value=(trigger == "device_hit_loss")
        )

        def match_prefix(params):
            session_res = tree_cache.session.try_match_prefix(params)
            if session_res is not None:
                return session_res
            node = current_match_node[0]
            res = MatchResult(
                device_prefix_len=128 if node == 1 else 0,
                last_device_node=node,
                last_host_node=node,
                best_match_node=node,
            )
            return mamba_comp.finalize_match_result_in_cache(params, res)

        tree_cache.match_prefix = match_prefix
        tree_cache.supports_mamba = lambda: True
        tree_cache.window_reprefill_tail_tokens = lambda req: 0
        return sched, req, free_mamba_slots, current_match_node

    def _run_admission_defer_case(
        self, trigger: str, *, session: Session | None = None
    ):
        sched, req, free_mamba_slots, _ = self._build_fixture(
            trigger=trigger, session=session
        )

        plan = sched.get_new_batch_prefill(sched.running_batch)

        self.assertIsNone(plan.batch_to_run)
        self.adder.add_one_req.assert_not_called()
        self.assertIsNone(req.kv.mamba_pool_idx)
        self.assertEqual(sorted(free_mamba_slots), [10, 11, 12])
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.mamba_needs_clear)

    def test_rollback_on_should_defer_with_defer_cow_slot_false(self):
        self._run_admission_defer_case("should_defer")

    def test_rollback_on_device_hit_loss_refetch(self):
        self._run_admission_defer_case("device_hit_loss")

    def test_rollback_on_staged_prefetch_shrunk(self):
        self._run_admission_defer_case("staged_shrunk")

    def test_interrupted_staging_returns_slot_before_group_closes(self):
        sched, req, slots, _ = self._build_fixture(trigger="staged_shrunk")
        allocator = sched.token_to_kv_pool_allocator.state_slots
        at_close = []
        allocator.alloc_group_end = lambda: at_close.append(sorted(slots))
        sched.tree_cache.buffer_pipeline.prepare_staged_prefetch.side_effect = (
            RuntimeError("staging interrupted")
        )
        with self.assertRaisesRegex(RuntimeError, "staging interrupted"):
            sched.get_new_batch_prefill(sched.running_batch)

        self.assertEqual(at_close, [[10, 11, 12]])
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.holds_mamba)

    def test_interrupted_match_returns_new_slot(self):
        """A match can stage the copy and fail before admission sees the request."""
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        match_prefix = sched.tree_cache.match_prefix

        def interrupted(params):
            match_prefix(params)
            self.assertTrue(req.kv.holds_mamba)
            raise RuntimeError("match interrupted")

        sched.tree_cache.match_prefix = interrupted
        with self.assertRaisesRegex(RuntimeError, "match interrupted"):
            sched.get_new_batch_prefill(sched.running_batch)
        self.adder.add_one_req.assert_not_called()
        self.assertEqual(sorted(slots), [10, 11, 12])
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.holds_mamba)

    def test_skipped_match_releases_capacity_for_next_candidate(self):
        sched, first, slots, _ = self._build_fixture(trigger="device_hit_loss")
        second = Req(
            rid="next",
            origin_input_text="",
            origin_input_ids=first.origin_input_ids,
            sampling_params=SamplingParams(),
        )
        sched.waiting_queue.append(second)
        slots[:] = [10]
        sched._prefetch_after_device_hit_loss.side_effect = [True, False]

        def reject(req, **kwargs):
            self.assertIs(req, second)
            self.assertFalse(first.kv.holds_mamba)
            self.assertIsNone(first.kv.mamba_cow_src_index)
            self.assertEqual(second.kv.mamba_pool_idx.item(), 10)
            return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.NO_TOKEN)

        self.adder.add_one_req.side_effect = reject
        sched.get_new_batch_prefill(sched.running_batch)
        self.adder.add_one_req.assert_called_once()
        self.assertEqual(slots, [10])
        self.assertFalse(second.kv.holds_mamba)

    def test_rejected_hit_then_miss_leaves_no_copy(self):
        sched, req, slots, node = self._build_fixture(trigger="no_token")
        for node_id in (1, 0):
            node[0] = node_id
            plan = sched.get_new_batch_prefill(sched.running_batch)
            self.assertIsNone(plan.batch_to_run)
            self.assertIsNone(req.kv.mamba_cow_src_index)
            self.assertFalse(req.kv.holds_mamba)
            self.assertEqual(sorted(slots), [10, 11, 12])

    def test_admitted_hit_survives_stop(self):
        sched, req, slots, _ = self._build_fixture(trigger="no_token")

        def admit_last(req, **kwargs):
            self.adder.can_run_list.append(req)
            return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.NO_TOKEN)

        self.adder.add_one_req.side_effect = admit_last
        self.adder.batch_is_full_after_no_token.return_value = False
        with sched.tree_cache.prefill_scan(
            self.adder.memory_budget, num_candidates=1
        ) as scan:
            sched._scan_waiting_queue(
                self.adder,
                sched.running_batch,
                scan,
                waiting_held_rows=0,
                running_loras=None,
            )
        self.assertEqual(self.adder.can_run_list, [req])
        self.assertFalse(sched.prefill_admission_no_token)
        self.assertFalse(sched.running_batch.batch_is_full)
        self.assertEqual(slots, [11, 12])
        self.assertEqual(req.kv.mamba_pool_idx.item(), 10)
        self.assertEqual(req.kv.mamba_cow_src_index.item(), 7)

    def test_invalid_outcome_cannot_abort_an_admitted_request(self):
        """Reject a contradictory result before it can queue an admitted row for abort."""
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        sched._abort_unavailable = Mock()

        def inconsistent_admission(req, **kwargs):
            return PrefillOutcome(
                admitted=True, scan_verdict=AddReqResult.UNSCHEDULABLE
            )

        self.adder.add_one_req.side_effect = inconsistent_admission
        with self.assertRaisesRegex(ValueError, "UNSCHEDULABLE"):
            sched.get_new_batch_prefill(sched.running_batch)
        sched._abort_unavailable.assert_not_called()
        self.assertFalse(req.kv.holds_mamba)
        self.assertEqual(sorted(slots), [10, 11, 12])

    def test_dllm_stop_retains_only_admitted_matches(self):
        """The same stop verdict can reject a row or admit the last row."""
        for admitted in (False, True):
            with self.subTest(admitted=admitted):
                sched, req, slots, _ = self._build_fixture(trigger="no_token")
                req.init_diffusion_llm(DllmConfig("LowConfidence", {}, 4, 15, 8))
                self.adder.add_one_req.return_value = PrefillOutcome(
                    admitted=admitted, scan_verdict=AddReqResult.NO_TOKEN
                )
                verdict = sched.process_dllm_incoming_reqs(
                    DllmAdmission(req.dllm_config, self.adder),
                    [req],
                    sched.running_batch,
                )
                self.assertEqual(verdict, AddReqResult.NO_TOKEN)
                self.assertTrue(sched.running_batch.batch_is_full)
                expected = (
                    DllmReqPhase.STAGING_PREFILL
                    if admitted
                    else DllmReqPhase.INCOMING_PREFILL
                )
                self.assertEqual(req.dllm_phase, expected)
                self.assertEqual(req.kv.holds_mamba, admitted)
                self.assertEqual(req.kv.mamba_cow_src_index is not None, admitted)
                self.assertEqual(sorted(slots), [11, 12] if admitted else [10, 11, 12])

    def test_dllm_session_reuses_its_row_in_a_full_table(self):
        session = Session(
            capacity_of_str_len=1024, session_id="dllm-turn", streaming=True
        )
        slot = SessionSlot(
            kv=ReqKvInfo(
                req_pool_idx=1,
                kv_allocated_len=128,
                kv_committed_len=128,
                mamba_pool_idx=torch.tensor(99),
            ),
            working_depth=128,
        )
        sched, req, _, _ = self._build_fixture(
            trigger="no_token", session=session, active_session_slot=slot
        )
        req.init_diffusion_llm(DllmConfig("LowConfidence", {}, 4, 15, 8))
        sched.get_num_allocatable_reqs = lambda running, num_held_rows: num_held_rows
        self.adder.add_one_req.return_value = PrefillOutcome(
            admitted=True, scan_verdict=AddReqResult.CONTINUE
        )
        sched.process_dllm_incoming_reqs(
            DllmAdmission(req.dllm_config, self.adder), [req], sched.running_batch
        )
        self.assertIs(req.kv, slot.kv)
        self.assertTrue(req.dllm_initialized)
        self.assertEqual(req.dllm_block_offset, 128)

    def test_unschedulable_dllm_request_is_retired_after_rollback(self):
        """A permanent refusal must leave neither a queued request nor a working slot."""
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        req.init_diffusion_llm(DllmConfig("LowConfidence", {}, 4, 15, 8))
        self.adder.add_one_req.return_value = PrefillOutcome(
            admitted=False, scan_verdict=AddReqResult.UNSCHEDULABLE
        )

        def abort(rejected, *, message):
            self.assertIs(rejected, req)
            self.assertFalse(rejected.kv.holds_mamba)
            self.assertIsNone(rejected.kv.mamba_cow_src_index)
            self.assertEqual(sorted(slots), [10, 11, 12])

        sched._abort_unavailable = Mock(side_effect=abort)
        verdict = sched.process_dllm_incoming_reqs(
            DllmAdmission(req.dllm_config, self.adder), [req], sched.running_batch
        )
        self.assertEqual(verdict, AddReqResult.UNSCHEDULABLE)
        sched._abort_unavailable.assert_called_once()

    def test_decode_preallocation_binds_a_slot_after_a_probe(self):
        """Ranking only observes the hit. Decode preallocation needs a working copy."""
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        cache = sched.tree_cache
        match_kv_cache(req, cache)
        self.assertEqual(req.prefix_len, 128)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.holds_mamba)

        cache.lock = Mock()
        queue = SimpleNamespace(
            tree_cache=cache,
            _uses_swa_tail_prealloc=lambda: False,
            _build_decode_prefix_match=Mock(),
        )
        DecodePreallocQueue._match_prefix_and_lock(queue, req)
        self.assertIs(req.lock, cache.lock.return_value)
        self.assertTrue(req.kv.holds_mamba)
        self.assertEqual(req.kv.mamba_cow_src_index.item(), 7)
        self.assertEqual(slots, [11, 12])

    def test_unranked_tail_probes_without_reserving_state(self):
        """A waiting row can carry a prefix length without owning a working copy."""
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        sched.tree_cache.supports_fast_match_prefix = lambda: True
        planner = SchedulePlanner(
            policy="lpm",
            tree_cache=sched.tree_cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=False,
        )
        planner._prepare_unranked_tail([req], ())
        self.assertEqual(req.prefix_len, 128)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.holds_mamba)
        self.assertEqual(slots, [10, 11, 12])

    def test_rejection_keeps_existing_destination_but_drops_copy(self):
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        destination = req.kv.mamba_pool_idx = torch.tensor(99)
        sched.get_new_batch_prefill(sched.running_batch)
        self.assertIs(req.kv.mamba_pool_idx, destination)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertEqual(slots, [10, 11, 12])

    def test_deferred_binding_drops_source_without_reserving_a_slot(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                sched, req, slots, _ = self._build_fixture(trigger="no_token")
                self.adder.memory_budget.has_state_slots = not shared
                allocator = sched.token_to_kv_pool_allocator
                allocator.pools_share_memory = shared
                allocator.state_slots.alloc_group_begin = Mock()

                def reject(req, **kwargs):
                    self.assertFalse(req.kv.holds_mamba)
                    self.assertEqual(req.kv.mamba_cow_src_index.item(), 7)
                    return PrefillOutcome(
                        admitted=False, scan_verdict=AddReqResult.NO_TOKEN
                    )

                self.adder.add_one_req.side_effect = reject
                sched.get_new_batch_prefill(sched.running_batch)
                self.adder.add_one_req.assert_called_once()
                allocator.state_slots.alloc_group_begin.assert_not_called()
                self.assertIsNone(req.kv.mamba_cow_src_index)
                self.assertEqual(slots, [10, 11, 12])

    def test_rejection_does_not_touch_a_replacement_record(self):
        sched, req, slots, _ = self._build_fixture(trigger="no_token")
        replacement = ReqKvInfo(mamba_pool_idx=torch.tensor(99), mamba_needs_clear=True)

        def replace_record(req, **kwargs):
            req.kv = replacement
            return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.NO_TOKEN)

        self.adder.memory_budget.has_state_slots = True
        self.adder.add_one_req.side_effect = replace_record
        sched.get_new_batch_prefill(sched.running_batch)
        self.assertIs(req.kv, replacement)
        self.assertTrue(replacement.mamba_needs_clear)
        self.assertEqual(replacement.mamba_pool_idx.item(), 99)
        self.assertEqual(slots, [10, 11, 12])

    def test_forward_consumes_copies_and_clears_once_in_request_order(self):
        rows = [
            SimpleNamespace(
                kv=ReqKvInfo(
                    mamba_pool_idx=torch.tensor(dst),
                    mamba_cow_src_index=torch.tensor([src])
                    if src is not None
                    else None,
                    mamba_needs_clear=True,
                )
            )
            for dst, src in [(12, 8), (11, None), (10, 7)]
        ]
        pending = take_pending_state_init(rows, previous=PendingStateInit())
        self.assertEqual(pending.cow_sources.tolist(), [8, 7])
        self.assertEqual(pending.cow_destinations.tolist(), [12, 10])
        self.assertEqual(pending.clear_indices.tolist(), [11])

        # A stateless pass leaves pending work alone. Bound rows replace it
        # even when the previous call consumed their last operation.
        stateless = SimpleNamespace(kv=ReqKvInfo())
        self.assertIs(take_pending_state_init([stateless], previous=pending), pending)
        self.assertEqual(
            take_pending_state_init(rows, previous=pending), PendingStateInit()
        )

    def test_non_streaming_session_rollback_frees_fresh_slot(self):
        session = Session(
            capacity_of_str_len=1024, session_id="sess-plain", streaming=False
        )
        self._run_admission_defer_case("staged_shrunk", session=session)

    def test_streaming_session_first_turn_rollback_frees_new_slot(self):
        session = Session(
            capacity_of_str_len=1024, session_id="sess-stream-turn1", streaming=True
        )
        self._run_admission_defer_case("staged_shrunk", session=session)

    def test_force_miss_preserves_non_replayable_continuations(self):
        from sglang.srt.environ import envs

        for retained in (0, 128):
            session = Session(
                capacity_of_str_len=1024, session_id="evicted", streaming=True
            )
            slot = SessionSlot(
                kv=ReqKvInfo(
                    req_pool_idx=1,
                    kv_allocated_len=retained,
                    kv_committed_len=retained,
                    mamba_pool_idx=torch.tensor(99),
                )
            )
            sched, req, _, _ = self._build_fixture(
                trigger="no_token",
                session=session,
                active_session_slot=slot,
            )
            req.eviction_request = SimpleNamespace(previous_committed_len=retained)
            with (
                envs.SGLANG_RADIX_FORCE_MISS.override(True),
                sched.tree_cache.prefill_scan(
                    self.adder.memory_budget, num_candidates=1
                ) as scan,
            ):
                with scan.match(req) as scope:
                    self.assertIs(req.last_node, slot.virtual_node)
                    self.assertEqual(req.prefix_len, retained)
                    scope.keep()
            self.assertIs(req.kv, slot.kv)

    def test_failed_host_load_after_private_miss_releases_temporary_slot(self):
        session = Session(capacity_of_str_len=1024, session_id="host", streaming=True)
        slot = SessionSlot(
            kv=ReqKvInfo(
                req_pool_idx=1,
                kv_allocated_len=128,
                kv_committed_len=128,
                mamba_pool_idx=torch.tensor(99),
            )
        )
        sched, req, free, _ = self._build_fixture(
            trigger="no_token",
            session=session,
            active_session_slot=slot,
        )
        cache = sched.tree_cache
        match = cache.match_prefix
        cache.match_prefix = lambda params: match(params)._replace(
            mamba_host_hit_length=1
        )
        previous = req.kv
        with cache.prefill_scan(self.adder.memory_budget, num_candidates=1) as scan:
            with scan.match(req):
                # A refused load may leave the allocated working slot for a
                # deferred copy from the device anchor. Repricing then fails.
                self.assertFalse(req.kv.holds_mamba)
                req.kv.mamba_pool_idx = (
                    cache.token_to_kv_pool_allocator.state_slots.alloc(1)[0]
                )
                req.kv.mamba_cow_src_index = torch.tensor([7])
        self.assertIs(req.kv, previous)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertEqual(slot.kv.mamba_pool_idx.item(), 99)
        self.assertEqual(sorted(free), [10, 11, 12])

    def test_streaming_session_borrowed_slot_preserved_on_rejection(self):
        session = Session(
            capacity_of_str_len=1024, session_id="sess-stream-turn2", streaming=True
        )
        borrowed_slot_idx = torch.tensor(99, dtype=torch.int64)
        active_slot = SessionSlot(
            kv=ReqKvInfo(
                req_pool_idx=1,
                kv_allocated_len=128,
                kv_committed_len=128,
                mamba_pool_idx=borrowed_slot_idx,
            ),
            working_depth=128,
        )
        sched, req, free_mamba_slots, _ = self._build_fixture(
            trigger="no_token",
            session=session,
            active_session_slot=active_slot,
        )

        previous = req.kv
        plan1 = sched.get_new_batch_prefill(sched.running_batch)

        self.assertIsNone(plan1.batch_to_run)
        self.assertIs(req.kv, previous)
        self.assertEqual(int(active_slot.kv.mamba_pool_idx.item()), 99)
        self.assertEqual(sorted(free_mamba_slots), [10, 11, 12])

        # Retry observes the original record again without acquiring it.
        active_slot.kv.mamba_next_track_idx = 1
        plan2 = sched.get_new_batch_prefill(sched.running_batch)

        self.assertIsNone(plan2.batch_to_run)
        self.assertEqual(active_slot.kv.mamba_next_track_idx, 1)
        self.assertIs(req.kv, previous)
        self.assertEqual(int(active_slot.kv.mamba_pool_idx.item()), 99)
        self.assertEqual(sorted(free_mamba_slots), [10, 11, 12])

    def test_attention_only_skips_mamba_snapshot_and_rollback(self):
        sched, req, _, _ = self._build_fixture(trigger="should_defer")
        sched.token_to_kv_pool_allocator.state_slots = None

        class _NoHoldsMambaRead:
            holds_kv = False

            @property
            def holds_mamba(self):
                raise AssertionError("holds_mamba should not be read without state")

        req.kv = _NoHoldsMambaRead()
        req.init_next_round_input = Mock()

        plan = sched.get_new_batch_prefill(sched.running_batch)

        self.assertIsNone(plan.batch_to_run)
        self.assertEqual(vars(req.kv), {})


if __name__ == "__main__":
    unittest.main()
