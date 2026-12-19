"""Unit tests for the cross-stage cold-long prefill KV quota guard."""

from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.srt.managers.scheduler_components.long_prefill_guard import (
    LongPrefillKvQuotaGuard,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq:
    """Minimal duck-typed request for LongPrefillKvQuotaGuard unit tests."""

    def __init__(
        self,
        rid: str,
        *,
        total_len: int,
        prefix_len: int = 0,
        host_hit_length: int = 0,
        max_new_tokens: int = 1024,
        holds_mamba: bool = False,
    ) -> None:
        self.rid = rid
        self.full_untruncated_fill_ids = [1] * total_len
        self.prefix_len = prefix_len
        self.host_hit_length = host_hit_length
        self.host_loaded_length = 0
        self.long_prefill_kv_reservation = 0
        self.owner_list = None
        self.bidir_prefix_len = -1
        self.input_embeds = None
        self.lora_id = None
        self.token_indices_to_pool = None
        self.beam_group = None
        self.pp_linker_verdict_pending = False
        self.kv = SimpleNamespace(holds_kv=False, holds_mamba=holds_mamba)
        self.init_next_round_input = lambda *a, **kw: None
        self.time_stats = SimpleNamespace(set_forward_entry_time=lambda *a, **kw: None)
        self.sampling_params = SimpleNamespace(max_new_tokens=max_new_tokens)


class TestLongPrefillKvQuotaGuard(CustomTestCase):
    def _make_guard(
        self,
        *,
        quota_ratio: float = 0.25,
        token_threshold: int = 65536,
        max_total_num_tokens: int = 10_000_000,
        context_len: int = 1_048_576,
    ) -> LongPrefillKvQuotaGuard:
        return LongPrefillKvQuotaGuard(
            quota_ratio=quota_ratio,
            token_threshold=token_threshold,
            max_total_num_tokens=max_total_num_tokens,
            context_len=context_len,
        )

    def test_validation_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            self._make_guard(quota_ratio=0.0)
        with self.assertRaises(ValueError):
            self._make_guard(quota_ratio=1.1)
        with self.assertRaises(ValueError):
            self._make_guard(token_threshold=0)
        with self.assertRaises(ValueError):
            self._make_guard(max_total_num_tokens=0)

    def test_short_and_warm_long_turns_always_bypass_quota(self):
        guard = self._make_guard(quota_ratio=0.15, max_total_num_tokens=10_000_000)
        # Quota = 1.5M tokens; fill it with one 1M active cold request.
        active = _FakeReq("cold0", total_len=1_000_000)
        active.long_prefill_kv_reservation = 1_001_024
        tracker = guard.begin_pass([active])

        # Second 1M cold request is deferred (1.0M + 1.0M > 1.5M).
        cold1 = _FakeReq("cold1", total_len=1_000_000)
        allowed, planned = tracker.can_admit(cold1)
        self.assertFalse(allowed)
        self.assertGreater(planned, 1_000_000)
        self.assertEqual(guard.deferred_admissions_total, 1)

        # Warm 900K multi-turn request (898K cached, 2K new) sails right through.
        warm_900k = _FakeReq("warm900k", total_len=900_000, prefix_len=898_000)
        allowed_w, planned_w = tracker.can_admit(warm_900k)
        self.assertTrue(allowed_w)
        self.assertEqual(planned_w, 0)

        # Short cold request (4K) also sails right through.
        short_4k = _FakeReq("short4k", total_len=4096, prefix_len=0)
        allowed_s, planned_s = tracker.can_admit(short_4k)
        self.assertTrue(allowed_s)
        self.assertEqual(planned_s, 0)

    def test_empty_quota_progress_guarantee_prevents_deadlock(self):
        # Quota is 500K (5% of 10M), smaller than a single 1M prompt.
        guard = self._make_guard(quota_ratio=0.05, max_total_num_tokens=10_000_000)
        self.assertEqual(guard.quota_tokens, 500_000)

        tracker = guard.begin_pass([])
        req1 = _FakeReq("giant1", total_len=1_000_000)
        allowed1, res1 = tracker.can_admit(req1)
        self.assertTrue(allowed1)
        tracker.record_committed(req1, res1)
        self.assertEqual(req1.long_prefill_kv_reservation, res1)

        # Second giant in the same or next pass must wait until giant1 finishes.
        req2 = _FakeReq("giant2", total_len=1_000_000)
        allowed2, _ = tracker.can_admit(req2)
        self.assertFalse(allowed2)

    def test_cross_stage_owner_lifecycle_is_leak_free(self):
        guard = self._make_guard(quota_ratio=0.25, max_total_num_tokens=10_000_000)
        # Quota = 2.5M tokens -> fits two 1M cold requests, blocks a third.
        waiting = IndexedReqList(ListKind.WAITING)
        chunked = IndexedReqList(ListKind.CHUNKED)
        launched = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        decoding = KeyedReqList(ListKind.DECODING)

        r1 = _FakeReq("r1", total_len=1_000_000)
        r2 = _FakeReq("r2", total_len=1_000_000)
        r3 = _FakeReq("r3", total_len=1_000_000)
        waiting._join([r1, r2, r3])

        # Pass 1: admit r1 into CHUNKED.
        p1 = guard.begin_pass(chunked, launched, decoding)
        ok, res = p1.can_admit(r1)
        self.assertTrue(ok)
        p1.record_committed(r1, res)
        move([r1], chunked)

        # Move r1 through PREFILL_LAUNCHED -> DECODING: counted exactly once.
        move([r1], launched)
        self.assertEqual(
            guard.active_reserved_tokens((chunked, launched, decoding)),
            r1.long_prefill_kv_reservation,
        )
        move([r1], decoding)
        self.assertEqual(
            guard.active_reserved_tokens((chunked, launched, decoding)),
            r1.long_prefill_kv_reservation,
        )

        # Pass 2: admit r2 while r1 is decoding; r3 must be deferred.
        p2 = guard.begin_pass(chunked, launched, decoding)
        ok2, res2 = p2.can_admit(r2)
        self.assertTrue(ok2)
        p2.record_committed(r2, res2)
        move([r2], chunked)

        ok3, _ = p2.can_admit(r3)
        self.assertFalse(ok3)

        # Retract r1 back to WAITING and clear reservation: quota opens for r3.
        r1.long_prefill_kv_reservation = 0
        move([r1], waiting)
        p3 = guard.begin_pass(chunked, launched, decoding)
        ok3_after, _ = p3.can_admit(r3)
        self.assertTrue(ok3_after)

        # Finish r2 (leave DECODING): active usage drops to zero automatically.
        move([r2], decoding)
        decoding._leave([r2])
        self.assertEqual(guard.active_reserved_tokens((chunked, launched, decoding)), 0)

    def test_skipped_chunk_in_chunked_reqs_is_counted_exactly_once(self):
        guard = self._make_guard(quota_ratio=0.15, max_total_num_tokens=10_000_000)
        chunked = IndexedReqList(ListKind.CHUNKED)
        launched = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        decoding = KeyedReqList(ListKind.DECODING)

        skipped_chunk = _FakeReq("chunk_skipped", total_len=1_000_000)
        skipped_chunk.long_prefill_kv_reservation = 1_001_024
        chunked._join([skipped_chunk])

        tracker = guard.begin_pass(chunked, launched, decoding)
        self.assertEqual(tracker.active_tokens, 1_001_024)

        cold_candidate = _FakeReq("cold_next", total_len=900_000)
        allowed, _ = tracker.can_admit(cold_candidate)
        self.assertFalse(allowed)

    def test_hicache_zero_load_fallback_is_accounted_on_commit(self):
        guard = self._make_guard(quota_ratio=0.20, max_total_num_tokens=10_000_000)
        tracker = guard.begin_pass([])
        # Promised 900K host hit -> looks warm (only 4K uncached) pre-admission.
        req = _FakeReq("hc", total_len=904_000, prefix_len=0, host_hit_length=900_000)
        allowed, planned = tracker.can_admit(req)
        self.assertTrue(allowed)
        self.assertEqual(planned, 0)

        # Suppose load-back returned 0 tokens so prefix_len stayed 0 on commit.
        tracker.record_committed(req, planned)
        self.assertGreaterEqual(req.long_prefill_kv_reservation, 904_000)
        self.assertEqual(tracker.active_tokens, req.long_prefill_kv_reservation)


class TestLongPrefillGuardServerArgs(CustomTestCase):
    def test_cli_parses_defaults_and_human_readable_threshold(self):
        parser = argparse.ArgumentParser(add_help=False)
        ServerArgs.add_cli_args(parser)

        args_default = parser.parse_args(["--model-path", "dummy"])
        self.assertIsNone(args_default.long_prefill_kv_quota_ratio)
        self.assertEqual(args_default.long_prefill_token_threshold, 65536)

        args_custom = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--long-prefill-kv-quota-ratio",
                "0.35",
                "--long-prefill-token-threshold",
                "128Ki",
            ]
        )
        self.assertAlmostEqual(args_custom.long_prefill_kv_quota_ratio, 0.35)
        self.assertEqual(args_custom.long_prefill_token_threshold, 131072)

    def test_validation_rejects_invalid_combinations(self):
        with self.assertRaisesRegex(ValueError, "must be in"):
            ServerArgs(
                model_path="dummy", long_prefill_kv_quota_ratio=0.0
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "must be in"):
            ServerArgs(
                model_path="dummy", long_prefill_kv_quota_ratio=1.5
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "must be positive"):
            ServerArgs(
                model_path="dummy", long_prefill_token_threshold=0
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "--disaggregation-mode"):
            ServerArgs(
                model_path="dummy",
                disaggregation_mode="prefill",
                long_prefill_kv_quota_ratio=0.3,
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "--enable-hisparse"):
            ServerArgs(
                model_path="dummy",
                enable_hisparse=True,
                long_prefill_kv_quota_ratio=0.3,
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "--enable-priority-scheduling"):
            ServerArgs(
                model_path="dummy",
                enable_priority_scheduling=True,
                long_prefill_kv_quota_ratio=0.3,
            ).resolve_once()

        # Priority scheduling remains valid when --long-prefill-kv-quota-ratio is unset.
        sa_prio = ServerArgs(model_path="dummy", enable_priority_scheduling=True)
        sa_prio.resolve_once()
        self.assertIsNone(sa_prio.long_prefill_kv_quota_ratio)

        sa = ServerArgs(
            model_path="dummy",
            long_prefill_kv_quota_ratio=0.35,
            long_prefill_token_threshold=65536,
        )
        sa.resolve_once()
        self.assertAlmostEqual(sa.long_prefill_kv_quota_ratio, 0.35)


class _StopAfterAdmission(Exception):
    pass


class _StubAdder:
    def __init__(self, *a, **kw):
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
        )

        self._continue = AddReqResult.CONTINUE
        self.can_run_list = []
        self.counted_reqs = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.chunked_req_waits = False
        self.has_chunk_budget = True
        self.memory_budget = SimpleNamespace(has_state_slots=False)

    def chunk_budget(self, req):
        return 16384

    def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
        self.counted_reqs.append(req)
        if chunk_tokens > 0:
            self.can_run_list.append(req)
        return req

    def budget_state(self):
        return self._continue

    def should_defer(self, req):
        return False

    def add_one_req(self, req, **_kw):
        self.can_run_list.append(req)
        self.counted_reqs.append(req)
        return self._continue


class _SchedulerAdmissionHarness:
    """Constructor-built harness driving Scheduler._get_new_batch_prefill_raw."""

    def __init__(self, *, state_slots=None, next_chunk_tokens: int = 16384) -> None:
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        self.enable_priority_preemption = False
        self.is_hybrid_swa = False
        self.min_free_slots_delayer = None
        self.get_num_allocatable_reqs = lambda *a, **kw: 16
        self._ack_waiting_health_checks = Mock()
        self.processed_tokens_counter = 0
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = KeyedReqList(ListKind.PD_SENDING)
        self.disaggregation_mode = None
        self.schedule_planner = SimpleNamespace(
            poll_storage_prefetches=Mock(),
            calc_priority=lambda q, *a, **kw: list(q),
            bounded_lpm_active=True,
            admission_candidates=lambda q: list(q),
            allows_admission=lambda r: True,
            mark_admission_skipped=Mock(),
            next_chunk_tokens=lambda *a, **kw: next_chunk_tokens,
        )
        self.chunked_prefill_size = 16384
        self.dynamic_chunk_sizer = None
        self.max_prefill_tokens = 16384
        self.is_mixed_chunk = False
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        self.page_size = 256
        self.tree_cache = MagicMock()
        self.tree_cache.buffer_pipeline = None
        self.tree_cache.storage_prefetch_retries = None
        self.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=state_slots,
            pools_share_memory=False,
        )
        self.req_to_token_pool = None
        self.model_config = None
        self.spec_algorithm = None
        self.new_token_ratio_tracker = SimpleNamespace(current=0.7)
        self.priority_scheduling_preemption_threshold = 10
        self.max_prefill_bs = 16
        self.max_running_requests = 32
        self.dllm_config = None
        self.enable_lora = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_unified_cache_external_linker = False
        self.truncation_align_size = None
        self._drop_unadmitted_match = Mock()
        self.invariant_checker = SimpleNamespace(check_admitted=Mock())
        self._maybe_log_schedule_decision = Mock()
        self.get_prefill_adder_class = lambda: _StubAdder
        self.long_prefill_guard = LongPrefillKvQuotaGuard(
            quota_ratio=0.15,
            token_threshold=65536,
            max_total_num_tokens=10_000_000,
            context_len=1_048_576,
        )

    @property
    def chunked_req(self):
        return next(iter(self.chunked_reqs), None)

    def get_max_running_requests(self) -> int:
        return self.max_running_requests


class TestSchedulerLongPrefillGuardIntegration(CustomTestCase):
    """End-to-end tests of Scheduler._get_new_batch_prefill_raw skipping quota-blocked
    cold-long requests while admitting warm/short requests behind them."""

    def _run_prefill_pass(
        self, harness: _SchedulerAdmissionHarness, running_batch
    ) -> list[_FakeReq]:
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.server_args import set_global_server_args_for_scheduler
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        captured: list[_FakeReq] = []

        def _capture_batch(can_run_list, *a, **kw):
            captured.extend(can_run_list)
            raise _StopAfterAdmission

        with (
            patch("sglang.srt.managers.scheduler.shares_memory", return_value=False),
            patch(
                "sglang.srt.managers.scheduler.ScheduleBatch.init_new",
                side_effect=_capture_batch,
            ),
        ):
            with self.assertRaises(_StopAfterAdmission):
                Scheduler._get_new_batch_prefill_raw(harness, None, running_batch)
        return captured

    def test_quota_skip_with_no_mamba_state_does_not_call_drop(self):
        s = _SchedulerAdmissionHarness(state_slots=None)
        active_giant = _FakeReq("giant0", total_len=1_000_000)
        active_giant.long_prefill_kv_reservation = 1_001_024
        s.running_reqs._join([active_giant])

        cold_waiter = _FakeReq("cold_blocked", total_len=900_000, prefix_len=0)
        cold_waiter.init_next_round_input = Mock()
        warm_waiter = _FakeReq("warm_ok", total_len=800_000, prefix_len=798_000)
        warm_waiter.init_next_round_input = Mock()
        short_waiter = _FakeReq("short_ok", total_len=4096, prefix_len=0)
        short_waiter.init_next_round_input = Mock()
        s.waiting_queue._join([cold_waiter, warm_waiter, short_waiter])

        running_batch = SimpleNamespace(
            reqs=[active_giant],
            batch_is_full=False,
            is_empty=lambda: False,
        )
        can_run = self._run_prefill_pass(s, running_batch)

        self.assertIn(cold_waiter, list(s.waiting_queue))
        self.assertIn(warm_waiter, s.prefill_launched_reqs)
        self.assertIn(short_waiter, s.prefill_launched_reqs)
        self.assertEqual(can_run, [warm_waiter, short_waiter])
        s._drop_unadmitted_match.assert_not_called()
        s.schedule_planner.mark_admission_skipped.assert_called_once_with(cold_waiter)
        self.assertEqual(s.long_prefill_guard.deferred_admissions_total, 1)
        self.assertFalse(running_batch.batch_is_full)

    def test_quota_skip_with_mamba_state_drops_match_with_cow_kwargs(self):
        for had_mamba_before in (False, True):
            with self.subTest(had_mamba_before=had_mamba_before):
                state_slots = SimpleNamespace(
                    alloc_group_begin=Mock(),
                    alloc_group_end=Mock(),
                )
                s = _SchedulerAdmissionHarness(state_slots=state_slots)
                active_giant = _FakeReq("giant0", total_len=1_000_000)
                active_giant.long_prefill_kv_reservation = 1_001_024
                s.running_reqs._join([active_giant])

                cold_waiter = _FakeReq(
                    "cold_blocked",
                    total_len=900_000,
                    prefix_len=0,
                    holds_mamba=had_mamba_before,
                )
                cold_waiter.init_next_round_input = Mock()
                short_waiter = _FakeReq("short_ok", total_len=4096, prefix_len=0)
                short_waiter.init_next_round_input = Mock()
                s.waiting_queue._join([cold_waiter, short_waiter])

                running_batch = SimpleNamespace(
                    reqs=[active_giant],
                    batch_is_full=False,
                    is_empty=lambda: False,
                )
                self._run_prefill_pass(s, running_batch)

                self.assertIn(cold_waiter, list(s.waiting_queue))
                self.assertIn(short_waiter, s.prefill_launched_reqs)
                s._drop_unadmitted_match.assert_called_once_with(
                    cold_waiter,
                    had_mamba_before=had_mamba_before,
                    kv_before=cold_waiter.kv,
                )
                state_slots.alloc_group_begin.assert_called_once()
                state_slots.alloc_group_end.assert_called_once()

    def test_skipped_chunked_req_remains_in_chunked_reqs_and_holds_quota_once(self):
        s = _SchedulerAdmissionHarness(state_slots=None, next_chunk_tokens=0)
        skipped_chunk = _FakeReq("chunk0", total_len=1_000_000)
        skipped_chunk.long_prefill_kv_reservation = 1_001_024
        skipped_chunk.init_next_round_input = Mock()
        s.chunked_reqs._join([skipped_chunk])

        cold_waiter = _FakeReq("cold_blocked", total_len=900_000, prefix_len=0)
        cold_waiter.init_next_round_input = Mock()
        warm_waiter = _FakeReq("warm_ok", total_len=800_000, prefix_len=798_000)
        warm_waiter.init_next_round_input = Mock()
        s.waiting_queue._join([cold_waiter, warm_waiter])

        running_batch = SimpleNamespace(
            reqs=[],
            batch_is_full=False,
            is_empty=lambda: True,
        )
        can_run = self._run_prefill_pass(s, running_batch)

        # Skipped chunk stayed in chunked_reqs (not in can_run_list or launched)
        # and still enforced its 1M cold-long reservation against cold_waiter.
        self.assertIn(skipped_chunk, list(s.chunked_reqs))
        self.assertNotIn(skipped_chunk, s.prefill_launched_reqs)
        self.assertNotIn(skipped_chunk, can_run)
        self.assertIn(cold_waiter, list(s.waiting_queue))
        self.assertIn(warm_waiter, s.prefill_launched_reqs)
        self.assertEqual(can_run, [warm_waiter])
        self.assertEqual(s.long_prefill_guard.deferred_admissions_total, 1)


if __name__ == "__main__":
    unittest.main()
