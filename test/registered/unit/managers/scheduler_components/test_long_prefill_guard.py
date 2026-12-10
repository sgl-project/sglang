"""Unit tests for the cross-stage cold-long prefill KV quota guard."""

from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace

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
        self.token_indices_to_pool = None
        self.beam_group = None
        self.kv = SimpleNamespace(holds_kv=False)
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

    def test_may_exceed_quota_prevents_unnecessary_preemption(self):
        guard = self._make_guard(quota_ratio=0.15, max_total_num_tokens=10_000_000)
        active = _FakeReq("c0", total_len=1_000_000)
        active.long_prefill_kv_reservation = 1_001_024
        tracker = guard.begin_pass([active])

        short_req = _FakeReq("s1", total_len=4096)
        long_req = _FakeReq("l1", total_len=800_000)
        self.assertFalse(tracker.may_exceed_quota(short_req))
        self.assertTrue(tracker.may_exceed_quota(long_req))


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

        sa = ServerArgs(
            model_path="dummy",
            long_prefill_kv_quota_ratio=0.35,
            long_prefill_token_threshold=65536,
        )
        sa.resolve_once()
        self.assertAlmostEqual(sa.long_prefill_kv_quota_ratio, 0.35)


class TestSchedulerLongPrefillGuardIntegration(CustomTestCase):
    """End-to-end test of Scheduler._get_new_batch_prefill_raw skipping quota-blocked
    cold-long requests while admitting warm/short requests behind them."""

    def test_quota_skip_continues_past_cold_long_and_admits_warm_and_short(self):
        from unittest.mock import MagicMock, Mock, patch

        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
        )
        from sglang.srt.server_args import set_global_server_args_for_scheduler
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

        s = Scheduler.__new__(Scheduler)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = lambda *a, **kw: 16
        s._ack_waiting_health_checks = Mock()
        s.processed_tokens_counter = 0
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = KeyedReqList(ListKind.PD_SENDING)
        s.schedule_planner = SimpleNamespace(
            poll_storage_prefetches=Mock(),
            calc_priority=lambda q, *a, **kw: list(q),
            bounded_lpm_active=True,
            admission_candidates=lambda q: list(q),
            allows_admission=lambda r: True,
            mark_admission_skipped=Mock(),
        )
        s.chunked_prefill_size = 16384
        s.dynamic_chunk_sizer = None
        s.max_prefill_tokens = 16384
        s.is_mixed_chunk = False
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.page_size = 256
        s.tree_cache = MagicMock()
        s.tree_cache.buffer_pipeline = None
        s.token_to_kv_pool_allocator = SimpleNamespace(state_slots=None)
        s.req_to_token_pool = None
        s.model_config = None
        s.spec_algorithm = None
        s.new_token_ratio_tracker = SimpleNamespace(current=0.7)
        s.priority_scheduling_preemption_threshold = 10
        s.max_prefill_bs = 16
        s.max_running_requests = 32
        s.dllm_config = None
        s.enable_lora = False
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s._drop_unadmitted_match = Mock()
        s.invariant_checker = SimpleNamespace(check_admitted=Mock())
        s._maybe_log_schedule_decision = Mock()
        s.long_prefill_guard = LongPrefillKvQuotaGuard(
            quota_ratio=0.15,
            token_threshold=65536,
            max_total_num_tokens=10_000_000,
            context_len=1_048_576,
        )

        # Already-decoding cold giant holding 1.0M reservation (>1.5M when doubled).
        active_giant = _FakeReq("giant0", total_len=1_000_000)
        active_giant.long_prefill_kv_reservation = 1_001_024
        s.running_reqs._join([active_giant])

        def _make_waiter(rid, total_len, prefix_len):
            r = _FakeReq(rid, total_len=total_len, prefix_len=prefix_len)
            r.init_next_round_input = Mock()
            return r

        cold_waiter = _make_waiter("cold_blocked", 900_000, 0)
        warm_waiter = _make_waiter("warm_ok", 800_000, 798_000)
        short_waiter = _make_waiter("short_ok", 4096, 0)
        s.waiting_queue._join([cold_waiter, warm_waiter, short_waiter])

        class _StubAdder:
            def __init__(self, *a, **kw):
                self.can_run_list = []
                self.preempt_list = []
                self.new_chunked_req = None
                self.memory_budget = SimpleNamespace(has_state_slots=False)

            def budget_state(self):
                return AddReqResult.CONTINUE

            def should_defer(self, req):
                return False

            def add_one_req(self, req, **_kw):
                self.can_run_list.append(req)
                return AddReqResult.CONTINUE

        s.get_prefill_adder_class = lambda: _StubAdder
        running_batch = SimpleNamespace(
            reqs=[active_giant],
            batch_is_full=False,
            is_empty=lambda: False,
        )

        class _StopAfterAdmission(Exception):
            pass

        with (
            patch("sglang.srt.managers.scheduler.shares_memory", return_value=False),
            patch(
                "sglang.srt.managers.scheduler.ScheduleBatch.init_new",
                side_effect=_StopAfterAdmission,
            ),
        ):
            with self.assertRaises(_StopAfterAdmission):
                s._get_new_batch_prefill_raw(None, running_batch)

        # cold_blocked was skipped (cleaned up + bounded_lpm notified), while
        # warm_ok and short_ok moved out of WAITING into PREFILL_LAUNCHED!
        self.assertIn(cold_waiter, list(s.waiting_queue))
        self.assertIn(warm_waiter, s.prefill_launched_reqs)
        self.assertIn(short_waiter, s.prefill_launched_reqs)
        s._drop_unadmitted_match.assert_called_once_with(cold_waiter)
        s.schedule_planner.mark_admission_skipped.assert_called_once_with(cold_waiter)
        self.assertEqual(s.long_prefill_guard.deferred_admissions_total, 1)
        self.assertFalse(running_batch.batch_is_full)


if __name__ == "__main__":
    unittest.main()
