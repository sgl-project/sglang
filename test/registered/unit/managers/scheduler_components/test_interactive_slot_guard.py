"""Unit tests for opt-in interactive reserved running slots (no GPU required)."""

from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock, Mock, patch

from sglang.srt.arg_groups.validation_hook import (
    validate_interactive_reserved_running_slots,
)
from sglang.srt.managers.scheduler_components.interactive_slot_guard import (
    InteractiveSlotGuard,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(
    *,
    prompt_len: int,
    prefix_len: int = 0,
    host_hit_length: int = 0,
    output_len: int = 0,
    max_new_tokens: int | None = 512,
    rid: str = "r",
) -> Any:
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=[1] * prompt_len,
        output_ids=[2] * output_len,
        prefix_len=prefix_len,
        host_hit_length=host_hit_length,
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
    )


def _make_cfg(**overrides) -> Any:
    defaults = {
        "interactive_reserved_running_slots": 0,
        "interactive_slot_max_uncached_tokens": 8192,
        "interactive_slot_max_new_tokens": 512,
        "disaggregation_mode": "null",
        "pp_size": 1,
        "enable_priority_scheduling": False,
        "max_running_requests": 144,
        "attn_dp_size": 1,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _SchedFakeReq:
    """Minimal request stub for exercising Scheduler._get_new_batch_prefill_raw."""

    def __init__(
        self,
        rid: str,
        prompt_len: int,
        prefix_len: int,
        max_new_tokens: int | None,
        *,
        holds_mamba: bool = False,
    ) -> None:
        self.rid = rid
        self.origin_input_ids = [1] * prompt_len
        self.full_untruncated_fill_ids = [1] * prompt_len
        self.fill_ids = [1] * prompt_len
        self.output_ids: list[int] = []
        self.prefix_len = prefix_len
        self.host_hit_length = 0
        self.host_loaded_length = 0
        self.owner_list = None
        self.bidir_prefix_len = -1
        self.input_embeds = None
        self.lora_id = None
        self.token_indices_to_pool = None
        self.beam_group = None
        self.pp_linker_verdict_pending = False
        self.kv = SimpleNamespace(holds_kv=False, holds_mamba=holds_mamba)
        self.time_stats = SimpleNamespace(set_forward_entry_time=lambda *a, **kw: None)
        self.sampling_params = SimpleNamespace(max_new_tokens=max_new_tokens)
        self.init_next_round_input = Mock()


class _FakeScheduler:
    """Plain test double constructed via __init__ (no __new__ bypass)."""

    def __init__(
        self,
        *,
        admission_cap: int,
        num_allocatable_reqs: int,
        guard: InteractiveSlotGuard | None,
        adder_cls: type,
        state_slots: Any = None,
        next_chunk_tokens: Callable[..., int] = lambda *a, **kw: 4096,
        max_prefill_bs: int = 16,
    ) -> None:
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            KeyedReqList,
            ListKind,
        )

        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        self.enable_priority_preemption = False
        self.is_hybrid_swa = False
        self.min_free_slots_delayer = None
        self.get_num_allocatable_reqs = lambda *a, **kw: num_allocatable_reqs
        self.get_admission_cap = lambda: admission_cap
        self._ack_waiting_health_checks = Mock()
        self.processed_tokens_counter = 0
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = KeyedReqList(ListKind.PD_SENDING)
        self.schedule_planner = SimpleNamespace(
            poll_storage_prefetches=Mock(),
            calc_priority=lambda q, *a, **kw: list(q),
            bounded_lpm_active=True,
            admission_candidates=lambda q: list(q),
            allows_admission=lambda r: True,
            mark_admission_skipped=Mock(),
            next_chunk_tokens=next_chunk_tokens,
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
        self.token_to_kv_pool_allocator = SimpleNamespace(state_slots=state_slots)
        self.req_to_token_pool = None
        self.model_config = None
        self.spec_algorithm = None
        self.new_token_ratio_tracker = SimpleNamespace(current=0.7)
        self.priority_scheduling_preemption_threshold = 10
        self.max_prefill_bs = max_prefill_bs
        self.max_running_requests = admission_cap
        self.dllm_config = None
        self.enable_lora = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_unified_cache_external_linker = False
        self.truncation_align_size = None
        self._drop_unadmitted_match = Mock()
        self.invariant_checker = SimpleNamespace(check_admitted=Mock())
        self._maybe_log_schedule_decision = Mock()
        self.interactive_slot_guard = guard
        self.get_prefill_adder_class = lambda: adder_cls

    @property
    def chunked_req(self) -> Any:
        return next(iter(self.chunked_reqs), None)

    def get_max_running_requests(self) -> int:
        return self.max_running_requests


class TestInteractiveSlotGuard(CustomTestCase):
    def test_ordinary_cap_and_deadlock_floor(self):
        guard = InteractiveSlotGuard(
            reserved_slots=16, max_uncached_tokens=8192, max_new_tokens=512
        )
        self.assertEqual(guard.ordinary_cap(144), 128)
        self.assertFalse(guard.in_reserved_zone(127, 144))
        self.assertTrue(guard.in_reserved_zone(128, 144))
        self.assertTrue(guard.in_reserved_zone(143, 144))

        # Runtime --max-running-requests-cap lowering admission_cap below
        # reserved_slots + 1 must still leave at least 1 ordinary slot.
        self.assertEqual(guard.ordinary_cap(16), 1)
        self.assertEqual(guard.ordinary_cap(8), 1)
        self.assertEqual(guard.ordinary_cap(1), 1)
        self.assertEqual(guard.ordinary_cap(0), 0)

    def test_short_request_classification(self):
        guard = InteractiveSlotGuard(
            reserved_slots=16, max_uncached_tokens=8192, max_new_tokens=512
        )
        short_interactive = _make_req(prompt_len=2048, max_new_tokens=512)
        short_bulk = _make_req(prompt_len=2048, max_new_tokens=2048)
        short_unbounded = _make_req(prompt_len=2048, max_new_tokens=None)
        short_zero_out = _make_req(prompt_len=2048, max_new_tokens=0)

        self.assertFalse(guard.can_never_qualify(short_interactive))
        self.assertTrue(guard.is_interactive(short_interactive))

        self.assertTrue(guard.can_never_qualify(short_bulk))
        self.assertFalse(guard.is_interactive(short_bulk))

        self.assertTrue(guard.can_never_qualify(short_unbounded))
        self.assertFalse(guard.is_interactive(short_unbounded))

        self.assertTrue(guard.can_never_qualify(short_zero_out))
        self.assertFalse(guard.is_interactive(short_zero_out))

    def test_warm_multiturn_reuse_qualifies_even_with_long_output(self):
        guard = InteractiveSlotGuard(
            reserved_slots=16, max_uncached_tokens=8192, max_new_tokens=512
        )
        # Long 64K prompt with 60K cached (93.75% >= 80%, >= 1024) and 4K uncached
        # qualifies even when max_new_tokens is unconstrained (4096).
        warm_turn = _make_req(prompt_len=65536, prefix_len=61440, max_new_tokens=4096)
        self.assertFalse(guard.can_never_qualify(warm_turn))
        self.assertTrue(guard.is_interactive(warm_turn))

        # Host cache hit counts toward prefix reuse as well.
        warm_host = _make_req(
            prompt_len=40960,
            prefix_len=16384,
            host_hit_length=20480,
            max_new_tokens=8192,
        )
        self.assertTrue(guard.is_interactive(warm_host))

        # Cold long prompt (0 cached) is rejected in reserved zone.
        cold_long = _make_req(prompt_len=65536, prefix_len=0, max_new_tokens=256)
        self.assertFalse(guard.is_interactive(cold_long))

        # Insufficient prefix reuse (<80%): 32K cached out of 48K (66.7%).
        low_reuse = _make_req(prompt_len=49152, prefix_len=32768, max_new_tokens=512)
        self.assertFalse(guard.is_interactive(low_reuse))

        # Cached prefix below _MIN_WARM_PREFIX_TOKENS (1024) is rejected even
        # when >= 80% cached and max_uncached_tokens is configured smaller.
        small_guard = InteractiveSlotGuard(
            reserved_slots=16, max_uncached_tokens=512, max_new_tokens=512
        )
        too_short_total = _make_req(prompt_len=900, prefix_len=800, max_new_tokens=2048)
        self.assertTrue(small_guard.can_never_qualify(too_short_total))
        self.assertFalse(small_guard.is_interactive(too_short_total))

        shallow_cached = _make_req(
            prompt_len=1200, prefix_len=1000, max_new_tokens=2048
        )
        self.assertFalse(small_guard.can_never_qualify(shallow_cached))
        self.assertFalse(small_guard.is_interactive(shallow_cached))

        boundary_warm = _make_req(prompt_len=1280, prefix_len=1024, max_new_tokens=2048)
        self.assertFalse(small_guard.can_never_qualify(boundary_warm))
        self.assertTrue(small_guard.is_interactive(boundary_warm))

        # Uncached delta exceeds max_uncached_tokens (10K > 8192) despite >80% hit.
        large_delta = _make_req(
            prompt_len=100000, prefix_len=90000, max_new_tokens=2048
        )
        self.assertFalse(guard.is_interactive(large_delta))

    def test_warm_16k_multiturn_qualifies_under_default_flags(self):
        # Regression: 16K cached + 256 uncached + max_new_tokens=768 must qualify
        # under default max_uncached_tokens=8192 and max_new_tokens=512.
        guard = InteractiveSlotGuard(reserved_slots=16)
        warm_16k = _make_req(
            prompt_len=16384 + 256, prefix_len=16384, max_new_tokens=768
        )
        self.assertFalse(guard.can_never_qualify(warm_16k))
        self.assertTrue(guard.is_interactive(warm_16k))

        # Tokenization jitter slightly below 16384 still qualifies cleanly.
        warm_16k_jitter = _make_req(
            prompt_len=16085 + 256, prefix_len=16085, max_new_tokens=768
        )
        self.assertFalse(guard.can_never_qualify(warm_16k_jitter))
        self.assertTrue(guard.is_interactive(warm_16k_jitter))

    def test_candidate_local_skip_prevents_hol_blocking(self):
        guard = InteractiveSlotGuard(
            reserved_slots=2, max_uncached_tokens=8192, max_new_tokens=512
        )
        admission_cap = 10  # ordinary_cap = 8
        running_bs = 8  # ordinary slots full, 2 reserved slots free

        queue = [
            _make_req(rid="bulk1", prompt_len=4096, max_new_tokens=2048),
            _make_req(
                rid="cold_long", prompt_len=32768, prefix_len=0, max_new_tokens=256
            ),
            _make_req(rid="short_ok", prompt_len=1024, max_new_tokens=256),
            _make_req(
                rid="warm_ok", prompt_len=40960, prefix_len=36864, max_new_tokens=4096
            ),
            _make_req(rid="short_overflow", prompt_len=512, max_new_tokens=128),
        ]
        admitted = []
        for req in queue:
            if running_bs + len(admitted) >= admission_cap:
                break
            in_reserved = guard.in_reserved_zone(
                running_bs + len(admitted), admission_cap
            )
            if in_reserved and guard.can_never_qualify(req):
                continue
            if in_reserved and not guard.is_interactive(req):
                continue
            admitted.append(req.rid)

        self.assertEqual(admitted, ["short_ok", "warm_ok"])

    def test_cli_args_defaults_and_human_readable_parsing(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        default_ns = parser.parse_args(["--model-path", "dummy"])
        self.assertEqual(default_ns.interactive_reserved_running_slots, 0)
        self.assertEqual(default_ns.interactive_slot_max_uncached_tokens, 8192)
        self.assertEqual(default_ns.interactive_slot_max_new_tokens, 512)

        custom_ns = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--interactive-reserved-running-slots",
                "16",
                "--interactive-slot-max-uncached-tokens",
                "4Ki",
                "--interactive-slot-max-new-tokens",
                "256",
            ]
        )
        self.assertEqual(custom_ns.interactive_reserved_running_slots, 16)
        self.assertEqual(custom_ns.interactive_slot_max_uncached_tokens, 4096)
        self.assertEqual(custom_ns.interactive_slot_max_new_tokens, 256)

    def test_validation_hook_accepts_valid_and_rejects_invalid(self):
        # Default disabled always passes.
        validate_interactive_reserved_running_slots(_make_cfg())
        # Valid opt-in configuration passes.
        validate_interactive_reserved_running_slots(
            _make_cfg(interactive_reserved_running_slots=16, max_running_requests=144)
        )
        # Valid DP attention split (32 // 2 = 16 < 128 // 2 = 64).
        validate_interactive_reserved_running_slots(
            _make_cfg(
                interactive_reserved_running_slots=32,
                max_running_requests=128,
                attn_dp_size=2,
            )
        )

        invalid_cases = [
            {"interactive_reserved_running_slots": -1},
            {"interactive_slot_max_uncached_tokens": 0},
            {"interactive_slot_max_new_tokens": 0},
            {
                "interactive_reserved_running_slots": 16,
                "disaggregation_mode": "prefill",
            },
            {"interactive_reserved_running_slots": 16, "pp_size": 2},
            {
                "interactive_reserved_running_slots": 16,
                "enable_priority_scheduling": True,
            },
            {
                "interactive_reserved_running_slots": 128,
                "max_running_requests": 128,
            },
            {
                "interactive_reserved_running_slots": 128,
                "max_running_requests": 128,
                "attn_dp_size": 2,
            },
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                validate_interactive_reserved_running_slots(_make_cfg(**kwargs))


class TestSchedulerInteractiveSlotGuardIntegration(CustomTestCase):
    """Integration tests of Scheduler._get_new_batch_prefill_raw with
    InteractiveSlotGuard, Mamba COW rollback (#56696), and skipped-chunk
    accounting (#57119)."""

    def _run_prefill_pass(self, s: _FakeScheduler, running: list[Any]) -> list[Any]:
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.runtime_context import get_context
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        running_batch = SimpleNamespace(
            reqs=running,
            batch_is_full=False,
            is_empty=lambda: False,
        )
        captured_can_run: list[Any] = []

        class _StopAfterAdmission(Exception):
            pass

        def _capture_init_new(can_run_list, *a, **kw):
            captured_can_run.extend(can_run_list)
            raise _StopAfterAdmission

        with (
            get_context().override_server_args(),
            patch("sglang.srt.managers.scheduler.shares_memory", return_value=False),
            patch(
                "sglang.srt.managers.scheduler.ScheduleBatch.init_new",
                side_effect=_capture_init_new,
            ),
            self.assertRaises(_StopAfterAdmission),
        ):
            Scheduler._get_new_batch_prefill_raw(s, None, running_batch)
        return captured_can_run

    @staticmethod
    def _make_stub_adder_cls() -> type:
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
        )

        class _StubAdder:
            def __init__(self, *a, **kw):
                self.can_run_list: list[Any] = []
                self.counted_reqs: list[Any] = []
                self.preempt_list: list[Any] = []
                self.new_chunked_req = None
                self.chunked_req_waits = False
                self.has_chunk_budget = True
                self.rem_chunk_tokens = 16384
                self.memory_budget = SimpleNamespace(has_state_slots=False)

            def chunk_budget(self, req):
                return self.rem_chunk_tokens

            def add_chunked_req(self, req, chunk_tokens, truncation_align_size=None):
                self.counted_reqs.append(req)
                if chunk_tokens > 0:
                    self.can_run_list.append(req)
                return req

            def budget_state(self):
                return AddReqResult.CONTINUE

            def should_defer(self, req):
                return False

            def add_one_req(self, req, **_kw):
                self.can_run_list.append(req)
                self.counted_reqs.append(req)
                return AddReqResult.CONTINUE

        return _StubAdder

    def test_scheduler_class_default_guard_is_none(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()
        self.assertIsNone(Scheduler.interactive_slot_guard)

        # Even a test double omitting interactive_slot_guard altogether runs
        # without AttributeError and admits ordinary bulk requests normally.
        s = _FakeScheduler(
            admission_cap=10,
            num_allocatable_reqs=2,
            guard=None,
            adder_cls=self._make_stub_adder_cls(),
        )
        delattr(s, "interactive_slot_guard")
        running = [_SchedFakeReq(f"run_{i}", 1024, 0, 1024) for i in range(8)]
        s.running_reqs._join(running)
        bulk_req = _SchedFakeReq("bulk_ok", 4096, 0, 2048)
        s.waiting_queue._join([bulk_req])

        can_run = self._run_prefill_pass(s, running)
        self.assertIn(bulk_req, can_run)
        self.assertIn(bulk_req, s.prefill_launched_reqs)

    def test_reserved_zone_skip_drops_unadmitted_match_with_mamba_state(self):
        for had_mamba_before in (False, True):
            with self.subTest(had_mamba_before=had_mamba_before):
                s = _FakeScheduler(
                    admission_cap=10,
                    num_allocatable_reqs=2,
                    guard=InteractiveSlotGuard(
                        reserved_slots=2,
                        max_uncached_tokens=8192,
                        max_new_tokens=512,
                    ),
                    adder_cls=self._make_stub_adder_cls(),
                    state_slots=SimpleNamespace(
                        alloc_group_begin=Mock(), alloc_group_end=Mock()
                    ),
                )
                running = [
                    _SchedFakeReq(f"run_{i}", 1024, 0, 1024)
                    for i in range(8)  # fills ordinary_cap = 8 of admission_cap = 10
                ]
                s.running_reqs._join(running)

                # Exceeds max_uncached_tokens (32768 > 8192) and has no prefix
                # cache hit, so it enters init_next_round_input() and is skipped.
                cold_bulk = _SchedFakeReq(
                    "cold_bulk", 32768, 0, 256, holds_mamba=had_mamba_before
                )
                short_ok = _SchedFakeReq("short_ok", 1024, 0, 256)
                warm_ok = _SchedFakeReq("warm_ok", 40960, 36864, 4096)
                s.waiting_queue._join([cold_bulk, short_ok, warm_ok])

                self._run_prefill_pass(s, running)

                cold_bulk.init_next_round_input.assert_called_once_with(
                    s.tree_cache, defer_cow_slot=False
                )
                s._drop_unadmitted_match.assert_called_once_with(
                    cold_bulk,
                    had_mamba_before=had_mamba_before,
                    kv_before=cold_bulk.kv,
                )
                s.schedule_planner.mark_admission_skipped.assert_called_once_with(
                    cold_bulk
                )
                self.assertIn(cold_bulk, list(s.waiting_queue))
                self.assertIn(short_ok, s.prefill_launched_reqs)
                self.assertIn(warm_ok, s.prefill_launched_reqs)

    def test_reserved_zone_skip_skips_mamba_drop_without_mamba_state(self):
        s = _FakeScheduler(
            admission_cap=10,
            num_allocatable_reqs=2,
            guard=InteractiveSlotGuard(
                reserved_slots=2,
                max_uncached_tokens=8192,
                max_new_tokens=512,
            ),
            adder_cls=self._make_stub_adder_cls(),
            state_slots=None,
        )
        running = [_SchedFakeReq(f"run_{i}", 1024, 0, 1024) for i in range(8)]
        s.running_reqs._join(running)

        cold_bulk = _SchedFakeReq("cold_bulk", 32768, 0, 256)
        short_ok = _SchedFakeReq("short_ok", 1024, 0, 256)
        warm_ok = _SchedFakeReq("warm_ok", 40960, 36864, 4096)
        s.waiting_queue._join([cold_bulk, short_ok, warm_ok])

        self._run_prefill_pass(s, running)

        cold_bulk.init_next_round_input.assert_called_once_with(
            s.tree_cache, defer_cow_slot=False
        )
        s._drop_unadmitted_match.assert_not_called()
        s.schedule_planner.mark_admission_skipped.assert_called_once_with(cold_bulk)
        self.assertIn(cold_bulk, list(s.waiting_queue))
        self.assertIn(short_ok, s.prefill_launched_reqs)
        self.assertIn(warm_ok, s.prefill_launched_reqs)

    def test_guard_stays_active_for_waiters_alongside_continuing_chunk(self):
        # 144 cap, 16 reserved -> ordinary_cap = 128; 127 running + 1 chunk = 128.
        s = _FakeScheduler(
            admission_cap=144,
            num_allocatable_reqs=17,
            guard=InteractiveSlotGuard(
                reserved_slots=16,
                max_uncached_tokens=8192,
                max_new_tokens=512,
            ),
            adder_cls=self._make_stub_adder_cls(),
            next_chunk_tokens=lambda *a, **kw: 4096,
            max_prefill_bs=32,
        )
        running = [_SchedFakeReq(f"run_{i}", 1024, 0, 1024) for i in range(127)]
        s.running_reqs._join(running)

        continuing_chunk = _SchedFakeReq("chunk_100k", 100_000, 16384, 1024)
        s.chunked_reqs._join([continuing_chunk])

        bulk_waiters = [_SchedFakeReq(f"bulk_{i}", 512, 0, 2048) for i in range(4)]
        short_interactive = _SchedFakeReq("short_ok", 512, 0, 256)
        s.waiting_queue._join([*bulk_waiters, short_interactive])

        can_run = self._run_prefill_pass(s, running)

        self.assertIs(s.chunked_req, continuing_chunk)
        self.assertIn(continuing_chunk, can_run)
        for b in bulk_waiters:
            self.assertIn(b, list(s.waiting_queue))
            b.init_next_round_input.assert_not_called()
        self.assertIn(short_interactive, s.prefill_launched_reqs)
        self.assertIn(short_interactive, can_run)

    def test_skipped_chunk_counts_toward_reserved_zone(self):
        # Regression for #57119: when next_chunk_tokens returns 0 (skipped chunk),
        # the chunk stays in counted_reqs (not can_run_list) and still occupies
        # slot #128 so ordinary bulk waiters cannot spill into reserved slots.
        s = _FakeScheduler(
            admission_cap=144,
            num_allocatable_reqs=17,
            guard=InteractiveSlotGuard(
                reserved_slots=16,
                max_uncached_tokens=8192,
                max_new_tokens=512,
            ),
            adder_cls=self._make_stub_adder_cls(),
            next_chunk_tokens=lambda *a, **kw: 0,
            max_prefill_bs=32,
        )
        running = [_SchedFakeReq(f"run_{i}", 1024, 0, 1024) for i in range(127)]
        s.running_reqs._join(running)

        continuing_chunk = _SchedFakeReq("chunk_100k", 100_000, 16384, 1024)
        s.chunked_reqs._join([continuing_chunk])

        bulk_waiters = [_SchedFakeReq(f"bulk_{i}", 512, 0, 2048) for i in range(4)]
        short_interactive = _SchedFakeReq("short_ok", 512, 0, 256)
        s.waiting_queue._join([*bulk_waiters, short_interactive])

        can_run = self._run_prefill_pass(s, running)

        self.assertIs(s.chunked_req, continuing_chunk)
        self.assertNotIn(continuing_chunk, can_run)
        for b in bulk_waiters:
            self.assertIn(b, list(s.waiting_queue))
            b.init_next_round_input.assert_not_called()
        self.assertIn(short_interactive, s.prefill_launched_reqs)
        self.assertIn(short_interactive, can_run)


if __name__ == "__main__":
    unittest.main()
