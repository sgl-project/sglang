"""Unit tests for Wave Prefill (--wave-prefill-size / --wave-ttft-budget-ms)."""

import time
import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.validation_hook import (
    check_pipeline_parallel_compat,
    check_server_args,
)
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.wave_prefill import (
    WavePrefillController,
)
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(self, rid: str, prompt_len: int, prefix_len: int = 0) -> None:
        ids = list(range(prompt_len))
        self.rid = rid
        self.origin_input_ids = ids
        self.output_ids = []
        self.full_untruncated_fill_ids = ids
        self.prefix_len = prefix_len
        self.num_matched_prefix_tokens = 0
        self.cache_request_handle = None
        self.pp_linker_verdict_pending = False
        self.discard_output_reason = None
        self.owner_list = None

    def finished(self) -> bool:
        return False


def _make_req(rid: str, prompt_len: int, prefix_len: int = 0) -> _FakeReq:
    return _FakeReq(rid, prompt_len, prefix_len)


def _tree_cache() -> SimpleNamespace:
    return SimpleNamespace(staged_storage_prefix_end=lambda _handle: 0)


class TestWavePrefillServerArgs(CustomTestCase):
    def test_defaults_disabled(self):
        args = ServerArgs(model_path="dummy")
        self.assertEqual(args.wave_prefill_size, 0)
        self.assertEqual(args.wave_ttft_budget_ms, 0.0)

    def test_rejects_negative_and_non_finite_values(self):
        base = dict(
            model_path="dummy",
            served_model_name="dummy",
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            page_size=128,
            device="cpu",
        )
        with self.assertRaisesRegex(ValueError, "--wave-prefill-size"):
            check_server_args(ServerArgs(**base, wave_prefill_size=-1))
        with self.assertRaisesRegex(ValueError, "--wave-ttft-budget-ms"):
            check_server_args(ServerArgs(**base, wave_ttft_budget_ms=-10.0))
        with self.assertRaisesRegex(ValueError, "--wave-ttft-budget-ms"):
            check_server_args(ServerArgs(**base, wave_ttft_budget_ms=float("nan")))
        with self.assertRaisesRegex(ValueError, "--wave-ttft-budget-ms"):
            check_server_args(ServerArgs(**base, wave_ttft_budget_ms=float("inf")))

    def test_rejects_unsupported_modes_when_enabled(self):
        base = dict(
            model_path="dummy",
            served_model_name="dummy",
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            page_size=128,
            device="cpu",
        )
        with self.assertRaisesRegex(AssertionError, "--wave-prefill-size"):
            check_pipeline_parallel_compat(
                SimpleNamespace(
                    disable_overlap_schedule=True,
                    speculative_algorithm=None,
                    enable_multi_layer_eagle=False,
                    disaggregation_mode="null",
                    min_free_slots_delay=None,
                    scheduler_recv_interval=1,
                    enable_return_routed_experts=False,
                    wave_prefill_size=2,
                )
            )
        with self.assertRaisesRegex(ValueError, "attention DP"):
            check_server_args(
                ServerArgs(
                    **base,
                    tp_size=2,
                    dp_size=2,
                    attn_dp_size=2,
                    wave_prefill_size=2,
                )
            )
        with self.assertRaisesRegex(ValueError, "PD disaggregation"):
            check_server_args(
                ServerArgs(
                    **base,
                    disaggregation_mode="prefill",
                    wave_prefill_size=2,
                )
            )
        with self.assertRaisesRegex(ValueError, "chunked prefill"):
            check_server_args(
                ServerArgs(
                    model_path="dummy",
                    served_model_name="dummy",
                    chunked_prefill_size=-1,
                    max_prefill_tokens=16384,
                    page_size=128,
                    device="cpu",
                    wave_prefill_size=2,
                )
            )


class TestWavePrefillController(CustomTestCase):
    def test_disabled_returns_noop(self):
        chunked = IndexedReqList(ListKind.CHUNKED)
        for w in (0, 1):
            wp = WavePrefillController(
                wave_prefill_size=w, chunked_prefill_size=8192, page_size=128
            )
            plan = wp.plan(
                running_bs=0,
                chunked_reqs=chunked,
                waiting_queue=[_make_req("r1", 16_384)],
                tree_cache=_tree_cache(),
                avail_kv=200_000,
            )
            self.assertEqual(plan.launch_reqs, [])
            self.assertFalse(plan.body_mode)
            self.assertEqual(plan.tail_reserve, 0)
            self.assertFalse(
                wp.should_hold_prefill(running_bs=1, active_chunked_req=None)
            )

    def test_tail_reserve_alignment(self):
        wp = WavePrefillController(
            wave_prefill_size=4, chunked_prefill_size=8192, page_size=128
        )
        self.assertEqual(wp.tail_reserve(), 2048)

        wp_small = WavePrefillController(
            wave_prefill_size=8, chunked_prefill_size=512, page_size=128
        )
        self.assertEqual(wp_small.tail_reserve(), 128)

    def test_stage_and_synchronized_launch_when_wave_full(self):
        wp = WavePrefillController(
            wave_prefill_size=2, chunked_prefill_size=8192, page_size=128
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        r1 = _make_req("r1", 16_384, prefix_len=0)
        r2 = _make_req("r2", 16_384, prefix_len=0)
        waiting = [r1, r2]

        # Step 1: Enter State A (body mode) for r1.
        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=waiting,
            tree_cache=_tree_cache(),
            avail_kv=200_000,
        )
        self.assertEqual(plan.launch_reqs, [])
        self.assertTrue(plan.body_mode)
        self.assertEqual(plan.tail_reserve, 4096)

        # Simulate r1 mid-body chunk (> tail_reserve remaining).
        waiting.pop(0)
        move([r1], chunked)
        r1.prefix_len = 8192
        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=waiting,
            tree_cache=_tree_cache(),
            avail_kv=200_000,
        )
        self.assertEqual(plan.launch_reqs, [])
        self.assertTrue(plan.body_mode)
        self.assertIs(wp.active_chunked_req(chunked), r1)

        # Simulate r1 reaching tail reserve (rem == 4096): r1 staged, r2 starts body mode.
        r1.prefix_len = 12_288
        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=waiting,
            tree_cache=_tree_cache(),
            avail_kv=200_000,
        )
        self.assertEqual(plan.launch_reqs, [])
        self.assertTrue(plan.body_mode)
        self.assertEqual(wp.staged_reqs, [r1])
        self.assertIsNone(wp.active_chunked_req(chunked))

        # Simulate r2 finishing its body up to tail reserve: wave is full -> launch both!
        waiting.pop(0)
        move([r2], chunked)
        r2.prefix_len = 12_288
        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=waiting,
            tree_cache=_tree_cache(),
            avail_kv=200_000,
        )
        self.assertEqual(plan.launch_reqs, [r1, r2])
        self.assertFalse(plan.body_mode)
        self.assertEqual(wp.staged_reqs, [])
        self.assertEqual(wp.staged_set, set())

    def test_zero_ms_launch_when_waiting_queue_empty(self):
        wp = WavePrefillController(
            wave_prefill_size=4, chunked_prefill_size=8192, page_size=128
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        r1 = _make_req("r1", 16_384, prefix_len=14_336)
        move([r1], chunked)

        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=[],
            tree_cache=_tree_cache(),
            avail_kv=200_000,
        )
        self.assertEqual(plan.launch_reqs, [r1])
        self.assertFalse(plan.body_mode)

    def test_kv_budget_stops_staging_and_launches_early(self):
        wp = WavePrefillController(
            wave_prefill_size=4, chunked_prefill_size=8192, page_size=128
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        r1 = _make_req("r1", 16_384, prefix_len=14_336)
        r2 = _make_req("r2", 16_384, prefix_len=0)
        move([r1], chunked)

        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=[r2],
            tree_cache=_tree_cache(),
            avail_kv=10_000,
        )
        self.assertEqual(plan.launch_reqs, [r1])
        self.assertFalse(plan.body_mode)

    def test_ttft_budget_stops_staging_and_launches_early(self):
        wp = WavePrefillController(
            wave_prefill_size=4,
            wave_ttft_budget_ms=5000.0,
            chunked_prefill_size=8192,
            page_size=128,
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        r1 = _make_req("r1", 16_384, prefix_len=14_336)
        r2 = _make_req("r2", 16_384, prefix_len=0)
        move([r1], chunked)
        wp._wave_start_time = time.perf_counter() - 3.0
        wp.record_body_tokens(14_336)

        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=[r2],
            tree_cache=_tree_cache(),
            avail_kv=500_000,
        )
        self.assertEqual(plan.launch_reqs, [r1])
        self.assertFalse(plan.body_mode)

    def test_ttft_budget_ignores_cached_prefix_tokens(self):
        wp = WavePrefillController(
            wave_prefill_size=4,
            wave_ttft_budget_ms=5000.0,
            chunked_prefill_size=8192,
            page_size=128,
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        # r1 has 63,488 prefix tokens total, of which 59,392 were cache hits
        # and only 4,096 tokens were actually computed in ~1.0s.
        r1 = _make_req("r1", 65_536, prefix_len=63_488)
        r2 = _make_req("r2", 32_768, prefix_len=0)
        move([r1], chunked)
        wp._wave_start_time = time.perf_counter() - 1.0
        wp.record_body_tokens(4_096)
        self.assertEqual(wp._wave_staged_prefill_tokens, 4_096)

        # Projected time for r2's 32,768 uncached tokens is ~1000 * (1 + 8) = 9000ms > 5000ms.
        # If prefix_len (63,488) were mistakenly used instead of computed tokens (4,096),
        # projected_ms would be ~1516ms and r1 would not launch early.
        plan = wp.plan(
            running_bs=0,
            chunked_reqs=chunked,
            waiting_queue=[r2],
            tree_cache=_tree_cache(),
            avail_kv=500_000,
        )
        self.assertEqual(plan.launch_reqs, [r1])
        self.assertFalse(plan.body_mode)

    def test_state_c_decode_admission_lock(self):
        wp = WavePrefillController(
            wave_prefill_size=2, chunked_prefill_size=8192, page_size=128
        )
        self.assertTrue(wp.should_hold_prefill(running_bs=1, active_chunked_req=None))
        self.assertFalse(wp.should_hold_prefill(running_bs=0, active_chunked_req=None))
        self.assertFalse(
            wp.should_hold_prefill(
                running_bs=1, active_chunked_req=_make_req("r", 1024)
            )
        )

    def test_abort_and_retract_staged_requests_clean_up(self):
        wp = WavePrefillController(
            wave_prefill_size=2, chunked_prefill_size=8192, page_size=128
        )
        chunked = IndexedReqList(ListKind.CHUNKED)
        r1 = _make_req("r1", 16_384, prefix_len=12_288)
        r2 = _make_req("r2", 16_384, prefix_len=12_288)
        move([r1, r2], chunked)
        wp.staged_reqs = [r1, r2]
        wp.staged_set = {r1, r2}

        wp.queue_aborts(AbortReq(rid="r1"))
        ready = wp.pop_ready_aborts(chunked)
        self.assertEqual([r for r, _ in ready], [r1])
        self.assertEqual(wp.staged_reqs, [r2])
        self.assertEqual(wp.staged_set, {r2})

        retracted = wp.take_staged_for_retract()
        self.assertEqual(retracted, [r2])
        self.assertEqual(wp.staged_reqs, [])
        self.assertEqual(wp.staged_set, set())


if __name__ == "__main__":
    unittest.main()
