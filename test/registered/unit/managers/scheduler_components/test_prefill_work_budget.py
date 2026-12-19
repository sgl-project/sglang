"""Unit tests for the decode-aware per-pass prefill work budget."""

from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

from sglang.srt.managers.scheduler_components.prefill_work_budget import (
    PrefillWorkBudget,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestPrefillWorkBudgetMath(CustomTestCase):
    def test_validation_rejects_non_positive_inputs(self):
        with self.assertRaises(ValueError):
            PrefillWorkBudget(chunk_budget_tokens=0, depth_tokens=65536)
        with self.assertRaises(ValueError):
            PrefillWorkBudget(chunk_budget_tokens=16384, depth_tokens=0)
        with self.assertRaises(ValueError):
            PrefillWorkBudget(chunk_budget_tokens=-1, depth_tokens=65536)

    def test_max_compute_tokens_is_exact_integer_solution(self):
        """Exhaustively verify q * max(D, L + q) <= R and (q + 1) * max(D, L + q + 1) > R."""
        for chunk in (512, 4096, 8192, 16384):
            for depth in (4096, 32768, 65536, 131072):
                budget = PrefillWorkBudget(
                    chunk_budget_tokens=chunk, depth_tokens=depth
                )
                for prefix_len in (
                    0,
                    1,
                    255,
                    256,
                    4095,
                    4096,
                    depth - chunk,
                    depth - 1,
                    depth,
                    depth + 1,
                    131072,
                    262144,
                    524288,
                    950000,
                    1048576,
                ):
                    if prefix_len < 0:
                        continue
                    q = budget.max_compute_tokens(prefix_len)
                    self.assertGreaterEqual(q, 0)
                    self.assertLessEqual(
                        budget.work_cost(prefix_len=prefix_len, compute_tokens=q),
                        budget.remaining_work,
                        f"overshot for C={chunk} D={depth} L={prefix_len} q={q}",
                    )
                    self.assertGreater(
                        budget.work_cost(prefix_len=prefix_len, compute_tokens=q + 1),
                        budget.remaining_work,
                        f"not maximal for C={chunk} D={depth} L={prefix_len} q={q}",
                    )

    def test_shallow_prompts_preserve_full_static_chunk(self):
        budget = PrefillWorkBudget(chunk_budget_tokens=16384, depth_tokens=65536)
        # L + C <= D => full chunk allowed.
        self.assertEqual(budget.max_compute_tokens(0), 16384)
        self.assertEqual(budget.max_compute_tokens(32768), 16384)
        self.assertEqual(budget.max_compute_tokens(49152), 16384)
        # Multiple shallow requests share the same C*D budget cleanly.
        for _ in range(4):
            cap = budget.max_extend_tokens(
                prefix_len=2048,
                replay_len=0,
                remaining=4096,
                min_step=256,
                allow_progress_floor=(budget.admitted_count == 0),
            )
            self.assertEqual(cap, 4096)
            budget.consume(prefix_len=2048, compute_tokens=4096)
        self.assertTrue(budget.exhausted)
        self.assertEqual(budget.max_compute_tokens(0), 0)

    def test_deep_context_shrinks_smoothly_and_allows_progress_floor(self):
        budget = PrefillWorkBudget(chunk_budget_tokens=16384, depth_tokens=65536)
        # Monotonic shrinkage with context depth.
        q_128k = budget.max_compute_tokens(131072)
        q_256k = budget.max_compute_tokens(262144)
        q_512k = budget.max_compute_tokens(524288)
        q_1m = budget.max_compute_tokens(1048576)
        self.assertGreater(16384, q_128k)
        self.assertGreater(q_128k, q_256k)
        self.assertGreater(q_256k, q_512k)
        self.assertGreater(q_512k, q_1m)
        self.assertGreater(q_1m, 512)

        # Extreme depth where natural budget < min_step: first request still
        # gets one legal progress step, then drains budget to zero.
        tiny = PrefillWorkBudget(chunk_budget_tokens=2048, depth_tokens=4096)
        cap_first = tiny.max_extend_tokens(
            prefix_len=1_000_000,
            replay_len=0,
            remaining=5000,
            min_step=256,
            allow_progress_floor=True,
        )
        self.assertEqual(cap_first, 256)
        tiny.consume(prefix_len=1_000_000, compute_tokens=256)
        self.assertTrue(tiny.exhausted)

        # Second request does NOT get a progress floor.
        cap_second = tiny.max_extend_tokens(
            prefix_len=0,
            replay_len=0,
            remaining=256,
            min_step=256,
            allow_progress_floor=False,
        )
        self.assertEqual(cap_second, 0)

    def test_replay_rows_subtracted_once(self):
        budget = PrefillWorkBudget(chunk_budget_tokens=4096, depth_tokens=65536)
        # Shallow prefix: max_compute = 4096; replay = 1024 -> extend <= 3072.
        cap = budget.max_extend_tokens(
            prefix_len=0,
            replay_len=1024,
            remaining=4096,
            min_step=256,
            allow_progress_floor=True,
        )
        self.assertEqual(cap, 3072)
        budget.consume(prefix_len=0, compute_tokens=3072 + 1024)
        self.assertTrue(budget.exhausted)

    def test_zero_compute_consume_is_noop_and_work_limit_caps_compute(self):
        budget = PrefillWorkBudget(chunk_budget_tokens=16384, depth_tokens=65536)
        initial_work = budget.remaining_work
        budget.consume(prefix_len=524_288, compute_tokens=0)
        self.assertEqual(budget.admitted_count, 0)
        self.assertEqual(budget.remaining_work, initial_work)

        # Optional work_limit further caps max_compute_tokens / max_extend_tokens
        # without mutating remaining_work.
        planner_work = 12288 * 65536
        q_uncapped = budget.max_compute_tokens(524_288)
        q_capped = budget.max_compute_tokens(524_288, work_limit=planner_work)
        self.assertLess(q_capped, q_uncapped)
        self.assertLessEqual(
            budget.work_cost(prefix_len=524_288, compute_tokens=q_capped),
            planner_work,
        )
        self.assertGreater(
            budget.work_cost(prefix_len=524_288, compute_tokens=q_capped + 1),
            planner_work,
        )
        ext_capped = budget.max_extend_tokens(
            prefix_len=524_288,
            replay_len=0,
            remaining=300_000,
            min_step=256,
            allow_progress_floor=True,
            work_limit=planner_work,
        )
        self.assertEqual(ext_capped, q_capped)
        self.assertEqual(budget.remaining_work, initial_work)


class TestDecodeAwarePrefillDepthServerArgs(CustomTestCase):
    def test_cli_parses_default_and_human_readable_values(self):
        parser = argparse.ArgumentParser(add_help=False)
        ServerArgs.add_cli_args(parser)

        args_default = parser.parse_args(["--model-path", "dummy"])
        self.assertEqual(args_default.decode_aware_prefill_depth_tokens, 0)

        args_iec = parser.parse_args(
            ["--model-path", "dummy", "--decode-aware-prefill-depth-tokens", "64Ki"]
        )
        self.assertEqual(args_iec.decode_aware_prefill_depth_tokens, 65536)

        args_si = parser.parse_args(
            ["--model-path", "dummy", "--decode-aware-prefill-depth-tokens", "64k"]
        )
        self.assertEqual(args_si.decode_aware_prefill_depth_tokens, 64000)

    def test_validation_rejects_invalid_combinations(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            ServerArgs(
                model_path="dummy", decode_aware_prefill_depth_tokens=-1
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "requires chunked prefill"):
            ServerArgs(
                model_path="dummy",
                chunked_prefill_size=-1,
                decode_aware_prefill_depth_tokens=65536,
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "DP attention"):
            ServerArgs(
                model_path="dummy",
                dp_size=2,
                tp_size=2,
                attn_dp_size=2,
                chunked_prefill_size=8192,
                decode_aware_prefill_depth_tokens=65536,
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "--enable-dynamic-chunking"):
            ServerArgs(
                model_path="dummy",
                pp_size=2,
                enable_dynamic_chunking=True,
                chunked_prefill_size=8192,
                decode_aware_prefill_depth_tokens=65536,
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "--dllm-algorithm"):
            ServerArgs(
                model_path="dummy",
                dllm_algorithm="LowConfidence",
                chunked_prefill_size=8192,
                decode_aware_prefill_depth_tokens=65536,
            ).resolve_once()

        # Valid configuration succeeds.
        sa = ServerArgs(
            model_path="dummy",
            chunked_prefill_size=16384,
            prefill_decode_interval=2,
            decode_aware_prefill_depth_tokens=65536,
        )
        sa.resolve_once()
        self.assertEqual(sa.decode_aware_prefill_depth_tokens, 65536)


class _FakeReq:
    """Minimal duck-typed request for PrefillAdder unit tests."""

    def __init__(
        self,
        rid: str,
        *,
        total_len: int,
        prefix_len: int = 0,
        max_new_tokens: int = 64,
    ) -> None:
        ids = [1] * total_len
        self.rid = rid
        self.origin_input_ids = ids
        self.output_ids: list[int] = []
        self.fill_ids = ids
        self.full_untruncated_fill_ids = ids
        self.prefix_len = prefix_len
        self.extend_end = prefix_len
        self.last_node = MagicMock()
        self.best_match_node = None
        self.lock = None
        self.host_hit_length = 0
        self.host_loaded_length = 0
        self.storage_hit_length = 0
        self.storage_hit_start = 0
        self.host_hit_is_storage = False
        self.cache_request_handle = None
        self.window_host_hit_lengths: dict[str, int] = {}
        self.retracted_stain = False
        self.bidir_prefix_len = -1
        self.input_embeds = None
        self.token_indices_to_pool = None
        self.beam_group = None
        self.sampling_params = SimpleNamespace(
            ignore_eos=False, max_new_tokens=max_new_tokens
        )
        self.kv = SimpleNamespace(holds_kv=False, req_pool_idx=None)

    @property
    def extend_len(self) -> int:
        return self.extend_end - self.prefix_len

    def needs_host_load_back(self) -> bool:
        return False

    def materialized_host_hit_len(self) -> int:
        return 0

    def fulfilled_storage_hit_len(self, prefix_len: int) -> int:
        return 0

    def finished(self) -> bool:
        return False


class TestPrefillAdderWorkBudgetIntegration(CustomTestCase):
    """Exercise PrefillAdder directly for idle bypass, deep continuation, fresh
    deep-prefix multi-turn, and multi-candidate pass exhaustion."""

    def _make_adder(
        self,
        *,
        running_reqs,
        rem_chunk_tokens: Optional[int] = 16384,
        depth_tokens: int = 65536,
        page_size: int = 256,
        is_prefill_only: bool = False,
        num_mixed_decode_tokens: int = 0,
        rem_input_tokens: Optional[int] = None,
        running_batch_override=None,
    ):
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            PrefillAdder,
        )
        from sglang.srt.mem_cache.base_prefix_cache import (
            DecLockRefResult,
            IncLockRefResult,
            TreeLock,
        )
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget
        from sglang.srt.server_args import set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        tree_cache = MagicMock()
        tree_cache.disable = False
        tree_cache.evictable_size.return_value = 0
        tree_cache.full_evictable_size.return_value = 0
        tree_cache.window_evictable_size.return_value = 0
        tree_cache.supports_mamba.return_value = False
        tree_cache.supports_prefix_sharing.return_value = True
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        tree_cache.lock.side_effect = lambda node: TreeLock(
            node, tree_cache.inc_lock_ref(node).to_dec_params()
        )
        tree_cache.unlock.side_effect = lambda lock: None
        tree_cache.buffer_pipeline = None
        tree_cache.window_checkpoint_interval.return_value = 0
        tree_cache.window_reprefill_tail_tokens.return_value = 0
        tree_cache.logical_page_size = page_size
        tree_cache.page_size = page_size

        allocator = MagicMock()
        allocator.page_size = page_size
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.swa_req_ring = False
        allocator.available_size.return_value = 10_000_000
        allocator.full_available_size.return_value = 10_000_000
        allocator.swa_available_size.return_value = 10_000_000
        allocator.request_slot_reserve.return_value = 0
        allocator.state = None
        allocator.state_slots = None
        allocator.shard_spec = None
        allocator.create_prefill_budget.side_effect = lambda tc, **kw: PrefillBudget(
            allocator, tc, **kw
        )

        running_batch = (
            running_batch_override
            if running_batch_override is not None
            else SimpleNamespace(
                reqs=list(running_reqs),
                is_empty=lambda: len(running_reqs) == 0,
                is_prefill_only=is_prefill_only,
                batch_size=lambda: len(running_reqs),
            )
        )

        return PrefillAdder(
            page_size=page_size,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            new_token_ratio=0.7,
            rem_input_tokens=(
                rem_input_tokens
                if rem_input_tokens is not None
                else (rem_chunk_tokens if rem_chunk_tokens is not None else 1_000_000)
            ),
            rem_chunk_tokens=rem_chunk_tokens,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            decode_aware_prefill_depth_tokens=depth_tokens,
        )

    def _make_req(
        self, rid: str, *, total_len: int, prefix_len: int = 0, max_new_tokens: int = 64
    ):
        return _FakeReq(
            rid,
            total_len=total_len,
            prefix_len=prefix_len,
            max_new_tokens=max_new_tokens,
        )

    def test_idle_decode_bypasses_work_budget_completely(self):
        adder = self._make_adder(
            running_reqs=[], rem_chunk_tokens=16384, depth_tokens=65536
        )
        self.assertIsNone(adder.prefill_work_budget)
        req = self._make_req("r1", total_len=600_000, prefix_len=500_000)
        resumed = adder.add_chunked_req(req, adder.chunk_budget(req))
        self.assertIs(resumed, req)
        # Full 16384 chunk when idle (0% idle regression).
        self.assertEqual(req.extend_len, 16384)

    def test_prefill_only_running_batch_does_not_enable_work_budget(self):
        dummy_running = self._make_req("run0", total_len=1024, prefix_len=0)
        adder = self._make_adder(
            running_reqs=[dummy_running],
            rem_chunk_tokens=16384,
            depth_tokens=65536,
            is_prefill_only=True,
        )
        self.assertIsNone(adder.prefill_work_budget)

    def test_active_decode_shrinks_deep_continuation_chunk(self):
        running = [
            self._make_req(f"d{i}", total_len=4096, prefix_len=4096) for i in range(4)
        ]
        adder = self._make_adder(
            running_reqs=running, rem_chunk_tokens=16384, depth_tokens=65536
        )
        self.assertIsNotNone(adder.prefill_work_budget)
        # Continuation at 512K depth: work budget 16384*65536 -> 2040 -> page-aligned 1792.
        req = self._make_req("long", total_len=900_000, prefix_len=524_288)
        resumed = adder.add_chunked_req(req, adder.chunk_budget(req))
        self.assertIs(resumed, req)
        self.assertGreaterEqual(req.extend_len, 256)
        self.assertLessEqual(req.extend_len, 2048)
        self.assertEqual(req.extend_len % 256, 0)
        # Must NOT have corrupted rem_chunk_tokens into work units.
        self.assertEqual(adder.rem_chunk_tokens, 16384 - req.extend_len)

    def test_active_decode_slices_fresh_deep_cached_multiturn_request(self):
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            AddReqResult,
        )

        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        adder = self._make_adder(
            running_reqs=running, rem_chunk_tokens=16384, depth_tokens=65536
        )
        # Fresh multi-turn request with 512K cached prefix + 8192 new tokens:
        # without work budget it would run all 8192 tokens in one stall.
        fresh = self._make_req("mt", total_len=524_288 + 8192, prefix_len=524_288)
        res = adder.add_one_req(
            fresh, has_chunked_req=False, truncation_align_size=None
        )
        self.assertIs(adder.new_chunked_req, fresh)
        self.assertLess(fresh.extend_len, 8192)
        self.assertGreaterEqual(fresh.extend_len, 256)
        # Work exhaustion returns OTHER, never memory NO_TOKEN.
        self.assertNotEqual(res, AddReqResult.NO_TOKEN)

    def test_active_decode_admits_small_deep_turn_whole_without_splitting(self):
        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        adder = self._make_adder(
            running_reqs=running, rem_chunk_tokens=16384, depth_tokens=65536
        )
        # 200K cached + 1000 new: cost = 1000 * 201000 = 2.01e8 << 16384 * 65536 (1.07e9).
        # Should be admitted whole without artificial splitting despite 1000 not
        # being a multiple of page_size=256.
        fresh = self._make_req(
            "agent_turn", total_len=200_000 + 1000, prefix_len=200_000
        )
        adder.add_one_req(fresh, has_chunked_req=False, truncation_align_size=None)
        self.assertIsNone(adder.new_chunked_req)
        self.assertEqual(fresh.extend_len, 1000)
        self.assertFalse(adder.prefill_work_budget.exhausted)

    def test_skipped_chunk_leaves_work_budget_untouched_and_waiter_gets_floor(self):
        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        adder = self._make_adder(
            running_reqs=running, rem_chunk_tokens=2048, depth_tokens=4096
        )
        initial_work = adder.prefill_work_budget.remaining_work
        chunked = self._make_req("chunked", total_len=900_000, prefix_len=524_288)
        resumed = adder.add_chunked_req(chunked, 0)
        self.assertIs(resumed, chunked)
        self.assertEqual(chunked.extend_len, 0)
        self.assertIn(chunked, adder.counted_reqs)
        self.assertNotIn(chunked, adder.can_run_list)
        # A 0-token planner skip must leave remaining_work and admitted_count untouched.
        self.assertEqual(adder.prefill_work_budget.remaining_work, initial_work)
        self.assertEqual(adder.prefill_work_budget.admitted_count, 0)

        # Because allow_progress_floor keys on can_run_list (not counted_reqs),
        # a deep waiter still receives one legal progress step.
        waiter = self._make_req(
            "waiter", total_len=1_048_576 + 256, prefix_len=1_048_576
        )
        self.assertLess(adder.prefill_work_budget.max_compute_tokens(1_048_576), 256)
        adder.add_one_req(waiter, has_chunked_req=True, truncation_align_size=None)
        self.assertIn(waiter, adder.can_run_list)
        self.assertEqual(waiter.extend_len, 256)
        self.assertTrue(adder.prefill_work_budget.exhausted)
        self.assertEqual(adder.prefill_work_budget.admitted_count, 1)

    def test_planner_capped_chunk_preserves_reserved_room_for_shallow_waiter(self):
        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        adder = self._make_adder(
            running_reqs=running, rem_chunk_tokens=16384, depth_tokens=65536
        )
        reserved = 4096
        planner_chunk = 16384 - reserved
        long_req = self._make_req("long", total_len=900_000, prefix_len=524_288)
        uncapped_q = adder.prefill_work_budget.max_compute_tokens(524_288)
        uncapped_aligned = (524_288 + uncapped_q) // 256 * 256 - 524_288
        self.assertGreater(
            adder.prefill_work_budget.work_cost(
                prefix_len=524_288, compute_tokens=uncapped_aligned
            ),
            planner_chunk * 65536,
        )

        resumed = adder.add_chunked_req(long_req, planner_chunk)
        self.assertIs(resumed, long_req)
        self.assertEqual(long_req.extend_len % 256, 0)
        self.assertLess(long_req.extend_len, uncapped_aligned)
        self.assertLessEqual(
            adder.prefill_work_budget.work_cost(
                prefix_len=524_288, compute_tokens=long_req.extend_len
            ),
            planner_chunk * 65536,
        )

        # Shallow waiter occupying the planner-reserved tokens must fit whole.
        waiter = self._make_req("shallow", total_len=reserved, prefix_len=0)
        adder.add_one_req(waiter, has_chunked_req=True, truncation_align_size=None)
        self.assertIn(waiter, adder.can_run_list)
        self.assertIsNone(adder.new_chunked_req)
        self.assertEqual(waiter.extend_len, reserved)

    def test_extreme_depth_continuation_gets_positive_page_aligned_floor(self):
        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        for prefix_len in (1_048_576, 1_000_000):
            adder = self._make_adder(
                running_reqs=running, rem_chunk_tokens=2048, depth_tokens=4096
            )
            self.assertLess(
                adder.prefill_work_budget.max_compute_tokens(prefix_len), 256
            )
            req = self._make_req(
                f"extreme_{prefix_len}",
                total_len=prefix_len + 5000,
                prefix_len=prefix_len,
            )
            resumed = adder.add_chunked_req(req, adder.chunk_budget(req))
            self.assertIs(resumed, req)
            self.assertGreater(req.extend_len, 0)
            self.assertEqual((req.prefix_len + req.extend_len) % 256, 0)
            self.assertTrue(adder.prefill_work_budget.exhausted)

    def test_has_chunk_budget_false_disables_work_budget(self):
        running = [self._make_req("d0", total_len=2048, prefix_len=2048)]
        adder = self._make_adder(
            running_reqs=running,
            rem_chunk_tokens=None,
            depth_tokens=65536,
            rem_input_tokens=1_000_000,
        )
        self.assertFalse(adder.has_chunk_budget)
        self.assertIsNone(adder.prefill_work_budget)
        req = self._make_req("unbounded", total_len=600_000, prefix_len=500_000)
        resumed = adder.add_chunked_req(req, adder.chunk_budget(req))
        self.assertIsNone(resumed)
        self.assertEqual(req.extend_len, 100_000)

    def test_simple_namespace_running_batch_without_is_empty_or_prefill_only(self):
        req = self._make_req("d0", total_len=2048, prefix_len=2048)
        stub_non_empty = SimpleNamespace(reqs=[req])
        stub_empty = SimpleNamespace(reqs=[])

        adder_off = self._make_adder(
            running_reqs=[],
            rem_chunk_tokens=16384,
            depth_tokens=0,
            running_batch_override=stub_non_empty,
        )
        self.assertIsNone(adder_off.prefill_work_budget)

        adder_on = self._make_adder(
            running_reqs=[],
            rem_chunk_tokens=16384,
            depth_tokens=65536,
            running_batch_override=stub_non_empty,
        )
        self.assertIsNotNone(adder_on.prefill_work_budget)

        adder_empty = self._make_adder(
            running_reqs=[],
            rem_chunk_tokens=16384,
            depth_tokens=65536,
            running_batch_override=stub_empty,
        )
        self.assertIsNone(adder_empty.prefill_work_budget)


if __name__ == "__main__":
    unittest.main()
