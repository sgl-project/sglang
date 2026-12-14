import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.cp.base as cp_base
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

maybe_stub_sgl_kernel()

from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def setUpModule():
    # Window rows retire at once here; the scheduler's window retirement is
    # priced in test_request_demand.py.
    patcher = patch(
        "sglang.srt.managers.scheduler.window_retirement",
        return_value=WindowRetirement(0, 0, 1),
    )
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class TestSchedulerInitReqMaxNewTokens(CustomTestCase):
    """Property tests for Scheduler.init_req_max_new_tokens.

    Rules enforced when clipping a request's max_new_tokens:
      1. context: input_len + max_new_tokens <= max_req_len
      2. admission budget (PrefillAdder):
         input_len + max_new_tokens + page_size * shard_widening
         < max_total_num_tokens * shard_widening
      3. env limit: <= SGLANG_MAX_NEW_TOKENS_LIMIT when set and positive
      4. never above the requested value
      5. min_new_tokens <= max_new_tokens afterwards

    Each case asserts all rules hold and the result is tight: one more token
    would violate a rule or exceed the request. An input the budget cannot
    admit even with max_new_tokens = 0 aborts the request.

    PD-prefill requests bypass all rules: they always budget exactly one
    handoff token (test_pd_prefill_forces_one_handoff_token).
    """

    @classmethod
    def setUpClass(cls):
        # Silence the per-request capping warning; the sweep triggers it a lot.
        cls._scheduler_logger = logging.getLogger("sglang.srt.managers.scheduler")
        cls._old_level = cls._scheduler_logger.level
        cls._scheduler_logger.setLevel(logging.ERROR)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_scheduler_logger") and hasattr(cls, "_old_level"):
            cls._scheduler_logger.setLevel(cls._old_level)

    def setUp(self):
        # Tests use an unsharded topology unless they explicitly override it.
        cm = get_parallel().override(attn_dcp_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def _new_scheduler(
        self,
        max_req_len: int = 128,
        max_total_num_tokens: int = 1024,
        page_size: int = 1,
        kv_shard_widening: int = 1,
    ) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.transfer_backend = TransferBackend.NIXL
        scheduler.max_req_len = max_req_len
        scheduler.max_total_num_tokens = max_total_num_tokens
        scheduler.page_size = page_size
        scheduler.kv_shard_widening = kv_shard_widening
        scheduler.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        scheduler.sliding_window_size = None
        scheduler.chunked_prefill_size = None
        scheduler.tree_cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True,
            window_checkpoint_interval=lambda: 0,
            transfers_in_flight=lambda: False,
        )
        scheduler.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=max_total_num_tokens,
            dtype=torch.int64,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        scheduler.token_to_kv_pool_allocator.page_size = page_size
        return scheduler

    def _new_req(
        self,
        max_new_tokens,
        input_len: int = 8,
        min_new_tokens: int = 0,
        bootstrap_host=None,
    ):
        return SimpleNamespace(
            rid="test-req",
            bootstrap_host=bootstrap_host,
            origin_input_ids=[0] * input_len,
            sampling_params=SimpleNamespace(
                max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens
            ),
        )

    def _init_and_check(self, scheduler, req) -> int:
        """Run init_req_max_new_tokens, then assert all admission rules hold
        and the result is tight. Returns the resulting max_new_tokens."""
        requested = req.sampling_params.max_new_tokens
        scheduler.init_req_max_new_tokens(req)
        max_new_tokens = req.sampling_params.max_new_tokens

        input_len = len(req.origin_input_ids)
        page_size = scheduler.page_size
        shard_widening = scheduler.kv_shard_widening
        limit = scheduler.max_new_tokens_limit
        limit_active = limit is not None and limit > 0

        def satisfies_rules(candidate: int) -> bool:
            context_ok = input_len + candidate <= scheduler.max_req_len
            budget_ok = (
                input_len + candidate + page_size * shard_widening
                < scheduler.max_total_num_tokens * shard_widening
            )
            limit_ok = not limit_active or candidate <= limit
            requested_ok = requested is None or candidate <= requested
            return context_ok and budget_ok and limit_ok and requested_ok

        self.assertGreaterEqual(max_new_tokens, 0)
        if max_new_tokens > 0:
            self.assertTrue(satisfies_rules(max_new_tokens))
        self.assertFalse(satisfies_rules(max_new_tokens + 1))
        self.assertLessEqual(req.sampling_params.min_new_tokens, max_new_tokens)
        return max_new_tokens

    def test_limit_clips_explicit_request(self):
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(16):
            scheduler = self._new_scheduler()
            req = self._new_req(max_new_tokens=64)
            self.assertEqual(self._init_and_check(scheduler, req), 16)

    def test_limit_applies_when_request_unset(self):
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(16):
            scheduler = self._new_scheduler()
            req = self._new_req(max_new_tokens=None)
            self.assertEqual(self._init_and_check(scheduler, req), 16)

    def test_context_rule_binds_tighter_than_limit(self):
        max_req_len, input_len = 32, 20
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(16):
            scheduler = self._new_scheduler(max_req_len=max_req_len)
            req = self._new_req(max_new_tokens=64, input_len=input_len)
            self.assertEqual(
                self._init_and_check(scheduler, req), max_req_len - input_len
            )

    def test_public_context_boundary_is_not_clipped(self):
        """A request accepted at the public context limit keeps its full output."""
        context_len, input_len = 4096, 4080
        scheduler = self._new_scheduler(
            max_req_len=context_len,
            max_total_num_tokens=1 << 20,
        )
        req = self._new_req(
            max_new_tokens=context_len - input_len,
            input_len=input_len,
        )
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(
            req.sampling_params.max_new_tokens,
            context_len - input_len,
        )

    def test_budget_rule_binds_tighter_than_limit(self):
        # An input off the page grid: admission charges it raw, not page-rounded.
        max_total_num_tokens, page_size, input_len = 24, 4, 9
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(32):
            scheduler = self._new_scheduler(
                max_total_num_tokens=max_total_num_tokens, page_size=page_size
            )
            req = self._new_req(max_new_tokens=64, input_len=input_len)
            self.assertEqual(
                self._init_and_check(scheduler, req),
                max_total_num_tokens - input_len - page_size - 1,
            )

    def test_dcp_budget_is_already_in_logical_tokens(self):
        with get_parallel().override(attn_dcp_size=4):
            scheduler = self._new_scheduler(max_total_num_tokens=24, page_size=4)
            req = self._new_req(max_new_tokens=64, input_len=8)

            self.assertEqual(self._init_and_check(scheduler, req), 11)

    def test_cp_sharded_clip_boundary(self):
        """A sharded CP KV layout clips by the group-padded prompt plus a CP
        group, but aborts only a prompt admission refuses: raw prompt plus a
        group. Between the two the request runs with no new tokens."""
        page_size, cp_size, local_size = 4, 2, 32
        group_size = page_size * cp_size
        capacity = local_size * cp_size
        strategy = SimpleNamespace(cp_size=cp_size, cp_kv_sharded=True)
        self.enterContext(patch.object(cp_base, "_STRATEGY", strategy))
        scheduler = self._new_scheduler(
            max_total_num_tokens=local_size, page_size=page_size
        )
        scheduler.logical_page_size = group_size
        for input_len, expected, expect_abort in (
            (1, capacity - 2 * group_size - 1, False),
            # The last group with a positive clip.
            (41, 7, False),
            (48, 7, False),
            # Group padding pushes the clip below 0; admission still accepts.
            (49, 0, False),
            (55, 0, False),
            # input + group == capacity: admission refuses the prompt alone.
            (56, 0, True),
        ):
            with self.subTest(input_len=input_len):
                req = self._new_req(max_new_tokens=64, input_len=input_len)
                aborted = []
                req.set_finish_with_abort = aborted.append
                scheduler.init_req_max_new_tokens(req)
                self.assertEqual(req.sampling_params.max_new_tokens, expected)
                self.assertEqual(bool(aborted), expect_abort)

    def test_sharded_budget_reserves_one_page_per_shard(self):
        max_total_num_tokens, page_size, input_len, shard_widening = 8, 4, 8, 3
        scheduler = self._new_scheduler(
            max_req_len=128,
            max_total_num_tokens=max_total_num_tokens,
            page_size=page_size,
            kv_shard_widening=shard_widening,
        )
        req = self._new_req(max_new_tokens=64, input_len=input_len)

        max_new_tokens = self._init_and_check(scheduler, req)

        widened_capacity = max_total_num_tokens * shard_widening
        per_req_overhead = page_size * shard_widening
        self.assertEqual(
            max_new_tokens,
            widened_capacity - input_len - per_req_overhead - 1,
        )
        self.assertLess(
            input_len + max_new_tokens + per_req_overhead,
            widened_capacity,
        )

    def test_min_new_tokens_clamped_to_limit(self):
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(16):
            scheduler = self._new_scheduler()
            req = self._new_req(max_new_tokens=64, min_new_tokens=32)
            self.assertEqual(self._init_and_check(scheduler, req), 16)
            self.assertEqual(req.sampling_params.min_new_tokens, 16)

    def test_unified_budget_rounds_prompt_and_decode_together(self):
        bundle = build_test_unified_pools(
            device="cpu",
            kv_cache_dtype=torch.float16,
            head_num=1,
            head_dim=8,
            v_head_dim=8,
            swa_head_num=1,
            swa_head_dim=8,
            swa_v_head_dim=8,
            page_size=4,
            start_layer=0,
            end_layer=2,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            # Eight pages: a prompt of up to two pages, its decode token and the
            # one page of allocation rounding admission charges per sub-pool.
            total_bytes=1024,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        )
        scheduler = self._new_scheduler(page_size=4)
        scheduler.token_to_kv_pool_allocator = bundle.token_to_kv_pool_allocator
        scheduler.sliding_window_size = 4
        # As the cache builder does: the pool's window states no length.
        bundle.token_to_kv_pool_allocator.storage.bind_window_retention(4, None)
        scheduler.chunked_prefill_size = 4
        scheduler.max_new_tokens_limit = None
        for prompt_len in (4, 5, 6, 7):
            with self.subTest(prompt_len=prompt_len):
                req = self._new_req(max_new_tokens=1, input_len=prompt_len)
                scheduler.init_req_max_new_tokens(req)
                self.assertEqual(req.sampling_params.max_new_tokens, 1)

    def _new_unified_scheduler(self) -> Scheduler:
        """A scheduler on a unified pool; a test sets max_total_num_tokens and
        max_req_len from the pool's full-band size."""
        bundle = build_test_unified_pools(
            device="cpu",
            kv_cache_dtype=torch.float16,
            head_num=1,
            head_dim=8,
            v_head_dim=8,
            swa_head_num=1,
            swa_head_dim=8,
            swa_v_head_dim=8,
            page_size=4,
            start_layer=0,
            end_layer=2,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            total_bytes=11648,
            enable_memory_saver=False,
            need_sort=False,
            lazy_compaction=True,
        )
        allocator = bundle.token_to_kv_pool_allocator
        allocator.storage.bind_window_retention(8, None)
        scheduler = self._new_scheduler(page_size=4)
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.sliding_window_size = 8
        scheduler.chunked_prefill_size = 8
        scheduler.max_new_tokens_limit = None
        return scheduler

    def test_unified_prompt_past_nominal_capacity_keeps_its_decode(self):
        """Bug regression: under unified memory a prompt longer than the sizing's
        nominal max_total_num_tokens, but within what the shared bands hold, was
        admitted and then generated 0 tokens."""
        scheduler = self._new_unified_scheduler()
        size_full = scheduler.token_to_kv_pool_allocator.size_full
        # The ratio-derived nominal capacity is well below what one request may hold.
        scheduler.max_total_num_tokens = size_full // 2
        scheduler.max_req_len = size_full
        req = self._new_req(max_new_tokens=32, input_len=size_full // 2 + 60)
        req.set_finish_with_abort = lambda msg: self.fail(f"aborted: {msg}")
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(req.sampling_params.max_new_tokens, 32)

    def test_unified_prompt_at_context_length_keeps_its_decode(self):
        """Under unified memory, a context length below the pool and a prompt
        within two pages of it keep the decode the context leaves; a page-
        rounded clip at max_req_len would leave 0 tokens."""
        scheduler = self._new_unified_scheduler()
        size_full = scheduler.token_to_kv_pool_allocator.size_full
        scheduler.max_total_num_tokens = size_full // 4
        scheduler.max_req_len = size_full // 2
        input_len = scheduler.max_req_len - 6
        req = self._new_req(max_new_tokens=32, input_len=input_len)
        req.set_finish_with_abort = lambda msg: self.fail(f"aborted: {msg}")
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(
            req.sampling_params.max_new_tokens, scheduler.max_req_len - input_len
        )

    def test_pd_prefill_forces_one_handoff_token(self):
        """Bug regression: a PD-prefill request whose memory budget clamps to
        0 became is_prefill_only, so the prefill node shipped a dummy token 0
        that the decode node committed as the user's first output token.
        Prefill must bypass the clamps and always budget exactly one token."""

        # Pool of 32 with a 30-token prompt: the memory clamp below the
        # PREFILL branch would compute max(0, 32 - 30 - 1 - 1) = 0.
        scheduler = self._new_scheduler(max_total_num_tokens=32)
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL

        req = self._new_req(
            max_new_tokens=64, input_len=30, min_new_tokens=8, bootstrap_host="10.0.0.1"
        )
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(req.sampling_params.max_new_tokens, 1)
        self.assertEqual(req.sampling_params.min_new_tokens, 1)

        # Without a user minimum, EOS stays legal as the handoff token.
        req = self._new_req(
            max_new_tokens=None,
            input_len=30,
            min_new_tokens=0,
            bootstrap_host="10.0.0.1",
        )
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(req.sampling_params.max_new_tokens, 1)
        self.assertEqual(req.sampling_params.min_new_tokens, 0)

    def test_pd_prefill_keeps_budget_of_request_it_answers_alone(self):
        """A hostless request on a real-backend prefill server has no decode
        to take a handoff, so a 0 or 1 budget stays; everything else gets 1."""
        scheduler = self._new_scheduler(max_total_num_tokens=32)
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL

        for asked in (0, 1):
            req = self._new_req(max_new_tokens=asked, input_len=30)
            scheduler.init_req_max_new_tokens(req)
            self.assertEqual(req.sampling_params.max_new_tokens, asked)

        # Intake rejects it before the budget matters; the budget itself stays
        # the handoff token.
        req = self._new_req(max_new_tokens=64, input_len=30, min_new_tokens=8)
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(req.sampling_params.max_new_tokens, 1)
        self.assertEqual(req.sampling_params.min_new_tokens, 1)

        for asked in (0, 1, 64, None):
            req = self._new_req(
                max_new_tokens=asked, input_len=30, bootstrap_host="10.0.0.1"
            )
            scheduler.init_req_max_new_tokens(req)
            self.assertEqual(req.sampling_params.max_new_tokens, 1)

        scheduler.transfer_backend = TransferBackend.FAKE
        req = self._new_req(max_new_tokens=0, input_len=30)
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(req.sampling_params.max_new_tokens, 1)


if __name__ == "__main__":
    unittest.main()
