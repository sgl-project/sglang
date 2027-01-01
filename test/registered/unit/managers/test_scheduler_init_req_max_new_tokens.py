import logging
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.dllm.admission import DllmAdmission, block_quota
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import compute_num_reserved_tokens
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context, get_parallel, get_spec
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

maybe_stub_sgl_kernel()


register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def tearDownModule():
    # pytest runs module teardown but omits unittest's module cleanup stack.
    unittest.doModuleCleanups()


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
      1. context: input_len + max_new_tokens + num_reserved_tokens <= max_req_len
      2. admission budget (PrefillAdder):
         ceil_page(input_len) + max_new_tokens + page_size * shard_widening
         < max_total_num_tokens * shard_widening
      3. env limit: <= SGLANG_MAX_NEW_TOKENS_LIMIT when set and positive
      4. never above the requested value
      5. min_new_tokens <= max_new_tokens afterwards

    Each case asserts all rules hold and the result is tight: one more token
    would violate a rule or exceed the request. Over-long inputs degenerate to
    max_new_tokens = 0 and are rejected by later admission checks.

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
        enter_scope(self, published_topology())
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
        scheduler.transfer_backend = TransferBackend.NIXL
        scheduler.max_req_len = max_req_len
        scheduler.num_reserved_tokens = compute_num_reserved_tokens()
        scheduler.max_total_num_tokens = max_total_num_tokens
        scheduler.page_size = page_size
        scheduler.kv_shard_widening = kv_shard_widening
        scheduler.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        scheduler.dllm_config = None
        scheduler.sliding_window_size = None
        scheduler.chunked_prefill_size = None
        scheduler.tree_cache = SimpleNamespace(
            supports_prefix_sharing=lambda: True,
            window_checkpoint_interval=lambda: 0,
            window_reprefill_tail_tokens=lambda req=None: 0,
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
            bidir_prefix_len=-1,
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
        paged_input_len = -(-input_len // page_size) * page_size
        limit = scheduler.max_new_tokens_limit
        limit_active = limit is not None and limit > 0

        def satisfies_rules(candidate: int) -> bool:
            context_ok = (
                input_len + candidate + scheduler.num_reserved_tokens
                <= scheduler.max_req_len
            )
            budget_ok = (
                paged_input_len + candidate + page_size * shard_widening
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

    def test_speculative_context_boundary(self):
        """Default and explicit budgets leave the same space for the draft."""
        with get_spec().override(
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        ):
            scheduler = self._new_scheduler(max_req_len=100)
            # 80 prompt + 16 completion + 4 draft slots exactly fills the context.
            for requested, expected in ((None, 16), (20, 16), (16, 16), (8, 8), (0, 0)):
                with self.subTest(requested=requested):
                    req = self._new_req(
                        max_new_tokens=requested,
                        input_len=80,
                        min_new_tokens=requested or 0,
                    )
                    self.assertEqual(self._init_and_check(scheduler, req), expected)

    def test_speculative_context_uses_largest_draft(self):
        with get_spec().override(
            speculative_algorithm="EAGLE3",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
            max_speculative_num_draft_tokens=8,
        ):
            scheduler = self._new_scheduler(max_req_len=100)
            req = self._new_req(max_new_tokens=None, input_len=80)
            self.assertEqual(self._init_and_check(scheduler, req), 12)

    def test_budget_rule_binds_tighter_than_limit(self):
        max_total_num_tokens, page_size, input_len = 24, 4, 8
        with envs.SGLANG_MAX_NEW_TOKENS_LIMIT.override(32):
            scheduler = self._new_scheduler(
                max_total_num_tokens=max_total_num_tokens, page_size=page_size
            )
            req = self._new_req(max_new_tokens=64, input_len=input_len)
            paged_input_len = -(-input_len // page_size) * page_size
            self.assertEqual(
                self._init_and_check(scheduler, req),
                max_total_num_tokens - paged_input_len - page_size - 1,
            )

    def _dllm_request(self, scheduler, prompt, requested, *, block=256, separate=True):
        scheduler.dllm_config = DllmConfig(
            "NemotronFastDiffuser" if separate else "LowConfidence",
            {},
            block,
            15,
            8,
            first_done_first_out_mode=True,
            requires_separate_context_encoding=separate,
        )
        req = Req(
            rid="dllm",
            origin_input_text="",
            origin_input_ids=array("q", [2] * prompt),
            sampling_params=SamplingParams(max_new_tokens=requested, temperature=0),
            vocab_size=16,
            dllm_config=scheduler.dllm_config,
        )
        req.sampling_params.normalize(None)
        scheduler.init_req_max_new_tokens(req)
        return req

    def test_dllm_limit_leaves_room_for_the_final_block(self):
        for capacity, prompt, block, separate, requested, expected in (
            (512, 128, 256, True, 257, 256),
            (641, 128, 256, True, 257, 256),  # Admission needs strict headroom.
            (642, 128, 256, True, 257, 257),
            (512, 128, 256, True, 1, 1),
            (512, 128, 256, True, 0, 0),
            (4352, 128, 256, True, 4097, 4096),  # Beyond the admission estimate.
            (512, 127, 32, False, 354, 353),  # First block shares the prompt tail.
        ):
            with self.subTest(capacity=capacity, prompt=prompt, requested=requested):
                scheduler = self._new_scheduler(
                    max_req_len=8192, max_total_num_tokens=capacity
                )
                req = self._dllm_request(
                    scheduler, prompt, requested, block=block, separate=separate
                )
                self.assertIsNone(req.to_finish)
                self.assertEqual(req.sampling_params.max_new_tokens, expected)

    def test_dllm_unaligned_prompt_leaves_room_for_a_separate_canvas(self):
        """Rounding the prompt before reserving the final canvas used to
        reject a request one token below the strict admission limit."""
        scheduler = self._new_scheduler(
            max_req_len=8192, max_total_num_tokens=4096, page_size=32
        )
        for prompt, requested, expected in (
            (4031, 1, 1),
            (4031, 33, 32),
            (3999, 33, 33),
            (4032, 1, None),
        ):
            with self.subTest(prompt=prompt, requested=requested):
                req = self._dllm_request(scheduler, prompt, requested, block=32)
                if expected is None:
                    self.assertIsInstance(req.to_finish, FINISH_ABORT)
                else:
                    self.assertIsNone(req.to_finish)
                    self.assertEqual(req.sampling_params.max_new_tokens, expected)

    def test_padded_cp_reserves_one_logical_page_for_mixed_blocks(self):
        scheduler = self._new_scheduler(max_total_num_tokens=16, page_size=4)
        scheduler.logical_page_size = 16
        with (
            patch(
                "sglang.srt.managers.scheduler.is_cp_sharded_padded", return_value=True
            ),
            patch(
                "sglang.srt.managers.scheduler.from_cp_sharded",
                side_effect=lambda n: n * 4,
            ),
        ):
            # Ordinary decode rounds 33 to 48 before reserving the guard page.
            ordinary = self._new_req(max_new_tokens=9, input_len=33)
            scheduler.init_req_max_new_tokens(ordinary)
            self.assertEqual(ordinary.sampling_params.max_new_tokens, 0)
            # The last mixed block ends at 44. The guard page fits beside it.
            req = self._dllm_request(scheduler, 33, 9, block=4, separate=False)
            self.assertIsNone(req.to_finish)
            self.assertEqual(req.sampling_params.max_new_tokens, 9)

    def test_dllm_prompt_must_leave_room_for_one_block(self):
        scheduler = self._new_scheduler(
            max_req_len=1024, max_total_num_tokens=384, page_size=32
        )
        req = self._dllm_request(scheduler, 100, 1)
        self.assertIsInstance(req.to_finish, FINISH_ABORT)

    def test_dllm_admission_retries_only_until_the_pool_drains(self):
        scheduler = self._new_scheduler(max_req_len=512, max_total_num_tokens=512)
        allocator = scheduler.token_to_kv_pool_allocator
        cache = RadixCache.create_simulated(disable=True, mock_allocator=allocator)
        busy = allocator.alloc(128)
        req = self._dllm_request(scheduler, 128, 257)

        def try_admit():
            adder = PrefillAdder(
                page_size=1,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=ScheduleBatch(reqs=[]),
                estimator=DecodeTokenEstimator.fixed(0.7),
                rem_input_tokens=2048,
                rem_chunk_tokens=None,
                block_tokens=block_quota(scheduler.dllm_config, input_tokens=2048),
            )
            with cache.prefill_scan(adder.memory_budget, num_candidates=1) as scan:
                with scan.match(req) as scope:
                    return DllmAdmission(req.dllm_config, adder).add_incoming(
                        req, truncation_align_size=None, match=scope
                    )

        blocked = try_admit()
        self.assertFalse(blocked.admitted)
        self.assertEqual(blocked.scan_verdict, AddReqResult.NO_TOKEN)
        allocator.free(busy)
        self.assertTrue(try_admit().admitted)
        self.assertEqual(req.sampling_params.max_new_tokens, 256)

    def test_dcp_rounds_ordinary_prompts_to_the_allocator_page(self):
        with get_parallel().override(attn_dcp_size=4):
            scheduler = self._new_scheduler(max_total_num_tokens=128, page_size=8)
            scheduler.token_to_kv_pool_allocator.page_size = 32
            req = self._new_req(max_new_tokens=100, input_len=9)
            scheduler.init_req_max_new_tokens(req)
            # One logical prompt page, the guard page and one spare token.
            self.assertEqual(req.sampling_params.max_new_tokens, 128 - 32 - 32 - 1)

    def test_dcp_budget_is_already_in_logical_tokens(self):
        with get_parallel().override(attn_dcp_size=4):
            scheduler = self._new_scheduler(max_total_num_tokens=24, page_size=4)
            req = self._new_req(max_new_tokens=64, input_len=8)

            self.assertEqual(self._init_and_check(scheduler, req), 11)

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

    def test_hisparse_worker_capacity_preserves_long_request_generation(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.enable_hisparse = True
        runner.is_hybrid_swa = False
        runner.max_total_num_tokens = 128
        runner.max_running_requests = 8
        runner.token_to_kv_pool_allocator = SimpleNamespace(size_full=256)
        runner.token_to_kv_pool = SimpleNamespace(size=128)
        runner.forward_stream = None
        runner.req_to_token_pool = ReqToTokenPool.__new__(ReqToTokenPool)
        runner.req_to_token_pool._aux_cache = None
        runner.req_to_token_pool.size = 8
        runner.req_to_token_pool.req_to_token = torch.empty(0, 1000, dtype=torch.int32)
        hf_config = SimpleNamespace(architectures=["LlamaForCausalLM"])
        configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
        configurator.is_hybrid_swa = False
        configurator.is_draft_worker = False
        configurator.use_mla_backend = False
        configurator.model_config = SimpleNamespace(hf_config=hf_config)
        runner.kv_cache_configurator = configurator
        worker = SimpleNamespace(
            model_runner=runner,
            model_config=SimpleNamespace(context_len=1000, hf_config=hf_config),
            random_seed=0,
            device="cpu",
            dllm_algorithm=None,
        )
        schedule = SimpleNamespace(max_prefill_tokens=128, max_queued_requests=None)
        with patch("sglang.srt.managers.tp_worker.get_schedule", return_value=schedule):
            worker_info = TpModelWorker.get_worker_info(worker)

        self.assertEqual(worker_info[0], 256)
        self.assertEqual(worker_info[4], 256)
        self.assertEqual(worker_info[5], 250)
        for input_len, requested, expected in ((192, 10, 10), (240, 32, 14)):
            with self.subTest(input_len=input_len):
                scheduler = self._new_scheduler(
                    max_req_len=worker_info[4],
                    max_total_num_tokens=worker_info[0],
                )
                req = self._new_req(max_new_tokens=requested, input_len=input_len)
                self.assertEqual(self._init_and_check(scheduler, req), expected)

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

    def test_pd_decode_prices_no_prefill_retire_lag(self):
        """A PD decode binding only window tails receives the prompt's KV and
        never runs its prefill, so a prefill retire lag that leaves no room for
        the prompt elsewhere does not cut its decode."""
        for mode, tails, expected in (
            ("decode", True, 32),
            ("decode", False, 0),
            ("null", True, 0),
        ):
            with self.subTest(mode=mode, binds_window_tails=tails):
                scheduler = self._new_unified_scheduler()
                size_full = scheduler.token_to_kv_pool_allocator.size_full
                scheduler.max_total_num_tokens = size_full
                scheduler.max_req_len = size_full
                get_context().override("test", disaggregation_mode=mode)
                req = self._new_req(max_new_tokens=32, input_len=size_full // 2 + 60)
                req.set_finish_with_abort = lambda msg: None
                scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
                    preallocator=SimpleNamespace(bind_window_tails=tails, reserve=0)
                )
                with patch(
                    "sglang.srt.managers.scheduler.window_retirement",
                    return_value=WindowRetirement(size_full, 0, 1),
                ):
                    scheduler.init_req_max_new_tokens(req)
                self.assertEqual(req.sampling_params.max_new_tokens, expected)

    def test_pd_decode_prices_growth_per_candidate_budget(self):
        """A tail-binding PD decode prices each window's decode growth by the
        budget it tries: a request asking past the clip and past what fits is
        cut to what fits rather than refused."""
        scheduler = self._new_unified_scheduler()
        size_full = scheduler.token_to_kv_pool_allocator.size_full
        scheduler.max_total_num_tokens = size_full
        scheduler.max_req_len = 4 * size_full
        get_context().override("test", disaggregation_mode="decode")
        req = self._new_req(max_new_tokens=8192, input_len=size_full // 2)
        aborts = []
        req.set_finish_with_abort = aborts.append
        scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
            preallocator=SimpleNamespace(bind_window_tails=True, reserve=0)
        )
        scheduler.init_req_max_new_tokens(req)
        self.assertEqual(aborts, [])
        self.assertEqual(req.sampling_params.max_new_tokens, 76)

    def test_pd_prefill_forces_one_handoff_token(self):
        """Bug regression: a PD-prefill request whose memory budget clamps to
        0 became is_prefill_only, so the prefill node shipped a dummy token 0
        that the decode node committed as the user's first output token.
        Prefill must bypass the clamps and always budget exactly one token."""

        # Pool of 32 with a 30-token prompt: the memory clamp below the
        # PREFILL branch would compute max(0, 32 - 30 - 1 - 1) = 0.
        scheduler = self._new_scheduler(max_total_num_tokens=32)
        get_context().override("test", disaggregation_mode="prefill")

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
        get_context().override("test", disaggregation_mode="prefill")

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
