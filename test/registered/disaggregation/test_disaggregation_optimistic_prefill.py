import os
import shutil
import tempfile
import time
import unittest
import uuid
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
import torch
from prometheus_client.parser import text_string_to_metric_families

from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.serving_hook import handle_other_validations
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    should_force_retry,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
    assert_process_healthy,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import DEFAULT_MODEL_NAME_FOR_TEST, CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cuda_ci(est_time=418, stage="extra-a", runner_config="2-gpu-large")


FORCE_RETRY_PROB = 0.1


def rid_that_forces_retry(prefix: str) -> str:
    """Return a rid that the test retry sampler will select."""
    for _ in range(1000):
        rid = f"{prefix}{uuid.uuid4().hex}"
        req = SimpleNamespace(
            rid=rid,
            is_retracted=False,
            prefill_attempt_count=0,
        )
        if should_force_retry(req):
            return rid
    raise RuntimeError("Failed to sample an optimistic prefill retry rid")


class OptimisticPrefillRetryCounterMixin:
    def _get_counter_total(self, family_name: str) -> float:
        """Sum of a prefill-side Prometheus counter across its label sets."""
        response = requests.get(f"{self.prefill_url}/metrics", timeout=10)
        response.raise_for_status()
        total = 0.0
        for family in text_string_to_metric_families(response.text):
            if family.name != family_name:
                continue
            for sample in family.samples:
                if sample.name == f"{family_name}_total":
                    total += sample.value
        return total

    def _get_retry_counter(self) -> float:
        return self._get_counter_total("sglang:num_prefill_retries")

    def assert_retry_counter_increases(self, fn):
        before_retries = self._get_retry_counter()
        result = fn()
        after_retries = self._get_retry_counter()
        self.assertGreater(after_retries, before_retries)
        return result


class TestOptimisticPrefill(
    OptimisticPrefillRetryCounterMixin, PDDisaggregationServerBase
):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._force_retry_prob_was_set = (
            envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.is_set()
        )
        cls._force_retry_prob_value = (
            envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
        )
        envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.set(FORCE_RETRY_PROB)
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.extra_prefill_args = [
            "--optimistic-prefill-attempts",
            "3",
            "--chunked-prefill-size",
            "128",
            "--enable-hierarchical-cache",
            "--hicache-write-policy",
            "write_through",
            "--enable-metrics",
            "--enable-request-time-stats-logging",
        ]
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            if getattr(cls, "_force_retry_prob_was_set", False):
                envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.set(
                    cls._force_retry_prob_value
                )
            else:
                envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.clear()

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = self.assert_retry_counter_increases(lambda: run_sgl_eval(args))
        print(f"Evaluation metrics: {metrics}")
        self.assertGreater(metrics["score"], 0.62)
        time.sleep(1)  # trigger memory check

    def test_logprob(self):
        request_id = rid_that_forces_retry("logprob-retry-")
        prompt = f"{request_id}: " + "The capital of France is Paris. " * 900
        j = self.assert_retry_counter_increases(
            lambda: requests.post(
                self.lb_url + "/generate",
                json={
                    "rid": request_id,
                    "text": prompt,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                    "return_logprob": True,
                    "return_input_logprob": True,
                    "logprob_start_len": 0,
                },
            ).json()
        )
        completion_tokens = j["meta_info"]["completion_tokens"]
        input_logprobs = j["meta_info"]["input_token_logprobs"]
        output_logprobs = j["meta_info"]["output_token_logprobs"]

        self.assertGreater(j["meta_info"]["prompt_tokens"], 512)
        assert len(output_logprobs) == completion_tokens
        # Input logprobs must be complete: retried or pending chunks must not
        # drop their logprobs.
        self.assertGreaterEqual(
            len(input_logprobs), j["meta_info"]["prompt_tokens"] - 1
        )


def _generate(url, *, input_ids, rid):
    response = requests.post(
        url + "/generate",
        json={
            "rid": rid,
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()
    assert len(result["output_ids"]) == 8, result
    return result


def _flush_cache(url):
    response = requests.post(url + "/flush_cache?timeout=30", timeout=40)
    response.raise_for_status()


class TestOptimisticPrefillFailure(
    OptimisticPrefillRetryCounterMixin, PDDisaggregationServerBase
):
    launch_module = "sglang.test.disaggregation_failure_server"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.failure_flag = Path(tmp.name) / "inject"
        control = ["--failure-flag", str(cls.failure_flag)]
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.extra_prefill_args = control + [
            "--optimistic-prefill-attempts",
            "3",
            "--chunked-prefill-size",
            "128",
            "--enable-hierarchical-cache",
            "--hicache-write-policy",
            "write_through",
            "--enable-metrics",
            "--enable-request-time-stats-logging",
        ]
        cls.extra_decode_args = control
        with (
            envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.override(
                FORCE_RETRY_PROB
            ),
            envs.SGLANG_TEST_DISAGG_FAILURE_PROB.override(FORCE_RETRY_PROB),
            # An injected failure can leave the peer waiting after the router
            # returns 5xx. Let those requests time out before the 30s flush.
            envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.override(10),
            envs.SGLANG_DISAGGREGATION_WAITING_TIMEOUT.override(10),
        ):
            cls.launch_all()

    def test_survive_requests(self):
        prompt = list(range(1000, 1513))
        baseline = _generate(self.lb_url, input_ids=prompt, rid="before-faults")

        def send(i):
            response = requests.post(
                self.lb_url + "/generate",
                json={
                    "rid": f"survive-{i}-{uuid.uuid4().hex}",
                    "text": "Hello world",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                },
                timeout=30,
            )
            return response.status_code

        def failure_count():
            return self._get_counter_total(
                "sglang:num_bootstrap_failed_reqs"
            ) + self._get_counter_total("sglang:num_transfer_failed_reqs")

        before = failure_count()
        self.failure_flag.touch()
        try:
            with ThreadPoolExecutor(max_workers=32) as executor:
                statuses = Counter(executor.map(send, range(100)))
        finally:
            self.failure_flag.unlink(missing_ok=True)
        print(f"Injected response status counts: {statuses}")
        self.assertTrue(any(500 <= code < 600 for code in statuses), statuses)
        self.assertGreater(failure_count(), before)
        assert_process_healthy(self, "router", self.process_lb, self.lb_url)
        assert_process_healthy(
            self, "prefill", self.process_prefill, self.prefill_url, "/health_generate"
        )
        assert_process_healthy(
            self, "decode", self.process_decode, self.decode_url, "/health_generate"
        )
        recovered = _generate(self.lb_url, input_ids=prompt, rid="after-faults")
        self.assertEqual(recovered["output_ids"], baseline["output_ids"])
        # Flush both sides so recovery also exercises a full cold chunked prefill
        # and full KV transfer, not just a warm prefix hit on the baseline prompt.
        _flush_cache(self.prefill_url)
        _flush_cache(self.decode_url)
        cold_recovered = _generate(
            self.lb_url, input_ids=prompt, rid="after-faults-cold"
        )
        self.assertEqual(cold_recovered["meta_info"]["cached_tokens"], 0)
        self.assertEqual(cold_recovered["output_ids"], baseline["output_ids"])


class TestOptimisticPrefillL3BufferWriteThrough(
    OptimisticPrefillRetryCounterMixin, PDDisaggregationServerBase
):
    """Optimistic prefill with buffer-only L3 (write-through, file backend)."""

    # 32 layers x K/V x 16 fragmented pages produce at most 1024 transfer blocks,
    # keeping each synchronous batch within the TCP fallback admission budget.
    extra_prefill_env = {"SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES": "16"}

    @classmethod
    def setUpClass(cls):
        cls.hicache_dir = tempfile.mkdtemp(prefix="sglang-hicache-")
        os.environ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = cls.hicache_dir
        super().setUpClass()
        cls._force_retry_prob_was_set = (
            envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.is_set()
        )
        cls._force_retry_prob_value = (
            envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.get()
        )
        envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.set(FORCE_RETRY_PROB)
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.extra_prefill_args = [
            "--optimistic-prefill-attempts",
            "2",
            "--chunked-prefill-size",
            "128",
            "--max-total-tokens",
            "16384",
            "--enable-metrics",
            "--enable-hierarchical-cache",
            "--hicache-size",
            "4",
            "--hicache-host-memory-mode",
            "buffer_only",
            "--hicache-write-policy",
            "write_through",
            "--hicache-storage-backend",
            "file",
            "--hicache-storage-prefetch-policy",
            "wait_complete",
        ]
        # A small decode pool gates bootstrap, so a yielded request waits long
        # enough for the prefill pool above to evict its cached prefix.
        cls.extra_decode_args = ["--max-total-tokens", "16384"]
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        try:
            super().tearDownClass()
        finally:
            if getattr(cls, "_force_retry_prob_was_set", False):
                envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.set(
                    cls._force_retry_prob_value
                )
            else:
                envs.SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB.clear()
            os.environ.pop("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", None)
            shutil.rmtree(cls.hicache_dir, ignore_errors=True)

    def _flush_prefill(self):
        # Drop the device tree but keep the file backend and its persisted KV.
        _flush_cache(self.prefill_url)

    def test_l3_prefix_reuse(self):
        # One uncached token beyond a page-aligned prefix above the 256-token threshold.
        prefix_len = 1024
        prompt = list(range(1000, 1000 + prefix_len + 1))
        self._flush_prefill()
        # CI can retry this method on the same server and file backend.
        requests.post(
            self.prefill_url + "/hicache/storage-backend/clear", timeout=30
        ).raise_for_status()
        before = self._get_counter_total("sglang:backuped_tokens")
        cold = self.assert_retry_counter_increases(
            lambda: _generate(
                self.lb_url, input_ids=prompt, rid=rid_that_forces_retry("cold-")
            )
        )
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)
        deadline = time.monotonic() + 60
        while self._get_counter_total("sglang:backuped_tokens") - before < prefix_len:
            self.assertLess(time.monotonic(), deadline, "L3 backup did not finish")
            time.sleep(0.2)

        self._flush_prefill()
        hits_before = self._get_counter_total("sglang:storage_prefetch_hit_tokens")
        reads_before = self._get_counter_total("sglang:prefetched_tokens")
        restored = self.assert_retry_counter_increases(
            lambda: _generate(
                self.lb_url, input_ids=prompt, rid=rid_that_forces_retry("restore-")
            )
        )
        hits = (
            self._get_counter_total("sglang:storage_prefetch_hit_tokens") - hits_before
        )
        reads = self._get_counter_total("sglang:prefetched_tokens") - reads_before
        details = restored["meta_info"]["cached_tokens_details"]
        print(f"L3 query hits={hits}, prefetched={reads}, cache sources={details}")
        self.assertGreaterEqual(hits, prefix_len)
        self.assertGreaterEqual(reads, prefix_len)
        self.assertIsNotNone(details)
        self.assertEqual(details["storage"], prefix_len)
        self.assertEqual(details["device"], 0)
        self.assertEqual(details["host"], 0)
        self.assertEqual(restored["output_ids"], cold["output_ids"])

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        before = self._get_counter_total("sglang:backuped_tokens")
        metrics = self.assert_retry_counter_increases(lambda: run_sgl_eval(args))
        print(f"Evaluation metrics: {metrics}")
        self.assertGreater(metrics["score"], 0.62)
        self.assertGreater(self._get_counter_total("sglang:backuped_tokens"), before)
        time.sleep(1)  # trigger memory check


class TestOptimisticPrefillMambaAdmission(CustomTestCase):
    """Mamba radix-cache models must keep optimistic prefill enabled.

    Regression guard: the validation hook used to zero
    ``optimistic_prefill_attempts`` whenever resolution marked the config as
    using the mamba radix cache, silently disabling optimistic prefill for
    hybrid-mamba models in disaggregated prefill. The PP and HiCache
    write-policy restrictions are independent of that gate and must remain.
    """

    BASE = dict(disaggregation_mode="prefill", optimistic_prefill_attempts=3)

    def _make_args(self, **fields) -> ServerArgs:
        server_args = ServerArgs(model_path="dummy")
        for name, value in fields.items():
            setattr(server_args, name, value)
        return server_args

    def _resolved_attempts(self, server_args) -> int:
        handle_other_validations(server_args)
        return resolving_view(server_args).optimistic_prefill_attempts

    def test_mamba_radix_cache_keeps_optimistic_prefill(self):
        server_args = self._make_args(**self.BASE)
        # Simulate resolution having identified a mamba radix-cache model.
        declare_resolution(server_args, "test", uses_mamba_radix_cache=True)
        self.assertEqual(self._resolved_attempts(server_args), 3)

    def test_pp_restriction_retained(self):
        server_args = self._make_args(pp_size=2, **self.BASE)
        self.assertEqual(self._resolved_attempts(server_args), 0)

    def test_l2_write_through_allowed(self):
        server_args = self._make_args(
            enable_hierarchical_cache=True,
            hicache_write_policy="write_through",
            **self.BASE,
        )
        self.assertEqual(self._resolved_attempts(server_args), 3)


class TestOptimisticPrefillMambaRetryRelease(CustomTestCase):
    """An optimistic-prefill retry leaves the donated prefix and exactly one
    Mamba checkpoint in the tree -- not zero, and not a second pinned clone.
    """

    SIZE = 128
    MAMBA_SIZE = 8
    TRACK_SEQLEN = 4
    PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]

    def _setup_mamba_tree(self):
        server_args = ServerArgs(
            model_path="dummy", page_size=1, disaggregation_mode="prefill"
        )
        # The mamba component reads mamba_cache_chunk_size, whose property
        # otherwise loads the HF config for the dummy model.
        server_args._mamba_cache_chunk_size = FLA_CHUNK_SIZE
        set_global_server_args_for_scheduler(server_args)
        num_layers = 48
        global_interval = 4
        full_attention_layer_ids = [
            i for i in range(global_interval - 1, num_layers, global_interval)
        ]
        mamba_layers = [
            i for i in range(num_layers) if i not in full_attention_layer_ids
        ]
        device = get_device()
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=4096,
                n_groups=16,
                num_heads=32,
                head_dim=128,
                state_size=128,
                conv_kernel=4,
            )
            cache_params = Mamba2CacheParams(shape=shape, layers=mamba_layers)
        req_to_token_pool = HybridReqToTokenPool(
            size=4,
            mamba_size=self.MAMBA_SIZE,
            mamba_spec_state_size=4,
            row_width=64,
            device=device,
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=mamba_layers,
            enable_mamba_extra_buffer=True,
            speculative_num_draft_tokens=3,
        )
        pool = HybridLinearKVPool(
            size=self.SIZE,
            dtype=torch.bfloat16,
            page_size=1,
            head_num=2,
            head_dim=256,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            enable_memory_saver=False,
            mamba_pool=req_to_token_pool.mamba_pool,
        )
        allocator = TokenToKVPoolAllocator(
            size=self.SIZE,
            dtype=torch.bfloat16,
            device=device,
            kvcache=pool,
            need_sort=False,
        )
        # As the KV cache configurator does: the allocator carries the state.
        allocator.state = req_to_token_pool.state
        tree = UnifiedRadixCache(
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                enable_mamba_extra_buffer=True,
                tree_slots=tree_slots_of((ComponentType.FULL, ComponentType.MAMBA)),
            )
        )
        return tree, allocator, req_to_token_pool

    def test_retry_release_retains_donated_checkpoint(self):
        tree, allocator, req_to_token_pool = self._setup_mamba_tree()

        # A request that finished optimistic prefill of PROMPT and tracked one
        # Mamba checkpoint at TRACK_SEQLEN.
        req = Req(
            rid="optimistic-mamba-retry",
            origin_input_text="",
            origin_input_ids=array("q", self.PROMPT),
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
        kv_indices = allocator.alloc(len(self.PROMPT))
        req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, len(self.PROMPT))), kv_indices
        )
        req.full_untruncated_fill_ids = array("q", self.PROMPT)
        req.extend_end = len(self.PROMPT)
        req.kv.kv_committed_len = len(self.PROMPT)
        req.kv.kv_allocated_len = len(self.PROMPT)
        req.kv.mamba_last_track_seqlen = self.TRACK_SEQLEN
        req.last_node = tree.root_node_handle()

        scheduler = SimpleNamespace(
            tree_cache=tree,
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        )
        move([req], scheduler.prefill_launched_reqs)
        with patch(
            "sglang.srt.disaggregation.prefill.get_disagg",
            return_value=SimpleNamespace(optimistic_prefill_attempts=3),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

        self.assertEqual(tree.total_size(), (self.TRACK_SEQLEN, 1))
        match = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", self.PROMPT)))
        )
        self.assertIsNotNone(
            tree.tree_core.get_component_device_value(
                match.last_device_node, ComponentType.MAMBA
            )
        )

        # Only the uncached tail and the request-owned Mamba buffers are
        # freed; the tree keeps the donated checkpoint slot.
        self.assertEqual(allocator.available_size(), self.SIZE - self.TRACK_SEQLEN)
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), self.MAMBA_SIZE - 1
        )


class TestOptimisticPrefillWriteThroughRetryPublish(CustomTestCase):
    """With a write-through cache, an optimistic-prefill retry publishes the KV
    the request computed, so write-through backs it up to L3 and the retry can
    fetch it back, instead of dropping it with the request-owned row."""

    SIZE = 128
    PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]

    def test_retry_publishes_request_owned_kv(self):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", page_size=1)
        )
        allocator = TokenToKVPoolAllocator(
            size=self.SIZE,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        req_to_token_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        tree = UnifiedRadixCache(
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )

        # A request that finished optimistic prefill of PROMPT before decode
        # bootstrapped: its KV is request-owned, none of it in the tree.
        req = Req(
            rid="optimistic-write-through-retry",
            origin_input_text="",
            origin_input_ids=array("q", self.PROMPT),
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        acquire_rows(req_to_token_pool, req_to_token_pool.state, [req])
        kv_indices = allocator.alloc(len(self.PROMPT))
        req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, len(self.PROMPT))), kv_indices
        )
        req.full_untruncated_fill_ids = array("q", self.PROMPT)
        req.extend_end = len(self.PROMPT)
        req.prefix_len = len(self.PROMPT)
        req.kv.kv_committed_len = len(self.PROMPT)
        req.kv.kv_allocated_len = len(self.PROMPT)
        req.last_node = tree.root_node_handle()
        req.pending_bootstrap = True

        scheduler = SimpleNamespace(
            tree_cache=tree,
            waiting_queue=IndexedReqList(ListKind.WAITING),
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=[]),
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            processed_tokens_counter=0,
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        )
        move([req], scheduler.prefill_launched_reqs)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=SimpleNamespace(optimistic_prefill_attempts=3),
            ),
            patch(
                "sglang.srt.disaggregation.prefill._uses_write_through_cache",
                return_value=True,
            ),
        ):
            SchedulerDisaggregationPrefillMixin.optimistic_release_and_requeue(
                scheduler, req
            )

        # The tree keeps the computed prefix (write-through backs it up on
        # insert), and the retry looks it up instead of recomputing it.
        match = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", self.PROMPT)))
        )
        self.assertEqual(match.device_prefix_len, len(self.PROMPT))
        self.assertEqual(allocator.available_size(), self.SIZE - len(self.PROMPT))
        # A retry must compute at least its last token, so it can match one less.
        self.assertEqual(req.storage_prefetch_last_match_len, len(self.PROMPT) - 1)


if __name__ == "__main__":
    unittest.main()
