"""Unit tests for HiSparse-aware max token pool sizing.

Covers the HiSparse host-backed capacity fix:
- `ModelRunner.max_token_pool_size` returns the allocator's `size_full` when
  `enable_hisparse` is set (host-backed logical pool), otherwise it delegates
  to `effective_max_total_num_tokens`.
- `DecodePreallocQueue._check_if_req_exceed_kv_capacity` uses that ratio-expanded
  capacity for admission when HiSparse is enabled, so long-context inputs are
  not truncated at the device-only `max_total_num_tokens`.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.separate_buffer_allocator_double import (
    separate_buffer_allocator_double,
)
from sglang.test.test_utils import CustomTestCase, enter_override

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_model_runner(**attrs):
    """Build a bare ModelRunner (bypass __init__) so that property descriptors
    like `max_token_pool_size` and `effective_max_total_num_tokens` resolve via
    normal attribute lookup — a plain SimpleNamespace would bypass them and
    raise AttributeError on the internal `self.effective_max_total_num_tokens`
    read inside `max_token_pool_size`."""
    instance = object.__new__(ModelRunner)
    instance.kv_cache_configurator = object.__new__(KVCacheConfigurator)
    for name, value in attrs.items():
        setattr(instance, name, value)
    return instance


class TestMaxTokenPoolSize(CustomTestCase):
    def test_logical_capacity_uses_host_pool_and_respects_aux_capacity(self):
        instance = _make_model_runner(
            enable_hisparse=True,
            token_to_kv_pool_allocator=SimpleNamespace(size_full=4096),
            is_hybrid_swa=False,
            max_total_num_tokens=1024,
        )
        instance.kv_cache_configurator.is_hybrid_swa = False
        instance.kv_cache_configurator.is_draft_worker = False
        instance.req_to_token_pool = ReqToTokenPool.__new__(ReqToTokenPool)
        instance.req_to_token_pool._aux_cache = None
        with get_parallel().override(attn_dcp_size=1):
            self.assertEqual(instance.logical_max_total_num_tokens, 4096)
            self.assertEqual(instance.effective_logical_max_total_num_tokens, 4096)
            instance.req_to_token_pool._aux_cache = SimpleNamespace(dense_capacity=2048)
            self.assertEqual(instance.logical_max_total_num_tokens, 2048)
            instance.enable_hisparse = False
            instance.req_to_token_pool._aux_cache = None
            self.assertEqual(instance.logical_max_total_num_tokens, 1024)

    def test_hisparse_returns_allocator_size_full(self):
        """When HiSparse is enabled and the allocator exposes `size_full`, the
        host-backed logical capacity (device_pool * host_to_device_ratio) wins
        over `effective_max_total_num_tokens`."""
        instance = _make_model_runner(
            enable_hisparse=True,
            token_to_kv_pool_allocator=SimpleNamespace(size_full=4096),
            is_hybrid_swa=False,
            max_total_num_tokens=1024,
            full_max_total_num_tokens=None,
            swa_max_total_num_tokens=None,
        )
        self.assertEqual(instance.max_token_pool_size, 4096)


def _make_prealloc_queue(
    *,
    enable_hisparse: bool,
    max_token_pool_size: int,
    max_total_num_tokens: int,
):
    """Build a minimal DecodePreallocQueue for _check_if_req_exceed_kv_capacity."""
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.max_total_num_tokens = max_total_num_tokens
    queue.token_to_kv_pool_allocator = separate_buffer_allocator_double(
        page_size=1, size_swa=10**9
    )
    # A request table without state slots: the ceiling prices tokens alone.
    queue.req_to_token_pool = SimpleNamespace(holds_state_slots=False)

    model_runner = SimpleNamespace(max_token_pool_size=max_token_pool_size)
    queue.preallocator = DecodePreallocator(
        queue.req_to_token_pool,
        queue.token_to_kv_pool_allocator,
        0,
        bind_window_tails=False,
        logical_capacity=(lambda: model_runner.max_token_pool_size)
        if enable_hisparse
        else None,
    )
    queue.request_retirer = SimpleNamespace(retire_unadmitted=MagicMock())
    return queue


class _Req(SimpleNamespace):
    finish_outside_step = Req.finish_outside_step


def _make_req(rid: str, prompt_len: int):
    return _Req(
        rid=rid,
        origin_input_ids=[0] * prompt_len,
        output_ids=[],
        return_logprob=False,
        finished_reason=None,
    )


class TestCheckIfReqExceedKvCapacity(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_override(self, get_context().override_server_args())

    def test_only_scalar_admission_reads_the_live_logical_limit(self):
        """An allocator can settle the request without a token limit. When it
        delegates, the logical pool may have changed since the previous request."""
        queue = _make_prealloc_queue(
            enable_hisparse=True, max_token_pool_size=128, max_total_num_tokens=64
        )
        capacity = MagicMock(side_effect=[128, 96])
        queue.preallocator.logical_capacity = capacity
        queue.token_to_kv_pool_allocator.prealloc_ceiling_fits = MagicMock(
            side_effect=[True, False, None, None]
        )
        for i, rejected in enumerate((False, True, False, True)):
            req = _make_req(str(i), prompt_len=128)
            self.assertEqual(queue._check_if_req_exceed_kv_capacity(req), rejected)
            self.assertEqual(capacity.call_count, max(0, i - 1))

    def test_hisparse_admits_beyond_device_pool_up_to_host_backed_size(self):
        """Core regression: request longer than device-only
        `max_total_num_tokens` but within HiSparse host-backed
        `max_token_pool_size` must NOT be aborted."""
        queue = _make_prealloc_queue(
            enable_hisparse=True,
            max_token_pool_size=4096,  # host-backed logical capacity
            max_total_num_tokens=1024,  # device pool
        )
        req = _make_req("hisparse-long", prompt_len=2048)

        self.assertFalse(queue._check_if_req_exceed_kv_capacity(req))
        queue.request_retirer.retire_unadmitted.assert_not_called()

    def test_hisparse_rejects_beyond_host_backed_size(self):
        """Requests longer than host-backed capacity are still aborted."""
        queue = _make_prealloc_queue(
            enable_hisparse=True,
            max_token_pool_size=4096,
            max_total_num_tokens=1024,
        )
        req = _make_req("hisparse-too-long", prompt_len=5000)

        self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))
        queue.request_retirer.retire_unadmitted.assert_called_once_with(req)
        # prepare_abort sets finished_reason to a BAD_REQUEST FINISH_ABORT.
        self.assertIsNotNone(req.finished_reason)

    def test_non_hisparse_uses_device_pool_capacity(self):
        """Non-HiSparse path must keep using `max_total_num_tokens` — the
        HiSparse branch must not bleed into normal decode admission."""
        queue = _make_prealloc_queue(
            enable_hisparse=False,
            max_token_pool_size=4096,  # ignored on non-HiSparse
            max_total_num_tokens=1024,
        )
        req = _make_req("non-hisparse-too-long", prompt_len=2048)

        self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))
        queue.request_retirer.retire_unadmitted.assert_called_once_with(req)

    def test_fixed_pool_ceiling_counts_fill_without_decode_headroom(self):
        """At the input limit the live reserve can delay admission without a permanent rejection."""
        queue = _make_prealloc_queue(
            enable_hisparse=False, max_token_pool_size=128, max_total_num_tokens=127
        )
        queue.token_to_kv_pool_allocator.page_size = 16
        queue.preallocator.reserve = 8
        for length in (126, 127, 128):
            with self.subTest(length=length):
                req = _make_req("boundary", prompt_len=length)
                self.assertEqual(
                    queue._check_if_req_exceed_kv_capacity(req), length > 127
                )

    def test_rebootstrap_input_len_used_for_capacity(self):
        """Rebootstrap requests carry both prompt and emitted output_ids; the
        admission gate must use the pre-alloc fill length (prompt + output - 1)
        rather than just the prompt length."""
        queue = _make_prealloc_queue(
            enable_hisparse=True,
            max_token_pool_size=100,
            max_total_num_tokens=100,
        )
        req = _Req(
            rid="rebootstrap",
            origin_input_ids=[0] * 60,
            output_ids=[0] * 60,  # 60 + 59 = 119 > 100
            return_logprob=False,
            finished_reason=None,
        )
        self.assertTrue(queue._check_if_req_exceed_kv_capacity(req))


if __name__ == "__main__":
    unittest.main()
