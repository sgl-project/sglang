"""Unit tests for attention-backend window KV pool resolution."""

import unittest

from sglang.srt.layers.attention.base_attn_backend import resolve_window_kv_pool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=11, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=8, suite="base-b-test-1-gpu-large-amd")
from sglang.test.swa_kv_pool_utils import (
    _mock_runner,
    _pool,
)


class TestResolveSwaKvPool(CustomTestCase):
    def test_active_pool_with_window_returns_it(self):
        swa = _pool(window=True)
        runner = _mock_runner(active_pool=swa)
        self.assertIs(resolve_window_kv_pool(runner), swa)

    def test_active_pool_without_window_falls_through_to_allocator(self):
        swa = _pool(window=True)
        runner = _mock_runner(active_pool=_pool(window=False), allocator_kvcache=swa)
        self.assertIs(resolve_window_kv_pool(runner), swa)

    def test_allocator_kvcache_without_window_returns_none(self):
        runner = _mock_runner(
            active_pool=_pool(window=False), allocator_kvcache=_pool(window=False)
        )
        self.assertIsNone(resolve_window_kv_pool(runner))

    def test_draft_worker_with_borrowed_window_pool_returns_active_pool(self):
        swa = _pool(window=True)
        runner = _mock_runner(
            active_pool=swa,
            is_draft_worker=True,
            spec_algorithm=SpeculativeAlgorithm.FROZEN_KV_MTP,
            allocator_kvcache=_pool(window=False),
        )
        self.assertIs(resolve_window_kv_pool(runner), swa)


if __name__ == "__main__":
    unittest.main()
