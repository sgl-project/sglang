"""Unit tests for attention-backend window KV pool resolution."""

import unittest

from sglang.srt.layers.attention.base_attn_backend import resolve_window_kv_pool
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=8, suite="extra-a-test-1-gpu-large-amd")
from sglang.test.swa_kv_pool_utils import (
    _mock_runner,
    _pool,
)


class TestResolveSwaKvPool(CustomTestCase):
    def test_draft_worker_non_frozen_kv_returns_none(self):
        runner = _mock_runner(
            active_pool=_pool(window=False),
            is_draft_worker=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            allocator_kvcache=_pool(window=True),
        )
        self.assertIsNone(resolve_window_kv_pool(runner))

    def test_non_draft_worker_ignores_spec_algorithm(self):
        swa = _pool(window=True)
        runner = _mock_runner(
            active_pool=_pool(window=False),
            is_draft_worker=False,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            allocator_kvcache=swa,
        )
        self.assertIs(resolve_window_kv_pool(runner), swa)


if __name__ == "__main__":
    unittest.main()
