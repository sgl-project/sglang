"""Unit tests for HybridLinearKVPool.get_v_head_dim() without FP4 dequant."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.kv.memory.views import MHAKVView  # noqa: E402
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool  # noqa: E402


class _NoDequantMHAPool(MHAKVView):
    start_layer = 0
    v_head_dim = 128

    def get_value_buffer(self, layer_id: int):
        raise AssertionError(
            "get_v_head_dim must not call get_value_buffer on MHA pools"
        )


def _hybrid_linear_pool(full_kv_pool):
    pool = HybridLinearKVPool(
        size=32,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=8,
        full_attention_layer_ids=[1, 3],
        device="cpu",
        mamba_pool=None,
    )
    pool.full_kv_pool = full_kv_pool
    return pool


class _FallbackValuePool:
    start_layer = 2

    def get_value_buffer(self, layer_id: int):
        assert layer_id == 2
        return torch.empty(4, 2, 64)


class TestHybridLinearKVPoolVHeadDim(CustomTestCase):
    def test_mha_view_reads_v_head_dim_without_dequantizing(self):
        pool = _hybrid_linear_pool(_NoDequantMHAPool())
        self.assertEqual(pool.get_v_head_dim(), 128)

    def test_non_mha_pool_falls_back_to_value_buffer_shape(self):
        pool = _hybrid_linear_pool(_FallbackValuePool())
        self.assertEqual(pool.get_v_head_dim(), 64)


if __name__ == "__main__":
    unittest.main()
