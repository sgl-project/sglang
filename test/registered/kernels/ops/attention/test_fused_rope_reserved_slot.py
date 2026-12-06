"""Verify fused_qk_rope_reshape_and_cache respects reserved_skip_index."""

import unittest

import torch

from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
    fused_qk_rope_reshape_and_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(
    torch.version.hip and torch.cuda.is_available(), "requires ROCm GPU"
)
class TestFusedRopeReservedSlot(CustomTestCase):
    def test_reserved_skip_index_skips_only_reserved_slot(self):
        num_pages, page_size, q_heads, kv_heads, head_dim = 4, 16, 8, 2, 64
        torch.manual_seed(0)
        q = torch.randn(3, q_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(3, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(3, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
        # Token 1 targets slot 0 with non-zero values; tokens 0 and 2 are live.
        k[1].fill_(3.0)
        v[1].fill_(5.0)
        slot_mapping = torch.tensor([17, 0, 35], dtype=torch.int64, device="cuda")
        pos = torch.arange(3, dtype=torch.int64, device="cuda")
        cos_sin = torch.cat(
            (
                torch.ones(16, head_dim // 2, dtype=torch.bfloat16, device="cuda"),
                torch.zeros(16, head_dim // 2, dtype=torch.bfloat16, device="cuda"),
            ),
            dim=-1,
        )
        scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")

        for cache_dtype in (torch.bfloat16, fp8_dtype):
            for skip_index in (0, -1):
                with self.subTest(cache_dtype=cache_dtype, skip_index=skip_index):
                    key_cache = torch.zeros(
                        num_pages,
                        page_size,
                        kv_heads,
                        head_dim,
                        dtype=cache_dtype,
                        device="cuda",
                    )
                    value_cache = torch.zeros_like(key_cache)
                    fused_qk_rope_reshape_and_cache(
                        q=q,
                        k=k,
                        v=v,
                        key_cache=key_cache,
                        value_cache=value_cache,
                        slot_mapping=slot_mapping,
                        pos=pos,
                        cos_sin=cos_sin,
                        k_scale=scale,
                        v_scale=scale,
                        is_neox=True,
                        flash_layout=True,
                        reserved_skip_index=skip_index,
                    )
                    flat_k = key_cache.view(-1, kv_heads, head_dim).float()
                    flat_v = value_cache.view(-1, kv_heads, head_dim).float()
                    expected_k = k.to(cache_dtype).float()
                    expected_v = v.to(cache_dtype).float()

                    torch.testing.assert_close(flat_k[17], expected_k[0])
                    torch.testing.assert_close(flat_v[17], expected_v[0])
                    torch.testing.assert_close(flat_k[35], expected_k[2])
                    torch.testing.assert_close(flat_v[35], expected_v[2])
                    if skip_index == 0:
                        torch.testing.assert_close(
                            flat_k[0], torch.zeros_like(flat_k[0])
                        )
                        torch.testing.assert_close(
                            flat_v[0], torch.zeros_like(flat_v[0])
                        )
                    else:
                        torch.testing.assert_close(flat_k[0], expected_k[1])
                        torch.testing.assert_close(flat_v[0], expected_v[1])


if __name__ == "__main__":
    unittest.main()
