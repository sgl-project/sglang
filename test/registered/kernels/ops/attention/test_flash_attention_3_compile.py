"""FA3 kvcache and varlen forward trace under torch.compile(fullgraph=True) and match eager output."""

import unittest

import torch

from sglang.kernels.ops.attention.flash_attention_v3 import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

skip_condition = not torch.cuda.is_available() or (
    torch.cuda.get_device_capability()[0] not in (8, 9)
)


@unittest.skipIf(skip_condition, "FA3 requires CUDA SM8x or SM90.")
class TestFlashAttentionV3Compile(CustomTestCase):
    def test_flash_attn_with_kvcache_fullgraph_matches_eager(self):
        torch.manual_seed(0)
        device = "cuda"
        dtype = torch.bfloat16
        q = torch.randn(2, 1, 4, 128, device=device, dtype=dtype)
        k_cache = torch.randn(64, 1, 2, 128, device=device, dtype=dtype)
        v_cache = torch.randn(64, 1, 2, 128, device=device, dtype=dtype)
        cache_seqlens = torch.tensor([12, 20], device=device, dtype=torch.int32)
        page_table = torch.arange(40, device=device, dtype=torch.int32).reshape(2, 20)

        def decode_step(q_in, k_pool, v_pool, seqlens, pages):
            return flash_attn_with_kvcache(
                q_in,
                k_pool,
                v_pool,
                cache_seqlens=seqlens,
                page_table=pages,
                causal=True,
            )

        eager_out = decode_step(q, k_cache, v_cache, cache_seqlens, page_table)
        compiled = torch.compile(decode_step, fullgraph=True, backend="inductor")
        compiled_out = compiled(q, k_cache, v_cache, cache_seqlens, page_table)
        self.assertTrue(torch.equal(compiled_out, eager_out))

    def test_flash_attn_varlen_fullgraph_matches_eager(self):
        torch.manual_seed(0)
        device = "cuda"
        dtype = torch.bfloat16
        seq_lens = [12, 20]
        total_tokens = sum(seq_lens)
        q = torch.randn(total_tokens, 4, 128, device=device, dtype=dtype)
        k = torch.randn(total_tokens, 2, 128, device=device, dtype=dtype)
        v = torch.randn(total_tokens, 2, 128, device=device, dtype=dtype)
        cu_seqlens = torch.tensor([0, 12, 32], device=device, dtype=torch.int32)

        def prefill_step(q_in, k_in, v_in, cu_q, cu_k):
            return flash_attn_varlen_func(
                q_in,
                k_in,
                v_in,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=20,
                max_seqlen_k=20,
                causal=True,
            )

        eager_out = prefill_step(q, k, v, cu_seqlens, cu_seqlens)
        compiled = torch.compile(prefill_step, fullgraph=True, backend="inductor")
        compiled_out = compiled(q, k, v, cu_seqlens, cu_seqlens)
        self.assertTrue(torch.equal(compiled_out, eager_out))


if __name__ == "__main__":
    unittest.main()
