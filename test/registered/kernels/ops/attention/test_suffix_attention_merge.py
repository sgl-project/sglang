"""CUDA correctness tests for the fused suffix-attention merge."""

import math
import unittest

import torch

from sglang.kernels.ops.attention.suffix_attention_merge import (
    merge_suffix_attention_in_place,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=15,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
)
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestSuffixAttentionMerge(CustomTestCase):
    def _case(self, *, num_queries: int, head_dim: int, dtype: torch.dtype):
        torch.manual_seed(7)
        device = torch.device("cuda")
        num_q_heads = 8
        num_kv_heads = 2
        num_slots = 2 * num_queries + 11

        q = torch.randn(num_queries, num_q_heads, head_dim, device=device, dtype=dtype)
        k_cache = torch.randn(
            num_slots, num_kv_heads, head_dim, device=device, dtype=dtype
        )
        v_cache = torch.randn_like(k_cache)
        page_table = torch.stack(
            [
                torch.randperm(num_slots, device=device)[:num_queries]
                for _ in range(num_queries)
            ]
        ).to(torch.int32)
        suffix_lengths = (
            torch.arange(num_queries, device=device, dtype=torch.int32)
            .remainder(num_queries)
            .add_(1)
        )
        prefix = torch.randn_like(q)
        prefix_lse = torch.randn(
            num_q_heads, num_queries, device=device, dtype=torch.float32
        )
        scale = 1.0 / math.sqrt(head_dim)

        reference = prefix.float().clone()
        heads_per_kv = num_q_heads // num_kv_heads
        kv_heads = torch.arange(num_q_heads, device=device) // heads_per_kv
        for token in range(num_queries):
            length = int(suffix_lengths[token])
            slots = page_table[token, :length].long()
            keys = k_cache[slots][:, kv_heads].float()
            values = v_cache[slots][:, kv_heads].float()
            scores = torch.einsum("lhd,hd->lh", keys, q[token].float()) * scale
            maximum = torch.maximum(prefix_lse[:, token], scores.max(dim=0).values)
            prefix_weight = torch.exp(prefix_lse[:, token] - maximum)
            suffix_weights = torch.exp(scores - maximum)
            reference[token] = (
                reference[token] * prefix_weight[:, None]
                + torch.einsum("lh,lhd->hd", suffix_weights, values)
            ) / (prefix_weight + suffix_weights.sum(dim=0))[:, None]

        static_prefix = prefix.clone()
        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            suffix_lengths,
            static_prefix,
            prefix_lse,
            scale,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_prefix.copy_(prefix)
            merge_suffix_attention_in_place(
                q,
                k_cache,
                v_cache,
                page_table,
                suffix_lengths,
                static_prefix,
                prefix_lse,
                scale,
            )
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(
            static_prefix.float(), reference, rtol=2e-2, atol=2e-2
        )

    def test_representative_shapes(self):
        cases = (
            (16, 64, torch.float16),
            (60, 128, torch.bfloat16),
        )
        for num_queries, head_dim, dtype in cases:
            with self.subTest(
                num_queries=num_queries,
                head_dim=head_dim,
                dtype=dtype,
            ):
                self._case(
                    num_queries=num_queries,
                    head_dim=head_dim,
                    dtype=dtype,
                )

    def test_empty_prefix_and_empty_suffix(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 8, 8, 2, 64
        q = torch.randn(
            num_queries, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k_cache = torch.randn(
            16, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache)
        page_table = torch.zeros((num_queries, 5), device=device, dtype=torch.int32)
        suffix_lengths = torch.zeros(num_queries, device=device, dtype=torch.int32)
        prefix = torch.full_like(q, float("nan"))
        prefix_lse = torch.full(
            (num_q_heads, num_queries),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )
        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            suffix_lengths,
            prefix,
            prefix_lse,
            1.0 / math.sqrt(head_dim),
        )
        self.assertTrue(torch.isfinite(prefix).all())
        torch.testing.assert_close(prefix, torch.zeros_like(prefix))

    def test_empty_prefix_sentinels_and_stale_nan(self):
        torch.manual_seed(12)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 8, 8, 2, 96
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(
            num_queries, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k_cache = torch.randn(
            32, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache) + 1.5
        page_table = torch.randint(
            0, 32, (num_queries, 5), device=device, dtype=torch.int32
        )
        suffix_lengths = torch.tensor(
            [1, 3, 5, 2, 4, 5, 1, 3], device=device, dtype=torch.int32
        )
        heads_per_kv = num_q_heads // num_kv_heads
        kv_heads = torch.arange(num_q_heads, device=device) // heads_per_kv
        reference = torch.zeros_like(q, dtype=torch.float32)
        for token in range(num_queries):
            length = int(suffix_lengths[token])
            slots = page_table[token, :length].long()
            keys = k_cache[slots][:, kv_heads].float()
            values = v_cache[slots][:, kv_heads].float()
            scores = torch.einsum("lhd,hd->lh", keys, q[token].float()) * scale
            weights = torch.softmax(scores, dim=0)
            reference[token] = torch.einsum("lh,lhd->hd", weights, values)

        for sentinel in (float("-inf"), float("inf")):
            with self.subTest(sentinel=sentinel):
                prefix = torch.full_like(q, float("nan"))
                prefix_lse = torch.full(
                    (num_q_heads, num_queries),
                    sentinel,
                    device=device,
                    dtype=torch.float32,
                )
                merge_suffix_attention_in_place(
                    q,
                    k_cache,
                    v_cache,
                    page_table,
                    suffix_lengths,
                    prefix,
                    prefix_lse,
                    scale,
                )
                self.assertTrue(torch.isfinite(prefix).all())
                torch.testing.assert_close(
                    prefix.float(), reference, rtol=2e-2, atol=2e-2
                )

    def test_empty_suffix_preserves_prefix_and_strided_seqlens(self):
        torch.manual_seed(13)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 8, 8, 2, 64
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(
            num_queries, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k_cache = torch.randn(
            32, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache) + 1.5
        page_table = torch.randint(
            0, 32, (num_queries, 6), device=device, dtype=torch.int32
        )
        prefix_orig = torch.randn_like(q)
        prefix_lse = torch.randn(
            num_q_heads, num_queries, device=device, dtype=torch.float32
        )

        # Mix of zero-length and non-zero-length suffixes in a strided view.
        packed = torch.zeros(2 * num_queries, device=device, dtype=torch.int32)
        packed[0::2] = torch.tensor(
            [0, 4, 0, 6, 2, 0, 5, 1], device=device, dtype=torch.int32
        )
        packed[1::2] = 6  # interleaved decoy lengths
        strided_lengths = packed[0::2]

        out_strided = prefix_orig.clone()
        out_contig = prefix_orig.clone()
        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            strided_lengths,
            out_strided,
            prefix_lse,
            scale,
        )
        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            strided_lengths.contiguous(),
            out_contig,
            prefix_lse,
            scale,
        )
        torch.testing.assert_close(out_strided, out_contig, rtol=0.0, atol=0.0)
        # Rows with suffix_length == 0 must preserve their original prefix.
        for zero_row in (0, 2, 5):
            torch.testing.assert_close(
                out_strided[zero_row], prefix_orig[zero_row], rtol=1e-2, atol=1e-2
            )

    def test_zero_column_page_table_handles_empty_and_valid_rows(self):
        torch.manual_seed(14)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 4, 8, 2, 64
        q = torch.randn(
            num_queries, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k_cache = torch.randn(
            8, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache)
        page_table = torch.empty((num_queries, 0), device=device, dtype=torch.int32)
        suffix_lengths = torch.zeros(num_queries, device=device, dtype=torch.int32)
        prefix = torch.randn_like(q)
        prefix[1].fill_(float("nan"))
        prefix[3].fill_(float("nan"))
        expected_valid = prefix.clone()
        prefix_lse = torch.randn(
            num_q_heads, num_queries, device=device, dtype=torch.float32
        )
        prefix_lse[:, 1] = float("-inf")
        prefix_lse[:, 3] = float("inf")

        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            suffix_lengths,
            prefix,
            prefix_lse,
            1.0 / math.sqrt(head_dim),
        )
        self.assertTrue(torch.isfinite(prefix).all())
        torch.testing.assert_close(prefix[0], expected_valid[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(prefix[2], expected_valid[2], rtol=0.0, atol=0.0)
        torch.testing.assert_close(prefix[1], torch.zeros_like(prefix[1]))
        torch.testing.assert_close(prefix[3], torch.zeros_like(prefix[3]))

    def test_suffix_length_exceeding_page_table_cols_is_clamped(self):
        torch.manual_seed(15)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 2, 8, 2, 64
        scale = 1.0 / math.sqrt(head_dim)
        q = torch.randn(
            num_queries, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k_cache = torch.randn(
            16, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache)
        # Distinct values in slots [5..9] (used by row 1) vs [0..4] (row 0) so
        # any accidental OOB read past row 0's 5 columns corrupts row 0.
        v_cache[:5] = 1.0
        v_cache[5:10] = 100.0
        page_table = torch.tensor(
            [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], device=device, dtype=torch.int32
        )
        # suffix_length=8 exceeds page_table.shape[1]=5 while BLOCK_SUFFIX=8.
        suffix_lengths = torch.tensor([8, 5], device=device, dtype=torch.int32)
        prefix = torch.zeros_like(q)
        prefix_lse = torch.full(
            (num_q_heads, num_queries),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )

        merge_suffix_attention_in_place(
            q, k_cache, v_cache, page_table, suffix_lengths, prefix, prefix_lse, scale
        )
        self.assertTrue(torch.isfinite(prefix).all())
        torch.testing.assert_close(
            prefix[0], torch.ones_like(prefix[0]), rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            prefix[1], torch.full_like(prefix[1], 100.0), rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    unittest.main()
