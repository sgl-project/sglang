"""
Unit tests for the torch.ops.cann_ops_transformer.quant_lightning_indexer /
quant_lightning_indexer_metadata kernel contract per v2 quant mode (1/3/5):
TND quantized query, PA_BBND paged key from the pool, mode-specific descales
(FP32 token-wise for mode 1, E8M0 (d/64, 2) for modes 3/5), int32 seqlen
tensors.

All tests require an Ascend NPU and the CANN ops-transformer kernels; the
MXFP4 (mode 5) test additionally needs torch.float4_e2m1fn_x2.
"""

from __future__ import annotations

import unittest

import torch

from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")

HAVE_NPU = is_npu() and torch.npu.is_available()
# The quant_lightning_indexer v2 kernels (and their quant ops) exist only in
# the arch35 CANN build; per-commit NPU CI runs on A3.
HAVE_ARCH35 = False

if HAVE_NPU:
    # The CANN ops-transformer kernels (torch.ops.cann_ops_transformer) are
    # registered by the arch-gated lazy "import cann_ops_transformer" that
    # init_npu_backend() schedules via torch_npu.npu._lazy_call; it fires on
    # the first NPU device use. Engine startup and sglang/test/runners.py call
    # it already; a bare pytest process must call it too (@call_once makes it
    # a no-op when the harness has already initialized the backend).
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend, is_npu_arch35
    from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
        _quantize_npu_indexer_activation,
    )
    from sglang.srt.runtime_context import get_parallel

    init_npu_backend()
    HAVE_ARCH35 = is_npu_arch35()

# quant_lightning_indexer (v2) quant modes: QUANT_MODE_TOKEN_FP8 /
# QUANT_MODE_MXFP8 / QUANT_MODE_MXFP4, imported from
# sglang.srt.mem_cache.kv_cache_dtype at the top of this file.
HAVE_FP4X2 = hasattr(torch, "float4_e2m1fn_x2")
HEAD_DIM = 128
N_HEADS_Q = 64
N_HEADS_K = 1
TOPK = 64
MASK_MODE_RIGHT_DOWN_CAUSAL = 3
CMP_RATIO = 1

PAGE_SIZE = 64
SIZE = 256
KV_LORA_RANK = 128
QK_ROPE_HEAD_DIM = 64
KV_CACHE_DIM = KV_LORA_RANK + KV_LORA_RANK // 128 * 4 + QK_ROPE_HEAD_DIM * 2


def _make_pool(indexer_quant_mode=None, index_page_size=None) -> NPUMLATokenToKVPool:
    # The pool reads the DCP topology from the runtime parallel context,
    # which nothing publishes in a unit test; state the single-rank
    # widths explicitly.
    with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
        return NPUMLATokenToKVPool(
            size=SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.float8_e4m3fn,
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            layer_num=1,
            device="npu",
            enable_memory_saver=False,
            index_head_dim=HEAD_DIM,
            kv_cache_dim=KV_CACHE_DIM,
            indexer_quant_mode=indexer_quant_mode,
            index_page_size=index_page_size,
        )


@unittest.skipUnless(HAVE_NPU, "Ascend NPU device required")
@unittest.skipUnless(
    HAVE_ARCH35,
    "quant_lightning_indexer v2 kernels require an arch35 NPU",
)
class TestQuantLightningIndexerOpSmoke(unittest.TestCase):
    """End-to-end smoke of the production call shape per quant mode: TND
    quantized query, PA_BBND paged key from the pool, mode-specific descales
    (FP32 token-wise for mode 1, E8M0 (d/64, 2) for modes 3/5), fp32
    weights, right-down causal mask."""

    def setUp(self):
        self.pool = _make_pool()
        self.hadamard = self.pool.indexer_hadamard_128
        torch.manual_seed(0)

        # 3 full pages of index-k (192 tokens).
        self.num_k_tokens = 3 * PAGE_SIZE
        self.loc = torch.arange(self.num_k_tokens, dtype=torch.int64, device="npu")
        self.k_bf16 = torch.randn(
            self.num_k_tokens, N_HEADS_K, HEAD_DIM, dtype=torch.bfloat16, device="npu"
        )
        k_fp8, k_scale = _quantize_npu_indexer_activation(
            self.k_bf16, self.hadamard, torch.float8_e4m3fn, torch.float32
        )
        self.pool.set_index_k_buffer(0, self.loc, k_fp8)
        self.pool.set_index_k_scale_buffer(0, self.loc, k_scale)

        # Single request with 8 query tokens, 64 indexer heads.
        self.num_q_tokens = 8
        self.q_bf16 = torch.randn(
            self.num_q_tokens,
            N_HEADS_Q,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device="npu",
        )
        self.query, self.query_scale = _quantize_npu_indexer_activation(
            self.q_bf16, self.hadamard, torch.float8_e4m3fn, torch.float32
        )
        self.weights = torch.randn(
            self.num_q_tokens, N_HEADS_Q, dtype=torch.float32, device="npu"
        )
        self.cu_seqlens_q = torch.tensor(
            [0, self.num_q_tokens], dtype=torch.int32, device="npu"
        )
        self.seqused_k = torch.tensor(
            [self.num_k_tokens], dtype=torch.int32, device="npu"
        )
        self.block_table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="npu")
        torch.npu.synchronize()

    def _metadata(self, cu_seqlens_q, seqused_k, quant_mode=QUANT_MODE_MXFP8):
        return torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
            N_HEADS_Q,
            N_HEADS_K,
            HEAD_DIM,
            TOPK,
            quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            batch_size=int(seqused_k.numel()),
            max_seqlen_q=-1,
            max_seqlen_k=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=MASK_MODE_RIGHT_DOWN_CAUSAL,
            cmp_ratio=CMP_RATIO,
        )

    def test_metadata_rejects_int64_cu_seqlens_q(self):
        # Regression guard: aclnnQuantLightningIndexerV2Metadata rejects
        # int64 cu_seqlens_q (EZ0020); int32 is required.
        with self.assertRaises(RuntimeError) as ctx:
            self._metadata(self.cu_seqlens_q.to(torch.int64), self.seqused_k)
        self.assertIn("cu_seqlens_q", str(ctx.exception))

    def test_full_kernel(self):
        metadata = self._metadata(self.cu_seqlens_q, self.seqused_k)

        topk_indices, _ = torch.ops.cann_ops_transformer.quant_lightning_indexer(
            self.query,
            self.pool.get_index_k_buffer(0),
            self.weights,
            self.query_scale,
            self.pool.get_index_k_scale_buffer(0),
            TOPK,
            QUANT_MODE_MXFP8,
            cu_seqlens_q=self.cu_seqlens_q,
            seqused_k=self.seqused_k,
            block_table=self.block_table,
            metadata=metadata,
            max_seqlen_q=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=MASK_MODE_RIGHT_DOWN_CAUSAL,
            cmp_ratio=CMP_RATIO,
        )
        torch.npu.synchronize()

        # TND output: (q_t, k_n, topk) of int32 slot indices.
        self.assertEqual(topk_indices.shape, (self.num_q_tokens, N_HEADS_K, TOPK))
        self.assertEqual(topk_indices.dtype, torch.int32)
        # All indices either point inside the request's 192 k tokens or are
        # the invalid marker -1.
        self.assertGreaterEqual(int(topk_indices.min().item()), -1)
        self.assertLess(int(topk_indices.max().item()), self.num_k_tokens)

    def _fill_pool_and_quantize(self, quant_mode):
        # Rebuild the pool in the requested quant mode, fill the same 192
        # index-k tokens through the production quantize + scatter path, and
        # quantize the 8 query tokens (mode 1 squeezes the q descale to
        # (q_t, q_n), matching the kernel contract).
        pool = _make_pool(indexer_quant_mode=quant_mode)
        k_q, k_scale = _quantize_npu_indexer_activation(
            self.k_bf16,
            pool.indexer_hadamard_128,
            torch.float8_e4m3fn,
            torch.float32,
            quant_mode=quant_mode,
        )
        pool.set_index_k_buffer(0, self.loc, k_q)
        pool.set_index_k_scale_buffer(0, self.loc, k_scale)
        query, query_scale = _quantize_npu_indexer_activation(
            self.q_bf16,
            pool.indexer_hadamard_128,
            torch.float8_e4m3fn,
            torch.float32,
            quant_mode=quant_mode,
        )
        if quant_mode == QUANT_MODE_TOKEN_FP8:
            query_scale = query_scale.squeeze(-1)
        torch.npu.synchronize()
        return pool, query, query_scale

    def _run_full_kernel(self, quant_mode, pool, query, query_scale):
        metadata = self._metadata(
            self.cu_seqlens_q, self.seqused_k, quant_mode=quant_mode
        )
        topk_indices, _ = torch.ops.cann_ops_transformer.quant_lightning_indexer(
            query,
            pool.get_index_k_buffer(0),
            self.weights,
            query_scale,
            pool.get_index_k_scale_buffer(0),
            TOPK,
            quant_mode,
            cu_seqlens_q=self.cu_seqlens_q,
            seqused_k=self.seqused_k,
            block_table=self.block_table,
            metadata=metadata,
            max_seqlen_q=-1,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=MASK_MODE_RIGHT_DOWN_CAUSAL,
            cmp_ratio=CMP_RATIO,
        )
        torch.npu.synchronize()
        # TND output: (q_t, k_n, topk) of int32 slot indices.
        self.assertEqual(topk_indices.shape, (self.num_q_tokens, N_HEADS_K, TOPK))
        self.assertEqual(topk_indices.dtype, torch.int32)
        self.assertGreaterEqual(int(topk_indices.min().item()), -1)
        self.assertLess(int(topk_indices.max().item()), self.num_k_tokens)
        return topk_indices

    def test_full_kernel_token_fp8(self):
        # quant_mode 1: TND fp8 query + FP32 (q_t, q_n) q descale, PA_BBND
        # fp8 paged key + FP32 (block_num, block_size, k_n) k descale.
        pool, query, query_scale = self._fill_pool_and_quantize(QUANT_MODE_TOKEN_FP8)
        self._run_full_kernel(QUANT_MODE_TOKEN_FP8, pool, query, query_scale)

    @unittest.skipUnless(HAVE_FP4X2, "torch.float4_e2m1fn_x2 required")
    def test_full_kernel_mxfp4(self):
        # quant_mode 5: TND packed-fp4 query (q_t, q_n, d//2) + E8M0
        # (q_t, q_n, d/64, 2) q descale, PA_BBND packed-fp4 paged key
        # (block_num, block_size, k_n, d//2) + the same E8M0 tail.
        pool, query, query_scale = self._fill_pool_and_quantize(QUANT_MODE_MXFP4)
        self._run_full_kernel(QUANT_MODE_MXFP4, pool, query, query_scale)


if __name__ == "__main__":
    unittest.main()
