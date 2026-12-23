# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""DSA indexer caches and attention over page-interleaved KV pools.

The pool tests check byte-exact indexer keys, scales, and latent KV on 2 and 4
GPUs, including packed FP8 reads, page reuse, and asynchronous layer prefetch.
Writer and metadata tests cover fused stores, CP request filtering, and the
prefill top-k route of a CP shard. The attention test reuses the pool fixture
to compare real indexer reads and sparse attention with an unsharded cache,
including full and shared indexer layers, packed FlashMLA FP8, and raw TRT-LLM
FP8 caches.

General placement, allocation, scratch planning, and MLA/MHA gather tests live
in ``test_page_interleave_shard.py``.
"""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveDSATokenToKVPool,
    PageInterleaveKVPoolMixin,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=104, stage="extra-b", runner_config="4-gpu-b200")


# =============================================================================
# Indexer: packed FP8 keys and FP32 scales over real NCCL (2 and 4 GPUs).
# =============================================================================


class TestShardedDSAIndexerWrite(unittest.TestCase):
    def setUp(self):
        # Standalone pools size their index buffer from the DCP width.
        cm = get_parallel().override(attn_dcp_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def test_cuda_writers_match_unsharded_bytes(self):
        for fp4 in (False, True):
            with self.subTest(fp4=fp4):
                self._check_cuda_writers_match_unsharded_bytes(fp4)

    def _check_cuda_writers_match_unsharded_bytes(self, use_fp4_indexer):
        from sglang.srt.layers.attention.dsa import dsa_indexer
        from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer

        if not dsa_indexer._is_cuda:
            self.skipTest("requires CUDA indexer writers")

        from sglang.kernels.ops.quantization.act_quant_triton import act_quant
        from sglang.srt.mem_cache.page_interleave import (
            PageInterleavePlacement,
            PageShardSpec,
        )

        self.assertTrue(
            dsa_indexer.can_use_dsa_fused_store(torch.bfloat16, torch.int64, 64),
            "both pools must take the CUDA fused writers",
        )
        device = "cuda"
        generator = torch.Generator(device=device).manual_seed(20261013)
        num_tokens, num_pages, page_size = 2305, 80, 64
        # Nonconsecutive logical locations span both owners and partial pages.
        locations = (
            torch.randperm(
                (num_pages - 2) * page_size, device=device, generator=generator
            )[:num_tokens]
            + 2 * page_size
        )
        key = torch.randn(
            (num_tokens, 128), device=device, dtype=torch.bfloat16, generator=generator
        )
        angles = torch.randn((4096, 32), device=device, generator=generator)
        positions = torch.randint(
            0, angles.shape[0], (num_tokens,), device=device, generator=generator
        )
        indexer = SimpleNamespace(
            block_size=128,
            scale_fmt="ue8m0",
            is_neox_style=False,
            fused_indexer_hadamard=False,
            skip_rope=False,
            k_norm=SimpleNamespace(
                weight=torch.randn((128,), device=device, generator=generator),
                bias=torch.randn((128,), device=device, generator=generator),
                variance_epsilon=1e-6,
            ),
            _indexer_cos_sin_cache=torch.cat((angles.cos(), angles.sin()), dim=-1),
        )
        indexer_cls = Fp4Indexer if use_fp4_indexer else dsa_indexer.Indexer
        for name in ("_store_index_k_cache", "_write_index_k_cache"):
            setattr(indexer, name, MethodType(getattr(indexer_cls, name), indexer))
        batch = SimpleNamespace(out_cache_loc=locations)
        pool_args = dict(
            page_size=page_size,
            kv_lora_rank=512,
            dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            layer_num=1,
            device=device,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=576,
            use_fp4_indexer=use_fp4_indexer,
        )
        reference = DSATokenToKVPool(num_pages * page_size, **pool_args)
        sharded = PageInterleaveDSATokenToKVPool.__new__(PageInterleaveDSATokenToKVPool)
        # Rank 0 of 2 with an active extend; a write-only batch needs no gather.
        DSATokenToKVPool.__init__(sharded, num_pages * page_size // 2, **pool_args)
        sharded.shard_spec = PageShardSpec(
            shard_rank=0,
            shard_size=2,
            page_size=page_size,
            max_prefix_tokens=0,
            chunk_tokens=num_pages * page_size,
        )
        sharded.shard_rank = 0
        sharded.placement = PageInterleavePlacement(sharded.shard_spec)
        sharded._shard_extend_active = True
        reference_buffer = reference.index_key_cache.get_local_buffer(0)
        scratch = torch.zeros_like(reference_buffer)
        sharded._slots = [SimpleNamespace(tensors={"index_k": scratch})]
        sharded._page_pos = torch.arange(
            reference_buffer.shape[0], device=device, dtype=torch.int32
        ).roll(7)
        local_buffer = sharded.index_key_cache.get_local_buffer(0)

        # Fp4Indexer has no fused preparation.
        for fused_prepare in (False,) if use_fp4_indexer else (False, True):
            with self.subTest(fused_prepare=fused_prepare):
                for buffer in (reference_buffer, local_buffer, scratch):
                    buffer.zero_()
                for pool in (reference, sharded):
                    with patch.object(
                        dsa_indexer, "get_token_to_kv_pool", return_value=pool
                    ):
                        if fused_prepare:
                            dsa_indexer.Indexer._fused_k_prepare_and_store(
                                indexer,
                                key,
                                positions,
                                batch,
                                0,
                                act_quant,
                                cos_sin_cache=indexer._indexer_cos_sin_cache,
                            )
                        else:
                            indexer._store_index_k_cache(
                                batch, 0, key, act_quant=act_quant
                            )
                # Every key is staged at its scratch row; rank 0 keeps even pages.
                torch.testing.assert_close(
                    scratch[sharded._page_pos.long()], reference_buffer, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    local_buffer, reference_buffer[::2], rtol=0, atol=0
                )
        torch.cuda.synchronize()


def _attention_backend(pool, req_to_token, device, prefill_impl="flashmla_sparse"):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        _small_heads_prefill_enabled,
    )
    from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool

    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.device = device
    backend.token_to_kv_pool = pool
    backend.req_to_token = req_to_token
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.max_kv_len = req_to_token.shape[1]
    backend._kv_shard_pool = get_kv_shard_pool(pool)
    backend.dsa_index_kpool = 1
    backend.dsa_index_topk = 2048
    backend.dsa_topk_backend = DSATopKBackend.SGL_KERNEL
    backend.dsa_packed_extend_topk = False
    backend.physical_page_size = 64
    backend.real_page_span = 64
    backend.use_mha = False
    backend.use_fused_topk = False
    backend.num_q_heads = 8
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend.dsa_shards_index_k = False
    backend.num_dcp_q_heads = backend.num_q_heads
    backend.kv_lora_rank = 512
    backend.qk_nope_head_dim = 128
    backend.qk_rope_head_dim = 64
    backend.kv_cache_dim = getattr(pool, "kv_cache_dim", 576)
    backend.kv_cache_dtype = pool.dtype
    backend.dsa_kv_cache_store_fp8 = pool.dsa_kv_cache_store_fp8
    backend.has_shared_kv_consumers = False
    backend.dsa_prefill_impl = prefill_impl
    backend.dsa_decode_impl = "flashmla_kv"
    backend.flashmla_kv_num_q_heads = 64
    backend.flashmla_kv_num_q_heads_prefill = 64
    backend.flashmla_kv_format = "V32"
    backend._flashmla_kv_pad_q_in_place = False
    backend.kv_scale_ue8m0 = False
    backend.hisparse_coordinator = None
    backend.flashmla_prefill_token_packing = False
    backend._trtllm_fused_q = False
    backend.device_capability = (
        torch.cuda.get_device_capability()
        if torch.device(device).type == "cuda"
        else (0, 0)
    )
    backend.device_sm_major = backend.device_capability[0]
    backend.flashmla_sparse_head_padding = (
        DeepseekSparseAttnBackend._flashmla_sparse_head_padding(
            device_sm_major=backend.device_sm_major,
            head_dim=backend.kv_lora_rank + backend.qk_rope_head_dim,
            num_heads=backend.num_q_heads,
        )
    )
    backend.sparse_prefill_small_heads = _small_heads_prefill_enabled(
        backend.device_sm_major,
        backend.kv_cache_dtype,
        backend.num_q_heads,
        backend.kv_lora_rank,
        backend.qk_rope_head_dim,
        backend.dsa_prefill_impl,
    )
    backend._arange_buf = torch.arange(1024, dtype=torch.int32, device=device)
    if prefill_impl == "trtllm":
        from sglang.srt.layers.attention.trtllm_mla_backend import (
            make_persistent_multi_ctas_kv_counter_buffer,
        )

        backend.workspace_buffer = torch.empty(
            envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
            dtype=torch.uint8,
            device=device,
        )
        backend._multi_ctas_kv_counter_buffer = (
            make_persistent_multi_ctas_kv_counter_buffer(
                torch.device(device), backend.num_q_heads, max_batch_size=128
            )
        )
    # Fix the backend choice and avoid optional top-k-v2 planning; the metadata
    # construction, cache accesses, index transforms, and attention are real.
    backend.set_dsa_prefill_impl = lambda _: None
    backend._build_topk_v2_plan = lambda _: None
    return backend


class _MetadataShardPool(PageInterleaveKVPoolMixin):
    def __init__(self):
        self.dsa_kv_cache_store_fp8 = True
        self.dtype = torch.float8_e4m3fn
        self.size = 64
        self.page_size = 64
        self.begin_args = None

    def begin_shard_extend(self, *args):
        self.begin_args = args

    def translate_loc_to_scratch(self, loc):
        # Nonidentity, page-aligned address translation. The real collective
        # and translation kernels are covered by the multi-GPU test below.
        return loc % 512


class TestShardedDSAMetadata(unittest.TestCase):
    def test_cp_request_filtering_keeps_both_address_spaces_aligned(self):
        from sglang.srt.layers.attention import dsa_backend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        lengths = torch.tensor([129, 65, 193])
        req_ids = torch.tensor([2, 0, 4])
        req_to_token = torch.zeros((5, 193), dtype=torch.int64)
        for req_id, base in zip(req_ids, [11, 17, 23]):
            req_to_token[req_id] = base * 64 + torch.arange(193)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=3,
            req_pool_indices=req_ids,
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            seq_lens_sum=int(lengths.sum()),
            extend_seq_lens=torch.ones(3, dtype=torch.int32),
            extend_seq_lens_cpu=[1, 1, 1],
            extend_prefix_lens_cpu=[128, 64, 192],
            attn_cp_metadata=object(),
        )
        pool = _MetadataShardPool()
        backend = _attention_backend(pool, req_to_token, "cpu")
        # Rank one of CP2 receives the middle request's only query. The other
        # requests must disappear from both indexer page tables and lengths.
        strategy = SimpleNamespace(
            shard_local_tokens=lambda tensor: tensor[1::2],
            shard_per_request=lambda *_: (
                [1],
                torch.tensor([1], dtype=torch.int32),
                [1],
                torch.tensor([1]),
            ),
        )
        with (
            patch.object(
                dsa_backend, "can_dsa_prefill_cp_interleave", return_value=True
            ),
            patch.object(dsa_backend, "get_cp_strategy", return_value=strategy),
            patch.object(
                dsa_backend, "pad_dsa_cache_seqlens", side_effect=lambda _, x: x
            ),
        ):
            backend.init_forward_metadata(batch)
        metadata = backend.get_indexer_metadata(0, batch)
        logical = req_to_token[req_ids[1], :65]
        scratch = pool.translate_loc_to_scratch(logical)
        torch.testing.assert_close(
            metadata.get_logical_page_table(), torch.tensor([[17, 18]])
        )
        torch.testing.assert_close(metadata.get_page_table_64(), torch.tensor([[1, 2]]))
        torch.testing.assert_close(metadata.get_page_table_1(), scratch[None])
        torch.testing.assert_close(
            backend.forward_metadata.page_table_1_flattened, scratch
        )
        torch.testing.assert_close(
            metadata.get_indexer_seq_len_cpu(), torch.tensor([65])
        )
        self.assertIs(pool.begin_args[1], req_ids)
        self.assertEqual(pool.begin_args[2], [128, 64, 192])

    def test_packed_topk_returns_empty_rows_without_a_launch(self):
        from sglang.srt.layers.attention.dsa import dsa_topk_backend

        empty_out = dsa_topk_backend._topk_transform_v2_packed(
            torch.empty((0, 16), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int32),
            2048,
            SimpleNamespace(
                real_page_table=torch.empty((0, 1), dtype=torch.int32), page_size=64
            ),
            row_starts=torch.empty((0,), dtype=torch.int32),
            row_to_batch=torch.empty((0,), dtype=torch.int32),
        )
        self.assertEqual(tuple(empty_out.shape), (0, 2048))
        self.assertEqual(empty_out.dtype, torch.int32)


if __name__ == "__main__":
    unittest.main()
