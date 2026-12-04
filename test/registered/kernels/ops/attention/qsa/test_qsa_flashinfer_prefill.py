"""Unit & numerical parity tests for FlashInfer 0.7.4+ QSA block-sparse prefill."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_mod
from sglang.srt.layers.attention.qsa import flashinfer_prefill as fi_prefill
from sglang.srt.layers.attention.qsa import kernel as qsa_kernel
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    UnquantizedKVCacheMethod,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestQSAFlashInferPrefillGating(CustomTestCase):
    """Capability gating, input validation, and safe fallback."""

    def test_rejects_when_prims_ts_unavailable(self):
        with (
            patch.object(fi_prefill, "is_npu", return_value=False),
            patch.object(fi_prefill, "is_hip", return_value=False),
            patch.object(fi_prefill, "is_sm100_supported", return_value=True),
            patch.object(
                fi_prefill, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(fi_prefill, "_is_cuda_stream_capturing", return_value=False),
            patch.object(fi_prefill, "_get_flashinfer_prims_ts", return_value=None),
        ):
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.float8_e4m3fn,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                )
            )

    def test_accepts_qwen38_blackwell_geometry_and_rejects_invalid(self):
        sentinel = (object(), object(), object())
        with (
            patch.object(fi_prefill, "is_npu", return_value=False),
            patch.object(fi_prefill, "is_hip", return_value=False),
            patch.object(fi_prefill, "is_sm100_supported", return_value=True),
            patch.object(
                fi_prefill, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(fi_prefill, "_is_cuda_stream_capturing", return_value=False),
            patch.object(fi_prefill, "_get_flashinfer_prims_ts", return_value=sentinel),
        ):
            for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
                self.assertTrue(
                    fi_prefill.is_flashinfer_qsa_prefill_supported(
                        kv_dtype=kv_dtype,
                        block_size=4,
                        block_topk=512,
                        head_dim=256,
                        num_q_heads=16,
                        num_kv_heads=2,
                        page_size=64,
                        q_dtype=torch.bfloat16,
                    )
                )
            self.assertTrue(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.float8_e4m3fn,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                    q_dtype=torch.float8_e4m3fn,
                )
            )
            # Unsupported q_dtype (fp16) or fp8 q with bf16 kv
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                    q_dtype=torch.float16,
                )
            )
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                    q_dtype=torch.float8_e4m3fn,
                )
            )
            # Unsupported page_size not divisible by block_size
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=62,
                )
            )
            # Unsupported group tile > 128 (8 * 32 = 256)
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=64,
                    num_kv_heads=2,
                    page_size=64,
                )
            )
            # Unsupported block_topk > 512
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=1024,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                )
            )

        # Deterministic mode must stay on Triton.
        with (
            patch.object(fi_prefill, "is_npu", return_value=False),
            patch.object(fi_prefill, "is_hip", return_value=False),
            patch.object(fi_prefill, "is_sm100_supported", return_value=True),
            patch.object(
                fi_prefill, "is_batch_invariant_mode_enabled", return_value=True
            ),
            patch.object(fi_prefill, "_is_cuda_stream_capturing", return_value=False),
            patch.object(fi_prefill, "_get_flashinfer_prims_ts", return_value=sentinel),
        ):
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                )
            )

        # CUDA graph capture must reject FlashInfer prefill planning.
        with (
            patch.object(fi_prefill, "is_npu", return_value=False),
            patch.object(fi_prefill, "is_hip", return_value=False),
            patch.object(fi_prefill, "is_sm100_supported", return_value=True),
            patch.object(
                fi_prefill, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(fi_prefill, "_is_cuda_stream_capturing", return_value=True),
            patch.object(fi_prefill, "_get_flashinfer_prims_ts", return_value=sentinel),
        ):
            self.assertFalse(
                fi_prefill.is_flashinfer_qsa_prefill_supported(
                    kv_dtype=torch.bfloat16,
                    block_size=4,
                    block_topk=512,
                    head_dim=256,
                    num_q_heads=16,
                    num_kv_heads=2,
                    page_size=64,
                )
            )

    def test_input_validation_and_contiguous_bf16_output_allocation(self):
        seen_out: list[torch.Tensor] = []
        seen_qo: list[torch.Tensor] = []

        class _FakeWrapper:
            def plan(self, *args, **kwargs):
                pass

            def run(self, *args, **kwargs):
                seen_out.append(kwargs["out"])
                seen_qo.append(kwargs["qo_indptr"])
                kwargs["out"].zero_()

        sentinel = (_FakeWrapper, lambda *a, **kw: 0, None)
        k_buf = torch.zeros((64, 2, 64), dtype=torch.float8_e4m3fn)
        v_buf = torch.zeros_like(k_buf)
        block_table = torch.zeros((1, 1), dtype=torch.int32)
        seq_lens = torch.tensor([8], dtype=torch.int32)
        block_indices = torch.zeros((8, 4), dtype=torch.int32)
        token_to_req = torch.zeros(8, dtype=torch.int32)
        positions = torch.arange(8, dtype=torch.int32)

        with patch.object(
            fi_prefill, "_get_flashinfer_prims_ts", return_value=sentinel
        ):
            # Non-contiguous FP8 query + non-contiguous int64 qo_indptr
            q_base = torch.zeros((8, 64, 4), dtype=torch.float8_e4m3fn)
            q_noncontig = q_base.transpose(1, 2)
            self.assertFalse(q_noncontig.is_contiguous())
            qo_noncontig = torch.tensor([0, 99, 8], dtype=torch.int64)[::2]
            self.assertFalse(qo_noncontig.is_contiguous())
            out = fi_prefill.qsa_sparse_paged_prefill_flashinfer(
                q_noncontig,
                k_buf,
                v_buf,
                block_table,
                seq_lens,
                block_indices,
                token_to_req,
                positions,
                page_size=64,
                block_size=4,
                scale=1.0 / 8.0,
                qo_indptr=qo_noncontig,
                skip_zero_partial_tail=True,
            )
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertTrue(out.is_contiguous())
            self.assertEqual(out.shape, q_noncontig.shape)
            self.assertEqual(seen_qo[0].dtype, torch.int32)
            self.assertTrue(seen_qo[0].is_contiguous())

            # Rank-4 HND pool rejected
            with self.assertRaises(ValueError):
                fi_prefill.qsa_sparse_paged_prefill_flashinfer(
                    torch.zeros((8, 4, 64), dtype=torch.bfloat16),
                    torch.zeros((1, 2, 64, 64), dtype=torch.bfloat16),
                    torch.zeros((1, 2, 64, 64), dtype=torch.bfloat16),
                    block_table,
                    seq_lens,
                    block_indices,
                    token_to_req,
                    positions,
                    page_size=64,
                    block_size=4,
                    scale=1.0,
                    qo_indptr=torch.tensor([0, 8], dtype=torch.int32),
                    skip_zero_partial_tail=True,
                )

            # k_buffer too small (num_pages == 0) rejected
            with self.assertRaises(ValueError):
                fi_prefill.qsa_sparse_paged_prefill_flashinfer(
                    torch.zeros((8, 4, 64), dtype=torch.bfloat16),
                    torch.zeros((32, 2, 64), dtype=torch.bfloat16),
                    torch.zeros((32, 2, 64), dtype=torch.bfloat16),
                    block_table,
                    seq_lens,
                    block_indices,
                    token_to_req,
                    positions,
                    page_size=64,
                    block_size=4,
                    scale=1.0,
                    qo_indptr=torch.tensor([0, 8], dtype=torch.int32),
                    skip_zero_partial_tail=True,
                )

            # Invalid qo_indptr (< 2 elements) rejected
            with self.assertRaises(ValueError):
                fi_prefill.qsa_sparse_paged_prefill_flashinfer(
                    torch.zeros((8, 4, 64), dtype=torch.bfloat16),
                    torch.zeros((64, 2, 64), dtype=torch.bfloat16),
                    torch.zeros((64, 2, 64), dtype=torch.bfloat16),
                    block_table,
                    seq_lens,
                    block_indices,
                    token_to_req,
                    positions,
                    page_size=64,
                    block_size=4,
                    scale=1.0,
                    qo_indptr=torch.tensor([0], dtype=torch.int32),
                    skip_zero_partial_tail=True,
                )

    def test_backend_vlm_kv_replication_hnd_zero_rows_and_cpu_len_fallbacks(self):
        vlm_cfg = SimpleNamespace(
            text_config=SimpleNamespace(
                num_attention_heads=32,
                num_key_value_heads=2,
                indexer_n_heads=4,
                indexer_kv_heads=1,
                indexer_head_dim=128,
                indexer_budget=2048,
                indexer_compress_ratio=4,
            )
        )
        storage = MHATokenToKVPool.__new__(MHATokenToKVPool)
        storage.dtype = torch.bfloat16
        storage.quant_method = UnquantizedKVCacheMethod()
        storage.head_dim = 256
        storage.head_num = 1  # KV-head replication at TP=8 (2 KV heads -> 1/rank)
        storage.page_size = 64
        storage.use_hnd = False

        pool = QSATokenToKVPool.__new__(QSATokenToKVPool)
        pool.full_kv_pool = storage
        pool.page_size = 64
        pool.qsa_compress_ratio = 4
        pool.qsa_block_topk = 512
        pool.qsa_compressed_page_size = 16

        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((2, 64), dtype=torch.int32)
            ),
            model_config=SimpleNamespace(
                hf_config=vlm_cfg,
                num_attention_heads=32,
                get_num_attention_heads=lambda tp: max(1, 32 // tp),
            ),
            dtype=torch.bfloat16,
        )
        with patch.object(
            qsa_backend_mod,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_size=8),
        ):
            backend = QwenSparseAttnBackend(runner)
        self.assertEqual(backend._flashinfer_prefill_tp_q_heads, 4)

        ext_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, attn_cp_metadata=None
        )
        sentinel = (object(), object(), object())
        with (
            patch.object(qsa_backend_mod, "_is_npu", False),
            patch.object(fi_prefill, "is_npu", return_value=False),
            patch.object(fi_prefill, "is_hip", return_value=False),
            patch.object(fi_prefill, "is_sm100_supported", return_value=True),
            patch.object(
                fi_prefill, "is_batch_invariant_mode_enabled", return_value=False
            ),
            patch.object(fi_prefill, "_is_cuda_stream_capturing", return_value=False),
            patch.object(fi_prefill, "_get_flashinfer_prims_ts", return_value=sentinel),
        ):
            self.assertTrue(backend._can_defer_extend_block_expansion(ext_batch))
            storage.use_hnd = True
            self.assertFalse(backend._can_defer_extend_block_expansion(ext_batch))
            storage.use_hnd = False
            runner.dtype = torch.float16
            self.assertFalse(backend._can_defer_extend_block_expansion(ext_batch))
            runner.dtype = torch.bfloat16

        # CPU length fallback when extend_seq_lens_cpu / seq_lens_cpu are None.
        fb_gpu_only = SimpleNamespace(
            extend_seq_lens_cpu=None,
            seq_lens_cpu=None,
            extend_seq_lens=torch.tensor([8, 12], dtype=torch.int32),
            seq_lens=torch.tensor([8, 16, 99], dtype=torch.int32),
        )
        meta_ok = SimpleNamespace(
            sequence_lengths=torch.tensor([8, 16], dtype=torch.int32)
        )
        ext_l, seq_l = backend._resolve_extend_seq_lens_cpu(fb_gpu_only, meta_ok)
        self.assertEqual(ext_l, [8, 12])
        self.assertEqual(seq_l, [8, 16])

        meta_bad = SimpleNamespace(
            sequence_lengths=torch.tensor([8], dtype=torch.int32)
        )
        with self.assertRaises(ValueError):
            backend._resolve_extend_seq_lens_cpu(fb_gpu_only, meta_bad)

        # num_valid_rows == 0 short-circuits cleanly and pads to num_output_rows.
        layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=4, head_dim=256, scaling=1.0 / 16.0
        )
        out = backend.forward_extend(
            q=torch.randn((3, 4, 256), dtype=torch.bfloat16),
            k=torch.empty((0, 1, 256), dtype=torch.bfloat16),
            v=torch.empty((0, 1, 256), dtype=torch.bfloat16),
            layer=layer,
            forward_batch=ext_batch,
            save_kv_cache=False,
            topk_indices=torch.empty((0, 512), dtype=torch.int32),
        )
        self.assertEqual(out.shape, (3, 4 * 256))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue((out == 0).all().item())


class TestQSAFlashInferPrefillCuda(CustomTestCase):
    """GPU tests for partial-tail zeroing and FlashInfer 0.7.4+ parity vs Triton."""

    def test_zero_partial_tail_kv_preserves_valid_and_clears_tail(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        page_size = 64
        block_size = 4
        num_kv_heads = 2
        head_dim = 256
        num_pages = 8

        # Fill entire KV pool with NaNs, then write valid values per request.
        k_pages = torch.full(
            (num_pages, page_size, num_kv_heads, head_dim),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        v_pages = torch.full_like(k_pages, float("inf"))

        seq_lens = [17, 64, 131]  # tail sizes: 3, 0, 1
        block_table = torch.tensor(
            [[5, 0, 0], [3, 0, 0], [1, 6, 2]], dtype=torch.int32, device=device
        )
        for r, sl in enumerate(seq_lens):
            for pos in range(sl):
                pg = int(block_table[r, pos // page_size])
                k_pages[pg, pos % page_size] = 1.0
                v_pages[pg, pos % page_size] = 2.0

        fi_prefill.zero_partial_tail_kv(
            k_pages,
            v_pages,
            block_table,
            torch.tensor(seq_lens, dtype=torch.int32, device=device),
            block_size=block_size,
        )

        for r, sl in enumerate(seq_lens):
            block_end = ((sl + block_size - 1) // block_size) * block_size
            for pos in range(sl):
                pg = int(block_table[r, pos // page_size])
                self.assertTrue((k_pages[pg, pos % page_size] == 1.0).all().item())
                self.assertTrue((v_pages[pg, pos % page_size] == 2.0).all().item())
            for pos in range(sl, block_end):
                pg = int(block_table[r, pos // page_size])
                self.assertTrue((k_pages[pg, pos % page_size] == 0.0).all().item())
                self.assertTrue((v_pages[pg, pos % page_size] == 0.0).all().item())

    def test_zero_partial_tail_kv_fp8(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        page_size = 64
        block_size = 4
        num_kv_heads = 2
        head_dim = 256
        num_pages = 8

        k_pages = torch.empty(
            (num_pages, page_size, num_kv_heads, head_dim),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        v_pages = torch.empty_like(k_pages)
        # Fill with FP8 NaN byte (0x7F).
        k_pages.view(torch.uint8).fill_(0x7F)
        v_pages.view(torch.uint8).fill_(0x7F)

        seq_lens = [17, 64, 131]  # tail sizes: 3, 0, 1
        block_table = torch.tensor(
            [[5, 0, 0], [3, 0, 0], [1, 6, 2]], dtype=torch.int32, device=device
        )
        one_byte = int(
            torch.tensor(1.0, dtype=torch.bfloat16, device=device)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .item()
        )
        two_byte = int(
            torch.tensor(2.0, dtype=torch.bfloat16, device=device)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .item()
        )
        k_bytes = k_pages.view(torch.uint8)
        v_bytes = v_pages.view(torch.uint8)
        for r, sl in enumerate(seq_lens):
            for pos in range(sl):
                pg = int(block_table[r, pos // page_size])
                k_bytes[pg, pos % page_size].fill_(one_byte)
                v_bytes[pg, pos % page_size].fill_(two_byte)

        fi_prefill.zero_partial_tail_kv(
            k_pages,
            v_pages,
            block_table,
            torch.tensor(seq_lens, dtype=torch.int32, device=device),
            block_size=block_size,
        )

        for r, sl in enumerate(seq_lens):
            block_end = ((sl + block_size - 1) // block_size) * block_size
            for pos in range(sl):
                pg = int(block_table[r, pos // page_size])
                self.assertTrue(
                    (k_pages[pg, pos % page_size].float() == 1.0).all().item()
                )
                self.assertTrue(
                    (v_pages[pg, pos % page_size].float() == 2.0).all().item()
                )
            for pos in range(sl, block_end):
                pg = int(block_table[r, pos // page_size])
                self.assertTrue((k_bytes[pg, pos % page_size] == 0).all().item())
                self.assertTrue((v_bytes[pg, pos % page_size] == 0).all().item())
            if block_end % page_size != 0:
                pg = int(block_table[r, block_end // page_size])
                self.assertTrue(
                    (k_bytes[pg, block_end % page_size] == 0x7F).all().item()
                )
                self.assertTrue(
                    (v_bytes[pg, block_end % page_size] == 0x7F).all().item()
                )

    def _build_batch_inputs(
        self,
        *,
        seq_lens: list[int],
        prefix_lens: list[int],
        kv_dtype: torch.dtype,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        page_size: int,
        block_size: int,
        block_topk: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_pages_per_req: int,
    ):
        device = k_pool.device
        total_pages = k_pool.shape[0] // page_size
        extend_lens = [s - p for s, p in zip(seq_lens, prefix_lens)]
        total_q = sum(extend_lens)

        if kv_dtype == torch.float8_e4m3fn:
            k_pool.view(torch.uint8).fill_(0x7F)
            v_pool.view(torch.uint8).fill_(0x7F)
        else:
            k_pool.fill_(float("nan"))
            v_pool.fill_(float("nan"))

        perm = torch.randperm(total_pages, device=device, dtype=torch.int32)
        block_table = torch.zeros(
            (len(seq_lens), max_pages_per_req), dtype=torch.int32, device=device
        )
        packed_k_list = []
        packed_v_list = []
        page_cursor = 0
        for r, sl in enumerate(seq_lens):
            n_pg = (sl + page_size - 1) // page_size
            req_pages = perm[page_cursor : page_cursor + n_pg]
            page_cursor += n_pg
            block_table[r, :n_pg] = req_pages
            k_req = (
                torch.randn(
                    (sl, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
                )
                * 0.5
            ).to(kv_dtype)
            v_req = (
                torch.randn(
                    (sl, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
                )
                * 0.5
            ).to(kv_dtype)
            packed_k_list.append(k_req.to(torch.bfloat16))
            packed_v_list.append(v_req.to(torch.bfloat16))
            for pg_i in range(n_pg):
                tok_start = pg_i * page_size
                tok_end = min(tok_start + page_size, sl)
                phys_start = int(req_pages[pg_i]) * page_size
                k_pool[phys_start : phys_start + (tok_end - tok_start)] = k_req[
                    tok_start:tok_end
                ]
                v_pool[phys_start : phys_start + (tok_end - tok_start)] = v_req[
                    tok_start:tok_end
                ]

        q = (
            torch.randn(
                (total_q, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.5
        )
        block_indices = torch.full(
            (total_q, block_topk), -1, dtype=torch.int32, device=device
        )
        token_to_req = torch.empty(total_q, dtype=torch.int32, device=device)
        positions = torch.empty(total_q, dtype=torch.int32, device=device)
        row_seq_lens = torch.empty(total_q, dtype=torch.int32, device=device)

        cursor = 0
        for r, (sl, pl, el) in enumerate(zip(seq_lens, prefix_lens, extend_lens)):
            for i in range(el):
                pos = pl + i
                row = cursor + i
                token_to_req[row] = r
                positions[row] = pos
                row_seq_lens[row] = sl
                num_full = (pos + 1) // block_size
                if num_full > 0:
                    k_take = min(num_full, block_topk)
                    if num_full <= block_topk:
                        sel = torch.arange(num_full, dtype=torch.int32, device=device)
                    else:
                        sel = torch.randperm(num_full, device=device)[:k_take].to(
                            torch.int32
                        )
                    block_indices[row, :k_take] = sel
            cursor += el

        cu_q_cpu = torch.tensor([0] + extend_lens, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        cu_k = torch.tensor([0] + seq_lens, dtype=torch.int32, device=device).cumsum(
            0, dtype=torch.int32
        )
        seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        return (
            q,
            block_table,
            seq_lens_t,
            block_indices,
            token_to_req,
            positions,
            row_seq_lens,
            cu_q_cpu,
            cu_k,
            torch.cat(packed_k_list, dim=0),
            torch.cat(packed_v_list, dim=0),
            extend_lens,
        )

    def _run_parity_case(
        self,
        *,
        seq_lens: list[int],
        prefix_lens: list[int],
        kv_dtype: torch.dtype,
    ):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        if not fi_prefill.is_flashinfer_qsa_prefill_supported(
            kv_dtype=kv_dtype,
            block_size=4,
            block_topk=512,
            head_dim=256,
            num_q_heads=16,
            num_kv_heads=2,
            page_size=64,
        ):
            self.skipTest("FlashInfer >= 0.7.4 prims_ts on SM100+ required")

        torch.manual_seed(42)
        device = torch.device("cuda")
        page_size = 64
        block_size = 4
        block_topk = 512
        token_topk = block_topk * block_size
        num_q_heads = 16
        num_kv_heads = 2
        head_dim = 256
        scale = 1.0 / math.sqrt(head_dim)

        max_pages_per_req = max((s + page_size - 1) // page_size for s in seq_lens)
        total_pages = sum((s + page_size - 1) // page_size for s in seq_lens) + 8
        k_pool = torch.empty(
            (total_pages * page_size, num_kv_heads, head_dim),
            dtype=kv_dtype,
            device=device,
        )
        v_pool = torch.empty_like(k_pool)

        (
            q,
            block_table,
            seq_lens_t,
            block_indices,
            token_to_req,
            positions,
            row_seq_lens,
            cu_q_cpu,
            cu_k,
            packed_k,
            packed_v,
            extend_lens,
        ) = self._build_batch_inputs(
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            kv_dtype=kv_dtype,
            k_pool=k_pool,
            v_pool=v_pool,
            page_size=page_size,
            block_size=block_size,
            block_topk=block_topk,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_pages_per_req=max_pages_per_req,
        )

        ws_holder: dict[str, torch.Tensor] = {}
        out_fi = fi_prefill.qsa_sparse_paged_prefill_flashinfer(
            q,
            k_pool,
            v_pool,
            block_table,
            seq_lens_t,
            block_indices,
            token_to_req,
            positions,
            cu_q_cpu,
            page_size=page_size,
            block_size=block_size,
            scale=scale,
            workspace_holder=ws_holder,
        )
        self.assertTrue(torch.isfinite(out_fi).all().item())

        expanded = expand_qsa_block_indices(
            block_indices, positions, row_seq_lens, block_size, token_topk
        )
        q_ref = (
            q.to(torch.float8_e4m3fn).to(torch.bfloat16)
            if kv_dtype == torch.float8_e4m3fn
            else q
        )
        out_ref = sparse_gqa_fwd_interface_triton_ck(
            q_ref,
            packed_k,
            packed_v,
            expanded,
            cu_q_cpu.to(device),
            cu_k,
            seq_lens_t,
            scale,
            max_q=max(extend_lens),
        )

        diff = (out_fi.float() - out_ref.float()).abs()
        tol_max = 0.08 if kv_dtype == torch.float8_e4m3fn else 0.03
        tol_mean = 0.01 if kv_dtype == torch.float8_e4m3fn else 0.005
        self.assertLess(diff.max().item(), tol_max)
        self.assertLess(diff.mean().item(), tol_mean)

    def test_parity_varlen_bf16_with_partial_tails(self):
        self._run_parity_case(
            seq_lens=[17, 131, 2500],
            prefix_lens=[0, 0, 0],
            kv_dtype=torch.bfloat16,
        )

    def test_parity_varlen_fp8_with_partial_tails_and_chunked_prefix(self):
        self._run_parity_case(
            seq_lens=[17, 259, 4101],
            prefix_lens=[0, 128, 2048],
            kv_dtype=torch.float8_e4m3fn,
        )

    def test_gpu_cached_wrapper_reuse_different_splits_and_multilayer(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        if not fi_prefill.is_flashinfer_qsa_prefill_supported(
            kv_dtype=torch.bfloat16,
            block_size=4,
            block_topk=512,
            head_dim=256,
            num_q_heads=16,
            num_kv_heads=2,
            page_size=64,
        ):
            self.skipTest("FlashInfer >= 0.7.4 prims_ts on SM100+ required")

        torch.manual_seed(123)
        device = torch.device("cuda")
        page_size = 64
        block_size = 4
        block_topk = 512
        token_topk = block_topk * block_size
        num_q_heads = 16
        num_kv_heads = 2
        head_dim = 256
        scale = 1.0 / math.sqrt(head_dim)
        total_pages = 8

        pools = [
            (
                torch.empty(
                    (total_pages * page_size, num_kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                ),
                torch.empty(
                    (total_pages * page_size, num_kv_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                ),
            )
            for _ in range(2)
        ]
        cache = fi_prefill.QSAFlashInferPrefillCache()

        # Both splits produce identical (num_routes=4, num_tokens=24, bs=2)
        # with different qo_indptr boundaries: [0, 8, 12, 20, 24] vs [0, 8, 10, 18, 24].
        saved_wrappers: list[object] = []
        batch_outputs: list[list[torch.Tensor]] = []
        for split in ([12, 12], [10, 14], [11, 13], [9, 15], [12, 12]):
            cu_q_cpu = torch.tensor([0] + split, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            qo_indptr = cache.prepare_qo_indptr(cu_q_cpu, sum(split), device=device)
            layer_outs = []
            for k_pool, v_pool in pools:
                (
                    q,
                    block_table,
                    seq_lens_t,
                    block_indices,
                    token_to_req,
                    positions,
                    row_seq_lens,
                    _,
                    cu_k,
                    packed_k,
                    packed_v,
                    extend_lens,
                ) = self._build_batch_inputs(
                    seq_lens=split,
                    prefix_lens=[0, 0],
                    kv_dtype=torch.bfloat16,
                    k_pool=k_pool,
                    v_pool=v_pool,
                    page_size=page_size,
                    block_size=block_size,
                    block_topk=block_topk,
                    num_q_heads=num_q_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    max_pages_per_req=1,
                )
                out_fi = fi_prefill.qsa_sparse_paged_prefill_flashinfer(
                    q,
                    k_pool,
                    v_pool,
                    block_table,
                    seq_lens_t,
                    block_indices,
                    token_to_req,
                    positions,
                    page_size=page_size,
                    block_size=block_size,
                    scale=scale,
                    qo_indptr=qo_indptr,
                    prefill_cache=cache,
                )
                self.assertTrue(torch.isfinite(out_fi).all().item())
                expanded = expand_qsa_block_indices(
                    block_indices, positions, row_seq_lens, block_size, token_topk
                )
                out_ref = sparse_gqa_fwd_interface_triton_ck(
                    q,
                    packed_k,
                    packed_v,
                    expanded,
                    cu_q_cpu.to(device),
                    cu_k,
                    seq_lens_t,
                    scale,
                    max_q=max(extend_lens),
                )
                diff = (out_fi.float() - out_ref.float()).abs()
                self.assertLess(diff.max().item(), 0.03)
                self.assertLess(diff.mean().item(), 0.005)
                layer_outs.append(out_fi)

            self.assertEqual(len(cache._wrappers), 2)
            cur_wrappers = list(cache._wrappers.values())
            if not saved_wrappers:
                saved_wrappers = cur_wrappers
                self.assertIsNot(saved_wrappers[0], saved_wrappers[1])
            else:
                self.assertEqual(
                    {id(w) for w in cur_wrappers},
                    {id(w) for w in saved_wrappers},
                )
            batch_outputs.append(layer_outs)

        # Verify ring wrap-around populated per-slot CUDA events and outputs differ.
        self.assertEqual(len(cache._qo_pin_events), fi_prefill._PIN_RING_SLOTS)
        self.assertGreater(
            (batch_outputs[0][0].float() - batch_outputs[1][0].float())
            .abs()
            .max()
            .item(),
            1e-3,
        )

    def test_cached_wrapper_parity_and_reuse(self):
        if fi_prefill._get_flashinfer_prims_ts() is None:
            self.skipTest("FlashInfer >= 0.7.4 prims_ts not installed")
        _, _, make_qo_ref = fi_prefill._get_flashinfer_prims_ts()
        for extend_lens, num_tokens in [
            ([8244], 8244),
            ([100, 8244, 8016], 16360),
            ([16, 0, 7, 24], 60),
        ]:
            cu_q = torch.tensor([0] + extend_lens, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            got = fi_prefill.build_qsa_prefill_qo_indptr_cpu(cu_q, num_tokens)
            ref = make_qo_ref(
                cu_q,
                num_tokens,
                group_size=fi_prefill.FLASHINFER_QSA_PREFILL_GROUP_SIZE,
                device="cpu",
            )
            torch.testing.assert_close(got, ref)


class TestQSAFlashInferGvr2TopKCuda(CustomTestCase):
    """SM100+ GPU tests for FlashInfer gvr_2 top-K edge cases and CUDA graph replay."""

    def _require_gvr2(self) -> torch.device:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        probe_logits = torch.zeros((2, 1024), dtype=torch.float32, device=device)
        probe_lengths = torch.tensor([1024, 1024], dtype=torch.int32, device=device)
        if not qsa_kernel.can_use_flashinfer_gvr2_topk(
            probe_logits, probe_lengths, 512
        ):
            self.skipTest("FlashInfer gvr_2 top-K on SM100+ required")
        return device

    def _assert_topk_row_contract(
        self,
        row_out: torch.Tensor,
        row_logits: torch.Tensor,
        length: int,
        topk: int,
    ) -> None:
        vals = row_out.tolist()
        if length == 0:
            self.assertTrue(all(v == -1 for v in vals))
            return
        if length <= topk:
            valid_prefix = vals[:length]
            pad_suffix = vals[length:]
            self.assertEqual(set(valid_prefix), set(range(length)))
            self.assertTrue(all(v == -1 for v in pad_suffix))
            return
        self.assertTrue(all(0 <= v < length for v in vals))
        self.assertEqual(len(set(vals)), topk)
        ref = set(torch.topk(row_logits[:length], topk).indices.tolist())
        self.assertEqual(set(vals), ref)

    def test_gvr2_varlen_edge_cases_and_nan_safety(self):
        device = self._require_gvr2()
        topk = 512
        # Unaligned max_len -> 4-aligned relative_width with trailing NaNs.
        row_lengths = [0, 1, 17, 512, 513, 1025, 1537]
        relative_width = ((max(row_lengths) + 3) // 4) * 4
        logits = torch.full(
            (len(row_lengths), relative_width),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        torch.manual_seed(7)
        for r, length in enumerate(row_lengths):
            if length > topk:
                # Strictly distinct exact FP32 scores so top-K set is unique.
                logits[r, :length] = torch.randperm(length, device=device).to(
                    torch.float32
                )
        lengths = torch.tensor(row_lengths, dtype=torch.int32, device=device)
        self.assertTrue(qsa_kernel.can_use_flashinfer_gvr2_topk(logits, lengths, topk))

        out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=topk)
        self.assertEqual(out.shape, (len(row_lengths), topk))
        self.assertEqual(out.dtype, torch.int32)
        for r, length in enumerate(row_lengths):
            self._assert_topk_row_contract(out[r], logits[r], length, topk)

        # Empty logits short-circuit cleanly without launching gvr_2.
        empty_rows = torch.empty((0, 1024), dtype=torch.float32, device=device)
        empty_cols = torch.empty((4, 0), dtype=torch.float32, device=device)
        out_r = qsa_kernel.qsa_fast_topk_zero_start(
            empty_rows, torch.empty(0, dtype=torch.int32, device=device), topk=topk
        )
        out_c = qsa_kernel.qsa_fast_topk_zero_start(
            empty_cols, torch.zeros(4, dtype=torch.int32, device=device), topk=topk
        )
        self.assertEqual(out_r.shape, (0, topk))
        self.assertEqual(out_c.shape, (4, topk))
        self.assertTrue((out_c == -1).all().item())

    def test_gvr2_cuda_graph_capture_and_replay(self):
        device = self._require_gvr2()
        topk = 512
        width = 1024
        logits = torch.full(
            (4, width), float("nan"), dtype=torch.float32, device=device
        )
        lengths = torch.tensor([0, 64, 512, 1024], dtype=torch.int32, device=device)
        logits[3, :1024] = torch.arange(1024, dtype=torch.float32, device=device)

        # Warm up on a non-default stream before CUDA graph capture.
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            _ = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=topk)
        torch.cuda.current_stream().wait_stream(warmup_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=topk)

        torch.manual_seed(99)
        for replay_lens in ([0, 33, 512, 900], [700, 0, 12, 1024]):
            logits.fill_(float("nan"))
            for r, length in enumerate(replay_lens):
                if length > topk:
                    logits[r, :length] = torch.randperm(length, device=device).to(
                        torch.float32
                    )
            lengths.copy_(torch.tensor(replay_lens, dtype=torch.int32, device=device))
            graph.replay()
            torch.cuda.synchronize()
            for r, length in enumerate(replay_lens):
                self._assert_topk_row_contract(static_out[r], logits[r], length, topk)


class TestQSAFlashInferPrefillCacheCPU(CustomTestCase):
    """CPU unit tests for vectorized qo_indptr builder and cache eviction."""

    def test_build_qo_indptr_cpu_edge_cases(self):
        cu = torch.tensor([0, 8, 11, 11, 27], dtype=torch.int32)
        got = fi_prefill.build_qsa_prefill_qo_indptr_cpu(cu, 35, group_size=8)
        self.assertEqual(got.dtype, torch.int32)
        self.assertEqual(got.tolist(), [0, 8, 11, 19, 27, 35])

    def test_wrapper_cache_reuse_lru_and_growth_eviction(self):
        plan_calls: list[int] = []

        class _FakeWrapper:
            def plan(self, *args, **kwargs):
                plan_calls.append(len(args))

            def run(self, *args, **kwargs):
                return kwargs.get("out")

        cache = fi_prefill.QSAFlashInferPrefillCache(
            max_wrappers=2, max_ws_size_entries=3
        )
        ws1 = torch.empty(1024, dtype=torch.uint8)
        kw = dict(
            num_routes=10,
            num_q_heads=6,
            num_kv_heads=1,
            head_dim=256,
            block_size=4,
            page_size=64,
            block_topk=512,
            max_seq_len_kv=4096,
            device=torch.device("cpu"),
            workspace=ws1,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
        k0 = ("k0", "v0", "qo", ws1.data_ptr(), 10)
        k1 = ("k1", "v1", "qo", ws1.data_ptr(), 10)
        k2 = ("k2", "v2", "qo", ws1.data_ptr(), 10)

        w0a = cache.get_wrapper(_FakeWrapper, k0, **kw)
        w0b = cache.get_wrapper(_FakeWrapper, k0, **kw)
        w1 = cache.get_wrapper(_FakeWrapper, k1, **kw)
        self.assertIs(w0a, w0b)
        self.assertIsNot(w0a, w1)
        self.assertEqual(len(plan_calls), 2)

        # Touch k0 so k1 becomes LRU, then insert k2 to evict k1.
        self.assertIs(cache.get_wrapper(_FakeWrapper, k0, **kw), w0a)
        w2 = cache.get_wrapper(_FakeWrapper, k2, **kw)
        self.assertEqual(len(plan_calls), 3)
        self.assertEqual(len(cache._wrappers), 2)
        self.assertIs(cache.get_wrapper(_FakeWrapper, k0, **kw), w0a)
        self.assertIs(cache.get_wrapper(_FakeWrapper, k2, **kw), w2)
        self.assertEqual(len(plan_calls), 3)
        # Re-inserting evicted k1 requires a new plan().
        w1_new = cache.get_wrapper(_FakeWrapper, k1, **kw)
        self.assertIsNot(w1_new, w1)
        self.assertEqual(len(plan_calls), 4)

        # Workspace with ws_bytes == 0 allocates >= 1 MiB and evicts wrappers.
        q_in = torch.empty((8, 6, 256), dtype=torch.bfloat16)
        k_hnd = torch.empty((2, 1, 64, 256), dtype=torch.bfloat16)
        bt = torch.zeros((1, 2), dtype=torch.int32)
        qo = torch.tensor([0, 8], dtype=torch.int32)
        ws_zero = cache.get_workspace(
            lambda *a, **k: 0,
            q_in,
            k_hnd,
            bt,
            block_topk=512,
            max_seq_len_kv=128,
            qo_indptr=qo,
            block_size=4,
            out_dtype=torch.bfloat16,
        )
        self.assertEqual(ws_zero.numel(), 1 << 20)
        self.assertEqual(len(cache._wrappers), 0)

        # Re-populate wrapper, then trigger workspace growth to 4 MiB step -> evicts.
        cache.get_wrapper(_FakeWrapper, k0, **kw)
        self.assertEqual(len(cache._wrappers), 1)
        ws_grown = cache.get_workspace(
            lambda *a, **k: 5 << 20,
            torch.empty((16, 6, 256), dtype=torch.bfloat16),
            k_hnd,
            bt,
            block_topk=512,
            max_seq_len_kv=128,
            qo_indptr=qo,
            block_size=4,
            out_dtype=torch.bfloat16,
        )
        self.assertEqual(ws_grown.numel(), 8 << 20)
        self.assertEqual(len(cache._wrappers), 0)

        # Bounded _ws_size_cache evicts oldest entries past max_ws_size_entries=3.
        for tok in (24, 32, 40, 48):
            cache.get_workspace(
                lambda *a, **k: 1024,
                torch.empty((tok, 6, 256), dtype=torch.bfloat16),
                k_hnd,
                bt,
                block_topk=512,
                max_seq_len_kv=128,
                qo_indptr=qo,
                block_size=4,
                out_dtype=torch.bfloat16,
            )
        self.assertEqual(len(cache._ws_size_cache), 3)

        # qo_indptr growth evicts cached wrappers.
        cu_small = torch.tensor([0, 16], dtype=torch.int32)
        cache.prepare_qo_indptr(cu_small, 16, device=torch.device("cpu"))
        cache.get_wrapper(_FakeWrapper, k0, **kw)
        self.assertEqual(len(cache._wrappers), 1)
        large_tokens = 4096 * fi_prefill.FLASHINFER_QSA_PREFILL_GROUP_SIZE + 8
        cu_large = torch.tensor([0, large_tokens], dtype=torch.int32)
        qo_large = cache.prepare_qo_indptr(
            cu_large, large_tokens, device=torch.device("cpu")
        )
        self.assertGreater(qo_large.numel(), 4096)
        self.assertEqual(len(cache._wrappers), 0)


if __name__ == "__main__":
    unittest.main()
