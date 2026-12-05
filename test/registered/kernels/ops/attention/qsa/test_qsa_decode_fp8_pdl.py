"""Unit, numerical parity, and CUDA-graph tests for Blackwell QSA decode kernels."""

from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa import fp8_decode, mqa
from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_sparse_attention_reference,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _require_sm100_fp8_decode(test_case: unittest.TestCase) -> torch.device:
    if not torch.cuda.is_available():
        test_case.skipTest("CUDA required")
    device = torch.device("cuda")
    q_probe = torch.empty((128, 16, 256), dtype=torch.bfloat16, device=device)
    k_probe = torch.empty((64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
    if not fp8_decode.is_qsa_fp8_decode_supported(q_probe, k_probe, k_probe):
        test_case.skipTest("SM100/SM103 Blackwell required")
    return device


class TestQSADecodeFP8Gating(CustomTestCase):
    """Verify hardware, dtype, alignment, workspace, and PDL config gating."""

    def test_deterministic_mode_disables_fp8_decode(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        q = torch.randn((128, 16, 256), dtype=torch.bfloat16, device=device)
        k = torch.randn((64, 2, 256), dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        v = torch.randn_like(k.float()).to(torch.float8_e4m3fn)
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=True
            ),
        ):
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k, v))

    def test_rejects_bf16_kv_and_non_sm100(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        q_small = torch.randn((4, 16, 256), dtype=torch.bfloat16, device=device)
        q = torch.randn((128, 16, 256), dtype=torch.bfloat16, device=device)
        k_bf16 = torch.randn((64, 2, 256), dtype=torch.bfloat16, device=device)
        k_fp8 = k_bf16.to(torch.float8_e4m3fn)
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertFalse(
                fp8_decode.is_qsa_fp8_decode_supported(q_small, k_fp8, k_fp8)
            )
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_bf16, k_bf16))
            self.assertTrue(fp8_decode.is_qsa_fp8_decode_supported(q, k_fp8, k_fp8))
        # SM107 (10, 7) must NOT be intercepted by the SM100/103 decode paths.
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 7)),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_fp8, k_fp8))
            with (
                patch.object(mqa, "is_hip", return_value=False),
                patch.object(mqa, "is_sm100_supported", return_value=True),
                patch.object(mqa, "is_batch_invariant_mode_enabled", return_value=False),
                patch.object(mqa, "HAS_TILELANG", True),
                patch.object(mqa, "triton_qsa_mqa_decode_uniform") as mock_triton,
                patch.object(
                    mqa, "tilelang_qsa_mqa_decode", return_value=torch.empty(0)
                ) as mock_tl,
            ):
                q_mqa = torch.empty((128, 32, 128), dtype=torch.bfloat16, device=device)
                k_mqa = torch.empty((2, 64, 128), dtype=torch.bfloat16, device=device)
                pt = torch.zeros((32, 2), dtype=torch.int32, device=device)
                lens = torch.full((128,), 64, dtype=torch.int32, device=device)
                mqa.qsa_mqa_decode(q_mqa, k_mqa, pt, lens, 128, rows_per_request=4)
                mock_triton.assert_not_called()
                mock_tl.assert_called_once()
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=False),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_fp8, k_fp8))

    def test_rejects_invalid_shapes_head_dim_gqa_and_alignment(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            # Non-power-of-two head_dim (and < 32) must be rejected.
            for bad_dim in (16, 48, 96, 192):
                q_bad = torch.empty(
                    (128, 16, bad_dim), dtype=torch.bfloat16, device=device
                )
                kv_bad = torch.empty(
                    (64, 2, bad_dim), dtype=torch.float8_e4m3fn, device=device
                )
                self.assertFalse(
                    fp8_decode.is_qsa_fp8_decode_supported(q_bad, kv_bad, kv_bad)
                )

            q = torch.empty((128, 16, 256), dtype=torch.bfloat16, device=device)
            k = torch.empty((64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
            v_wrong_slots = torch.empty(
                (32, 2, 256), dtype=torch.float8_e4m3fn, device=device
            )
            v_wrong_heads = torch.empty(
                (64, 4, 256), dtype=torch.float8_e4m3fn, device=device
            )
            v_wrong_dim = torch.empty(
                (64, 2, 128), dtype=torch.float8_e4m3fn, device=device
            )
            self.assertFalse(
                fp8_decode.is_qsa_fp8_decode_supported(q, k, v_wrong_slots)
            )
            self.assertFalse(
                fp8_decode.is_qsa_fp8_decode_supported(q, k, v_wrong_heads)
            )
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k, v_wrong_dim))

            # Mismatched q head_dim and non-3D q.
            q_wrong_dim = torch.empty(
                (128, 16, 128), dtype=torch.bfloat16, device=device
            )
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q_wrong_dim, k, k))
            self.assertFalse(
                fp8_decode.is_qsa_fp8_decode_supported(q.reshape(128, -1), k, k)
            )

            # Non-divisible GQA head counts.
            q_non_div = torch.empty((128, 15, 256), dtype=torch.bfloat16, device=device)
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q_non_div, k, k))

            # Unaligned data_ptr (valid strides but offset by 1 byte).
            raw = torch.empty(
                64 * 2 * 256 + 16, dtype=torch.float8_e4m3fn, device=device
            )
            k_unaligned = raw[1 : 1 + 64 * 2 * 256].view(64, 2, 256)
            self.assertNotEqual(k_unaligned.data_ptr() & 15, 0)
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_unaligned, k))
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k, k_unaligned))

    def test_workspace_fits_checks_heads_dim_and_device(self):
        ws = fp8_decode.QSAFP8DecodeWorkspace(
            max_rows=64,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim=256,
            max_slot_cols=2112,
            device=torch.device("cpu"),
        )
        self.assertTrue(
            ws.fits(
                64,
                2112,
                1,
                num_q_heads=16,
                head_dim=256,
                device=torch.device("cpu"),
            )
        )
        self.assertFalse(
            ws.fits(
                64,
                2112,
                1,
                num_q_heads=8,
                head_dim=256,
                device=torch.device("cpu"),
            )
        )
        self.assertFalse(
            ws.fits(
                64,
                2112,
                1,
                num_q_heads=16,
                head_dim=128,
                device=torch.device("cpu"),
            )
        )
        self.assertFalse(
            ws.fits(
                64,
                2112,
                1,
                num_q_heads=16,
                head_dim=256,
                device=torch.device("cuda:0"),
            )
        )
        self.assertFalse(
            ws.fits(
                65,
                2112,
                1,
                num_q_heads=16,
                head_dim=256,
                device=torch.device("cpu"),
            )
        )
        self.assertFalse(
            ws.fits(
                64,
                2176,
                1,
                num_q_heads=16,
                head_dim=256,
                device=torch.device("cpu"),
            )
        )

    def test_select_decode_config_enables_pdl_for_single_split(self):
        with patch.object(fp8_decode, "_supports_triton_pdl", return_value=True):
            _, _, num_splits, _, _, use_pdl = fp8_decode._select_decode_config(
                base_programs=256, selection_width=2051
            )
            self.assertEqual(num_splits, 1)
            self.assertTrue(use_pdl)
        with patch.object(fp8_decode, "_supports_triton_pdl", return_value=False):
            _, _, num_splits, _, _, use_pdl = fp8_decode._select_decode_config(
                base_programs=512, selection_width=2051
            )
            self.assertGreater(num_splits, 1)
            self.assertFalse(use_pdl)


class TestQSADecodeUniformMQACuda(CustomTestCase):
    """Numerical parity of uniform-batch shared-K MQA decode on Blackwell."""

    def _check_uniform_mqa(self, dtype: torch.dtype, num_reqs: int, dql: int):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(7)
        device = torch.device("cuda")
        page_size = 16
        num_pages_per_req = 16  # 256 compressed blocks = 1024 tokens
        max_model_len = num_pages_per_req * page_size
        total_pages = num_reqs * num_pages_per_req + 8
        head_dim = 128
        num_heads = 4
        padded_heads = 8
        num_rows = num_reqs * dql

        q = torch.zeros(
            (num_rows, padded_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        q[:, :num_heads, :] = (
            torch.randn(
                (num_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.5
        )
        k_cache = (
            torch.randn(
                (total_pages, page_size, 1, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.5
        )
        if dtype == torch.float8_e4m3fn:
            q = q.to(dtype)
            k_cache = k_cache.to(dtype)

        perm = torch.randperm(total_pages, device=device, dtype=torch.int32)
        req_pt = perm[: num_reqs * num_pages_per_req].view(num_reqs, num_pages_per_req)
        page_table = req_pt.repeat_interleave(dql, dim=0).contiguous()

        base_lens = torch.randint(
            20, max_model_len - dql, (num_reqs,), dtype=torch.int32, device=device
        )
        context_lens = (
            base_lens.unsqueeze(1)
            + torch.arange(dql, dtype=torch.int32, device=device).unsqueeze(0)
        ).reshape(-1)

        out = mqa.triton_qsa_mqa_decode_uniform(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            min_scored_len=0,
            rows_per_request=dql,
            num_query_heads=num_heads,
        )
        ref = mqa.torch_qsa_mqa_decode(
            q[:, :num_heads, :],
            k_cache,
            page_table,
            context_lens,
            max_model_len,
        )
        valid_mask = torch.arange(max_model_len, device=device).unsqueeze(
            0
        ) < context_lens.unsqueeze(1)
        diff = (out[valid_mask] - ref[valid_mask]).abs()
        tol = 0.08 if dtype == torch.float8_e4m3fn else 0.05
        self.assertLess(diff.max().item(), tol)
        self.assertTrue(torch.isneginf(out[~valid_mask]).all().item())

    def test_uniform_mqa_bf16_dql4(self):
        self._check_uniform_mqa(torch.bfloat16, num_reqs=8, dql=4)

    def test_uniform_mqa_fp8_dql4(self):
        self._check_uniform_mqa(torch.float8_e4m3fn, num_reqs=16, dql=4)

    def test_uniform_mqa_min_scored_len_512_straddling(self):
        """Verify min_scored_len=512 with a request straddling [512, 512, 512, 513]."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        dql = 4
        page_size = 16
        num_pages_per_req = 36  # 576 compressed blocks (> 512)
        max_model_len = num_pages_per_req * page_size
        num_reqs = 4
        num_rows = num_reqs * dql
        total_pages = num_reqs * num_pages_per_req + 8
        head_dim = 128
        num_heads = 4
        padded_heads = 8
        min_scored_len = 512

        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            torch.manual_seed(17)
            q = torch.zeros(
                (num_rows, padded_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            q[:, :num_heads, :] = (
                torch.randn(
                    (num_rows, num_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            k_cache = (
                torch.randn(
                    (total_pages, page_size, 1, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            if dtype == torch.float8_e4m3fn:
                q = q.to(dtype)
                k_cache = k_cache.to(dtype)

            perm = torch.randperm(total_pages, device=device, dtype=torch.int32)
            req_pt = perm[: num_reqs * num_pages_per_req].view(
                num_reqs, num_pages_per_req
            )
            page_table = req_pt.repeat_interleave(dql, dim=0).contiguous()
            # Req 0 straddles 512 -> 513 (page 32 exists only on row 3).
            # Earlier rows leave page 32+ as -1 to verify last-row page table lookup.
            req_lens = [
                [512, 512, 512, 513],
                [510, 511, 512, 512],
                [513, 514, 515, 516],
                [511, 512, 513, 514],
            ]
            context_lens = torch.tensor(
                req_lens, dtype=torch.int32, device=device
            ).reshape(-1)
            page_table[0:3, 32:] = -1
            page_table[12:14, 32:] = -1

            out = mqa.triton_qsa_mqa_decode_uniform(
                q,
                k_cache,
                page_table,
                context_lens,
                max_model_len,
                min_scored_len=min_scored_len,
                rows_per_request=dql,
                num_query_heads=num_heads,
            )
            ref = mqa.torch_qsa_mqa_decode(
                q[:, :num_heads, :],
                k_cache,
                page_table,
                context_lens,
                max_model_len,
            )
            tol = 0.08 if dtype == torch.float8_e4m3fn else 0.05
            for r in range(num_rows):
                length = int(context_lens[r].item())
                if length > min_scored_len:
                    diff = (out[r, :length] - ref[r, :length]).abs()
                    self.assertTrue(torch.isfinite(out[r, :length]).all().item())
                    self.assertLess(diff.max().item(), tol)

    def test_uniform_mqa_input_validation(self):
        q = torch.zeros((4, 8, 64), dtype=torch.bfloat16)
        k_cache = torch.zeros((4, 16, 1, 64), dtype=torch.bfloat16)
        page_table = torch.zeros((4, 2), dtype=torch.int32)
        context_lens = torch.ones((4,), dtype=torch.int32)
        with self.assertRaises(ValueError):
            mqa.triton_qsa_mqa_decode_uniform(
                q, k_cache, page_table, context_lens, 32, rows_per_request=0
            )
        with self.assertRaises(ValueError):
            mqa.triton_qsa_mqa_decode_uniform(
                q,
                k_cache,
                page_table,
                context_lens,
                32,
                rows_per_request=2,
                num_query_heads=0,
            )
        with self.assertRaises(ValueError):
            mqa.triton_qsa_mqa_decode_uniform(
                q,
                k_cache,
                page_table,
                context_lens,
                32,
                rows_per_request=2,
                num_query_heads=9,
            )


class TestQSASparseFP8DecodeCuda(CustomTestCase):
    """Parity, edge-case, and CUDA-graph tests for Blackwell FP8 sparse decode."""

    def _run_fp8_decode_parity(
        self,
        num_rows: int,
        is_block_indices: bool,
        *,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        device = _require_sm100_fp8_decode(self)

        torch.manual_seed(123 + num_rows)
        num_q_heads = 16
        num_kv_heads = 2
        head_dim = 256
        compress_ratio = 4
        block_topk = 512
        token_topk = block_topk * compress_ratio
        scale = 1.0 / math.sqrt(head_dim)

        num_reqs = max(1, num_rows // 4)
        max_seq_len = 3072
        total_slots = num_reqs * max_seq_len + 128

        k_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        v_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        q = (
            torch.randn(
                (num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.5
        )

        # Shuffled physical slot mapping.
        perm = torch.randperm(total_slots, device=device, dtype=torch.int32)
        req_to_token = perm[: num_reqs * max_seq_len].view(num_reqs, max_seq_len)
        row_req = (
            torch.arange(num_rows, dtype=torch.int32, device=device) % num_reqs
        ).contiguous()
        seq_lens = torch.randint(
            13, max_seq_len, (num_rows,), dtype=torch.int32, device=device
        )
        query_pos = seq_lens - 1

        block_indices = torch.full(
            (num_rows, block_topk), -1, dtype=torch.int32, device=device
        )
        for r in range(num_rows):
            n_full = (int(query_pos[r]) + 1) // compress_ratio
            if n_full > 0:
                take = min(n_full, block_topk)
                sel = (
                    torch.arange(n_full, dtype=torch.int32, device=device)
                    if n_full <= block_topk
                    else torch.randperm(n_full, device=device)[:take].to(torch.int32)
                )
                block_indices[r, :take] = sel

        expanded = expand_qsa_block_indices(
            block_indices, query_pos, seq_lens, compress_ratio, token_topk
        )
        ws = fp8_decode.QSAFP8DecodeWorkspace(
            max_rows=num_rows,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_slot_cols=((token_topk + compress_ratio - 1 + 63) // 64) * 64,
            device=device,
        )
        out = fp8_decode.qsa_sparse_fp8_decode_sm100(
            q,
            k_buf,
            v_buf,
            req_to_token,
            row_req,
            block_indices if is_block_indices else expanded,
            seq_lens,
            scale,
            is_block_indices=is_block_indices,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            query_positions=query_pos if is_block_indices else None,
            k_scale=k_scale,
            v_scale=v_scale,
            workspace=ws,
        )
        self.assertTrue(out.is_contiguous())
        self.assertTrue(torch.isfinite(out).all().item())

        # Reference on subset of rows to keep test fast.
        check_rows = min(num_rows, 8)
        slots_ref = torch.full(
            (check_rows, expanded.shape[1]), -1, dtype=torch.int32, device=device
        )
        for r in range(check_rows):
            toks = expanded[r]
            valid = (toks >= 0) & (toks < seq_lens[r])
            slots_ref[r, valid] = req_to_token[row_req[r].long(), toks[valid].long()]

        k_ref = k_buf.float() * k_scale
        v_ref = v_buf.float() * v_scale
        q_quant_bf16 = q[:check_rows].to(torch.float8_e4m3fn).to(torch.bfloat16)
        ref_fp8_q = qsa_sparse_attention_reference(
            q_quant_bf16, k_ref, v_ref, slots_ref, scale
        )
        v_mult = max(abs(v_scale), 1.0)
        diff = (out[:check_rows].float() - ref_fp8_q.float()).abs()
        self.assertLess(diff.max().item(), 0.03 * v_mult)
        self.assertLess(diff.mean().item(), 0.005 * v_mult)

        # End-to-end BF16-Q reference comparison: allows realistic E4M3 Q
        # quantization error (3 mantissa bits -> up to ~6.25% per-element Q step).
        ref_bf16_q = qsa_sparse_attention_reference(
            q[:check_rows], k_ref, v_ref, slots_ref, scale
        )
        bf16_diff = (out[:check_rows].float() - ref_bf16_q.float()).abs()
        self.assertLess(bf16_diff.max().item(), 0.08 * v_mult)
        self.assertLess(bf16_diff.mean().item(), 0.015 * v_mult)

    def test_parity_splitk_64_tiny_batch_blocks(self):
        self._run_fp8_decode_parity(num_rows=4, is_block_indices=True)

    def test_parity_single_pass_128_expanded(self):
        self._run_fp8_decode_parity(num_rows=128, is_block_indices=False)

    def test_parity_splitk_2_full_c64_mtp4_blocks(self):
        self._run_fp8_decode_parity(num_rows=256, is_block_indices=True)

    def test_parity_non_unit_kv_scales(self):
        self._run_fp8_decode_parity(
            num_rows=4, is_block_indices=True, k_scale=0.35, v_scale=2.25
        )
        self._run_fp8_decode_parity(
            num_rows=128, is_block_indices=False, k_scale=0.35, v_scale=2.25
        )

    def test_empty_rows_all_neg_one_and_zero_selection_width(self):
        device = _require_sm100_fp8_decode(self)
        num_q_heads, num_kv_heads, head_dim = 16, 2, 256
        scale = 1.0 / math.sqrt(head_dim)
        total_slots = 64
        k_buf = torch.randn(
            (total_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        v_buf = torch.randn(
            (total_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        req_to_token = torch.arange(total_slots, dtype=torch.int32, device=device).view(
            1, total_slots
        )

        # selection_width == 0 with non-contiguous q returns contiguous zeros.
        q_noncontig = torch.randn(
            (num_q_heads, 4, head_dim), dtype=torch.bfloat16, device=device
        ).transpose(0, 1)
        self.assertFalse(q_noncontig.is_contiguous())
        row_req_4 = torch.zeros((4,), dtype=torch.int32, device=device)
        seq_lens_4 = torch.full((4,), 16, dtype=torch.int32, device=device)
        empty_idx = torch.empty((4, 0), dtype=torch.int32, device=device)
        out_zero_w = fp8_decode.qsa_sparse_fp8_decode_sm100(
            q_noncontig,
            k_buf,
            v_buf,
            req_to_token,
            row_req_4,
            empty_idx,
            seq_lens_4,
            scale,
            is_block_indices=False,
        )
        self.assertEqual(out_zero_w.shape, q_noncontig.shape)
        self.assertTrue(out_zero_w.is_contiguous())
        self.assertTrue(torch.equal(out_zero_w, torch.zeros_like(out_zero_w)))

        # num_rows == 0 returns empty tensor cleanly.
        q_zero_r = torch.empty(
            (0, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        out_zero_r = fp8_decode.qsa_sparse_fp8_decode_sm100(
            q_zero_r,
            k_buf,
            v_buf,
            req_to_token,
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0, 64), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            scale,
            is_block_indices=False,
        )
        self.assertEqual(out_zero_r.shape, (0, num_q_heads, head_dim))

        # All -1 rows in both split-K (4 rows) and single-pass (128 rows).
        for num_rows in (4, 128):
            q = torch.randn(
                (num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            row_req = torch.zeros((num_rows,), dtype=torch.int32, device=device)
            seq_zero = torch.zeros((num_rows,), dtype=torch.int32, device=device)
            pos_neg = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
            blk_neg = torch.full((num_rows, 512), -1, dtype=torch.int32, device=device)
            out_blk = fp8_decode.qsa_sparse_fp8_decode_sm100(
                q,
                k_buf,
                v_buf,
                req_to_token,
                row_req,
                blk_neg,
                seq_zero,
                scale,
                is_block_indices=True,
                compress_ratio=4,
                token_topk=2048,
                query_positions=pos_neg,
            )
            self.assertTrue(torch.equal(out_blk, torch.zeros_like(out_blk)))

            tok_neg = torch.full((num_rows, 64), -1, dtype=torch.int32, device=device)
            seq_pos = torch.full((num_rows,), 16, dtype=torch.int32, device=device)
            out_tok = fp8_decode.qsa_sparse_fp8_decode_sm100(
                q,
                k_buf,
                v_buf,
                req_to_token,
                row_req,
                tok_neg,
                seq_pos,
                scale,
                is_block_indices=False,
            )
            self.assertTrue(torch.equal(out_tok, torch.zeros_like(out_tok)))

    def test_tail_only_seq_len_lt_4_no_full_blocks(self):
        """seq_len in {1, 2, 3} has 0 full compressed blocks (tail tokens only)."""
        device = _require_sm100_fp8_decode(self)
        torch.manual_seed(314)
        num_q_heads, num_kv_heads, head_dim = 16, 2, 256
        compress_ratio, block_topk, token_topk = 4, 512, 2048
        scale = 1.0 / math.sqrt(head_dim)
        total_slots = 64
        k_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        v_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        req_to_token = (
            torch.randperm(total_slots, dtype=torch.int32, device=device)
            .view(4, 16)
            .contiguous()
        )

        for num_rows in (4, 128):
            q = (
                torch.randn(
                    (num_rows, num_q_heads, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                * 0.5
            )
            row_req = (
                torch.arange(num_rows, dtype=torch.int32, device=device) % 4
            ).contiguous()
            seq_lens = (
                (torch.arange(num_rows, dtype=torch.int32, device=device) % 3) + 1
            ).contiguous()
            query_pos = seq_lens - 1
            blk_idx = torch.full(
                (num_rows, block_topk), -1, dtype=torch.int32, device=device
            )
            out = fp8_decode.qsa_sparse_fp8_decode_sm100(
                q,
                k_buf,
                v_buf,
                req_to_token,
                row_req,
                blk_idx,
                seq_lens,
                scale,
                is_block_indices=True,
                compress_ratio=compress_ratio,
                token_topk=token_topk,
                query_positions=query_pos,
            )
            self.assertTrue(torch.isfinite(out).all().item())
            check_rows = min(num_rows, 8)
            slots_ref = torch.full(
                (check_rows, 3), -1, dtype=torch.int32, device=device
            )
            for r in range(check_rows):
                L = int(seq_lens[r].item())
                slots_ref[r, :L] = req_to_token[row_req[r].long(), :L]
            ref = qsa_sparse_attention_reference(
                q[:check_rows].to(torch.float8_e4m3fn).to(torch.bfloat16),
                k_buf.to(torch.bfloat16),
                v_buf.to(torch.bfloat16),
                slots_ref,
                scale,
            )
            diff = (out[:check_rows].float() - ref.float()).abs()
            self.assertLess(diff.max().item(), 0.03)
            self.assertLess(diff.mean().item(), 0.005)

    def test_cuda_graph_capture_and_replay(self):
        device = _require_sm100_fp8_decode(self)

        torch.manual_seed(99)
        num_rows = 64
        num_q_heads, num_kv_heads, head_dim = 16, 2, 256
        block_topk, compress_ratio, token_topk = 512, 4, 2048
        scale = 1.0 / math.sqrt(head_dim)
        total_slots = 4096

        k_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.4
        ).to(torch.float8_e4m3fn)
        v_buf = (
            torch.randn(
                (total_slots, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.4
        ).to(torch.float8_e4m3fn)
        req_to_token = (
            torch.arange(total_slots, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(16, total_slots)
            .contiguous()
        )
        row_req = torch.arange(num_rows, dtype=torch.int32, device=device) // 4
        q = (
            torch.randn(
                (num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
            )
            * 0.4
        )
        seq_lens = torch.full((num_rows,), 2500, dtype=torch.int32, device=device)
        pos = seq_lens - 1
        blk_idx = (
            torch.arange(block_topk, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .repeat(num_rows, 1)
        )

        ws = fp8_decode.QSAFP8DecodeWorkspace(
            max_rows=num_rows,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_slot_cols=2112,
            device=device,
        )
        # Warmup outside graph capture.
        _ = fp8_decode.qsa_sparse_fp8_decode_sm100(
            q,
            k_buf,
            v_buf,
            req_to_token,
            row_req,
            blk_idx,
            seq_lens,
            scale,
            is_block_indices=True,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            query_positions=pos,
            workspace=ws,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = fp8_decode.qsa_sparse_fp8_decode_sm100(
                q,
                k_buf,
                v_buf,
                req_to_token,
                row_req,
                blk_idx,
                seq_lens,
                scale,
                is_block_indices=True,
                compress_ratio=compress_ratio,
                token_topk=token_topk,
                query_positions=pos,
                workspace=ws,
            )

        # Mutate inputs in-place and replay.
        q.normal_(0.0, 0.5)
        seq_lens.fill_(1027)
        pos.copy_(seq_lens - 1)
        blk_idx.fill_(-1)
        blk_idx[:, :256] = torch.arange(256, dtype=torch.int32, device=device)
        g.replay()
        torch.cuda.synchronize()

        eager_out = fp8_decode.qsa_sparse_fp8_decode_sm100(
            q,
            k_buf,
            v_buf,
            req_to_token,
            row_req,
            blk_idx,
            seq_lens,
            scale,
            is_block_indices=True,
            compress_ratio=compress_ratio,
            token_topk=token_topk,
            query_positions=pos,
            workspace=ws,
        )
        self.assertTrue(torch.equal(cg_out, eager_out))


if __name__ == "__main__":
    unittest.main()
