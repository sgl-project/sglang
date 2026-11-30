"""Unit, numerical parity, and CUDA-graph tests for Blackwell QSA decode optimizations."""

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

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")


class TestQSADecodeFP8Gating(CustomTestCase):
    """Verify hardware, dtype, alignment, and deterministic-mode gating."""

    def test_deterministic_mode_disables_fp8_decode(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        q = torch.randn((4, 16, 256), dtype=torch.bfloat16, device=device)
        k = torch.randn((64, 2, 256), dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        v = torch.randn_like(k.float()).to(torch.float8_e4m3fn)
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=True),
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
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q_small, k_fp8, k_fp8))
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_bf16, k_bf16))
            self.assertTrue(fp8_decode.is_qsa_fp8_decode_supported(q, k_fp8, k_fp8))
        with (
            patch.object(fp8_decode, "is_npu", return_value=False),
            patch.object(fp8_decode, "is_hip", return_value=False),
            patch.object(fp8_decode, "is_sm100_supported", return_value=False),
            patch.object(
                fp8_decode, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            self.assertFalse(fp8_decode.is_qsa_fp8_decode_supported(q, k_fp8, k_fp8))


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
        q[:, :num_heads, :] = torch.randn(
            (num_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device
        ) * 0.5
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


class TestQSASparseFP8DecodeCuda(CustomTestCase):
    """Parity and CUDA-graph replay tests for Blackwell FP8 int16-pair sparse decode."""

    def _run_fp8_decode_parity(self, num_rows: int, is_block_indices: bool):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        q_probe = torch.empty((128, 16, 256), dtype=torch.bfloat16, device=device)
        k_probe = torch.empty((64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
        if not fp8_decode.is_qsa_fp8_decode_supported(q_probe, k_probe, k_probe):
            self.skipTest("SM100/SM103 Blackwell required")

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
            workspace=ws,
        )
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
        q_quant_bf16 = q[:check_rows].to(torch.float8_e4m3fn).to(torch.bfloat16)
        ref = qsa_sparse_attention_reference(
            q_quant_bf16,
            k_buf.to(torch.bfloat16),
            v_buf.to(torch.bfloat16),
            slots_ref,
            scale,
        )
        diff = (out[:check_rows].float() - ref.float()).abs()
        self.assertLess(diff.max().item(), 0.03)
        self.assertLess(diff.mean().item(), 0.005)

    def test_parity_splitk_64_tiny_batch_blocks(self):
        self._run_fp8_decode_parity(num_rows=4, is_block_indices=True)

    def test_parity_single_pass_128_expanded(self):
        self._run_fp8_decode_parity(num_rows=128, is_block_indices=False)

    def test_parity_splitk_2_full_c64_mtp4_blocks(self):
        self._run_fp8_decode_parity(num_rows=256, is_block_indices=True)

    def test_cuda_graph_capture_and_replay(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        q_probe = torch.empty((128, 16, 256), dtype=torch.bfloat16, device=device)
        k_probe = torch.empty((64, 2, 256), dtype=torch.float8_e4m3fn, device=device)
        if not fp8_decode.is_qsa_fp8_decode_supported(q_probe, k_probe, k_probe):
            self.skipTest("SM100/SM103 Blackwell required")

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
        row_req = (torch.arange(num_rows, dtype=torch.int32, device=device) // 4)
        q = torch.randn((num_rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=device) * 0.4
        seq_lens = torch.full((num_rows,), 2500, dtype=torch.int32, device=device)
        pos = seq_lens - 1
        blk_idx = torch.arange(block_topk, dtype=torch.int32, device=device).unsqueeze(0).repeat(num_rows, 1)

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
            q, k_buf, v_buf, req_to_token, row_req, blk_idx, seq_lens, scale,
            is_block_indices=True, compress_ratio=compress_ratio, token_topk=token_topk,
            query_positions=pos, workspace=ws,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out = fp8_decode.qsa_sparse_fp8_decode_sm100(
                q, k_buf, v_buf, req_to_token, row_req, blk_idx, seq_lens, scale,
                is_block_indices=True, compress_ratio=compress_ratio, token_topk=token_topk,
                query_positions=pos, workspace=ws,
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
            q, k_buf, v_buf, req_to_token, row_req, blk_idx, seq_lens, scale,
            is_block_indices=True, compress_ratio=compress_ratio, token_topk=token_topk,
            query_positions=pos, workspace=ws,
        )
        self.assertTrue(torch.equal(cg_out, eager_out))


if __name__ == "__main__":
    unittest.main()
