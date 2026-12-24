"""GPU unit tests for merged DeepSeek-V4 C4 compressor wkv_gate projection."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import (
    compress_forward,
    compress_norm_rope_store,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_v4 import (
    _is_merged_c4_wkv_gate_valid,
    _pack_merged_c4_wkv_gate,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import make_legacy_context, to_seq_extend

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV4C4MergedWkvGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_strided_compress_forward_bit_exact_prefill_and_decode(self):
        for buf_dtype in (torch.float32, torch.bfloat16):
            pairs = [(37, 37), (20, 19), (14, 12), (28, 23), (58, 45), (164, 100)]
            seq_lens_cpu, extend_lens_cpu, total_q = to_seq_extend(pairs)
            ctx = make_legacy_context(bs=len(pairs), compress_ratio=4, head_dim=512)
            plan_p = ctx.make_prefill_plan(seq_lens_cpu, extend_lens_cpu, total_q)
            merged = torch.randn(total_q, 2560, dtype=torch.float32, device=self.device)

            for head_dim, sl in ((512, slice(0, 2048)), (128, slice(2048, 2560))):
                buf_ref = torch.randn(
                    ctx.num_pages, 4, 4 * head_dim, dtype=buf_dtype, device=self.device
                )
                buf_str = buf_ref.clone()
                ape = torch.randn(8, head_dim, dtype=torch.float32, device=self.device)
                kv_strided = merged[:, sl]
                self.assertFalse(kv_strided.is_contiguous())
                out_ref = compress_forward(
                    kv_score_buffer=buf_ref,
                    kv_score_input=kv_strided.contiguous(),
                    ape=ape,
                    plan=plan_p,
                    head_dim=head_dim,
                    compress_ratio=4,
                )
                out_str = compress_forward(
                    kv_score_buffer=buf_str,
                    kv_score_input=kv_strided,
                    ape=ape,
                    plan=plan_p,
                    head_dim=head_dim,
                    compress_ratio=4,
                )
                self.assertTrue(torch.equal(out_ref, out_str))
                self.assertTrue(torch.equal(buf_ref, buf_str))

            dec_seqs = [1, 3, 4, 5, 8, 12, 16, 64]
            ctx_d = make_legacy_context(
                bs=len(dec_seqs), compress_ratio=4, head_dim=512
            )
            plan_d = ctx_d.make_decode_plan(
                torch.tensor(dec_seqs, dtype=torch.int64, device=self.device)
            )
            merged_d = torch.randn(
                len(dec_seqs), 2560, dtype=torch.float32, device=self.device
            )
            mask = torch.tensor([s % 4 == 0 for s in dec_seqs], device=self.device)
            for head_dim, sl in ((512, slice(0, 2048)), (128, slice(2048, 2560))):
                buf_ref = torch.randn(
                    ctx_d.num_pages,
                    4,
                    4 * head_dim,
                    dtype=buf_dtype,
                    device=self.device,
                )
                buf_str = buf_ref.clone()
                ape = torch.randn(8, head_dim, dtype=torch.float32, device=self.device)
                kv_strided = merged_d[:, sl]
                out_ref = compress_forward(
                    kv_score_buffer=buf_ref,
                    kv_score_input=kv_strided.contiguous(),
                    ape=ape,
                    plan=plan_d,
                    head_dim=head_dim,
                    compress_ratio=4,
                )
                out_str = compress_forward(
                    kv_score_buffer=buf_str,
                    kv_score_input=kv_strided,
                    ape=ape,
                    plan=plan_d,
                    head_dim=head_dim,
                    compress_ratio=4,
                )
                self.assertTrue(torch.equal(out_ref[mask], out_str[mask]))
                self.assertTrue(torch.equal(buf_ref, buf_str))

    def test_merged_cache_aliasing_online_update_and_fallbacks(self):
        w_core = torch.nn.Parameter(
            torch.randn(2048, 512, dtype=torch.bfloat16, device=self.device) * 0.02,
            requires_grad=False,
        )
        w_idx = torch.nn.Parameter(
            torch.randn(512, 512, dtype=torch.bfloat16, device=self.device) * 0.02,
            requires_grad=False,
        )
        w_core_orig = w_core.data.clone()
        w_idx_orig = w_idx.data.clone()

        merged = _pack_merged_c4_wkv_gate(w_core, w_idx)
        self.assertIsNotNone(merged)
        self.assertEqual(tuple(merged.shape), (2560, 512))
        self.assertTrue(torch.equal(w_core.data, w_core_orig))
        self.assertTrue(torch.equal(w_idx.data, w_idx_orig))
        self.assertTrue(_is_merged_c4_wkv_gate_valid(merged, w_core, w_idx))

        # Re-packing keeps the exact same storage pointer (CUDA Graph safe).
        merged2 = _pack_merged_c4_wkv_gate(w_core, w_idx, existing=merged)
        self.assertIs(merged2, merged)

        # Online in-place weight update propagates into the merged buffer automatically.
        new_core = torch.randn_like(w_core_orig)
        new_idx = torch.randn_like(w_idx_orig)
        default_weight_loader(w_core, new_core)
        default_weight_loader(w_idx, new_idx)
        self.assertTrue(torch.equal(merged[:2048], new_core))
        self.assertTrue(torch.equal(merged[2048:], new_idx))

        # Replacing parameter storage without re-packing invalidates the cache safely.
        w_core.data = torch.randn_like(w_core_orig)
        self.assertFalse(_is_merged_c4_wkv_gate_valid(merged, w_core, w_idx))

        # Non-BF16 / mismatched hidden size inputs decline packing cleanly.
        self.assertIsNone(
            _pack_merged_c4_wkv_gate(
                torch.randn(2048, 512, dtype=torch.float16, device=self.device), w_idx
            )
        )
        self.assertIsNone(
            _pack_merged_c4_wkv_gate(
                torch.randn(2048, 256, dtype=torch.bfloat16, device=self.device), w_idx
            )
        )

    def test_merged_gemm_and_tail_kernels_parity(self):
        K, M = 7168, 512
        w_core = torch.nn.Parameter(
            torch.randn(2048, K, dtype=torch.bfloat16, device=self.device) * 0.02,
            requires_grad=False,
        )
        w_idx = torch.nn.Parameter(
            torch.randn(512, K, dtype=torch.bfloat16, device=self.device) * 0.02,
            requires_grad=False,
        )
        merged = _pack_merged_c4_wkv_gate(w_core, w_idx)
        self.assertIsNotNone(merged)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=self.device)

        ctx = make_legacy_context(bs=1, compress_ratio=4, head_dim=512)
        seq_lens_cpu, extend_lens_cpu, total_q = to_seq_extend([(M, M)])
        plan_p = ctx.make_prefill_plan(seq_lens_cpu, extend_lens_cpu, total_q)
        out_loc = torch.arange(M, dtype=torch.int64, device=self.device) // 4
        page_size = 64
        num_pages = (M // 4 + page_size - 1) // page_size + 2
        freqs_cis = torch.polar(
            torch.ones(2048, 32, dtype=torch.float32, device=self.device),
            torch.linspace(
                0, 10, 2048 * 32, dtype=torch.float32, device=self.device
            ).view(2048, 32),
        )

        ape_core = torch.randn(8, 512, dtype=torch.float32, device=self.device)
        ape_idx = torch.randn(8, 128, dtype=torch.float32, device=self.device)
        norm_core = torch.ones(512, dtype=torch.bfloat16, device=self.device)
        norm_idx = torch.ones(128, dtype=torch.bfloat16, device=self.device)

        buf_core_a = torch.zeros(
            ctx.num_pages, 4, 2048, dtype=torch.float32, device=self.device
        )
        buf_idx_a = torch.zeros(
            ctx.num_pages, 4, 512, dtype=torch.float32, device=self.device
        )
        buf_core_b = buf_core_a.clone()
        buf_idx_b = buf_idx_a.clone()

        kv_core_a = torch.zeros(num_pages, 37440, dtype=torch.uint8, device=self.device)
        kv_idx_a = torch.zeros(num_pages, 8448, dtype=torch.uint8, device=self.device)
        kv_core_b = kv_core_a.clone()
        kv_idx_b = kv_idx_a.clone()

        # Split baseline
        s_idx_a = linear_bf16_fp32(x, w_idx)
        c_idx_a = compress_forward(
            kv_score_buffer=buf_idx_a,
            kv_score_input=s_idx_a,
            ape=ape_idx,
            plan=plan_p,
            head_dim=128,
            compress_ratio=4,
        )
        compress_norm_rope_store(
            c_idx_a,
            plan_p,
            norm_weight=norm_idx,
            norm_eps=1e-6,
            freq_cis=freqs_cis,
            out_loc=out_loc,
            kvcache=kv_idx_a,
            page_size=page_size,
            layout=KVLayout.V4,
        )
        s_core_a = linear_bf16_fp32(x, w_core)
        c_core_a = compress_forward(
            kv_score_buffer=buf_core_a,
            kv_score_input=s_core_a,
            ape=ape_core,
            plan=plan_p,
            head_dim=512,
            compress_ratio=4,
        )
        compress_norm_rope_store(
            c_core_a,
            plan_p,
            norm_weight=norm_core,
            norm_eps=1e-6,
            freq_cis=freqs_cis,
            out_loc=out_loc,
            kvcache=kv_core_a,
            page_size=page_size,
            layout=KVLayout.V4,
        )

        # Merged path
        s_all = linear_bf16_fp32(x, merged)
        c_idx_b = compress_forward(
            kv_score_buffer=buf_idx_b,
            kv_score_input=s_all[:, 2048:],
            ape=ape_idx,
            plan=plan_p,
            head_dim=128,
            compress_ratio=4,
        )
        compress_norm_rope_store(
            c_idx_b,
            plan_p,
            norm_weight=norm_idx,
            norm_eps=1e-6,
            freq_cis=freqs_cis,
            out_loc=out_loc,
            kvcache=kv_idx_b,
            page_size=page_size,
            layout=KVLayout.V4,
        )
        c_core_b = compress_forward(
            kv_score_buffer=buf_core_b,
            kv_score_input=s_all[:, :2048],
            ape=ape_core,
            plan=plan_p,
            head_dim=512,
            compress_ratio=4,
        )
        compress_norm_rope_store(
            c_core_b,
            plan_p,
            norm_weight=norm_core,
            norm_eps=1e-6,
            freq_cis=freqs_cis,
            out_loc=out_loc,
            kvcache=kv_core_b,
            page_size=page_size,
            layout=KVLayout.V4,
        )

        torch.testing.assert_close(c_core_b, c_core_a, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(c_idx_b, c_idx_a, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(buf_core_b, buf_core_a, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(buf_idx_b, buf_idx_a, atol=1e-3, rtol=1e-3)
        self.assertGreater((kv_core_a == kv_core_b).float().mean().item(), 0.999)
        self.assertGreater((kv_idx_a == kv_idx_b).float().mean().item(), 0.999)


if __name__ == "__main__":
    unittest.main()
