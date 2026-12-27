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
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDSV4C4MergedWkvGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def _check_strides(self, ctx, plan, rows, mask=None):
        merged = torch.randn(rows, 2560, dtype=torch.float32, device=self.device)
        for scores in merged.split((2048, 512), dim=-1):
            dim = scores.size(1) // 4
            self.assertFalse(scores.is_contiguous())
            ape = torch.randn(8, dim, dtype=torch.float32, device=self.device)
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dim=dim, dtype=dtype, decode=mask is not None):
                    buf = torch.randn(
                        ctx.num_pages, 4, 4 * dim, dtype=dtype, device=self.device
                    )
                    ref_buf = buf.clone()
                    kwargs = dict(ape=ape, plan=plan, head_dim=dim, compress_ratio=4)
                    expected = compress_forward(
                        kv_score_buffer=ref_buf,
                        kv_score_input=scores.contiguous(),
                        **kwargs,
                    )
                    actual = compress_forward(
                        kv_score_buffer=buf, kv_score_input=scores, **kwargs
                    )
                    if mask is not None:
                        actual, expected = actual[mask], expected[mask]
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(buf, ref_buf))

    def test_strided_prefill_and_decode(self):
        pairs = [(37, 37), (20, 19), (14, 12), (28, 23), (58, 45), (164, 100)]
        lengths, extends, total = to_seq_extend(pairs)
        ctx = make_legacy_context(bs=len(pairs), compress_ratio=4, head_dim=512)
        self._check_strides(ctx, ctx.make_prefill_plan(lengths, extends, total), total)

        seq = torch.tensor([1, 3, 4, 5, 8, 12, 16, 64], device=self.device)
        ctx = make_legacy_context(bs=len(seq), compress_ratio=4, head_dim=512)
        self._check_strides(ctx, ctx.make_decode_plan(seq), len(seq), mask=seq % 4 == 0)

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

        new_core = torch.randn_like(w_core_orig)
        new_idx = torch.randn_like(w_idx_orig)
        default_weight_loader(w_core, new_core)
        default_weight_loader(w_idx, new_idx)
        self.assertTrue(torch.equal(merged[:2048], new_core))
        self.assertTrue(torch.equal(merged[2048:], new_idx))

        w_core.data = torch.randn_like(w_core_orig)
        self.assertFalse(_is_merged_c4_wkv_gate_valid(merged, w_core, w_idx))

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
        num_pages = (M // 4 + page_size - 1) // page_size
        freqs_cis = torch.polar(
            torch.ones(2048, 32, dtype=torch.float32, device=self.device),
            torch.linspace(
                0, 10, 2048 * 32, dtype=torch.float32, device=self.device
            ).view(2048, 32),
        )

        def compress(scores, ape, page_bytes):
            dim = ape.size(1)
            buf = torch.zeros(
                ctx.num_pages, 4, 4 * dim, dtype=torch.float32, device=self.device
            )
            cache = torch.zeros(
                num_pages, page_bytes, dtype=torch.uint8, device=self.device
            )
            result = compress_forward(
                kv_score_buffer=buf,
                kv_score_input=scores,
                ape=ape,
                plan=plan_p,
                head_dim=dim,
                compress_ratio=4,
            )
            compress_norm_rope_store(
                result,
                plan_p,
                norm_weight=torch.ones(dim, dtype=torch.bfloat16, device=self.device),
                norm_eps=1e-6,
                freq_cis=freqs_cis,
                out_loc=out_loc,
                kvcache=cache,
                page_size=page_size,
                layout=KVLayout.V4,
            )
            return result, buf, cache

        scores = linear_bf16_fp32(x, merged)
        for weight, view, dim, page_bytes in (
            (w_idx, scores[:, 2048:], 128, 8448),
            (w_core, scores[:, :2048], 512, 37440),
        ):
            with self.subTest(dim=dim):
                ape = torch.randn(8, dim, dtype=torch.float32, device=self.device)
                ref, ref_buf, ref_cache = compress(
                    linear_bf16_fp32(x, weight), ape, page_bytes
                )
                actual, buf, cache = compress(view, ape, page_bytes)
                torch.testing.assert_close(actual, ref, atol=1e-3, rtol=1e-3)
                torch.testing.assert_close(buf, ref_buf, atol=1e-3, rtol=1e-3)
                self.assertGreater((cache == ref_cache).float().mean().item(), 0.999)


if __name__ == "__main__":
    unittest.main()
