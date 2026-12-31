"""DeepSeek-V4.1 opus sparse attention with the wo_a front end fused in (gfx950): the attention,
the inverse RoPE of its output and the block32 MXFP8 quant for wo_a in one aiter launch, against
opus_v41_sparse_attention followed by the same inverse RoPE and quant. The fused kernel may split the
attention with its own fp32 reduction, and its inverse RoPE need not round like this test's bf16
reference, so its codes may round differently. Also the fallbacks: an aiter without the capability query, and SGLANG_USE_AITER=0."""

import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HEADS, DIM, ROPE, PAGES, PAGE_SIZE, POSITIONS = 64, 512, 64, 64, 64, 4096


def _fused_available() -> bool:
    if not (is_hip() and is_gfx95_supported()):
        return False
    from sglang.kernels.ops.attention.dsv4 import opus_v41_attention_hip as m

    return m.aiter_fused_norm_rope_attn_rope_cast() is not None


@unittest.skipUnless(_fused_available(), "gfx950 with aiter's fused attention + wo_a")
class TestOpusFusedAttentionWoA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.dsv4 import opus_v41_attention_hip as m
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        cls.m = m
        cls.layout = KVLayout
        cls.quant = staticmethod(mxfp8_e4m3_quantize)
        cls.dequant = staticmethod(dequant_mxfp8_to_bf16)
        g = torch.Generator(device="cuda").manual_seed(0)
        cls.swa_cache = cls._cache(g)
        cls.compressed_cache = cls._cache(g)
        angles = torch.rand(POSITIONS, ROPE // 2, generator=g, device="cuda") * 6.3
        cls.freqs = torch.polar(torch.ones_like(angles), angles)
        cls.cos = cls.freqs.real.to(torch.bfloat16).contiguous()
        cls.sin = cls.freqs.imag.to(torch.bfloat16).contiguous()
        cls.sink = torch.randn(HEADS, generator=g, device="cuda")

    @classmethod
    def _cache(cls, g):
        """An MXFP8 interleaved cache of finite rows: e4m3 codes of a bf16 normal and
        ue8m0 scales near 1."""
        bpt = cls.layout.V41_NEW.bytes_per_token
        cache = torch.zeros(PAGES, PAGE_SIZE, 1, bpt, dtype=torch.uint8, device="cuda")
        values, scales = cls.m._rows(cache)
        values.copy_(torch.randn(values.shape, generator=g, device="cuda"))
        scales.copy_(
            torch.randint(
                122, 130, scales.shape, generator=g, device="cuda", dtype=torch.uint8
            )
        )
        return cache

    def _lists(self, n, width, g):
        idx = torch.randint(
            0, PAGES * PAGE_SIZE, (n, width), generator=g, device="cuda"
        ).to(torch.int32)
        length = torch.randint(
            1, width + 1, (n,), generator=g, device="cuda", dtype=torch.int32
        )
        return idx, length

    def _inverse_rope(self, o, positions):
        """o's trailing ROPE features rotated back by the bf16 (cos, sin) of positions."""
        head, tail = o[..., :-ROPE].float(), o[..., -ROPE:].float()
        x0, x1 = tail[..., 0::2], tail[..., 1::2]
        c = self.cos[positions].float()[:, None, :]
        s = self.sin[positions].float()[:, None, :]
        rotated = torch.stack((x0 * c + x1 * s, x1 * c - x0 * s), dim=-1).flatten(-2)
        return torch.cat((head, rotated), dim=-1).to(torch.bfloat16)

    def _check(self, n, with_compressed, q_is_rotated):
        g = torch.Generator(device="cuda").manual_seed(n)
        q = (torch.randn(n, HEADS, DIM, generator=g, device="cuda") * 0.5).to(
            torch.bfloat16
        )
        positions = torch.randint(0, POSITIONS, (n,), generator=g, device="cuda")
        swa = self._lists(n, 128, g)
        extra = (
            (self.compressed_cache, *self._lists(n, 512, g))
            if with_compressed
            else (None, None, None)
        )
        scale = DIM**-0.5
        rope = (
            None
            if q_is_rotated
            else (torch.view_as_real(self.freqs).flatten(-2), positions)
        )
        o = self.m.opus_v41_sparse_attention(
            q, self.swa_cache, *swa, self.sink, scale, *extra, q_rope_freqs=rope
        )
        ref = self._inverse_rope(o, positions).reshape(n * HEADS // 8, 8 * DIM)
        ref_codes, ref_scales = self.quant(ref)
        codes, scales = self.m.opus_v41_fused_attention_rope_cast(
            q,
            self.swa_cache,
            *swa,
            self.sink,
            scale,
            self.cos,
            self.sin,
            positions,
            *extra,
            q_is_rotated=q_is_rotated,
        )
        self.assertEqual(codes.shape, (n, HEADS // 8, 8 * DIM))
        self.assertEqual(scales.shape, (n, HEADS // 8, 8 * DIM // 32))
        got = self.dequant(codes.reshape(ref.shape), scales.reshape(ref_scales.shape))
        want = self.dequant(ref_codes, ref_scales)
        err = ((got.float() - want.float()).norm() / want.float().norm()).item()
        same_scales = (scales.reshape(ref_scales.shape) == ref_scales).float().mean()
        self.assertLess(err, 2e-2, f"relative error {err:.2e}")
        self.assertGreater(same_scales.item(), 0.995)

    def test_matches_attention_then_wo_a_quant(self):
        # 24 / 126 / 150 / 512 rows span the AgentX decode and verify batches of a DP rank;
        # 16384 is a full prefill chunk
        for n in (24, 126, 150, 512, 16384):
            for with_compressed in (True, False):
                with self.subTest(rows=n, compressed=with_compressed):
                    self._check(n, with_compressed, q_is_rotated=True)

    def test_query_rope_in_the_kernel(self):
        # a decode batch, and a full prefill chunk
        for n in (150, 16384):
            for with_compressed in (True, False):
                with self.subTest(rows=n, compressed=with_compressed):
                    self._check(n, with_compressed, q_is_rotated=False)

    def test_gate(self):
        q = torch.zeros(4, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
        fp4 = torch.zeros(
            1,
            PAGE_SIZE,
            1,
            self.layout.V41_FP4_NEW.bytes_per_token,
            dtype=torch.uint8,
            device="cuda",
        )
        supported = self.m.opus_v41_fused_attention_supported
        self.assertTrue(supported(q, self.swa_cache, self.compressed_cache))
        self.assertTrue(supported(q, self.swa_cache, None))
        self.assertFalse(supported(q, fp4, None))
        self.assertFalse(supported(q, self.swa_cache, fp4))
        self.assertFalse(supported(q.float(), self.swa_cache, None))
        self.assertFalse(supported(q[..., :256], self.swa_cache, None))

    def test_no_rows(self):
        q = torch.zeros(0, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
        idx = torch.zeros(0, 128, dtype=torch.int32, device="cuda")
        length = torch.zeros(0, dtype=torch.int32, device="cuda")
        empty = torch.zeros(0, dtype=torch.long, device="cuda")
        codes, scales = self.m.opus_v41_fused_attention_rope_cast(
            q,
            self.swa_cache,
            idx,
            length,
            self.sink,
            DIM**-0.5,
            self.cos,
            self.sin,
            empty,
        )
        self.assertEqual(codes.shape, (0, HEADS // 8, 8 * DIM))
        self.assertEqual(scales.shape, (0, HEADS // 8, 8 * DIM // 32))


@unittest.skipUnless(is_hip(), "ROCm")
class TestFusedAttentionWoAFallback(CustomTestCase):
    def test_aiter_with_the_kernel_but_no_capability_query(self):
        """An aiter that ships fused_norm_rope_attn_rope_cast without
        is_fused_norm_rope_attn_rope_cast_supported keeps the separate launches."""
        from sglang.kernels.ops.attention.dsv4 import opus_v41_attention_hip as m
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

        older = types.ModuleType("aiter.ops.fused_norm_rope_attn_rope_cast")
        older.fused_norm_rope_attn_rope_cast = object()
        m.aiter_fused_norm_rope_attn_rope_cast.cache_clear()
        self.addCleanup(m.aiter_fused_norm_rope_attn_rope_cast.cache_clear)
        q = torch.zeros(4, HEADS, DIM, dtype=torch.bfloat16)
        cache = torch.zeros(
            1, PAGE_SIZE, 1, KVLayout.V41_NEW.bytes_per_token, dtype=torch.uint8
        )
        with mock.patch.dict(sys.modules, {older.__name__: older}):
            self.assertIsNone(m.aiter_fused_norm_rope_attn_rope_cast())
            self.assertFalse(m.opus_v41_fused_attention_supported(q, cache, None))

    def test_forward_modes(self):
        """Without the slow large-row build, decode, verify and plain prefill take the
        fusion at any row count. With it, only decode and verify up to 768 rows do."""
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4 as m

        decode = {ForwardMode.DECODE, ForwardMode.TARGET_VERIFY}
        layer = types.SimpleNamespace(
            wo_a_fp8=True, _fused_attn_wo_a_ok=True, freqs_cis=None
        )
        for any_rows, rows, expected in (
            (True, 768, decode | {ForwardMode.EXTEND}),
            (True, 16384, decode | {ForwardMode.EXTEND}),
            (False, 768, decode),
            (False, 769, set()),
        ):
            positions = torch.zeros(rows, dtype=torch.long)
            with mock.patch.multiple(
                m,
                _FUSED_ATTN_WO_A_ANY_ROWS=any_rows,
                _wo_a_fp8_mxscale_fused_invrope=object(),
                _freqs_cis_to_cos_sin=lambda *_: (None, None),
            ):
                for mode in ForwardMode:
                    with self.subTest(mode=mode.name, any_rows=any_rows, rows=rows):
                        rope = m.MQALayer._fused_attn_wo_a_rope(
                            layer,
                            positions,
                            types.SimpleNamespace(forward_mode=mode),
                            None,
                        )
                        self.assertEqual(rope is not None, mode in expected)

    @unittest.skipUnless(is_gfx95_supported(), "gfx950")
    def test_aiter_off_keeps_the_separate_front_end(self):
        """SGLANG_USE_AITER=0 turns the fusion off, as it does the other aiter paths."""
        code = (
            "from sglang.srt.models import deepseek_v4 as m; print(m._FUSED_ATTN_WO_A)"
        )
        for use_aiter, expected in (("0", "False"), ("1", "True")):
            with self.subTest(SGLANG_USE_AITER=use_aiter):
                out = subprocess.run(
                    [sys.executable, "-c", code],
                    env={**os.environ, "SGLANG_USE_AITER": use_aiter},
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(out.stdout.strip().splitlines()[-1], expected)


if __name__ == "__main__":
    unittest.main()
