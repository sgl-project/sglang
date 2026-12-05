"""Numerical stability tests for the ROCm gfx950 split-KV windowed GQA verify kernel."""

import math
import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_gqa_window_hip import (
    _is_gfx950_device,
    verify_gqa_window_hip_fwd,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    BF16_ATOL,
    BF16_RTOL,
)
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    build_verify_gqa_inputs as _build_inputs,
)
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    run_verify_gqa_window_hip,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.cuda.is_available() and _is_gfx950_device(torch.cuda.current_device()),
    "verify_gqa_window_hip requires ROCm gfx950",
)
class TestVerifyGqaWindowNumericsHip(CustomTestCase):
    _run_verify = staticmethod(run_verify_gqa_window_hip)

    def test_out_of_window_and_boundary_nan_in_v_does_not_poison_masked_rows(self):
        """A NaN in V strictly left of the sliding window must not poison any row,
        and a NaN on the straddling boundary must only affect rows that see it."""
        h_q, h_kv, head_dim, rows, swa = 12, 2, 64, 7, 32
        sm_scale = head_dim**-0.5

        q, k, v, kb, vb, qo, kvp, kvi = _build_inputs(
            prefix_lens=[2048],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        vb[int(kvi[2048 - 180].item())] = float("nan")
        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        out = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=swa,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        self.assertTrue(torch.isfinite(ref).all())
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        q2, k2, v2, kb2, vb2, qo2, kvp2, kvi2 = _build_inputs(
            prefix_lens=[128],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        vb2[int(kvi2[128 - swa].item())] = float("nan")
        out2 = torch.full_like(q2, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q2,
                k2,
                v2,
                out2,
                kb2,
                vb2,
                qo2,
                kvp2,
                kvi2,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=swa,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        self.assertTrue(torch.isnan(out2[0]).all())
        self.assertTrue(torch.isfinite(out2[1:]).all())

    def test_large_equal_finite_logits_preserve_unequal_split_and_draft_weights(self):
        """Equal huge logits (2^28) across two unequal prefix splits (64 keys with
        V=1.0 and 1 key with V=3.0) plus draft V=0.0 must preserve exact count weights."""
        h_q, h_kv, head_dim, rows = 12, 2, 64, 4
        q, k, v, kb, vb, qo, kvp, kvi = _build_inputs(
            prefix_lens=[65],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        q.zero_()
        k.zero_()
        kb.zero_()
        q[:, :, 0] = 2.0**14
        k[:, :, 0] = 2.0**14
        kb[:, :, 0] = 2.0**14
        v.zero_()
        vb.fill_(1.0)
        vb[int(kvi[64].item())] = 3.0
        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=1.0,
            sliding_window_size=-1,
            bf16_dot=True,
        )
        out = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        expected = torch.tensor(
            [67.0 / (65 + row_idx) for row_idx in range(1, rows + 1)],
            dtype=torch.bfloat16,
            device="cuda",
        )[:, None, None].expand_as(out)
        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)
        torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0)

    def test_identical_extreme_magnitude_prefix_and_draft_keys_get_equal_weights(self):
        """Prefix, window-boundary, and draft score paths must use the same tl.dot
        K-reduction so identical BF16 keys receive identical logits (exact 0.5 weight)."""
        head_dim = 64
        sm_scale = head_dim**-0.5
        q = torch.ones((1, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k = torch.ones((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k)
        vb = torch.zeros_like(k)
        indptr = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        indices = indptr[:1]
        for large, idx in ((2**25, 0), (2**25, 6), (2**26, 31)):
            with self.subTest(large=large, idx=idx):
                k.fill_(1.0)
                k[:, :, idx] = float(large)
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    k,
                    vb,
                    indptr,
                    indptr,
                    indices,
                    None,
                    True,
                    None,
                    1,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=-1,
                    allow_sliding_window=False,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                torch.testing.assert_close(
                    out, torch.full_like(out, 0.5), atol=0.0, rtol=0.0
                )

        # Also check a straddling window-boundary key against an identical draft key.
        q_w = torch.ones((2, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k_w = torch.ones((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        k_w[:, :, 0] = float(2**25)
        v_w = torch.ones_like(k_w)
        kb_w = torch.ones((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        kb_w[:, :, 0] = float(2**25)
        vb_w = torch.zeros_like(kb_w)
        qo_w = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
        kvp_w = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
        kvi_w = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        out_w = torch.full_like(q_w, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_w,
                k_w,
                v_w,
                out_w,
                kb_w,
                vb_w,
                qo_w,
                kvp_w,
                kvi_w,
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=2,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        # Row 0 sees 2 prefix keys (V=0) + 1 draft key (V=1) -> 1/3; row 1 sees 1+2 -> 2/3.
        expected_w = torch.tensor(
            [1.0 / 3.0, 2.0 / 3.0], dtype=torch.bfloat16, device="cuda"
        )[:, None, None].expand_as(out_w)
        torch.testing.assert_close(out_w, expected_w, atol=0.0, rtol=0.0)

    def test_large_finite_draft_values_avoid_intermediate_fp32_overflow(self):
        """Draft softmax weights and final merge weights must be normalized before
        multiplying by values near 2**127 so finite BF16 inputs never produce inf/NaN."""
        head_dim = 64
        q = torch.ones((2, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v = torch.full_like(k, 2.0**127)
        kb = torch.ones_like(k[:1])
        vb = torch.full_like(kb, 1.0)
        qo = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        kvp = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kvi = kvp[:1]
        for prefix_logit in (8.0, 128.0):
            with self.subTest(prefix_logit=prefix_logit):
                kb.fill_(prefix_logit / head_dim)
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    2,
                    1.0,
                    1.0,
                    sm_scale=1.0,
                    sliding_window_size=-1,
                    bf16_dot=True,
                )
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    2,
                    1.0,
                    1.0,
                    sm_scale=1.0,
                    sliding_window_size=-1,
                    allow_sliding_window=False,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        # Prefix split accumulation: 64 keys with logit 8 and V=0 followed by 2 keys
        # in the next split with logit 0 and V=2**127 must stay finite and match ref.
        q_p = torch.ones((4, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k_p = torch.zeros((4, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v_p = torch.zeros_like(k_p)
        kb_p = torch.zeros((66, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        kb_p[:64] = 8.0 / head_dim
        vb_p = torch.zeros_like(kb_p)
        vb_p[64:] = 2.0**127
        qo_p = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
        kvp_p = torch.tensor([0, 66], dtype=torch.int32, device="cuda")
        kvi_p = torch.arange(66, dtype=torch.int32, device="cuda")
        ref_p = torch.empty_like(q_p)
        extend_attention_fwd(
            q_p,
            k_p,
            v_p,
            ref_p,
            kb_p,
            vb_p,
            qo_p,
            kvp_p,
            kvi_p,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=1.0,
            sliding_window_size=-1,
            bf16_dot=True,
        )
        out_p = torch.full_like(q_p, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_p,
                k_p,
                v_p,
                out_p,
                kb_p,
                vb_p,
                qo_p,
                kvp_p,
                kvi_p,
                None,
                True,
                None,
                4,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        self.assertTrue(torch.isfinite(out_p).all())
        torch.testing.assert_close(out_p, ref_p, atol=BF16_ATOL, rtol=BF16_RTOL)

        # Deferred v_scale on FP8 cache: 64 keys (logit 8, V=0) + 1 key (logit 0,
        # V=448.0) with v_scale=2.0 and 2**120 must stay finite and match reference.
        q_vs = torch.ones((1, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k_vs = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v_vs = torch.zeros_like(k_vs)
        kb_vs = torch.zeros((65, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        kb_vs[:64] = 8.0 / head_dim
        vb_vs = torch.zeros_like(kb_vs)
        vb_vs[64:] = 448.0
        kb_vs_fp8 = kb_vs.to(torch.float8_e4m3fn)
        vb_vs_fp8 = vb_vs.to(torch.float8_e4m3fn)
        qo_1 = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kvp_65 = torch.tensor([0, 65], dtype=torch.int32, device="cuda")
        kvi_65 = torch.arange(65, dtype=torch.int32, device="cuda")
        for vs in (2.0, 2.0**120):
            ref_vs = torch.empty_like(q_vs)
            extend_attention_fwd(
                q_vs,
                k_vs,
                v_vs,
                ref_vs,
                kb_vs_fp8,
                vb_vs_fp8,
                qo_1,
                kvp_65,
                kvi_65,
                None,
                True,
                None,
                1,
                1.0,
                vs,
                sm_scale=1.0,
                sliding_window_size=-1,
                bf16_dot=True,
            )
            out_vs = torch.full_like(q_vs, float("nan"))
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q_vs,
                    k_vs,
                    v_vs,
                    out_vs,
                    kb_vs_fp8,
                    vb_vs_fp8,
                    qo_1,
                    kvp_65,
                    kvi_65,
                    None,
                    True,
                    None,
                    1,
                    1.0,
                    vs,
                    sm_scale=1.0,
                    sliding_window_size=-1,
                    allow_sliding_window=False,
                    bf16_dot=True,
                )
            )
            self.assertTrue(torch.isfinite(out_vs).all())
            torch.testing.assert_close(out_vs, ref_vs, atol=BF16_ATOL, rtol=BF16_RTOL)

        # FP16 small-weight underflow guard: 32 keys (logit 0, V=0) + 32 keys
        # (logit -14, V=65504) must preserve the ~0.053 weighted output instead of 0.
        q_fp16 = torch.ones((1, 12, head_dim), device="cuda", dtype=torch.float16)
        k_fp16 = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.float16)
        v_fp16 = torch.zeros_like(k_fp16)
        kb_fp16 = torch.zeros((64, 2, head_dim), device="cuda", dtype=torch.float16)
        kb_fp16[32:] = -14.0 / head_dim
        vb_fp16 = torch.zeros_like(kb_fp16)
        vb_fp16[32:] = 65504.0
        kvp_64 = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
        kvi_64 = torch.arange(64, dtype=torch.int32, device="cuda")
        ref_fp16 = torch.empty_like(q_fp16)
        extend_attention_fwd(
            q_fp16,
            k_fp16,
            v_fp16,
            ref_fp16,
            kb_fp16,
            vb_fp16,
            qo_1,
            kvp_64,
            kvi_64,
            None,
            True,
            None,
            1,
            1.0,
            1.0,
            sm_scale=1.0,
            sliding_window_size=-1,
            bf16_dot=True,
        )
        out_fp16 = torch.full_like(q_fp16, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_fp16,
                k_fp16,
                v_fp16,
                out_fp16,
                kb_fp16,
                vb_fp16,
                qo_1,
                kvp_64,
                kvi_64,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(out_fp16, ref_fp16, atol=1e-3, rtol=1e-2)

        # Unquantized BF16/FP16 caches with non-unit v_scale must decline cleanly
        # so callers fall back to extend_attention_fwd.
        kb_bf = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        vb_bf = torch.full_like(kb_bf, 2.0**-128)
        kvp_1 = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kvi_1 = torch.tensor([0], dtype=torch.int32, device="cuda")
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                q_vs,
                k_vs,
                v_vs,
                torch.empty_like(q_vs),
                kb_bf,
                vb_bf,
                qo_1,
                kvp_1,
                kvi_1,
                None,
                True,
                None,
                1,
                1.0,
                2.0**127,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )

    def test_fp16_output_direct_fp64_rounding_avoids_double_rounding_overflow(self):
        """A finite FP64 quotient (65519.9998) must round directly to FP16 65504
        instead of double-rounding via FP32 65520 to FP16 +inf."""
        h_q, h_kv, hd = 12, 2, 64
        q = torch.zeros((1, h_q, hd), device="cuda", dtype=torch.float16)
        q[:, :, 0] = 1.0
        k = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.float16)
        v = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.float16)
        kb = torch.zeros((2, h_kv, hd), device="cuda", dtype=torch.float8_e4m3fn)
        kb[1, :, 0] = -3.0
        vb = torch.zeros((2, h_kv, hd), device="cuda", dtype=torch.float8_e4m3fn)
        vb[1, :, 0] = 448.0
        ran, out = self._run_verify(
            q,
            k,
            v,
            kb,
            vb,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 2], dtype=torch.int32, device="cuda"),
            torch.arange(2, dtype=torch.int32, device="cuda"),
            l_ext=1,
            sm_scale=1.0,
            v_scale=6021.26953125,
        )
        self.assertTrue(ran)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(
            out[:, :, 0],
            torch.full_like(out[:, :, 0], 65504.0),
            atol=0.0,
            rtol=0.0,
        )

        # FP64 softmax preserves tiny FP16 probabilities (exp(-18)) where FP16
        # P*V baselines flush to 0, matching dense FP64 attention (~0.25537).
        q_u = torch.zeros((1, h_q, hd), device="cuda", dtype=torch.float16)
        q_u[:, :, 0] = 1.0
        k_u = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.float16)
        v_u = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.float16)
        kb_u = torch.zeros((1024, h_kv, hd), device="cuda", dtype=torch.float16)
        kb_u[1:, :, 0] = -18.0
        vb_u = torch.zeros((1024, h_kv, hd), device="cuda", dtype=torch.float16)
        vb_u[1:, :, 0] = 32768.0
        ran_u, out_u = self._run_verify(
            q_u,
            k_u,
            v_u,
            kb_u,
            vb_u,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 1024], dtype=torch.int32, device="cuda"),
            torch.arange(1024, dtype=torch.int32, device="cuda"),
            l_ext=1,
            sm_scale=1.0,
        )
        self.assertTrue(ran_u)
        expected_u = (1023.0 * math.exp(-18.0) * 32768.0) / (
            2.0 + 1023.0 * math.exp(-18.0)
        )
        torch.testing.assert_close(
            out_u[:, :, 0],
            torch.full_like(out_u[:, :, 0], expected_u),
            atol=1e-3,
            rtol=1e-2,
        )

    def test_unequal_split_exact_cancellation_bf16_and_fp8(self):
        """Opposite-signed values across unequal prefix splits (64 + 3 keys) must
        cancel to exact zero rather than drifting from rounded split means."""
        head_dim = 64
        q = torch.zeros((1, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v = torch.zeros_like(k)
        qo = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kvp = torch.tensor([0, 67], dtype=torch.int32, device="cuda")
        kvi = torch.arange(67, dtype=torch.int32, device="cuda")
        for cache_dtype, mag, v_scale in (
            (torch.bfloat16, 2.0**30, 1.0),
            (torch.bfloat16, 2.0**60, 1.0),
            (torch.bfloat16, 2.0**127, 1.0),
            (torch.float8_e4m3fn, 1.0, 2.0**30),
        ):
            with self.subTest(cache_dtype=cache_dtype, mag=mag, v_scale=v_scale):
                kb = torch.zeros((67, 2, head_dim), device="cuda", dtype=cache_dtype)
                vb = torch.zeros((67, 2, head_dim), device="cuda", dtype=torch.bfloat16)
                vb[0] = mag
                vb[64] = -mag
                vb = vb.to(cache_dtype)
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    1,
                    1.0,
                    v_scale,
                    sm_scale=1.0,
                    sliding_window_size=-1,
                    allow_sliding_window=False,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                torch.testing.assert_close(
                    out, torch.zeros_like(out), atol=0.0, rtol=0.0
                )

        # Prefix-vs-draft exact cancellation: FP8 prefix [11, 0, 0, 0] with
        # v_scale = 3 * 2**60 vs one BF16 draft row -33 * 2**60 must cancel to 0.
        kb_pd = torch.zeros((4, 2, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
        vb_pd = torch.zeros((4, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        vb_pd[0] = 11.0
        vb_pd = vb_pd.to(torch.float8_e4m3fn)
        v_pd = torch.full(
            (1, 2, head_dim), -33.0 * (2.0**60), device="cuda", dtype=torch.bfloat16
        )
        kvp_4 = torch.tensor([0, 4], dtype=torch.int32, device="cuda")
        kvi_4 = torch.arange(4, dtype=torch.int32, device="cuda")
        out_pd = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v_pd,
                out_pd,
                kb_pd,
                vb_pd,
                qo,
                kvp_4,
                kvi_4,
                None,
                True,
                None,
                1,
                1.0,
                3.0 * (2.0**60),
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(out_pd, torch.zeros_like(out_pd), atol=0.0, rtol=0.0)

        # Large BF16 value (2**127) in another channel (both masked future draft
        # row and prefix channel) must not shift or erase 2**-120 in channel 0.
        q_c = torch.zeros((2, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k_c = torch.zeros((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v_c = torch.zeros((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        v_c[:, :, 0] = 2.0**-120
        v_c[1, :, 1] = 2.0**127
        kb_c = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        vb_c = torch.zeros((1, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        vb_c[0, :, 0] = 2.0**-120
        vb_c[0, :, 1] = 2.0**127
        qo_2 = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        kvp_1 = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kvi_1 = torch.tensor([0], dtype=torch.int32, device="cuda")
        out_c = torch.full_like(q_c, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_c,
                k_c,
                v_c,
                out_c,
                kb_c,
                vb_c,
                qo_2,
                kvp_1,
                kvi_1,
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_c[0, :, 0],
            torch.full_like(out_c[0, :, 0], 2.0**-120),
            atol=0.0,
            rtol=0.0,
        )

        # Overflow-risk BF16 tile [2**96, -2**95, -2**95, 0, ..., 64] must preserve
        # the 64/65 residual (0.984375) when large cancelling terms sum in FP64.
        kb_res = torch.zeros((64, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        vb_res = torch.zeros_like(kb_res)
        vb_res[0] = 2.0**96
        vb_res[1:3] = -(2.0**95)
        vb_res[63] = 64.0
        kvp_64 = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
        kvi_64 = torch.arange(64, dtype=torch.int32, device="cuda")
        out_res = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out_res,
                kb_res,
                vb_res,
                qo,
                kvp_64,
                kvi_64,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_res, torch.full_like(out_res, 64.0 / 65.0), atol=0.0, rtol=0.0
        )

        # Identical prefix/draft logits [0, -1] with opposite values [0, 128] and
        # [0, -128] must cancel to exact 0 on row 1; likewise on a window boundary.
        q_p2 = torch.ones((2, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        dk_p2 = torch.zeros((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        dk_p2[1] = -1.0 / head_dim
        dv_p2 = torch.zeros_like(dk_p2)
        dv_p2[1] = -128.0
        pk_p2 = dk_p2.clone()
        pv_p2 = torch.zeros_like(pk_p2)
        pv_p2[1] = 128.0
        kvp_2 = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
        kvi_2 = torch.arange(2, dtype=torch.int32, device="cuda")
        out_p2 = torch.full_like(q_p2, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_p2,
                dk_p2,
                dv_p2,
                out_p2,
                pk_p2,
                pv_p2,
                qo_2,
                kvp_2,
                kvi_2,
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_p2[1], torch.zeros_like(out_p2[1]), atol=0.0, rtol=0.0
        )

        pk_wb = torch.zeros((3, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        pk_wb[:2] = -1.0 / head_dim
        pv_wb = torch.zeros_like(pk_wb)
        pv_wb[0] = 128.0
        pv_wb[1] = -128.0
        dk_wb = torch.zeros((2, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        dv_wb = torch.zeros_like(dk_wb)
        kvp_3 = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
        kvi_3 = torch.arange(3, dtype=torch.int32, device="cuda")
        out_wb = torch.full_like(q_p2, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_p2,
                dk_wb,
                dv_wb,
                out_wb,
                pk_wb,
                pv_wb,
                qo_2,
                kvp_3,
                kvi_3,
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=3,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_wb[0], torch.zeros_like(out_wb[0]), atol=0.0, rtol=0.0
        )

        # Draft probabilities use combined max(m_p, m_d): prefix logits [0, -1]
        # with values [0, 128] vs single draft logit -1 with value -128 -> exact 0.
        q_dm = torch.ones((1, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        k_dm = torch.full(
            (1, 2, head_dim), -1.0 / head_dim, device="cuda", dtype=torch.bfloat16
        )
        v_dm = torch.full_like(k_dm, -128.0)
        out_dm = torch.full_like(q_dm, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_dm,
                k_dm,
                v_dm,
                out_dm,
                pk_p2,
                pv_p2,
                qo,
                kvp_2,
                kvi_2,
                None,
                True,
                None,
                1,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=-1,
                allow_sliding_window=False,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(out_dm, torch.zeros_like(out_dm), atol=0.0, rtol=0.0)

        # Window-boundary keys run before main tiles in ascending key order: swa=3,
        # 3 draft rows, prefix logits [0, -1, -1] and values [0, 128, -128] -> row 0 == 0.
        q_w3 = torch.ones((3, 12, head_dim), device="cuda", dtype=torch.bfloat16)
        dk_w3 = torch.zeros((3, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        dv_w3 = torch.zeros_like(dk_w3)
        pk_w3 = torch.zeros((3, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        pk_w3[1:] = -1.0 / head_dim
        pv_w3 = torch.zeros_like(pk_w3)
        pv_w3[1] = 128.0
        pv_w3[2] = -128.0
        qo_3 = torch.tensor([0, 3], dtype=torch.int32, device="cuda")
        out_w3 = torch.full_like(q_w3, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_w3,
                dk_w3,
                dv_w3,
                out_w3,
                pk_w3,
                pv_w3,
                qo_3,
                kvp_3,
                kvi_3,
                None,
                True,
                None,
                3,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=3,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_w3[0], torch.zeros_like(out_w3[0]), atol=0.0, rtol=0.0
        )

        # Boundary tile owned by split 1 (64 masked keys + 3 visible keys at 64..66
        # with logits [-1, -1, 0] and values [128, -128, 0]) -> row 0 == 0.
        pk_w67 = torch.zeros((67, 2, head_dim), device="cuda", dtype=torch.bfloat16)
        pk_w67[64:66] = -1.0 / head_dim
        pv_w67 = torch.zeros_like(pk_w67)
        pv_w67[64] = 128.0
        pv_w67[65] = -128.0
        out_w67 = torch.full_like(q_p2, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q_p2,
                dk_wb,
                dv_wb,
                out_w67,
                pk_w67,
                pv_w67,
                qo_2,
                kvp,
                kvi,
                None,
                True,
                None,
                2,
                1.0,
                1.0,
                sm_scale=1.0,
                sliding_window_size=3,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(
            out_w67[0], torch.zeros_like(out_w67[0]), atol=0.0, rtol=0.0
        )

    def test_nonfinite_committed_key_nan_propagation_and_neg_inf_prefix(self):
        for swa, allow_swa in ((-1, False), (2047, True)):
            for bad_val in (float("nan"), float("inf")):
                with self.subTest(swa=swa, bad_val=bad_val):
                    (
                        q,
                        k,
                        v,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                    ) = _build_inputs(
                        prefix_lens=[128],
                        l_ext=7,
                        h_q=12,
                        head_dim=64,
                        v_head_dim=64,
                        h_kv=2,
                        cache_dtype=torch.bfloat16,
                    )
                    k_buffer[int(kv_indices[0].item()), :, 0] = bad_val
                    q[:, :, 0] = q[:, :, 0].abs() + 1.0
                    ref = torch.empty_like(q)
                    extend_attention_fwd(
                        q,
                        k,
                        v,
                        ref,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        True,
                        None,
                        7,
                        1.0,
                        1.0,
                        sm_scale=64**-0.5,
                        sliding_window_size=swa,
                    )
                    out = torch.empty_like(q)
                    ran = verify_gqa_window_hip_fwd(
                        q,
                        k,
                        v,
                        out,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        True,
                        None,
                        7,
                        1.0,
                        1.0,
                        sm_scale=64**-0.5,
                        sliding_window_size=swa,
                        allow_sliding_window=allow_swa,
                    )
                    self.assertTrue(ran)
                    self.assertTrue(torch.isnan(ref).all())
                    self.assertTrue(torch.isnan(out).all())

            with self.subTest(swa=swa, bad_val=float("-inf")):
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = _build_inputs(
                    prefix_lens=[128],
                    l_ext=7,
                    h_q=12,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=2,
                    cache_dtype=torch.bfloat16,
                )
                q.zero_()
                q[:, :, 0] = 1.0
                k.zero_()
                v.fill_(2.0)
                k_buffer.zero_()
                k_buffer[:, :, 0] = float("-inf")
                v_buffer.zero_()
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=swa,
                )
                out = torch.empty_like(q)
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=swa,
                    allow_sliding_window=allow_swa,
                )
                self.assertTrue(ran)
                self.assertFalse(torch.isnan(out).any())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_causal_neg_inf_draft_row_preserves_finite_prefix(self):
        for swa, allow_swa in ((2047, True), (-1, False)):
            with self.subTest(swa=swa):
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = _build_inputs(
                    prefix_lens=[128, 128],
                    l_ext=7,
                    h_q=12,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=2,
                    cache_dtype=torch.bfloat16,
                )
                q.zero_()
                q[:, :, 0] = 1.0
                k.zero_()
                k[0, :, 0] = float("-inf")
                v.zero_()
                k_buffer.zero_()
                v_buffer.fill_(2.0)
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=swa,
                    bf16_dot=True,
                )
                out = torch.empty_like(q)
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=swa,
                    allow_sliding_window=allow_swa,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                self.assertFalse(torch.isnan(out).any())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_zero_mass_split_nan_batch_invariance(self):
        """A visible key with -inf logit and NaN value must propagate NaN
        identically at bs=1 (isolated split) and bs=32 (shared split)."""
        l_ext, h_q, h_kv, hd = 7, 12, 2, 64
        plen = 2047
        for bs in (1, 32):
            with self.subTest(nan_bs=bs):
                q = torch.zeros(
                    (bs * l_ext, h_q, hd), device="cuda", dtype=torch.bfloat16
                )
                q[:, :, 0] = 1.0
                k = torch.zeros(
                    (bs * l_ext, h_kv, hd), device="cuda", dtype=torch.bfloat16
                )
                v = torch.full(
                    (bs * l_ext, h_kv, hd), 2.0, device="cuda", dtype=torch.bfloat16
                )
                kb = torch.zeros(
                    (bs * plen, h_kv, hd), device="cuda", dtype=torch.bfloat16
                )
                vb = torch.ones(
                    (bs * plen, h_kv, hd), device="cuda", dtype=torch.bfloat16
                )
                kb[:64, :, 0] = float("-inf")
                vb[0, :, 0] = float("nan")
                qo = torch.arange(
                    0, (bs + 1) * l_ext, l_ext, dtype=torch.int32, device="cuda"
                )
                kvp = torch.arange(
                    0, (bs + 1) * plen, plen, dtype=torch.int32, device="cuda"
                )
                kvi = torch.arange(bs * plen, dtype=torch.int32, device="cuda")
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=hd**-0.5,
                    sliding_window_size=-1,
                    bf16_dot=True,
                )
                ran, out = self._run_verify(
                    q, k, v, kb, vb, qo, kvp, kvi, l_ext=l_ext, sm_scale=hd**-0.5
                )
                self.assertTrue(ran)
                self.assertTrue(torch.isnan(ref[:l_ext, :, 0]).all())
                self.assertTrue(torch.isnan(out[:l_ext, :, 0]).all())
                self.assertFalse(torch.isnan(out[:l_ext, :, 1:]).any())
                torch.testing.assert_close(
                    out[:l_ext, :, 1:],
                    ref[:l_ext, :, 1:],
                    atol=BF16_ATOL,
                    rtol=BF16_RTOL,
                )

    def test_cross_split_rounding_and_unequal_max_cancellation(self):
        """Cross-split probabilities and merge weights must cancel to zero both
        on the 66-key BF16/FP8 example and on unequal-max splits at hd=128."""
        h_q, h_kv, hd = 12, 2, 64
        for cache_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(split_round_dtype=cache_dtype):
                q = torch.zeros((1, h_q, hd), device="cuda", dtype=torch.bfloat16)
                q[:, :, 0] = 1.0
                k = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.bfloat16)
                v = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.bfloat16)
                kb_bf = torch.zeros((66, h_kv, hd), device="cuda", dtype=torch.bfloat16)
                vb_bf = torch.zeros((66, h_kv, hd), device="cuda", dtype=torch.bfloat16)
                kb_bf[0, :, 0] = 0.0
                vb_bf[0, :, 0] = -128.0
                kb_bf[1:64, :, 0] = (
                    -400.0 if cache_dtype == torch.float8_e4m3fn else -1000.0
                )
                kb_bf[64, :, 0] = -0.125
                kb_bf[65, :, 0] = -1.0
                vb_bf[65, :, 0] = 256.0
                qo = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
                kvp = torch.tensor([0, 66], dtype=torch.int32, device="cuda")
                kvi = torch.arange(66, dtype=torch.int32, device="cuda")
                ran, out = self._run_verify(
                    q,
                    k,
                    v,
                    kb_bf.to(cache_dtype),
                    vb_bf.to(cache_dtype),
                    qo,
                    kvp,
                    kvi,
                    l_ext=1,
                    sm_scale=math.log(2.0),
                )
                self.assertTrue(ran)
                torch.testing.assert_close(
                    out, torch.zeros_like(out), atol=1e-4, rtol=0.0
                )

        # Two 32-key splits at hd=128 with unequal local maxima (1 vs 2) and
        # opposite +2**30 / -2**30 values at logit 0 must cancel to exact zero.
        hd128 = 128
        q128 = torch.zeros((1, h_q, hd128), device="cuda", dtype=torch.bfloat16)
        q128[:, :, 0] = 1.0
        k128 = torch.zeros((1, h_kv, hd128), device="cuda", dtype=torch.bfloat16)
        v128 = torch.zeros((1, h_kv, hd128), device="cuda", dtype=torch.bfloat16)
        kb128 = torch.full(
            (64, h_kv, hd128), -64.0, device="cuda", dtype=torch.bfloat16
        )
        vb128 = torch.zeros((64, h_kv, hd128), device="cuda", dtype=torch.bfloat16)
        kb128[0, :, 0] = 0.0
        vb128[0, :, 0] = 2.0**30
        kb128[1, :, 0] = 1.0
        kb128[32, :, 0] = 0.0
        vb128[32, :, 0] = -(2.0**30)
        kb128[33, :, 0] = 2.0
        ran128, out128 = self._run_verify(
            q128,
            k128,
            v128,
            kb128,
            vb128,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 64], dtype=torch.int32, device="cuda"),
            torch.arange(64, dtype=torch.int32, device="cuda"),
            l_ext=1,
            sm_scale=1.0,
        )
        self.assertTrue(ran128)
        torch.testing.assert_close(out128, torch.zeros_like(out128), atol=0.0, rtol=0.0)

    def test_extreme_logit_gap_underflow_batch_invariance(self):
        """FP8 prefix and BF16 draft weights with extreme logit gaps must match
        FP64 identically across bs=1 (32 splits) and bs=70 (4 splits)."""
        l_ext, h_q, h_kv, hd, plen = 7, 12, 2, 64, 2047
        fp8_cases = (
            (
                "max_512_v3e38",
                slice(0, 448),
                ((448, 64.0), (512, 104.0)),
                3e38,
                (448.0 * 448.0 * math.exp(-104.0) * 3e38)
                / (1.0 + math.exp(-40.0) + 2046.0 * math.exp(-104.0)),
            ),
            (
                "max_0_v3e38",
                slice(64, 512),
                ((0, 104.0),),
                3e38,
                (448.0 * 448.0 * math.exp(-104.0) * 3e38)
                / (1.0 + 2047.0 * math.exp(-104.0)),
            ),
            (
                "max_0_v4096",
                slice(64, 512),
                ((0, 104.0),),
                4096.0,
                (448.0 * 448.0 * math.exp(-104.0) * 4096.0)
                / (1.0 + 2047.0 * math.exp(-104.0)),
            ),
            (
                "max_64_v3e38",
                slice(0, 64),
                ((64, 120.0),),
                3e38,
                (64.0 * 448.0 * math.exp(-120.0) * 3e38)
                / (1.0 + 2047.0 * math.exp(-120.0)),
            ),
        )
        for case_name, v_slice, k_peaks, v_scale, expected_val in fp8_cases:
            rescale_outputs = []
            for bs in (1, 70):
                with self.subTest(rescale_case=case_name, bs=bs):
                    qr = torch.zeros((bs, h_q, hd), device="cuda", dtype=torch.bfloat16)
                    qr[:, :, 0] = 1.0
                    kr = torch.zeros(
                        (bs, h_kv, hd), device="cuda", dtype=torch.bfloat16
                    )
                    vr = torch.zeros(
                        (bs, h_kv, hd), device="cuda", dtype=torch.bfloat16
                    )
                    kbr = torch.zeros(
                        (bs * plen, h_kv, hd), device="cuda", dtype=torch.float8_e4m3fn
                    )
                    vbr = torch.zeros(
                        (bs * plen, h_kv, hd), device="cuda", dtype=torch.float8_e4m3fn
                    )
                    vbr[v_slice, :, 0] = 448.0
                    for pos, val in k_peaks:
                        kbr[pos, :, 0] = val
                    ran, outr = self._run_verify(
                        qr,
                        kr,
                        vr,
                        kbr,
                        vbr,
                        torch.arange(0, bs + 1, dtype=torch.int32, device="cuda"),
                        torch.arange(
                            0, (bs + 1) * plen, plen, dtype=torch.int32, device="cuda"
                        ),
                        torch.arange(bs * plen, dtype=torch.int32, device="cuda"),
                        l_ext=1,
                        sm_scale=1.0,
                        v_scale=v_scale,
                    )
                    self.assertTrue(ran)
                    torch.testing.assert_close(
                        outr[0, :, 0],
                        torch.full_like(outr[0, :, 0], expected_val),
                        atol=0.0,
                        rtol=1e-2,
                    )
                    rescale_outputs.append(outr[0].clone())
            torch.testing.assert_close(
                rescale_outputs[0], rescale_outputs[1], atol=0.0, rtol=0.0
            )

        # BF16 draft weights with extreme prefix-vs-draft gap (104) and unit scales.
        bf16_max = float(torch.finfo(torch.bfloat16).max)
        qd = torch.zeros((l_ext, h_q, hd), device="cuda", dtype=torch.bfloat16)
        qd[:, :, 0] = 1.0
        kd = torch.zeros((l_ext, h_kv, hd), device="cuda", dtype=torch.bfloat16)
        vd = torch.zeros((l_ext, h_kv, hd), device="cuda", dtype=torch.bfloat16)
        vd[:, :, 0] = bf16_max
        kbd = torch.zeros((1, h_kv, hd), device="cuda", dtype=torch.bfloat16)
        kbd[:, :, 0] = 104.0
        vbd = torch.zeros_like(kbd)
        rand, outd = self._run_verify(
            qd,
            kd,
            vd,
            kbd,
            vbd,
            torch.tensor([0, l_ext], dtype=torch.int64, device="cuda"),
            torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
            torch.tensor([0], dtype=torch.int64, device="cuda"),
            l_ext=l_ext,
            sm_scale=1.0,
            swa=plen,
        )
        self.assertTrue(rand)
        expected_draft = (l_ext * math.exp(-104.0) * bf16_max) / (
            1.0 + l_ext * math.exp(-104.0)
        )
        torch.testing.assert_close(
            outd[-1, :, 0],
            torch.full_like(outd[-1, :, 0], expected_draft),
            atol=0.0,
            rtol=1e-2,
        )


if __name__ == "__main__":
    unittest.main()
