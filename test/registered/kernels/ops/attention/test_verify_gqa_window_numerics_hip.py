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
    run_extend_attention_reference,
    run_verify_gqa_window_hip,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

_HEAD_DIM = 64
_FP8 = torch.float8_e4m3fn


def _filled(rows, heads, value=0.0, dtype=torch.bfloat16):
    return torch.full((rows, heads, _HEAD_DIM), value, device="cuda", dtype=dtype)


def _single_request(q, k, v, kb, vb):
    """One request whose draft is all of q and whose prefix is every row of kb."""
    qo = torch.tensor([0, q.shape[0]], dtype=torch.int32, device="cuda")
    kvp = torch.tensor([0, kb.shape[0]], dtype=torch.int32, device="cuda")
    kvi = torch.arange(kb.shape[0], dtype=torch.int32, device="cuda")
    return q, k, v, kb, vb, qo, kvp, kvi


def _kimi_inputs(prefix_lens, l_ext=7):
    return _build_inputs(
        prefix_lens=prefix_lens,
        l_ext=l_ext,
        h_q=12,
        head_dim=_HEAD_DIM,
        v_head_dim=_HEAD_DIM,
        h_kv=2,
    )


@unittest.skipUnless(
    torch.cuda.is_available() and _is_gfx950_device(torch.cuda.current_device()),
    "verify_gqa_window_hip requires ROCm gfx950",
)
class TestVerifyGqaWindowNumericsHip(CustomTestCase):
    _run_verify = staticmethod(run_verify_gqa_window_hip)

    def _verify(self, layer, *, sm_scale=1.0, l_ext=None, **kwargs):
        l_ext = layer[0].shape[0] if l_ext is None else l_ext
        ran, out = run_verify_gqa_window_hip(
            *layer, l_ext=l_ext, sm_scale=sm_scale, **kwargs
        )
        self.assertTrue(ran)
        return out

    def _assert_matches_reference(self, layer, *, atol=BF16_ATOL, rtol=BF16_RTOL, **kw):
        l_ext = kw.pop("l_ext", layer[0].shape[0])
        sm_scale = kw.pop("sm_scale", 1.0)
        ref = run_extend_attention_reference(
            *layer, l_ext=l_ext, sm_scale=sm_scale, **kw
        )
        out = self._verify(layer, l_ext=l_ext, sm_scale=sm_scale, **kw)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

    def _assert_exact(self, actual, value):
        torch.testing.assert_close(
            actual, torch.full_like(actual, value), atol=0.0, rtol=0.0
        )

    def test_nan_left_of_window_does_not_poison_rows(self):
        layer = _kimi_inputs([2048])
        layer[4][int(layer[7][2048 - 180].item())] = float("nan")
        self._assert_matches_reference(layer, sm_scale=_HEAD_DIM**-0.5, swa=32)

    def test_nan_on_window_boundary_only_poisons_rows_that_see_it(self):
        swa = 32
        layer = _kimi_inputs([128])
        layer[4][int(layer[7][128 - swa].item())] = float("nan")
        out = self._verify(
            layer, sm_scale=_HEAD_DIM**-0.5, swa=swa, out=torch.zeros_like(layer[0])
        )
        self.assertTrue(torch.isnan(out[0]).all())
        self.assertTrue(torch.isfinite(out[1:]).all())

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

    def test_large_draft_values_avoid_fp32_overflow(self):
        """Draft softmax weights must be normalized before multiplying values near
        2**127 so finite BF16 inputs never produce inf/NaN."""
        layer = _single_request(
            _filled(2, 12, 1.0),
            _filled(2, 2),
            _filled(2, 2, 2.0**127),
            _filled(1, 2),
            _filled(1, 2, 1.0),
        )
        for prefix_logit in (8.0, 128.0):
            with self.subTest(prefix_logit=prefix_logit):
                layer[3].fill_(prefix_logit / _HEAD_DIM)
                self._assert_matches_reference(layer)

    def test_large_values_in_later_prefix_split_avoid_fp32_overflow(self):
        """64 keys (logit 8, V=0) then 2 keys in the next split (logit 0, V=2**127)."""
        kb = _filled(66, 2)
        kb[:64] = 8.0 / _HEAD_DIM
        vb = _filled(66, 2)
        vb[64:] = 2.0**127
        layer = _single_request(
            _filled(4, 12, 1.0), _filled(4, 2), _filled(4, 2), kb, vb
        )
        self._assert_matches_reference(layer)

    def test_fp8_deferred_v_scale_avoids_fp32_overflow(self):
        """64 keys (logit 8, V=0) + 1 key (logit 0, V=448) on an FP8 cache whose
        v_scale is applied after the merge must stay finite up to 2**120."""
        kb = _filled(65, 2)
        kb[:64] = 8.0 / _HEAD_DIM
        vb = _filled(65, 2)
        vb[64:] = 448.0
        layer = _single_request(
            _filled(1, 12, 1.0), _filled(1, 2), _filled(1, 2), kb.to(_FP8), vb.to(_FP8)
        )
        for v_scale in (2.0, 2.0**120):
            with self.subTest(v_scale=v_scale):
                self._assert_matches_reference(layer, v_scale=v_scale)

    def test_fp16_small_weight_does_not_underflow(self):
        """32 keys (logit 0, V=0) + 32 keys (logit -14, V=65504) must keep the
        ~0.053 weighted output instead of flushing it to 0."""
        f16 = torch.float16
        kb = _filled(64, 2, dtype=f16)
        kb[32:] = -14.0 / _HEAD_DIM
        vb = _filled(64, 2, dtype=f16)
        vb[32:] = 65504.0
        layer = _single_request(
            _filled(1, 12, 1.0, f16),
            _filled(1, 2, dtype=f16),
            _filled(1, 2, dtype=f16),
            kb,
            vb,
        )
        self._assert_matches_reference(layer, atol=1e-3, rtol=1e-2)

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

    def test_unequal_split_values_cancel_exactly(self):
        """Opposite-signed values across unequal prefix splits (64 + 3 keys) must
        cancel to exact zero rather than drifting from rounded split means."""
        for cache_dtype, mag, v_scale in (
            (torch.bfloat16, 2.0**30, 1.0),
            (torch.bfloat16, 2.0**60, 1.0),
            (torch.bfloat16, 2.0**127, 1.0),
            (_FP8, 1.0, 2.0**30),
        ):
            with self.subTest(cache_dtype=cache_dtype, mag=mag, v_scale=v_scale):
                vb = _filled(67, 2)
                vb[0] = mag
                vb[64] = -mag
                layer = _single_request(
                    _filled(1, 12),
                    _filled(1, 2),
                    _filled(1, 2),
                    _filled(67, 2, dtype=cache_dtype),
                    vb.to(cache_dtype),
                )
                self._assert_exact(self._verify(layer, v_scale=v_scale), 0.0)

    def test_fp8_prefix_cancels_bf16_draft_exactly(self):
        """FP8 prefix [11, 0, 0, 0] with v_scale 3 * 2**60 vs one draft V of
        -33 * 2**60 must cancel to exact zero."""
        vb = _filled(4, 2)
        vb[0] = 11.0
        layer = _single_request(
            _filled(1, 12),
            _filled(1, 2),
            _filled(1, 2, -33.0 * 2.0**60),
            _filled(4, 2, dtype=_FP8),
            vb.to(_FP8),
        )
        self._assert_exact(self._verify(layer, v_scale=3.0 * 2.0**60), 0.0)

    def test_huge_channel_does_not_erase_tiny_channel(self):
        """2**127 in channel 1 (masked future draft row and prefix) must not shift
        or erase 2**-120 in channel 0."""
        v = _filled(2, 2)
        v[:, :, 0] = 2.0**-120
        v[1, :, 1] = 2.0**127
        vb = _filled(1, 2)
        vb[0, :, 0] = 2.0**-120
        vb[0, :, 1] = 2.0**127
        layer = _single_request(_filled(2, 12), _filled(2, 2), v, _filled(1, 2), vb)
        self._assert_exact(self._verify(layer)[0, :, 0], 2.0**-120)

    def test_cancelling_huge_terms_preserve_small_residual(self):
        """[2**96, -2**95, -2**95, 0, ..., 64] must keep the 64/65 residual when the
        cancelling terms are summed in FP64."""
        vb = _filled(64, 2)
        vb[0] = 2.0**96
        vb[1:3] = -(2.0**95)
        vb[63] = 64.0
        layer = _single_request(
            _filled(1, 12), _filled(1, 2), _filled(1, 2), _filled(64, 2), vb
        )
        self._assert_exact(self._verify(layer), 64.0 / 65.0)

    def test_identical_prefix_and_draft_logits_cancel_exactly(self):
        """Equal logits [0, -1] carrying opposite values must cancel to exact zero,
        whether the -128 lives in the draft or on a window-boundary prefix key."""
        logit = -1.0 / _HEAD_DIM
        draft_k = _filled(2, 2)
        draft_k[1] = logit
        draft_v = _filled(2, 2)
        draft_v[1] = -128.0
        prefix_v = _filled(2, 2)
        prefix_v[1] = 128.0
        boundary_k = _filled(3, 2)
        boundary_k[:2] = logit
        boundary_v = _filled(3, 2)
        boundary_v[0], boundary_v[1] = 128.0, -128.0
        cases = {
            "prefix_vs_draft": ((draft_k, draft_v, draft_k.clone(), prefix_v), -1, 1),
            "window_boundary": (
                (_filled(2, 2), _filled(2, 2), boundary_k, boundary_v),
                3,
                0,
            ),
        }
        for name, ((k, v, kb, vb), swa, row) in cases.items():
            with self.subTest(name):
                out = self._verify(
                    _single_request(_filled(2, 12, 1.0), k, v, kb, vb), swa=swa
                )
                self._assert_exact(out[row], 0.0)

    def test_draft_probabilities_use_combined_max(self):
        """Prefix logits [0, -1] with values [0, 128] vs one draft key at logit -1
        with value -128 cancel only if draft weights use max(m_prefix, m_draft)."""
        kb = _filled(2, 2)
        kb[1] = -1.0 / _HEAD_DIM
        vb = _filled(2, 2)
        vb[1] = 128.0
        layer = _single_request(
            _filled(1, 12, 1.0),
            _filled(1, 2, -1.0 / _HEAD_DIM),
            _filled(1, 2, -128.0),
            kb,
            vb,
        )
        self._assert_exact(self._verify(layer), 0.0)

    def test_window_boundary_keys_accumulate_in_key_order(self):
        """Visible boundary keys with logits [-1, -1] and values [128, -128] must
        cancel in row 0, whether they sit in split 0 or in a split-1 boundary tile."""
        # (prefix keys, first visible boundary key, draft rows)
        for n_keys, pos, rows in ((3, 1, 3), (67, 64, 2)):
            with self.subTest(n_keys=n_keys, pos=pos):
                kb = _filled(n_keys, 2)
                kb[pos : pos + 2] = -1.0 / _HEAD_DIM
                vb = _filled(n_keys, 2)
                vb[pos], vb[pos + 1] = 128.0, -128.0
                layer = _single_request(
                    _filled(rows, 12, 1.0), _filled(rows, 2), _filled(rows, 2), kb, vb
                )
                self._assert_exact(self._verify(layer, swa=3)[0], 0.0)

    def test_nonfinite_committed_key_propagates_nan(self):
        for swa in (-1, 2047):
            for bad_val in (float("nan"), float("inf")):
                with self.subTest(swa=swa, bad_val=bad_val):
                    layer = _kimi_inputs([128])
                    q, kb, kvi = layer[0], layer[3], layer[7]
                    kb[int(kvi[0].item()), :, 0] = bad_val
                    q[:, :, 0] = q[:, :, 0].abs() + 1.0
                    ref = run_extend_attention_reference(
                        *layer,
                        l_ext=7,
                        sm_scale=_HEAD_DIM**-0.5,
                        swa=swa,
                        bf16_dot=False,
                    )
                    out = self._verify(
                        layer,
                        sm_scale=_HEAD_DIM**-0.5,
                        swa=swa,
                        bf16_dot=False,
                        out=torch.zeros_like(q),
                    )
                    self.assertTrue(torch.isnan(ref).all())
                    self.assertTrue(torch.isnan(out).all())

    def test_all_neg_inf_prefix_keys_fall_back_to_draft(self):
        for swa in (-1, 2047):
            with self.subTest(swa=swa):
                layer = _kimi_inputs([128])
                q, k, v, kb, vb = layer[:5]
                for t in (q, k, kb, vb):
                    t.zero_()
                q[:, :, 0] = 1.0
                v.fill_(2.0)
                kb[:, :, 0] = float("-inf")
                self._assert_matches_reference(
                    layer, sm_scale=_HEAD_DIM**-0.5, swa=swa, bf16_dot=False
                )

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

    def test_fp8_extreme_logit_gap_underflow_batch_invariance(self):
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

    def test_bf16_draft_weights_survive_extreme_logit_gap(self):
        """BF16 draft keys 104 logits below the prefix max must keep their FP64 weight."""
        l_ext, h_q, h_kv, hd, plen = 7, 12, 2, 64, 2047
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
