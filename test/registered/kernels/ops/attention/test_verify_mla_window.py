"""Correctness tests for windowed and even-group VerifyMLA kernels."""

import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_mla import _get_vmla, verify_shared_kv_fwd
from sglang.kernels.ops.attention.verify_mla_window import WindowedVerifyMLA
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

BF16_ATOL = 2e-2
BF16_RTOL = 1e-2


def _build_inputs(
    prefix_lens,
    l_ext,
    h_q,
    head_dim,
    v_head_dim,
    h_kv=1,
    cache_dtype=torch.bfloat16,
):
    device = "cuda"
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(0)
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device=device)
    total_prefix = sum(prefix_lens)
    batch_size = len(prefix_lens)

    q = torch.randn(
        (batch_size * l_ext, h_q, head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    k = torch.randn(
        (batch_size * l_ext, h_kv, head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    v = torch.randn(
        (batch_size * l_ext, h_kv, v_head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    )
    pool_rows = max(1, total_prefix) + 8
    k_buffer = torch.randn(
        (pool_rows, h_kv, head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    ).to(cache_dtype)
    v_buffer = torch.randn(
        (pool_rows, h_kv, v_head_dim),
        dtype=dtype,
        device=device,
        generator=generator,
    ).to(cache_dtype)

    qo_indptr = torch.arange(
        0, (batch_size + 1) * l_ext, l_ext, dtype=torch.int32, device=device
    )
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(prefix_lens_t, dim=0)
    kv_indices = torch.arange(total_prefix, dtype=torch.int32, device=device)
    return q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices


class TestVerifyMLAWindow(CustomTestCase):
    def test_kimi_k31_dspark_windowed_causal_fp8_bf16_dot(self):
        h_q, h_kv, head_dim, swa = 12, 2, 64, 2047
        sm_scale = head_dim**-0.5
        for l_ext in (7, 5):
            for prefix_lens in ([1], [7], [63], [64], [512], [2047], [0, 7, 512, 2047]):
                with self.subTest(l_ext=l_ext, prefix_lens=prefix_lens):
                    inputs = _build_inputs(
                        prefix_lens=prefix_lens,
                        l_ext=l_ext,
                        h_q=h_q,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        h_kv=h_kv,
                        cache_dtype=torch.float8_e4m3fn,
                    )
                    (
                        q,
                        k,
                        v,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                    ) = inputs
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
                        l_ext,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        bf16_dot=True,
                    )
                    out = torch.empty_like(q)
                    ran = verify_shared_kv_fwd(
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
                        l_ext,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        allow_sliding_window=True,
                        bf16_dot=True,
                    )
                    self.assertTrue(ran)
                    self.assertFalse(torch.isnan(out).any())
                    torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_kimi_k31_dspark_windowed_padded_six_head_tile_large_bs(self):
        h_q, h_kv, head_dim, swa, l_ext = 12, 2, 64, 2047, 7
        sm_scale = head_dim**-0.5
        for bs in (2, 8, 32):
            with self.subTest(bs=bs):
                prefix_lens = [2047 if i % 3 else 63 for i in range(bs)]
                inputs = _build_inputs(
                    prefix_lens=prefix_lens,
                    l_ext=l_ext,
                    h_q=h_q,
                    head_dim=head_dim,
                    v_head_dim=head_dim,
                    h_kv=h_kv,
                    cache_dtype=torch.float8_e4m3fn,
                )
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = inputs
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
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    bf16_dot=True,
                )
                out = torch.empty_like(q)
                ran = verify_shared_kv_fwd(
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
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    allow_sliding_window=True,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                self.assertFalse(torch.isnan(out).any())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        # The bs==1 2-head tile variant caps its workspace at 1 request even when max_bs is large.
        vk_bs1 = _get_vmla(
            256, 12, 64, 64, 7, torch.device("cuda"), 6, WindowedVerifyMLA, bs=1
        )
        vk_bs2 = _get_vmla(
            256, 12, 64, 64, 7, torch.device("cuda"), 6, WindowedVerifyMLA, bs=2
        )
        self.assertEqual(vk_bs1.block_h, 2)
        self.assertEqual(vk_bs1.max_bs, 1)
        self.assertEqual(vk_bs2.block_h, 8)
        self.assertGreaterEqual(vk_bs2.max_bs, 256)

    def test_kimi_k31_dspark_window_2047_boundary_and_wrapped_ring(self):
        h_q, h_kv, head_dim, swa, l_ext = 12, 2, 64, 2047, 7
        sm_scale = head_dim**-0.5
        device = "cuda"
        ring_rows = 2055
        q = torch.zeros(l_ext, h_q, head_dim, dtype=torch.bfloat16, device=device)
        q[:, :, 0] = 16.0
        k = torch.zeros(l_ext, h_kv, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.zeros(l_ext, h_kv, head_dim, dtype=torch.bfloat16, device=device)
        k[2, :, 0] = 6.0
        v[2, :, 1] = 10.0
        k_buffer = torch.zeros(
            ring_rows, h_kv, head_dim, dtype=torch.bfloat16, device=device
        )
        v_buffer = torch.zeros(
            ring_rows, h_kv, head_dim, dtype=torch.bfloat16, device=device
        )
        kv_indices = (
            torch.arange(swa, dtype=torch.int64, device=device) + 1500
        ) % ring_rows
        oldest_slot = int(kv_indices[0].item())
        k_buffer[oldest_slot, :, 0] = 6.0
        v_buffer[oldest_slot, :, 2] = 12.0
        k_buffer_fp8 = k_buffer.to(torch.float8_e4m3fn)
        v_buffer_fp8 = v_buffer.to(torch.float8_e4m3fn)
        qo_indptr = torch.tensor([0, l_ext], dtype=torch.int32, device=device)
        kv_indptr = torch.tensor([0, swa], dtype=torch.int32, device=device)

        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            k_buffer_fp8,
            v_buffer_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            l_ext,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        out = torch.empty_like(q)
        ran = verify_shared_kv_fwd(
            q,
            k,
            v,
            out,
            k_buffer_fp8,
            v_buffer_fp8,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            l_ext,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            allow_sliding_window=True,
            bf16_dot=True,
        )
        self.assertTrue(ran)
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)
        self.assertGreater(out[0, :, 2].min().item(), 1.0)
        self.assertLess(out[1, :, 2].abs().max().item(), 1e-3)
        self.assertLess(out[:2, :, 1].abs().max().item(), 1e-3)

    def test_non_windowed_empty_prefix_row_and_mha_group_one(self):
        for h_q, h_kv, prefix_lens in ((12, 2, [0, 64]), (2, 2, [128])):
            with self.subTest(h_q=h_q, h_kv=h_kv, prefix_lens=prefix_lens):
                l_ext, head_dim = 7, 64
                inputs = _build_inputs(
                    prefix_lens=prefix_lens,
                    l_ext=l_ext,
                    h_q=h_q,
                    head_dim=head_dim,
                    v_head_dim=head_dim,
                    h_kv=h_kv,
                    cache_dtype=torch.bfloat16,
                )
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = inputs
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
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=head_dim**-0.5,
                )
                out = torch.empty_like(q)
                ran = verify_shared_kv_fwd(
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
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=head_dim**-0.5,
                )
                self.assertTrue(ran)
                self.assertFalse(torch.isnan(out).any())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_windowed_declines_custom_mask(self):
        inputs = _build_inputs(
            prefix_lens=[64],
            l_ext=7,
            h_q=12,
            head_dim=64,
            v_head_dim=64,
            h_kv=2,
            cache_dtype=torch.float8_e4m3fn,
        )
        q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = inputs
        custom_mask = torch.ones((7 * (64 + 7),), dtype=torch.bool, device=q.device)
        mask_indptr = torch.tensor(
            [0, custom_mask.numel()], dtype=torch.int64, device=q.device
        )
        out = torch.empty_like(q)
        ran = verify_shared_kv_fwd(
            q,
            k,
            v,
            out,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
            custom_mask,
            True,
            mask_indptr,
            7,
            1.0,
            1.0,
            sm_scale=64**-0.5,
            sliding_window_size=2047,
            allow_sliding_window=True,
            bf16_dot=True,
        )
        self.assertFalse(ran)

    def test_nonfinite_committed_key_nan_propagation_and_neg_inf_prefix(self):
        for swa, allow_swa in ((-1, False), (2047, True)):
            for bad_val in (float("nan"), float("inf")):
                with self.subTest(swa=swa, bad_val=bad_val):
                    inputs = _build_inputs(
                        prefix_lens=[128],
                        l_ext=7,
                        h_q=12,
                        head_dim=64,
                        v_head_dim=64,
                        h_kv=2,
                        cache_dtype=torch.bfloat16,
                    )
                    (
                        q,
                        k,
                        v,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                    ) = inputs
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
                    ran = verify_shared_kv_fwd(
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

            # All -inf prefix scores must fall back to the finite draft rows without NaN.
            with self.subTest(swa=swa, bad_val=float("-inf")):
                inputs = _build_inputs(
                    prefix_lens=[128],
                    l_ext=7,
                    h_q=12,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=2,
                    cache_dtype=torch.bfloat16,
                )
                q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = inputs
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
                ran = verify_shared_kv_fwd(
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
                inputs = _build_inputs(
                    prefix_lens=[128, 128],
                    l_ext=7,
                    h_q=12,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=2,
                    cache_dtype=torch.bfloat16,
                )
                q, k, v, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices = inputs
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
                ran = verify_shared_kv_fwd(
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

    def test_draft_verify_mla_shrinks_block_h_for_mha_group_one(self):
        from sglang.kernels.ops.attention.verify_mla_draft import DraftVerifyMLA

        vk = _get_vmla(
            4,
            2,
            576,
            512,
            7,
            torch.device("cuda"),
            kv_group_num=1,
            vmla_cls=DraftVerifyMLA,
        )
        self.assertEqual(vk.block_h, 1)


if __name__ == "__main__":
    unittest.main()
