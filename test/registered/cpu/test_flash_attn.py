import unittest

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import parametrize, precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=54, suite="extra-test-cpu-intel")

flash_attn_varlen_func = torch.ops.sgl_kernel.flash_attn_varlen_func

torch.manual_seed(1234)


def flash_attn_varlen_ref(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    is_causal,
    enable_gqa,
    softmax_scale=None,
):
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    batch = len(cu_k) - 1

    # [T, H, D] -> [1, H, T, D]
    q, k, v = [x.unsqueeze(0).transpose(1, 2) for x in [q, k, v]]

    B, H, T, D = q.shape
    out = torch.empty(B, H, T, v.size(-1), dtype=q.dtype)
    for b in range(batch):
        start_q, end_q = cu_q[b], cu_q[b + 1]
        start_k, end_k = cu_k[b], cu_k[b + 1]
        sq = end_q - start_q
        sk = end_k - start_k

        q_b = q[:, :, start_q:end_q, :]
        k_b = k[:, :, start_k:end_k, :]
        v_b = v[:, :, start_k:end_k, :]

        if is_causal and sq != sk:
            # Tri Dao FA2/FA3 bottom-right causal alignment: col <= row + sk - sq
            row_idx = torch.arange(sq).unsqueeze(1)
            col_idx = torch.arange(sk).unsqueeze(0)
            attn_mask = col_idx <= (row_idx + sk - sq)
            # Rows with all-False mask must produce 0 (not NaN)
            empty_rows = ~attn_mask.any(dim=1)
            if empty_rows.any():
                attn_mask_safe = attn_mask.clone()
                attn_mask_safe[empty_rows, 0] = True
                res = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    attn_mask=attn_mask_safe,
                    enable_gqa=enable_gqa,
                    scale=softmax_scale,
                )
                res[:, :, empty_rows, :] = 0
                out[:, :, start_q:end_q, :] = res
            else:
                out[:, :, start_q:end_q, :] = F.scaled_dot_product_attention(
                    q_b,
                    k_b,
                    v_b,
                    attn_mask=attn_mask,
                    enable_gqa=enable_gqa,
                    scale=softmax_scale,
                )
        else:
            out[:, :, start_q:end_q, :] = F.scaled_dot_product_attention(
                q_b,
                k_b,
                v_b,
                is_causal=is_causal,
                enable_gqa=enable_gqa,
                scale=softmax_scale,
            )

    # [1, H, T, D] -> [T, H, D]
    return out.transpose(1, 2).squeeze(0)


# faster version ref kernel for non varlen case
def flash_attn_non_varlen_ref(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    is_causal,
    enable_gqa,
    softmax_scale=None,
):
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    batch = len(cu_k) - 1

    B_T, H, D = q.shape
    T = B_T // batch

    # [T, H, D] -> [1, H, T, D]
    q, k, v = [x.reshape(batch, T, H, D).transpose(1, 2) for x in [q, k, v]]

    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        enable_gqa=enable_gqa,
        scale=softmax_scale,
    )
    # [B, H, T, D] -> [B * T, H, D]
    return out.transpose(1, 2).reshape(batch * T, H, D)


class TestFlashAttn(CustomTestCase):
    @parametrize(
        batch=[4],
        max_seqlen_q=[35, 96],
        max_seqlen_k=[35, 96],
        num_heads=[16],
        num_heads_kv=[16, 2],
        head_dim=[32, 48],  # test when D is not 32x
        head_dim_v=[32],
        is_causal=[True, False],
        softmax_scale=[None, 0.2],
    )
    def test_flash_attn_varlen(
        self,
        batch,
        max_seqlen_q,
        max_seqlen_k,
        num_heads,
        num_heads_kv,
        head_dim,
        head_dim_v,
        is_causal,
        softmax_scale,
    ):
        dtype = torch.bfloat16

        # random seqlens for k and kv
        seqlens_q = torch.randint(1, max_seqlen_q, (batch,), dtype=torch.int32)
        seqlens_k = torch.randint(1, max_seqlen_k, (batch,), dtype=torch.int32)
        cu_seqlens_q = torch.zeros((batch + 1,), dtype=torch.int32)
        cu_seqlens_k = torch.zeros((batch + 1,), dtype=torch.int32)
        cu_seqlens_q[1:] = torch.cumsum(seqlens_q, 0)
        cu_seqlens_k[1:] = torch.cumsum(seqlens_k, 0)

        sum_seqlen_q = seqlens_q.sum().item()
        sum_seqlen_k = seqlens_k.sum().item()
        q = torch.randn(sum_seqlen_q, num_heads, head_dim).to(dtype)
        k = torch.randn(sum_seqlen_k, num_heads_kv, head_dim).to(dtype)
        v = torch.randn(sum_seqlen_k, num_heads_kv, head_dim_v).to(dtype)

        out_ref = flash_attn_varlen_ref(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            is_causal=is_causal,
            enable_gqa=num_heads != num_heads_kv,
            softmax_scale=softmax_scale,
        )

        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=seqlens_q.max().item(),
            max_seqlen_k=seqlens_k.max().item(),
            softmax_scale=softmax_scale,
            causal=is_causal,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)

    # test with large size to capture overflow issue
    @parametrize(
        batch=[4097],
        max_seqlen_q=[4097],
        max_seqlen_k=[4097],
        num_heads=[4],
        num_heads_kv=[4],
        head_dim=[32],
        head_dim_v=[32],
        is_causal=[False],
        softmax_scale=[None, 0.2],
    )
    def test_flash_attn_large_size(
        self,
        batch,
        max_seqlen_q,
        max_seqlen_k,
        num_heads,
        num_heads_kv,
        head_dim,
        head_dim_v,
        is_causal,
        softmax_scale,
    ):
        dtype = torch.bfloat16

        # test the non varlen case
        seqlens_q = torch.full((batch,), max_seqlen_q, dtype=torch.int32)
        seqlens_k = torch.full((batch,), max_seqlen_k, dtype=torch.int32)

        cu_seqlens_q = torch.zeros((batch + 1,), dtype=torch.int32)
        cu_seqlens_k = torch.zeros((batch + 1,), dtype=torch.int32)
        cu_seqlens_q[1:] = torch.cumsum(seqlens_q, 0)
        cu_seqlens_k[1:] = torch.cumsum(seqlens_k, 0)

        sum_seqlen_q = seqlens_q.sum().item()
        sum_seqlen_k = seqlens_k.sum().item()
        q = torch.randn(sum_seqlen_q, num_heads, head_dim).to(dtype)
        k = torch.randn(sum_seqlen_k, num_heads_kv, head_dim).to(dtype)
        v = torch.randn(sum_seqlen_k, num_heads_kv, head_dim_v).to(dtype)

        out_ref = flash_attn_non_varlen_ref(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            is_causal=is_causal,
            enable_gqa=num_heads != num_heads_kv,
            softmax_scale=softmax_scale,
        )

        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=seqlens_q.max().item(),
            max_seqlen_k=seqlens_k.max().item(),
            softmax_scale=softmax_scale,
            causal=is_causal,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)

    def _test_flash_attn_large_seq_causal_mask_once(self, seqlens):
        dtype = torch.bfloat16
        num_heads = 8
        num_heads_kv = 2
        head_dim = 64

        seqlens_t = torch.tensor(seqlens, dtype=torch.int32)
        cu_seqlens = torch.zeros(len(seqlens) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.cumsum(seqlens_t, 0)
        total = cu_seqlens[-1].item()
        max_seqlen = seqlens_t.max().item()

        q = torch.randn(total, num_heads, head_dim, dtype=dtype)
        k = torch.randn(total, num_heads_kv, head_dim, dtype=dtype)
        v = torch.randn(total, num_heads_kv, head_dim, dtype=dtype)

        out_ref = flash_attn_varlen_ref(
            q, k, v, cu_seqlens, cu_seqlens, is_causal=True, enable_gqa=True
        )
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=True,
        )

        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)

    def test_flash_attn_large_seq_causal_mask(self):
        # Non-varlen path: single sequence, has_varlen_sequences returns False
        # → dispatches to flash_attn_kernel_impl.
        self._test_flash_attn_large_seq_causal_mask_once([5000])
        # Varlen path: sequences with different lengths, has_varlen_sequences
        # returns True → dispatches to flash_attn_varlen_kernel_impl
        self._test_flash_attn_large_seq_causal_mask_once([5000, 4999])

    def test_zero_kv_heads_raises(self):
        dtype = torch.bfloat16
        q = torch.randn(4, 2, 32, dtype=dtype)
        k = torch.randn(4, 0, 32, dtype=dtype)
        v = torch.randn(4, 0, 32, dtype=dtype)
        for cu_seqlens in (
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([0, 1, 4], dtype=torch.int32),
        ):
            with self.assertRaisesRegex(RuntimeError, "num_heads_kv must be positive"):
                flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, 4, 4, causal=True
                )

    def test_flash_attn_fa3_api_compat(self):
        dtype = torch.bfloat16
        q = torch.randn(64, 8, 64, dtype=dtype)
        k = torch.randn(64, 8, 64, dtype=dtype)
        v = torch.randn(64, 8, 64, dtype=dtype)
        cu = torch.tensor([0, 32, 64], dtype=torch.int32)

        # Omitted max_seqlen_q/k, default causal=False, window_size=(-1, -1), pre-allocated out
        out_buf = torch.empty_like(q)
        out = flash_attn_varlen_func(q, k, v, cu, cu, window_size=(-1, -1), out=out_buf)
        self.assertEqual(out.data_ptr(), out_buf.data_ptr())
        out_ref = flash_attn_varlen_ref(
            q, k, v, cu, cu, is_causal=False, enable_gqa=False
        )
        torch.testing.assert_close(
            out_ref, out, atol=precision[dtype], rtol=precision[dtype]
        )

        # Non-contiguous (last-dim-contiguous) pre-allocated out view
        out_backing = torch.full((64, 16, 64), -1.0, dtype=dtype)
        out_view = out_backing[:, ::2, :]
        out2 = flash_attn_varlen_func(q, k, v, cu, cu, out=out_view)
        self.assertEqual(out2.data_ptr(), out_view.data_ptr())
        torch.testing.assert_close(
            out_ref, out_view, atol=precision[dtype], rtol=precision[dtype]
        )
        self.assertTrue((out_backing[:, 1::2, :] == -1.0).all())

        # Unsupported FA2/FA3 args raise RuntimeError at entry
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, window_size=(16, 0))
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, softcap=50.0)
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, return_softmax_lse=True)
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, sinks=torch.zeros(8, dtype=dtype))
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(
                q, k, v, cu, cu, seqused_q=torch.tensor([32, 32], dtype=torch.int32)
            )
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(
                q, k, v, cu, cu, page_table=torch.zeros(2, 4, dtype=torch.int32)
            )
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, attention_chunk=16)
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, num_splits=2)
        with self.assertRaises(RuntimeError):
            flash_attn_varlen_func(q, k, v, cu, cu, only_qv=True)

    def test_flash_attn_causal_bottom_right_all_masked(self):
        dtype = torch.bfloat16
        atol = rtol = precision[dtype]
        cases = [
            # seqlen_q > seqlen_k: entire leading m-blocks and rows are masked out -> 0 (no NaN)
            ([160], [32], 8, 2, 64, 64),
            # varlen mix of sq > sk, sq == sk, and sq < sk
            ([160, 48, 32], [32, 48, 100], 8, 2, 64, 64),
            # short window (32x64 tile) with sq > sk
            ([40], [10], 8, 4, 64, 64),
        ]
        for (
            seqlens_q,
            seqlens_k,
            num_heads,
            num_heads_kv,
            head_dim,
            head_dim_v,
        ) in cases:
            cu_q = torch.zeros(len(seqlens_q) + 1, dtype=torch.int32)
            cu_k = torch.zeros(len(seqlens_k) + 1, dtype=torch.int32)
            cu_q[1:] = torch.cumsum(torch.tensor(seqlens_q, dtype=torch.int32), 0)
            cu_k[1:] = torch.cumsum(torch.tensor(seqlens_k, dtype=torch.int32), 0)

            q = torch.randn(cu_q[-1].item(), num_heads, head_dim, dtype=dtype)
            k = torch.randn(cu_k[-1].item(), num_heads_kv, head_dim, dtype=dtype)
            v = torch.randn(cu_k[-1].item(), num_heads_kv, head_dim_v, dtype=dtype)

            out_ref = flash_attn_varlen_ref(
                q,
                k,
                v,
                cu_q,
                cu_k,
                is_causal=True,
                enable_gqa=num_heads != num_heads_kv,
            )
            out = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_seqlen_q=max(seqlens_q),
                max_seqlen_k=max(seqlens_k),
                causal=True,
            )
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)

    @parametrize(
        shape=[
            (16, 16, 72, 72),  # Qwen3-VL / SigLIP2 ViT (non-32-multiple D)
            (16, 16, 80, 80),  # Qwen2.5-VL ViT (non-32-multiple D)
            (8, 8, 192, 128),  # MLA-style asymmetric D != Dv
        ],
        seqlens=[[550, 550], [550, 301]],
        causal=[False, True],
    )
    def test_flash_attn_prepack_128x512_shapes(self, shape, seqlens, causal):
        # Exercises BLOCK_M=128, BLOCK_N=512 with USE_PREPACK=True for both
        # fixed-length and varlen paths.
        dtype = torch.bfloat16
        num_heads, num_heads_kv, head_dim, head_dim_v = shape

        seqlens_t = torch.tensor(seqlens, dtype=torch.int32)
        cu = torch.zeros(len(seqlens) + 1, dtype=torch.int32)
        cu[1:] = torch.cumsum(seqlens_t, 0)
        total = cu[-1].item()
        max_seqlen = seqlens_t.max().item()

        q = torch.randn(total, num_heads, head_dim, dtype=dtype)
        k = torch.randn(total, num_heads_kv, head_dim, dtype=dtype)
        v = torch.randn(total, num_heads_kv, head_dim_v, dtype=dtype)

        out_ref = flash_attn_varlen_ref(
            q,
            k,
            v,
            cu,
            cu,
            is_causal=causal,
            enable_gqa=num_heads != num_heads_kv,
        )
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu,
            cu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            causal=causal,
        )
        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)

    @parametrize(
        seqlen_q=[16, 65],  # 32x64 and 64x512 tiles
        seqlen_k=[1024],
        shape=[
            (1, 1, 64, 64),
            (2, 1, 192, 128),  # GQA + asymmetric D != Dv
        ],
        causal=[False, True],
    )
    def test_flash_attn_split_kv(self, seqlen_q, seqlen_k, shape, causal):
        # Deterministically exercises flash_attn_split_kv_impl:
        # fixed-length, max_seqlen_k > 512, total_q_tasks <= 4 < num_threads.
        dtype = torch.bfloat16
        num_heads, num_heads_kv, head_dim, head_dim_v = shape
        cu_q = torch.tensor([0, seqlen_q], dtype=torch.int32)
        cu_k = torch.tensor([0, seqlen_k], dtype=torch.int32)

        q = torch.randn(seqlen_q, num_heads, head_dim, dtype=dtype)
        k = torch.randn(seqlen_k, num_heads_kv, head_dim, dtype=dtype)
        v = torch.randn(seqlen_k, num_heads_kv, head_dim_v, dtype=dtype)

        out_ref = flash_attn_varlen_ref(
            q,
            k,
            v,
            cu_q,
            cu_k,
            is_causal=causal,
            enable_gqa=num_heads != num_heads_kv,
        )
        out_backing = torch.full(
            (seqlen_q, num_heads * 2, head_dim_v), -1.0, dtype=dtype
        )
        out_view = out_backing[:, ::2, :]
        out = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_q,
            cu_k,
            max_seqlen_q=seqlen_q,
            max_seqlen_k=seqlen_k,
            causal=causal,
            out=out_view,
        )
        self.assertEqual(out.data_ptr(), out_view.data_ptr())
        atol = rtol = precision[dtype]
        torch.testing.assert_close(out_ref, out, atol=atol, rtol=rtol)
        self.assertTrue((out_backing[:, 1::2, :] == -1.0).all())

    def test_flash_attn_empty_input(self):
        dtype = torch.bfloat16
        for cu in (
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0, 0, 0], dtype=torch.int32),
        ):
            q = torch.empty(0, 8, 64, dtype=dtype)
            k = torch.empty(0, 4, 64, dtype=dtype)
            v = torch.empty(0, 4, 32, dtype=dtype)
            out = flash_attn_varlen_func(q, k, v, cu, cu, causal=False)
            self.assertEqual(out.shape, (0, 8, 32))
            self.assertEqual(out.dtype, dtype)


if __name__ == "__main__":
    unittest.main()
