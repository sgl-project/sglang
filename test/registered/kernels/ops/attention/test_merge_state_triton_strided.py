"""Regression tests for strided inputs and outputs in merge_state_triton."""

import unittest

import torch
from sglang.kernels.ops.attention.merge_state import merge_state_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


def _reference(prefix, p_lse, suffix, s_lse):
    lse = torch.logaddexp(p_lse.float(), s_lse.float())
    p_w = torch.exp(p_lse.float() - lse).unsqueeze(-1)
    s_w = torch.exp(s_lse.float() - lse).unsqueeze(-1)
    return prefix.float() * p_w + suffix.float() * s_w, lse


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMergeStateTritonStrided(CustomTestCase):
    def _make_contiguous(self, num_tokens, num_heads, head_size, dtype):
        torch.manual_seed(0)
        prefix = torch.randn(
            num_tokens, num_heads, head_size, device="cuda", dtype=dtype
        )
        suffix = torch.randn_like(prefix)
        p_lse = torch.randn(num_tokens, num_heads, device="cuda", dtype=torch.float32)
        s_lse = torch.randn_like(p_lse)
        return prefix, p_lse, suffix, s_lse

    def test_strided_output_no_oob_write(self):
        """Writing into a strided output view must not corrupt adjacent storage."""
        num_tokens, num_heads, head_size = 8, 4, 80
        canary = 1024.0
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            prefix, p_lse, suffix, s_lse = self._make_contiguous(
                num_tokens, num_heads, head_size, dtype
            )
            ref_out, ref_lse = _reference(prefix, p_lse, suffix, s_lse)

            out_backing = torch.full(
                (num_tokens, num_heads + 4, head_size + 16),
                canary,
                device="cuda",
                dtype=dtype,
            )
            lse_backing = torch.full(
                (num_tokens, num_heads + 4),
                canary,
                device="cuda",
                dtype=torch.float32,
            )
            out_view = out_backing[:, :num_heads, :head_size]
            lse_view = lse_backing[:, :num_heads]
            self.assertFalse(out_view.is_contiguous())
            self.assertFalse(lse_view.is_contiguous())

            out, out_lse = merge_state_triton(
                prefix, p_lse, suffix, s_lse, output=out_view, output_lse=lse_view
            )
            self.assertEqual(out.data_ptr(), out_view.data_ptr())
            self.assertEqual(out_lse.data_ptr(), lse_view.data_ptr())

            tol = (
                2e-2
                if dtype == torch.bfloat16
                else (1e-2 if dtype == torch.float16 else 1e-5)
            )
            torch.testing.assert_close(out.float(), ref_out, atol=tol, rtol=tol)
            torch.testing.assert_close(out_lse, ref_lse, atol=1e-5, rtol=1e-5)

            # Adjacent canary elements outside the active slice must remain untouched.
            torch.testing.assert_close(
                out_backing[:, num_heads:, :],
                torch.full_like(out_backing[:, num_heads:, :], canary),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                out_backing[:, :num_heads, head_size:],
                torch.full_like(out_backing[:, :num_heads, head_size:], canary),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                lse_backing[:, num_heads:],
                torch.full_like(lse_backing[:, num_heads:], canary),
                atol=0,
                rtol=0,
            )

    def test_strided_inputs_and_transposed_views(self):
        """Sliced and transposed input/output views must match contiguous merge."""
        num_tokens, num_heads = 11, 4
        canary = 1024.0
        for head_size in (64, 80, 128):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                prefix, p_lse, suffix, s_lse = self._make_contiguous(
                    num_tokens, num_heads, head_size, dtype
                )
                ref_out, ref_lse = _reference(prefix, p_lse, suffix, s_lse)

                # Head-sliced non-contiguous inputs with canary padding.
                p_buf = torch.full(
                    (num_tokens, num_heads + 3, head_size + 8),
                    canary,
                    device="cuda",
                    dtype=dtype,
                )
                s_buf = torch.full_like(p_buf, canary)
                p_buf[:, :num_heads, :head_size] = prefix
                s_buf[:, :num_heads, :head_size] = suffix
                p_lse_buf = torch.full(
                    (num_tokens, num_heads + 3),
                    canary,
                    device="cuda",
                    dtype=torch.float32,
                )
                s_lse_buf = torch.full_like(p_lse_buf, canary)
                p_lse_buf[:, :num_heads] = p_lse
                s_lse_buf[:, :num_heads] = s_lse

                out_sliced, lse_sliced = merge_state_triton(
                    p_buf[:, :num_heads, :head_size],
                    p_lse_buf[:, :num_heads],
                    s_buf[:, :num_heads, :head_size],
                    s_lse_buf[:, :num_heads],
                )
                tol = (
                    2e-2
                    if dtype == torch.bfloat16
                    else (1e-2 if dtype == torch.float16 else 1e-5)
                )
                torch.testing.assert_close(
                    out_sliced.float(), ref_out, atol=tol, rtol=tol
                )
                torch.testing.assert_close(lse_sliced, ref_lse, atol=1e-5, rtol=1e-5)

                # Transposed [H, T, D] -> [T, H, D] views with output=None
                # (empty_like preserves transposed strides).
                p_t = prefix.transpose(0, 1).contiguous().transpose(0, 1)
                s_t = suffix.transpose(0, 1).contiguous().transpose(0, 1)
                pl_t = p_lse.transpose(0, 1).contiguous().transpose(0, 1)
                sl_t = s_lse.transpose(0, 1).contiguous().transpose(0, 1)
                out_t, lse_t = merge_state_triton(p_t, pl_t, s_t, sl_t)
                torch.testing.assert_close(out_t.float(), ref_out, atol=tol, rtol=tol)
                torch.testing.assert_close(lse_t, ref_lse, atol=1e-5, rtol=1e-5)

                # Non-unit inner head-dim stride (stride(2) == 2) with canary odd lanes.
                p_inner = torch.full(
                    (num_tokens, num_heads, head_size * 2),
                    canary,
                    device="cuda",
                    dtype=dtype,
                )
                s_inner = torch.full_like(p_inner, canary)
                o_inner = torch.full_like(p_inner, canary)
                p_inner[:, :, ::2] = prefix
                s_inner[:, :, ::2] = suffix
                out_in, lse_in = merge_state_triton(
                    p_inner[:, :, ::2],
                    p_lse,
                    s_inner[:, :, ::2],
                    s_lse,
                    output=o_inner[:, :, ::2],
                )
                torch.testing.assert_close(out_in.float(), ref_out, atol=tol, rtol=tol)
                torch.testing.assert_close(lse_in, ref_lse, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(
                    o_inner[:, :, 1::2],
                    torch.full_like(o_inner[:, :, 1::2], canary),
                    atol=0,
                    rtol=0,
                )


if __name__ == "__main__":
    unittest.main()
