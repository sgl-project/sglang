"""Vision complex RoPE parity and input constraints."""

import unittest

import torch

from sglang.kernels.ops.attention.vision_rope import (
    apply_fused_qk_complex_rope,
    apply_fused_qk_complex_rope_inplace,
    prepare_fused_qk_complex_rope_inplace,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=25, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestVisionRoPE(CustomTestCase):
    def test_vision_rope(self):
        torch.manual_seed(4)
        qkv = torch.randn(480, 3, 12, 128, device="cuda", dtype=torch.bfloat16)
        q, k, _ = qkv.unbind(1)
        angles = torch.randn(480, 64, device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)
        freqs_expanded = freqs.unsqueeze(-2)

        def reference(x):
            value = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
            return torch.view_as_real(value * freqs_expanded).flatten(-2).type_as(x)

        actual_q, actual_k = apply_fused_qk_complex_rope(q, k, freqs)
        atol = 2 * torch.finfo(torch.bfloat16).eps
        torch.testing.assert_close(actual_q, reference(q), rtol=0, atol=atol)
        torch.testing.assert_close(actual_k, reference(k), rtol=0, atol=atol)

    def test_vision_rope_int32_offset_overflow(self):
        torch.manual_seed(4)
        qkv_projections = 3
        num_heads = 12
        head_dim = 128
        token_stride = qkv_projections * num_heads * head_dim
        int32_max = torch.iinfo(torch.int32).max
        first_overflow_row = int32_max // token_stride + 1
        tokens = first_overflow_row + 1
        qkv = torch.randn(
            tokens,
            qkv_projections,
            num_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        q, k, _ = qkv.unbind(1)
        self.assertGreater((tokens - 1) * q.stride(0), int32_max)
        angles = torch.randn(tokens, head_dim // 2, device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)

        actual_q, actual_k = apply_fused_qk_complex_rope(q, k, freqs)
        torch.cuda.synchronize()

        # Check the beginning and both sides of the overflow boundary.
        first_rows = torch.arange(16, device="cuda")
        last_rows = torch.arange(tokens - 16, tokens, device="cuda")
        rows = torch.cat((first_rows, last_rows))
        freqs_expanded = freqs[rows].unsqueeze(-2)
        for source, actual in zip((q, k), (actual_q, actual_k)):
            self.assertTrue(torch.isfinite(actual).all())
            pairs = source[rows].float().reshape(-1, num_heads, head_dim // 2, 2)
            rotated = torch.view_as_complex(pairs) * freqs_expanded
            expected = torch.view_as_real(rotated).flatten(-2).to(source.dtype)
            torch.testing.assert_close(
                actual[rows],
                expected,
                rtol=0,
                atol=2 * torch.finfo(source.dtype).eps,
            )

    def test_vision_rope_inplace(self):
        # VisionAttention hands the applier contiguous q/k, which is what the
        # in-place kernel requires; mirror that rather than qkv.unbind views.
        for dtype in (torch.bfloat16, torch.float16):
            torch.manual_seed(4)
            q = torch.randn(480, 12, 128, device="cuda", dtype=dtype)
            k = torch.randn(480, 12, 128, device="cuda", dtype=dtype)
            angles = torch.randn(480, 64, device="cuda")
            freqs = torch.polar(torch.ones_like(angles), angles)
            freqs_expanded = freqs.unsqueeze(-2)

            def reference(x):
                value = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
                return torch.view_as_real(value * freqs_expanded).flatten(-2).type_as(x)

            expected_q, expected_k = reference(q), reference(k)
            prepared = prepare_fused_qk_complex_rope_inplace(freqs)
            actual_q, actual_k = apply_fused_qk_complex_rope_inplace(q, k, prepared)

            atol = 2 * torch.finfo(dtype).eps
            torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=atol)
            torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=atol)


if __name__ == "__main__":
    unittest.main()
