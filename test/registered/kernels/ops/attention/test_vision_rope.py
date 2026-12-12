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

    def test_pixtral_rope_matches_complex_reference(self):
        from sglang.srt.models.pixtral import (
            _apply_pixtral_rotary_emb,
            apply_rotary_emb_vit,
            precompute_cos_sin_2d,
        )

        side, head_dim = 110, 128
        cos_2d, sin_2d = precompute_cos_sin_2d(
            dim=head_dim, height=side, width=side, theta=10000.0
        )
        cos_2d, sin_2d = cos_2d.cuda(), sin_2d.cuda()
        cache = torch.cat([cos_2d, sin_2d], dim=-1).view(side * side, -1)
        # Two images: 32x64 and a full 110x110 grid of patches.
        positions = torch.cat(
            [
                (r * side + c).reshape(-1)
                for r, c in (
                    torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
                    for h, w in ((32, 64), (side, side))
                )
            ]
        ).cuda()
        freqs = torch.complex(cos_2d, sin_2d).view(side * side, -1)[positions]
        for dtype in (torch.bfloat16, torch.float16):
            torch.manual_seed(4)
            q = torch.randn(positions.numel(), 16, head_dim, device="cuda", dtype=dtype)
            k = torch.randn(positions.numel(), 16, head_dim, device="cuda", dtype=dtype)
            expected_q, expected_k = apply_rotary_emb_vit(
                q.unsqueeze(0), k.unsqueeze(0), freqs_cis=freqs
            )
            actual_q, actual_k = _apply_pixtral_rotary_emb(
                q, k, (cache, positions), q.shape
            )

            eps = torch.finfo(dtype).eps
            torch.testing.assert_close(
                actual_q, expected_q.squeeze(0), rtol=2 * eps, atol=2 * eps
            )
            torch.testing.assert_close(
                actual_k, expected_k.squeeze(0), rtol=2 * eps, atol=2 * eps
            )


if __name__ == "__main__":
    unittest.main()
