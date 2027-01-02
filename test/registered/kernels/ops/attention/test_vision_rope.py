"""Vision RoPE parity (complex interleaved & NeoX) and input constraints."""

import unittest

import torch

from sglang.kernels.ops.attention.vision_rope import (
    apply_fused_qk_complex_rope,
    apply_fused_qk_complex_rope_inplace,
    apply_fused_qk_neox_rope,
    can_use_fused_qk_neox_rope,
    prepare_fused_qk_complex_rope_inplace,
)
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=35, stage="base-a-jit-kernel-unit", runner_config="amd")


def _neox_reference(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
):
    if cos.shape[-1] * 2 == q.shape[-1]:
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
    return apply_rotary_pos_emb_native_eager(q, k, cos, sin)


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

    def test_vision_neox_rope_head_dims_and_dtypes(self):
        # include non-power-of-2 head dims (e.g. 72 = 1152 / 16, 80, 96)
        cases = [
            (1, 16, 16, 72, torch.bfloat16, torch.float32, False),
            (37, 16, 16, 72, torch.bfloat16, torch.bfloat16, False),
            (3800, 16, 16, 72, torch.bfloat16, torch.float32, False),
            (256, 16, 16, 64, torch.bfloat16, torch.float32, True),
            (192, 16, 16, 80, torch.float16, torch.float32, False),
            (128, 12, 12, 96, torch.float16, torch.float16, True),
            (320, 16, 16, 128, torch.bfloat16, torch.bfloat16, True),
            (64, 8, 8, 256, torch.float32, torch.float32, False),
            (32, 32, 32, 256, torch.bfloat16, torch.float32, False),
            (129, 16, 4, 72, torch.bfloat16, torch.float32, False),
        ]
        for (
            n_tokens,
            n_q_heads,
            n_k_heads,
            head_dim,
            dtype,
            cs_dtype,
            full_cs,
        ) in cases:
            with self.subTest(
                n_tokens=n_tokens,
                n_q_heads=n_q_heads,
                n_k_heads=n_k_heads,
                head_dim=head_dim,
                dtype=dtype,
                cs_dtype=cs_dtype,
                full_cs=full_cs,
            ):
                torch.manual_seed(7)
                if n_q_heads == n_k_heads:
                    qkv = torch.randn(
                        n_tokens, 3, n_q_heads, head_dim, device="cuda", dtype=dtype
                    )
                    q, k, _ = qkv.unbind(1)
                else:
                    q_size = n_q_heads * head_dim
                    kv_size = n_k_heads * head_dim
                    qkv = torch.randn(
                        n_tokens, q_size + 2 * kv_size, device="cuda", dtype=dtype
                    )
                    q_raw, k_raw, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
                    q = q_raw.reshape(n_tokens, n_q_heads, head_dim)
                    k = k_raw.reshape(n_tokens, n_k_heads, head_dim)

                angles = torch.randn(n_tokens, head_dim // 2, device="cuda")
                if full_cs:
                    angles = torch.cat([angles, angles], dim=-1)
                cos = angles.cos().to(cs_dtype)
                sin = angles.sin().to(cs_dtype)

                self.assertTrue(can_use_fused_qk_neox_rope(q, k, cos, sin))
                actual_q, actual_k = apply_fused_qk_neox_rope(q, k, cos, sin)
                expected_q, expected_k = _neox_reference(q, k, cos, sin)

                if dtype == torch.float32:
                    atol, rtol = 1e-5, 1e-5
                else:
                    # fma contraction vs separate mul+add can round a tie by 1 ULP,
                    # which scales with |x| * eps once |x| >= 2
                    eps = torch.finfo(dtype).eps
                    atol, rtol = eps, eps
                torch.testing.assert_close(actual_q, expected_q, rtol=rtol, atol=atol)
                torch.testing.assert_close(actual_k, expected_k, rtol=rtol, atol=atol)

    def test_vision_neox_rope_cuda_graph_capture_and_replay(self):
        torch.manual_seed(11)
        n_tokens, n_heads, head_dim = 512, 16, 72
        qkv = torch.randn(
            n_tokens, 3, n_heads, head_dim, device="cuda", dtype=torch.bfloat16
        )
        q, k, _ = qkv.unbind(1)
        angles = torch.randn(n_tokens, head_dim // 2, device="cuda")
        cos = angles.cos().to(torch.bfloat16)
        sin = angles.sin().to(torch.bfloat16)

        # warm up Triton JIT before capture
        apply_fused_qk_neox_rope(q, k, cos, sin)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_q, out_k = apply_fused_qk_neox_rope(q, k, cos, sin)

        for seed in (12, 13):
            torch.manual_seed(seed)
            qkv.copy_(
                torch.randn(
                    n_tokens, 3, n_heads, head_dim, device="cuda", dtype=torch.bfloat16
                )
            )
            new_angles = torch.randn(n_tokens, head_dim // 2, device="cuda")
            cos.copy_(new_angles.cos().to(torch.bfloat16))
            sin.copy_(new_angles.sin().to(torch.bfloat16))
            graph.replay()
            torch.cuda.synchronize()
            expected_q, expected_k = _neox_reference(q, k, cos, sin)
            eps = torch.finfo(torch.bfloat16).eps
            torch.testing.assert_close(out_q, expected_q, rtol=eps, atol=eps)
            torch.testing.assert_close(out_k, expected_k, rtol=eps, atol=eps)

    def test_vision_neox_rope_guard_rejects_unsupported_inputs(self):
        q = torch.randn(16, 4, 72, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(16, 4, 72, device="cuda", dtype=torch.bfloat16)
        cos = torch.ones(16, 36, device="cuda", dtype=torch.float32)
        sin = torch.zeros(16, 36, device="cuda", dtype=torch.float32)
        self.assertTrue(can_use_fused_qk_neox_rope(q, k, cos, sin))

        self.assertFalse(
            can_use_fused_qk_neox_rope(q.cpu(), k.cpu(), cos.cpu(), sin.cpu())
        )
        self.assertFalse(
            can_use_fused_qk_neox_rope(
                torch.empty(0, 4, 72, device="cuda", dtype=torch.bfloat16),
                torch.empty(0, 4, 72, device="cuda", dtype=torch.bfloat16),
                torch.empty(0, 36, device="cuda", dtype=torch.float32),
                torch.empty(0, 36, device="cuda", dtype=torch.float32),
            )
        )
        self.assertFalse(
            can_use_fused_qk_neox_rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        )
        self.assertFalse(
            can_use_fused_qk_neox_rope(
                torch.randn(16, 4, 74, device="cuda", dtype=torch.bfloat16),
                torch.randn(16, 4, 74, device="cuda", dtype=torch.bfloat16),
                cos,
                sin,
            )
        )


if __name__ == "__main__":
    unittest.main()
