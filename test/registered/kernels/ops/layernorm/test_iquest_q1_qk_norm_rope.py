import unittest

import torch

from sglang.kernels.ops.layernorm.iquest_qk_norm_rope import (
    can_use_fused_qk_norm_rope,
    fused_qk_norm_rope,
)
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.models.iquest_q1 import IQuestQ1RMSNorm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


def _reference_qk_norm_rope(
    qkv: torch.Tensor,
    q_norm: IQuestQ1RMSNorm,
    k_norm: IQuestQ1RMSNorm,
    rotary_emb: RotaryEmbedding,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
):
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q_norm(q.view(-1, num_q_heads, head_dim)).view(q.shape)
    k = k_norm(k.view(-1, num_kv_heads, head_dim)).view(k.shape)
    return rotary_emb.forward_native(positions, q, k)


class TestIQuestQ1FusedQKNormRoPE(CustomTestCase):
    def test_matches_reference_partial_and_full_rope(self):
        torch.manual_seed(17)
        eps = 1e-6
        max_pos = 2048
        configs = [
            # (num_tokens, num_q_heads, num_kv_heads, head_dim, rope_dim, dtype)
            (0, 6, 1, 128, 64, torch.bfloat16),
            (1, 6, 1, 128, 64, torch.bfloat16),
            (7, 6, 1, 128, 64, torch.bfloat16),
            (16, 48, 8, 128, 64, torch.bfloat16),
            (129, 6, 1, 128, 128, torch.bfloat16),
            (37, 8, 2, 64, 32, torch.float16),
            (19, 6, 1, 128, 64, torch.float32),
        ]
        for num_tokens, num_q, num_kv, head_dim, rope_dim, dtype in configs:
            with self.subTest(
                num_tokens=num_tokens,
                num_q=num_q,
                num_kv=num_kv,
                head_dim=head_dim,
                rope_dim=rope_dim,
                dtype=dtype,
            ):
                q_size = num_q * head_dim
                kv_size = num_kv * head_dim
                qkv = torch.randn(
                    num_tokens, q_size + 2 * kv_size, device="cuda", dtype=dtype
                )
                positions = torch.randint(
                    0, max_pos, (num_tokens,), device="cuda", dtype=torch.int64
                )
                q_norm = IQuestQ1RMSNorm(head_dim, eps=eps).to(
                    device="cuda", dtype=dtype
                )
                k_norm = IQuestQ1RMSNorm(head_dim, eps=eps).to(
                    device="cuda", dtype=dtype
                )
                q_norm.weight.data.normal_()
                k_norm.weight.data.normal_()
                rotary_emb = RotaryEmbedding(
                    head_size=head_dim,
                    rotary_dim=rope_dim,
                    max_position_embeddings=max_pos,
                    base=1000000,
                    is_neox_style=True,
                    dtype=dtype,
                ).to(device="cuda")

                expected_q, expected_k = _reference_qk_norm_rope(
                    qkv, q_norm, k_norm, rotary_emb, positions, num_q, num_kv, head_dim
                )
                actual_q, actual_k = fused_qk_norm_rope(
                    qkv,
                    q_norm.weight,
                    k_norm.weight,
                    positions,
                    rotary_emb.cos_sin_cache,
                    eps,
                    num_q,
                    num_kv,
                    head_dim,
                    rope_dim,
                )

                self.assertEqual(actual_q.shape, expected_q.shape)
                self.assertEqual(actual_k.shape, expected_k.shape)
                self.assertEqual(actual_q.dtype, dtype)
                self.assertEqual(actual_k.dtype, dtype)
                self.assertTrue(actual_q.is_contiguous())
                self.assertTrue(actual_k.is_contiguous())

                if dtype == torch.float32:
                    rtol, atol = 1e-5, 1e-5
                elif dtype == torch.float16:
                    rtol, atol = 1e-2, 1e-2
                else:
                    rtol, atol = 2e-2, 2e-2
                torch.testing.assert_close(actual_q, expected_q, rtol=rtol, atol=atol)
                torch.testing.assert_close(actual_k, expected_k, rtol=rtol, atol=atol)

    def test_row_strided_qkv_and_guard_rejections(self):
        torch.manual_seed(31)
        eps = 1e-6
        num_q, num_kv, head_dim, rope_dim = 6, 1, 128, 64
        q_size, kv_size = num_q * head_dim, num_kv * head_dim
        base = torch.randn(
            18, q_size + 2 * kv_size, device="cuda", dtype=torch.bfloat16
        )
        qkv = base[::2]
        self.assertFalse(qkv.is_contiguous())
        positions = torch.arange(qkv.shape[0], device="cuda", dtype=torch.int64)
        q_norm = IQuestQ1RMSNorm(head_dim, eps=eps).to(
            device="cuda", dtype=torch.bfloat16
        )
        k_norm = IQuestQ1RMSNorm(head_dim, eps=eps).to(
            device="cuda", dtype=torch.bfloat16
        )
        q_norm.weight.data.normal_()
        k_norm.weight.data.normal_()
        rotary_emb = RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=rope_dim,
            max_position_embeddings=128,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
        ).to(device="cuda")

        expected_q, expected_k = _reference_qk_norm_rope(
            qkv, q_norm, k_norm, rotary_emb, positions, num_q, num_kv, head_dim
        )
        actual_q, actual_k = fused_qk_norm_rope(
            qkv,
            q_norm.weight,
            k_norm.weight,
            positions,
            rotary_emb.cos_sin_cache,
            eps,
            num_q,
            num_kv,
            head_dim,
            rope_dim,
        )
        torch.testing.assert_close(actual_q, expected_q, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual_k, expected_k, rtol=2e-2, atol=2e-2)

        # Non-power-of-two head_dim and 2D positions must be rejected by the guard.
        self.assertFalse(
            can_use_fused_qk_norm_rope(
                qkv,
                torch.ones(96, device="cuda", dtype=torch.bfloat16),
                torch.ones(96, device="cuda", dtype=torch.bfloat16),
                positions,
                rotary_emb.cos_sin_cache,
                num_q,
                num_kv,
                96,
                rope_dim,
            )
        )
        self.assertFalse(
            can_use_fused_qk_norm_rope(
                qkv,
                q_norm.weight,
                k_norm.weight,
                positions.unsqueeze(0),
                rotary_emb.cos_sin_cache,
                num_q,
                num_kv,
                head_dim,
                rope_dim,
            )
        )


if __name__ == "__main__":
    unittest.main()
