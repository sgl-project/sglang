"""Fused DSpark MLA Q/K RoPE, k_pe broadcast and V zero-pad vs the eager draft path."""

import unittest

import torch

from sglang.kernels.ops.speculative.dspark_mla_qkv_rope_pad import (
    fused_dspark_mla_context_kv,
    fused_dspark_mla_qkv_rope_pad,
)
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.utils import assert_max_ulp
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEV = "cuda"
# Mistral Large 4 draft at TP4: 16 local heads, qk_nope 64, qk_rope 64, v 128.
HEADS, KV_LORA_RANK = 16, 512
# (qk_nope, qk_rope, v): ML4's draft, then a V narrower than the K head (zero tail).
DIMS = ((64, 64, 128), (128, 64, 128))
# Triton contracts x1 * cos - x2 * sin into an FMA; where the terms cancel the fp32
# results differ by ~1e-7, many bf16 ULPs of a near-zero output.
ROPE_ATOL = 1e-6


def _yarn_rope(rope_dim: int, is_neox_style: bool) -> DeepseekScalingRotaryEmbedding:
    # ML4's draft YaRN (original 512 positions), with a smaller factor to keep the table small.
    return DeepseekScalingRotaryEmbedding(
        rope_dim,
        rope_dim,
        512,
        1_000_000,
        is_neox_style,
        64.0,
        torch.float32,
        beta_fast=32,
        beta_slow=1,
        device=DEV,
    )


def _rope_ref(x, positions, cos_sin_cache, is_neox_style):
    """forward_native's rotation in fp32: [T, ..., rope] -> same shape, x.dtype."""
    cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    xf = x.float()
    if is_neox_style:
        x1, x2 = xf.chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    else:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)
    return out.to(x.dtype)


def _inputs(tokens, nope, rope, v, max_pos):
    head_dim = nope + rope
    # As in the draft forward: q and latent_pe are column slices of one GEMM output,
    # kv is the kv_b_proj output viewed per head.
    q_kv_a = torch.randn(
        tokens, HEADS * head_dim + KV_LORA_RANK + rope, device=DEV, dtype=torch.bfloat16
    )
    q_flat, latent_pe = q_kv_a.split([HEADS * head_dim, KV_LORA_RANK + rope], dim=-1)
    q = q_flat.view(tokens, HEADS, head_dim)
    k_pe = latent_pe[:, KV_LORA_RANK:]
    kv = torch.randn(tokens, HEADS, nope + v, device=DEV, dtype=torch.bfloat16)
    positions = torch.randint(0, max_pos, (tokens,), device=DEV, dtype=torch.int64)
    if tokens > 0:
        positions[0] = max_pos - 1
    return q, kv, k_pe, positions


def _eager_kv(kv, k_pe, positions, rope, nope, v_dim, head_dim):
    k_nope, v = kv.split([nope, v_dim], dim=-1)
    v = torch.nn.functional.pad(v, (0, head_dim - v_dim))
    k_rot = _rope_ref(k_pe, positions, rope.cos_sin_cache, rope.is_neox_style)
    return k_nope, k_rot, v


class TestDSparkMlaQkvRopePad(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(0)

    def _check_k_v(self, k, v, kv, k_pe, positions, rope, nope, rope_dim, v_dim):
        head_dim = nope + rope_dim
        k_nope, k_rot, v_ref = _eager_kv(
            kv, k_pe, positions, rope, nope, v_dim, head_dim
        )
        self.assertTrue(torch.equal(k[..., :nope], k_nope))
        # One shared k_pe, broadcast to every head.
        assert_max_ulp(
            k[..., nope:],
            k_rot.unsqueeze(1).expand(-1, HEADS, -1),
            max_ulp=1,
            atol=ROPE_ATOL,
        )
        self.assertTrue(torch.equal(v, v_ref))

    def test_qkv_rope_pad_matches_eager(self):
        for is_neox_style in (False, True):
            for nope, rope_dim, v_dim in DIMS:
                rope = _yarn_rope(rope_dim, is_neox_style)
                max_pos = rope.cos_sin_cache.shape[0]
                for tokens in (0, 1, 7, 333):
                    with self.subTest(
                        neox=is_neox_style, dims=(nope, rope_dim, v_dim), tokens=tokens
                    ):
                        q, kv, k_pe, positions = _inputs(
                            tokens, nope, rope_dim, v_dim, max_pos
                        )
                        q_out, k, v = fused_dspark_mla_qkv_rope_pad(
                            q,
                            kv,
                            k_pe,
                            positions,
                            rope.cos_sin_cache,
                            qk_nope_head_dim=nope,
                            qk_rope_head_dim=rope_dim,
                            v_head_dim=v_dim,
                            is_neox_style=is_neox_style,
                        )
                        self.assertTrue(torch.equal(q_out[..., :nope], q[..., :nope]))
                        assert_max_ulp(
                            q_out[..., nope:],
                            _rope_ref(
                                q[..., nope:],
                                positions,
                                rope.cos_sin_cache,
                                is_neox_style,
                            ),
                            max_ulp=1,
                            atol=ROPE_ATOL,
                        )
                        self._check_k_v(
                            k, v, kv, k_pe, positions, rope, nope, rope_dim, v_dim
                        )

    def test_context_kv_matches_eager(self):
        for is_neox_style in (False, True):
            for nope, rope_dim, v_dim in DIMS:
                rope = _yarn_rope(rope_dim, is_neox_style)
                max_pos = rope.cos_sin_cache.shape[0]
                for tokens in (0, 1, 7, 333):
                    with self.subTest(
                        neox=is_neox_style, dims=(nope, rope_dim, v_dim), tokens=tokens
                    ):
                        _, kv, k_pe, positions = _inputs(
                            tokens, nope, rope_dim, v_dim, max_pos
                        )
                        k, v = fused_dspark_mla_context_kv(
                            kv,
                            k_pe,
                            positions,
                            rope.cos_sin_cache,
                            qk_nope_head_dim=nope,
                            qk_rope_head_dim=rope_dim,
                            v_head_dim=v_dim,
                            is_neox_style=is_neox_style,
                        )
                        self._check_k_v(
                            k, v, kv, k_pe, positions, rope, nope, rope_dim, v_dim
                        )


if __name__ == "__main__":
    unittest.main()
