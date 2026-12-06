"""sgl-kernel-xpu ops MiniMax-H3 runs at quality="exact": each must equal its eager chain.

Each case needs an Intel XPU and skips when the installed sgl-kernel-xpu lacks the op.
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    can_use_fused_inplace_qknorm_rope_sycl,
    can_use_indexed_modulation_sycl,
    can_use_rmsnorm_indexed_scale_shift_sycl,
    can_use_silu_and_mul_sycl,
    fused_inplace_qknorm_rope_sycl,
    indexed_gate_bf16_sycl_,
    indexed_scale_shift_bf16_sycl_,
    rmsnorm_indexed_scale_shift_sycl,
    silu_and_mul_sycl,
)
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

# MiniMax-H3 DiT per rank at TP 4: 14 heads x 128, NeoX RoPE over 96 dims, hidden 5376
_HEADS, _HEAD_DIM, _ROPE_DIM, _HIDDEN = 14, 128, 96, 5376
_BF16 = torch.bfloat16


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _eager_neox_rope(x: torch.Tensor, cache: torch.Tensor) -> torch.Tensor:
    # rotate the first rope_dim dims as eager does; dtype follows promotion with the cache
    half = cache.shape[-1] // 2
    cos, sin = cache.split(half, dim=-1)
    cos, sin = torch.cat((cos, cos), -1).unsqueeze(1), torch.cat(
        (sin, sin), -1
    ).unsqueeze(1)
    x_rot, x_pass = x[..., : 2 * half], x[..., 2 * half :]
    x1, x2 = x_rot.chunk(2, dim=-1)
    rotated = x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin
    return torch.cat((rotated.to(x.dtype), x_pass), dim=-1)


@unittest.skipUnless(_has_xpu(), "needs an Intel XPU")
class TestMiniMaxH3XpuSyclOps(CustomTestCase):
    def test_qknorm_rope_matches_eager(self):
        if not can_use_fused_inplace_qknorm_rope_sycl(
            _HEAD_DIM, _ROPE_DIM, True, _BF16, round_norm_before_rope=True
        ):
            self.skipTest("sgl-kernel-xpu without round_norm_before_rope")
        g = torch.Generator(device="xpu").manual_seed(0)
        tokens = 4096
        q, k = torch.randn(2, tokens, _HEADS, _HEAD_DIM, device="xpu", generator=g)
        q, k = q.to(_BF16), k.to(_BF16)
        norms = [
            torch.nn.RMSNorm(_HEAD_DIM, eps=1e-5, device="xpu", dtype=_BF16)
            for _ in range(2)
        ]
        with torch.no_grad():
            for norm in norms:
                norm.weight.copy_(
                    1 + 0.2 * torch.randn(_HEAD_DIM, device="xpu", generator=g)
                )
        angles = (
            torch.randn(tokens, _ROPE_DIM // 2, device="xpu", generator=g).cumsum(0)
            * 0.01
        )
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(_BF16)
        positions = torch.arange(tokens, device="xpu")
        for cache_dtype in (_BF16, torch.float32):
            with self.subTest(cache_dtype=cache_dtype), torch.no_grad():
                c = cache.to(cache_dtype)
                ref_q, ref_k = (
                    _eager_neox_rope(n(t), c) for n, t in zip(norms, (q, k))
                )
                out_q, out_k = q.clone(), k.clone()
                fused_inplace_qknorm_rope_sycl(
                    out_q,
                    out_k,
                    norms[0].weight,
                    norms[1].weight,
                    c,
                    positions,
                    is_neox=True,
                    eps=1e-5,
                    head_dim=_HEAD_DIM,
                    rope_dim=_ROPE_DIM,
                    round_norm_before_rope=True,
                )
                self.assertTrue(torch.equal(out_q, ref_q))
                self.assertTrue(torch.equal(out_k, ref_k))

    def test_indexed_modulation_matches_eager(self):
        if not can_use_indexed_modulation_sycl():
            self.skipTest("sgl-kernel-xpu without the indexed modulation ops")
        g = torch.Generator(device="xpu").manual_seed(1)
        rows, tables = 1031, 3
        x = torch.randn(rows, _HIDDEN, device="xpu", generator=g).to(_BF16)
        table = torch.randn(tables, 3 * _HIDDEN, device="xpu", generator=g).to(_BF16)
        shift, scale, gate = table.split(_HIDDEN, dim=-1)
        other = torch.randn(rows, _HIDDEN, device="xpu", generator=g).to(_BF16)
        idx = torch.arange(rows, device="xpu") % tables
        ref = (x * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)).to(
            _BF16
        )
        self.assertTrue(
            torch.equal(
                indexed_scale_shift_bf16_sycl_(x.clone(), shift, scale, idx), ref
            )
        )
        ref = (x + gate.index_select(0, idx) * other).to(_BF16)
        self.assertTrue(
            torch.equal(indexed_gate_bf16_sycl_(x.clone(), gate, other, idx), ref)
        )

    def test_rmsnorm_indexed_scale_shift_matches_eager(self):
        g = torch.Generator(device="xpu").manual_seed(2)
        rows, tables = 1031, 3
        x = torch.randn(rows, _HIDDEN, device="xpu", generator=g).to(_BF16)
        norm = torch.nn.RMSNorm(_HIDDEN, eps=1e-6, device="xpu", dtype=_BF16)
        table = torch.randn(tables, 2 * _HIDDEN, device="xpu", generator=g).to(_BF16)
        shift, scale = table.split(_HIDDEN, dim=-1)
        idx = torch.arange(rows, device="xpu") % tables
        if not can_use_rmsnorm_indexed_scale_shift_sycl(
            x, norm.weight, shift, scale, idx
        ):
            self.skipTest("sgl-kernel-xpu without rmsnorm_indexed_scale_shift")
        with torch.no_grad():
            normed = norm(x)
            ref = (
                normed * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx)
            ).to(_BF16)
            out = rmsnorm_indexed_scale_shift_sycl(
                x, norm.weight, shift, scale, idx, 1e-6
            )
        self.assertTrue(torch.equal(out, ref))

    def test_silu_and_mul_matches_eager(self):
        g = torch.Generator(device="xpu").manual_seed(3)
        hidden = torch.randn(1031, 2 * 4096, device="xpu", generator=g).to(_BF16)
        self.assertTrue(can_use_silu_and_mul_sycl(hidden))
        gate, up = hidden.chunk(2, dim=-1)
        self.assertTrue(torch.equal(silu_and_mul_sycl(hidden), F.silu(gate) * up))


if __name__ == "__main__":
    unittest.main()
