"""Hopper prefix attention against an fp64 reference, for every kind of prefix length."""

import math
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DIM, HALF, EPS = 256, 32, 1e-6


def _norm_rope(x, gain, cos, sin):
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * gain
    a, b, rest = x.split([HALF, HALF, DIM - 2 * HALF], dim=-1)
    x = torch.cat((a * cos - b * sin, b * cos + a * sin, rest), dim=-1)
    return x.bfloat16().double()  # the attention operands are bf16


def _reference(qkv, prefix_k, prefix_v, length, cos, sin, q_gain, k_gain, heads):
    m, kv_heads = qkv.shape[0], prefix_k.shape[0]
    qkv, cos, sin = qkv.double(), cos.double()[:, None], sin.double()[:, None]
    qg, k, v = qkv.split([2 * heads * DIM, kv_heads * DIM, kv_heads * DIM], dim=-1)
    q, gate = qg.view(m, heads, 2, DIM).unbind(2)
    q = _norm_rope(q, q_gain.double(), cos, sin).transpose(0, 1)
    k = _norm_rope(k.view(m, kv_heads, DIM), k_gain.double(), cos, sin).transpose(0, 1)
    v = v.view(m, kv_heads, DIM).transpose(0, 1)
    group = heads // kv_heads
    k = torch.cat((prefix_k[:, :length].double(), k), 1).repeat_interleave(group, 0)
    v = torch.cat((prefix_v[:, :length].double(), v), 1).repeat_interleave(group, 0)
    out = torch.softmax(q @ k.mT / math.sqrt(DIM), dim=-1) @ v
    return (out.transpose(0, 1) * gate.sigmoid()).reshape(m, heads * DIM)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    "requires an SM90 GPU",
)
class TestHopperPrefixAttention(CustomTestCase):
    def _check(self, heads, kv_heads, m, length, capacity=2048):
        from sglang.kernels.ops.attention.hopper_prefix_attention import (
            hopper_prefix_attention,
        )

        torch.manual_seed(length)
        qkv = torch.randn(m, 2 * (heads + kv_heads) * DIM, device="cuda").bfloat16()
        prefix = torch.randn(2, kv_heads, capacity, DIM, device="cuda").bfloat16()
        # Slots past the length hold another request's values. Reading one breaks the comparison.
        prefix[:, :, length:] = 100.0
        angles = torch.rand(m, HALF, device="cuda") * 100
        q_gain, k_gain = 1.0 + 2.0 * torch.rand(2, DIM, device="cuda")
        args = (angles.cos(), angles.sin(), q_gain, k_gain)
        on_device = torch.tensor([length], dtype=torch.int32, device="cuda")
        out = hopper_prefix_attention(qkv, *prefix, on_device, *args, EPS)
        exact = _reference(qkv, *prefix, length, *args, heads)
        error = float((out.double() - exact).abs().max() / exact.abs().max())
        self.assertLess(error, 5e-3, (heads, m, length))

    def test_prefix_lengths(self):
        # On 132 SMs, 16 heads run in clusters of 6, so the key tiles wrap around the ranks at 320 to 385.
        for length in (0, 1, 63, 64, 65, 320, 321, 384, 385, 2048):
            self._check(16, 4, 50, length)

    def test_rows_and_head_shards(self):
        for heads, kv_heads, m in ((16, 4, 1), (16, 4, 64), (8, 2, 50), (4, 1, 33)):
            for length in (448, 449, 512, 513, 700):
                self._check(heads, kv_heads, m, length)


if __name__ == "__main__":
    unittest.main()
