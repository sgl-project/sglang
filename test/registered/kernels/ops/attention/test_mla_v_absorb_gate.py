"""mla_v_absorb with Kimi K3's output gate in its epilogue against the absorb
followed by kimi_k3_mla_output_gate, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.mla_v_absorb import covered, mla_v_absorb
from sglang.kernels.ops.elementwise.mla_output_gate import kimi_k3_mla_output_gate
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: mla_v_absorb only runs under the AMD monokernel
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

HEADS, RANK, WIDTH = 12, 512, 128


# 6 and 8 rows are a c1 verify block; 64 is the largest batch the kernel covers
@pytest.mark.parametrize("rows", [1, 6, 8, 12, 37, 60, 64])
def test_gated_absorb_matches_absorb_then_gate(rows):
    gen = torch.Generator(device="cuda").manual_seed(rows)

    def bf16(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(
            torch.bfloat16
        )

    attn_output = bf16(rows, HEADS, RANK)
    w_vc = bf16(HEADS, WIDTH, RANK, scale=0.05).transpose(1, 2)
    # wide enough to saturate the sigmoid on both sides
    gate = bf16(rows, HEADS * WIDTH, scale=4.0)
    assert covered(attn_output, w_vc)

    expected = torch.empty(rows, HEADS, WIDTH, dtype=torch.bfloat16, device="cuda")
    mla_v_absorb(attn_output, w_vc, expected)
    expected = kimi_k3_mla_output_gate(expected.flatten(1, 2), gate)

    actual = torch.empty(rows, HEADS, WIDTH, dtype=torch.bfloat16, device="cuda")
    mla_v_absorb(attn_output, w_vc, actual, gate=gate)
    assert torch.equal(expected, actual.flatten(1, 2))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
