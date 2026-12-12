import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash_grouped_conv import (
    conv_applies,
    conv_finish_add_rmsnorm,
    conv_prepare,
)
from sglang.srt.models.dflash import _grouped_conv
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the fused conv kernels only run on gfx950-like devices
# (SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV)
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

GROUP_SIZE, TAPS, BLOCK_SIZE, EPS = 16, 2, 8, 1e-5


def _make_conv_inputs(hidden_size: int, num_tokens: int):
    num_groups = hidden_size // GROUP_SIZE
    gen = torch.Generator(device="cuda").manual_seed(hidden_size + num_tokens)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    return (
        randn(num_tokens, hidden_size),
        randn(num_tokens, 2 * TAPS * num_groups),
        randn(2, TAPS, hidden_size),
        num_groups,
    )


# 448 groups is the Kimi-K3.1 draft (hidden 7168): not a power of two.
@pytest.mark.parametrize("hidden_size", [7168, 8192])
@pytest.mark.parametrize("num_tokens", [1, 8, 21])
def test_prepare_matches_reference(hidden_size, num_tokens):
    hidden, projection, base, num_groups = _make_conv_inputs(hidden_size, num_tokens)
    assert conv_applies(
        hidden,
        block_size=BLOCK_SIZE,
        taps=TAPS,
        num_groups=num_groups,
        any_num_groups=True,
    )
    deltas = projection.view(num_tokens, 2, TAPS, num_groups)
    out, side1 = conv_prepare(
        projection,
        hidden,
        base[0],
        block_size=BLOCK_SIZE,
        taps=TAPS,
        num_groups=num_groups,
    )
    ref = _grouped_conv(
        hidden, deltas[:, 0], base[0], BLOCK_SIZE, num_groups, GROUP_SIZE, TAPS
    )[:num_tokens]
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(side1, deltas[:, 1], rtol=0, atol=0)


@pytest.mark.parametrize("hidden_size", [7168, 8192])
@pytest.mark.parametrize("num_tokens", [1, 8, 21])
def test_finish_add_rmsnorm_matches_reference(hidden_size, num_tokens):
    hidden, projection, base, num_groups = _make_conv_inputs(hidden_size, num_tokens)
    side1 = projection.view(num_tokens, 2, TAPS, num_groups)[:, 1]
    residual = torch.randn_like(hidden)
    weight = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
    out, residual_out = conv_finish_add_rmsnorm(
        hidden, side1, base[1], residual, weight, EPS, block_size=BLOCK_SIZE
    )
    conv = _grouped_conv(
        hidden, side1, base[1], BLOCK_SIZE, num_groups, GROUP_SIZE, TAPS
    )[:num_tokens]
    summed = conv.float() + residual.float()
    torch.testing.assert_close(residual_out, summed.bfloat16(), rtol=0, atol=0)
    normed = summed * torch.rsqrt(summed.pow(2).mean(-1, keepdim=True) + EPS)
    # the FP32 sum of squares is reduced in a different order: one BF16 ulp
    torch.testing.assert_close(
        out.float(), (normed * weight.float()).bfloat16().float(), rtol=1e-2, atol=1e-3
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
