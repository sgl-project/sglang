"""Fused RMSNorm + per-token scale/shift against the same math in fp32."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_rmsnorm_scale_shift_per_token,
    rmsnorm_scale_shift_per_token,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

EPS = 1e-6


def _reference(x, weight, scale, shift):
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    return normed * (1 + scale.float()) + shift.float()


def _modulated_inputs(seq: int, hidden: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(1, seq, hidden, device="cuda", generator=g).to(torch.bfloat16)
    weight = (1 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).to(
        torch.bfloat16
    )
    # shift/scale are chunks of one [B, S, 6 * hidden] modulation tensor
    mod = torch.empty(1, seq, 6 * hidden, device="cuda", dtype=torch.bfloat16)
    mod.normal_(0.0, 0.1, generator=g)
    shift, scale = mod[..., :hidden], mod[..., hidden : 2 * hidden]
    return x, weight, scale, shift


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("seq", [1, 37, 1025])
def test_matches_fp32(seq: int) -> None:
    x, weight, scale, shift = _modulated_inputs(seq, 1024, seq)
    assert can_use_rmsnorm_scale_shift_per_token(x, weight, scale, shift)
    got = rmsnorm_scale_shift_per_token(x, weight, scale, shift, EPS)
    torch.testing.assert_close(
        got.float(), _reference(x, weight, scale, shift), rtol=2**-6, atol=2**-6
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_modulation_offsets_past_int32() -> None:
    # The last rows sit past 2**31 elements into the [S, 6 * hidden] modulation
    # tensor, so int32 row offsets wrap there.
    hidden = 1024
    seq = 2**31 // (6 * hidden) + 64
    element = torch.tensor([], dtype=torch.bfloat16).element_size()
    needed = seq * hidden * element * 8
    free, _ = torch.cuda.mem_get_info()
    if free < needed + (1 << 30):
        pytest.skip(f"needs about {needed / 2**30:.1f} GiB of free GPU memory")

    x, weight, scale, shift = _modulated_inputs(seq, hidden, 0)
    got = rmsnorm_scale_shift_per_token(x, weight, scale, shift, EPS)
    torch.cuda.synchronize()
    for rows in (slice(0, 64), slice(seq - 64, seq)):
        torch.testing.assert_close(
            got[:, rows].float(),
            _reference(x[:, rows], weight, scale[:, rows], shift[:, rows]),
            rtol=2**-6,
            atol=2**-6,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
