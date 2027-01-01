"""Gemma-4-Unified rotate-half RoPE: one Triton launch, bit-exact to eager.

Covers both activation dtypes the encoder can run in: BF16 through the shared
``fused_rope_rotate_half_bitexact`` kernel and FP32 through
``fused_rope_rotate_half_fp32_rows``. FP32 comparisons also use the int32 bit
view, so the sign of zero, subnormals and NaN/Inf payloads must match exactly.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_fused_rope_rotate_half_fp32_rows,
    fused_rope_rotate_half_bitexact,
    fused_rope_rotate_half_fp32_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = "cuda"
SHAPES = [(1, 300, 8, 256), (1, 1024, 8, 256), (1, 300, 4, 256), (2, 64, 3, 64)]


def _eager(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos.unsqueeze(2) + rotated * sin.unsqueeze(2)


def _make_tables(b, s, d, partial, dtype):
    # full-width rope, or Gemma-4's proportional rope (zero-frequency tail)
    rotary = 2 * int(partial * d // 2)
    exponents = torch.arange(0, rotary, 2, dtype=torch.float32, device=DEVICE)
    inv_freq = 1.0 / (10000.0 ** (exponents / d))
    inv_freq = torch.nn.functional.pad(inv_freq, (0, d // 2 - rotary // 2))
    positions = torch.arange(s, dtype=torch.float32, device=DEVICE)[None, :].expand(
        b, s
    )
    emb = torch.cat((positions[..., None] * inv_freq,) * 2, dim=-1)
    return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("partial", [1.0, 0.25])
def test_fp32_rope_bit_exact(shape, partial):
    b, s, h, d = shape
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=torch.float32)
    cos, sin = _make_tables(b, s, d, partial, torch.float32)
    ref = _eager(x, cos, sin)
    assert can_use_fused_rope_rotate_half_fp32_rows(x, cos, sin)
    out = fused_rope_rotate_half_fp32_rows(x, cos, sin)
    assert torch.equal(out, ref)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


def test_fp32_special_values_bit_exact():
    b, s, h, d = 1, 8, 2, 256
    x = torch.randn((b, s, h, d), device=DEVICE, dtype=torch.float32)
    flat = x.view(-1)
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            1e-45,
            -1e-45,
            1.1754942e-38,
        ],
        device=DEVICE,
        dtype=torch.float32,
    )
    flat[: specials.numel()] = specials
    cos, sin = _make_tables(b, s, d, 1.0, torch.float32)
    # exact zeros / negative zeros in the table so signed-zero and NaN flows
    cos[0, 0, :8] = torch.tensor(
        [1.0, -1.0, 0.0, -0.0, 1.0, 1.0, 0.0, 1.0], device=DEVICE
    )
    sin[0, 0, :8] = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1.0, -0.0, 0.0, 1.0], device=DEVICE
    )
    ref = _eager(x, cos, sin)
    out = fused_rope_rotate_half_fp32_rows(x, cos, sin)
    assert torch.equal(out.view(torch.int32), ref.view(torch.int32))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("partial", [1.0, 0.25])
def test_bf16_rope_bit_exact(shape, partial):
    b, s, h, d = shape
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    cos, sin = _make_tables(b, s, d, partial, torch.bfloat16)
    ref = _eager(x, cos, sin)
    out = fused_rope_rotate_half_bitexact(
        x.view(b * s, 1, h, d), cos.view(b * s, d), sin.view(b * s, d)
    ).view(b, s, h, d)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_fp32_contract_rejects_unsupported():
    x = torch.randn((1, 4, 2, 256), device=DEVICE, dtype=torch.float32)
    cos, sin = _make_tables(1, 4, 256, 1.0, torch.float32)
    assert not can_use_fused_rope_rotate_half_fp32_rows(x, cos, sin.half())
    assert not can_use_fused_rope_rotate_half_fp32_rows(x.bfloat16(), cos, sin)
    assert not can_use_fused_rope_rotate_half_fp32_rows(x, cos[:, :2], sin[:, :2])
    assert not can_use_fused_rope_rotate_half_fp32_rows(
        x, cos[..., :128], sin[..., :128]
    )
    assert not can_use_fused_rope_rotate_half_fp32_rows(x.cpu(), cos.cpu(), sin.cpu())
    with pytest.raises(ValueError):
        fused_rope_rotate_half_fp32_rows(x, cos.half(), sin.half())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
