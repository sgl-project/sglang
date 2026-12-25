"""Bit-exactness of the fused SenseNova-U1 split-3 RoPE generation kernel."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import fused_neo_unify_split3_rope
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _segment_rope(x, cos, sin, batch, seq_len):
    c = cos.reshape(batch, seq_len, 1, -1).transpose(1, 2)
    s = sin.reshape(batch, seq_len, 1, -1).transpose(1, 2)
    return x * c + _rotate_half(x) * s


def _reference(t, hw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w):
    batch, seq_len, _, _ = t.shape
    t_part = t.transpose(1, 2)
    hw_part = hw.transpose(1, 2)
    h_part, w_part = hw_part.chunk(2, dim=-1)
    return torch.cat(
        [
            _segment_rope(t_part, cos_t, sin_t, batch, seq_len),
            _segment_rope(h_part, cos_h, sin_h, batch, seq_len),
            _segment_rope(w_part, cos_w, sin_w, batch, seq_len),
        ],
        dim=-1,
    )


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the split-3 RoPE kernel is a CUDA Triton kernel",
)
@pytest.mark.parametrize(("batch", "seq_len"), [(1, 5), (2, 7), (1, 128), (2, 129)])
@pytest.mark.parametrize("heads", [2, 8, 32])
def test_split3_rope_bit_exact(batch, seq_len, heads):
    generator = torch.Generator(device="cuda").manual_seed(41 + heads)
    t = torch.randn(
        batch,
        seq_len,
        heads,
        64,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    hw = torch.randn(
        batch,
        seq_len,
        heads,
        64,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    rows = batch * seq_len
    tables = [
        torch.randn(
            rows, width, generator=generator, device="cuda", dtype=torch.bfloat16
        )
        for width in (64, 64, 32, 32, 32, 32)
    ]
    out = fused_neo_unify_split3_rope(t, hw, *tables)
    ref = _reference(t, hw, *tables)
    assert out.shape == (batch, heads, seq_len, 128)
    assert out.is_contiguous()
    assert torch.equal(out.view(torch.int16), ref.contiguous().view(torch.int16))


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the split-3 RoPE kernel is a CUDA Triton kernel",
)
def test_split3_rope_rejects_bad_inputs():
    t = torch.randn(1, 4, 2, 64, device="cuda", dtype=torch.bfloat16)
    hw = torch.randn_like(t)
    rows = 4
    cos_t = torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16)
    sin_t = torch.randn_like(cos_t)
    cos_h = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
    sin_h = torch.randn_like(cos_h)
    cos_w = torch.randn_like(cos_h)
    sin_w = torch.randn_like(cos_h)
    with pytest.raises(RuntimeError):
        fused_neo_unify_split3_rope(
            t.float(), hw, cos_t, sin_t, cos_h, sin_h, cos_w, sin_w
        )
    with pytest.raises(RuntimeError):
        fused_neo_unify_split3_rope(
            t, hw, cos_t, sin_t, cos_h[:, :16].contiguous(), sin_h, cos_w, sin_w
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
