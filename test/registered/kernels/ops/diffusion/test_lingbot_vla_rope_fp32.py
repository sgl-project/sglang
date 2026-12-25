"""Numerical contracts of the LingBot-VLA-2.0 FP32 rotate-half RoPE fusion."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

Q_HEADS, KV_HEADS, HEAD_DIM = 32, 8, 128


def _eager(q, k, cos, sin):
    """Replay the transformers eager chain with plain torch ops."""

    def rotate_half(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def _bits(tensor):
    return tensor.contiguous().view(torch.int32)


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the LingBot-VLA-2.0 RoPE fusion is a CUDA kernel",
)
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("seq", [5, 51, 236, 512])
def test_fused_rope_fp32_matches_eager(batch, seq):
    from sglang.kernels.ops.diffusion import (
        can_use_fused_lingbot_vla_rope_fp32,
        fused_lingbot_vla_rope_fp32,
    )

    generator = torch.Generator(device="cuda").manual_seed(160)
    q = torch.randn(batch, seq, Q_HEADS, HEAD_DIM, generator=generator, device="cuda")
    k = torch.randn(batch, seq, KV_HEADS, HEAD_DIM, generator=generator, device="cuda")
    angle = torch.randn(batch, seq, HEAD_DIM, generator=generator, device="cuda")
    cos, sin = angle.cos().contiguous(), angle.sin().contiguous()
    q_orig, k_orig = q.clone(), k.clone()

    assert can_use_fused_lingbot_vla_rope_fp32(q, k, cos, sin)
    out_q, out_k = fused_lingbot_vla_rope_fp32(q, k, cos, sin)
    ref_q, ref_k = _eager(q, k, cos, sin)

    assert torch.equal(out_q, ref_q) and torch.equal(out_k, ref_k)
    # Bitwise identical, including the sign of every zero.
    assert torch.equal(_bits(out_q), _bits(ref_q))
    assert torch.equal(_bits(out_k), _bits(ref_k))
    assert torch.equal(q, q_orig) and torch.equal(k, k_orig)


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the LingBot-VLA-2.0 RoPE fusion is a CUDA kernel",
)
def test_fused_rope_fp32_subnormal_and_signed_zero():
    from sglang.kernels.ops.diffusion import fused_lingbot_vla_rope_fp32

    # Products and sums that leave the normal FP32 range, plus signed zeros.
    values = torch.tensor(
        [
            0.0,
            -0.0,
            1.4e-45,
            -1.4e-45,
            1e-42,
            -1e-42,
            1.1754942e-38,
            -1.1754942e-38,
            1.17549435e-38,
            -1.17549435e-38,
            1.0,
            -1.0,
            0.5,
            -3.0,
            1.0000001,
        ],
        device="cuda",
    )
    factors = torch.tensor(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.0,
            -2.0,
            1e-20,
            -1e-20,
            1.17549435e-38,
            -1.17549435e-38,
            1.0000001,
        ],
        device="cuda",
    )
    generator = torch.Generator(device="cuda").manual_seed(161)
    q = values[
        torch.randint(
            values.numel(),
            (2, 4, Q_HEADS, HEAD_DIM),
            generator=generator,
            device="cuda",
        )
    ].contiguous()
    k = values[
        torch.randint(
            values.numel(),
            (2, 4, KV_HEADS, HEAD_DIM),
            generator=generator,
            device="cuda",
        )
    ].contiguous()
    cos = factors[
        torch.randint(
            factors.numel(), (2, 4, HEAD_DIM), generator=generator, device="cuda"
        )
    ].contiguous()
    sin = factors[
        torch.randint(
            factors.numel(), (2, 4, HEAD_DIM), generator=generator, device="cuda"
        )
    ].contiguous()

    out_q, out_k = fused_lingbot_vla_rope_fp32(q, k, cos, sin)
    ref_q, ref_k = _eager(q, k, cos, sin)
    assert torch.equal(_bits(out_q), _bits(ref_q))
    assert torch.equal(_bits(out_k), _bits(ref_k))


@pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(),
    reason="the LingBot-VLA-2.0 RoPE fusion is a CUDA kernel",
)
def test_fused_rope_fp32_rejects_unsupported_inputs():
    from sglang.kernels.ops.diffusion import (
        can_use_fused_lingbot_vla_rope_fp32,
        fused_lingbot_vla_rope_fp32,
    )

    generator = torch.Generator(device="cuda").manual_seed(162)
    q = torch.randn(1, 5, Q_HEADS, HEAD_DIM, generator=generator, device="cuda")
    k = torch.randn(1, 5, KV_HEADS, HEAD_DIM, generator=generator, device="cuda")
    cos = torch.randn(1, 5, HEAD_DIM, generator=generator, device="cuda").cos()
    sin = torch.randn(1, 5, HEAD_DIM, generator=generator, device="cuda").sin()

    def rejects(q_, k_, cos_, sin_):
        assert not can_use_fused_lingbot_vla_rope_fp32(q_, k_, cos_, sin_)
        with pytest.raises(ValueError):
            fused_lingbot_vla_rope_fp32(q_, k_, cos_, sin_)

    rejects(q.cpu(), k.cpu(), cos.cpu(), sin.cpu())
    rejects(q.bfloat16(), k.bfloat16(), cos.bfloat16(), sin.bfloat16())
    rejects(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
    rejects(q, k, cos.unsqueeze(2), sin.unsqueeze(2))
    rejects(q, k, cos.to(torch.float64), sin.to(torch.float64))
    rejects(torch.cat((q, q[..., :64]), -1), k, cos[..., :64].repeat(1, 1, 2), sin)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
