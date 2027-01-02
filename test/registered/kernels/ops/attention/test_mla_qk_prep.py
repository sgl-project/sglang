"""Regression tests for MLA Q/K prep Triton kernels.

Covers FP8 non-power-of-two head padding in ``concat_and_cast_mha_k_pad_kernel``
and int64 offset arithmetic past 2^31 elements across ``mla_qk_prep`` kernels.
"""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.mla_qk_prep import (
    concat_and_cast_mha_k_triton,
    concat_and_cast_q_fp8_heads,
    concat_and_cast_q_fp8_pad,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

FP8 = torch.float8_e4m3fn
requires_fp8_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="float8_e4m3fn Triton kernels require CUDA SM89+",
)


def _skip_if_low_memory(required_bytes: int) -> None:
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < required_bytes + (1 << 30):
        pytest.skip(
            f"requires ~{required_bytes / (1 << 30):.1f} GiB free VRAM, "
            f"only {free_bytes / (1 << 30):.1f} GiB available"
        )


@requires_fp8_cuda
@pytest.mark.parametrize("num_heads", [12, 96])
@pytest.mark.parametrize("src_dtype", [FP8, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 17])
def test_concat_and_cast_mha_k_pad_fp8(
    num_tokens: int, num_heads: int, src_dtype: torch.dtype
) -> None:
    """Non-pow2 head counts (e.g. Kimi-K3 H=96 / TP8 H=12) compile and match on FP8."""
    nope_dim, rope_dim = 128, 64
    torch.manual_seed(0)
    k_nope = torch.randn(
        num_tokens, num_heads, nope_dim, device="cuda", dtype=torch.bfloat16
    ).to(src_dtype)
    k_rope = torch.randn(
        num_tokens, 1, rope_dim, device="cuda", dtype=torch.bfloat16
    ).to(src_dtype)
    k_out = torch.empty(
        num_tokens, num_heads, nope_dim + rope_dim, device="cuda", dtype=FP8
    )

    concat_and_cast_mha_k_triton(k_out, k_nope, k_rope)

    expected_nope = k_nope.to(FP8)
    expected_rope = k_rope.expand(-1, num_heads, -1).to(FP8)
    assert torch.equal(
        k_out[:, :, :nope_dim].view(torch.uint8),
        expected_nope.view(torch.uint8),
    )
    assert torch.equal(
        k_out[:, :, nope_dim:].view(torch.uint8),
        expected_rope.view(torch.uint8),
    )


@requires_fp8_cuda
@pytest.mark.parametrize("num_heads", [128, 96])
def test_concat_and_cast_mha_k_int64_offsets(num_heads: int) -> None:
    """Offsets past 2^31 elements work for both pow2 and non-pow2 head counts."""
    nope_dim, rope_dim = 128, 64
    head_dim = nope_dim + rope_dim
    row_stride = num_heads * head_dim
    num_tokens = (2**31 // row_stride) + 4
    # k_out (fp8) + k_nope (fp8) + k_rope (fp8)
    _skip_if_low_memory(num_tokens * (num_heads * (head_dim + nope_dim) + rope_dim))

    k_out = torch.empty(num_tokens, num_heads, head_dim, device="cuda", dtype=FP8)
    k_nope = torch.zeros(num_tokens, num_heads, nope_dim, device="cuda", dtype=FP8)
    k_rope = torch.zeros(num_tokens, 1, rope_dim, device="cuda", dtype=FP8)

    torch.manual_seed(1)
    sample_nope = torch.randn(
        5, num_heads, nope_dim, device="cuda", dtype=torch.bfloat16
    ).to(FP8)
    sample_rope = torch.randn(5, 1, rope_dim, device="cuda", dtype=torch.bfloat16).to(
        FP8
    )
    k_nope[0] = sample_nope[0]
    k_rope[0] = sample_rope[0]
    k_nope[-4:] = sample_nope[1:]
    k_rope[-4:] = sample_rope[1:]

    concat_and_cast_mha_k_triton(k_out, k_nope, k_rope)
    torch.cuda.synchronize()

    assert torch.equal(
        k_out[0, :, :nope_dim].view(torch.uint8), sample_nope[0].view(torch.uint8)
    )
    assert torch.equal(
        k_out[0, :, nope_dim:].view(torch.uint8),
        sample_rope[0].expand(num_heads, -1).view(torch.uint8),
    )
    assert torch.equal(
        k_out[-4:, :, :nope_dim].view(torch.uint8), sample_nope[1:].view(torch.uint8)
    )
    assert torch.equal(
        k_out[-4:, :, nope_dim:].view(torch.uint8),
        sample_rope[1:].expand(-1, num_heads, -1).view(torch.uint8),
    )


@requires_fp8_cuda
@pytest.mark.parametrize("transposed_nope", [False, True])
def test_concat_and_cast_q_fp8_pad_int64_offsets(transposed_nope: bool) -> None:
    """DeepSeek-V3 Q8KV8 geometry past 2^31 element offsets (token & head strides)."""
    num_heads, nope_dim, rope_dim = 128, 512, 64
    head_dim = nope_dim + rope_dim
    # Token-stride overflow happens at T >= 29,129; transposed head-stride
    # overflow (127 * T * 512 >= 2^31) happens at T >= 33,027.
    num_tokens = 33030 if transposed_nope else (2**31 // (num_heads * head_dim)) + 4
    # q_fp8_pad (fp8) + q_nope (bf16) + q_rope (bf16)
    _skip_if_low_memory(
        num_tokens * num_heads * (head_dim + 2 * nope_dim + 2 * rope_dim)
    )

    q_fp8_pad = torch.empty(num_tokens, num_heads, head_dim, device="cuda", dtype=FP8)
    q_fp8_pad.view(torch.uint8).fill_(0x7F)
    if transposed_nope:
        q_nope = torch.zeros(
            num_heads, num_tokens, nope_dim, device="cuda", dtype=torch.bfloat16
        ).transpose(0, 1)
    else:
        q_nope = torch.zeros(
            num_tokens, num_heads, nope_dim, device="cuda", dtype=torch.bfloat16
        )
    q_rope = torch.zeros(
        num_tokens, num_heads, rope_dim, device="cuda", dtype=torch.bfloat16
    )

    torch.manual_seed(2)
    sample_nope = torch.randn(
        5, num_heads, nope_dim, device="cuda", dtype=torch.bfloat16
    )
    sample_rope = torch.randn(
        5, num_heads, rope_dim, device="cuda", dtype=torch.bfloat16
    )
    q_nope[0] = sample_nope[0]
    q_rope[0] = sample_rope[0]
    q_nope[-4:] = sample_nope[1:]
    q_rope[-4:] = sample_rope[1:]

    concat_and_cast_q_fp8_pad(q_fp8_pad, q_nope, q_rope, num_heads)
    torch.cuda.synchronize()

    expected_first = torch.cat([sample_nope[:1], sample_rope[:1]], dim=-1).to(FP8)
    expected_tail = torch.cat([sample_nope[1:], sample_rope[1:]], dim=-1).to(FP8)
    assert torch.equal(
        q_fp8_pad[:1].view(torch.uint8), expected_first.view(torch.uint8)
    )
    assert torch.equal(
        q_fp8_pad[-4:].view(torch.uint8), expected_tail.view(torch.uint8)
    )


@requires_fp8_cuda
def test_concat_and_cast_q_fp8_heads_transposed_int64_offsets() -> None:
    """Transposed q_nope [H, T, NOPE].transpose(0, 1) where hr * nope_s1 > 2^31."""
    num_heads, nope_dim, rope_dim = 128, 512, 64
    head_dim = nope_dim + rope_dim
    num_tokens = 33030
    _skip_if_low_memory(
        num_tokens * num_heads * (head_dim + 2 * nope_dim + 2 * rope_dim)
    )

    out = torch.empty(num_tokens, num_heads, head_dim, device="cuda", dtype=FP8)
    out.view(torch.uint8).fill_(0x7F)
    q_nope = torch.zeros(
        num_heads, num_tokens, nope_dim, device="cuda", dtype=torch.bfloat16
    ).transpose(0, 1)
    q_rope = torch.zeros(
        num_tokens, num_heads, rope_dim, device="cuda", dtype=torch.bfloat16
    )

    torch.manual_seed(3)
    sample_nope = torch.randn(
        5, num_heads, nope_dim, device="cuda", dtype=torch.bfloat16
    )
    sample_rope = torch.randn(
        5, num_heads, rope_dim, device="cuda", dtype=torch.bfloat16
    )
    q_nope[0] = sample_nope[0]
    q_rope[0] = sample_rope[0]
    q_nope[-4:] = sample_nope[1:]
    q_rope[-4:] = sample_rope[1:]

    concat_and_cast_q_fp8_heads(out, q_nope, q_rope)
    torch.cuda.synchronize()

    expected_first = torch.cat([sample_nope[:1], sample_rope[:1]], dim=-1).to(FP8)
    expected_tail = torch.cat([sample_nope[1:], sample_rope[1:]], dim=-1).to(FP8)
    assert torch.equal(out[:1].view(torch.uint8), expected_first.view(torch.uint8))
    assert torch.equal(out[-4:].view(torch.uint8), expected_tail.view(torch.uint8))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
