# SPDX-License-Identifier: Apache-2.0
"""CUDA MXFP8 SiLU-mul producer matches the Triton producer byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.activation.silu_mul_mxfp8_cuda import (
    can_use_silu_mul_mxfp8_cuda,
    silu_mul_mxfp8_cuda,
)
from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import (
    can_use_silu_mul_mxfp8,
    silu_mul_mxfp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"


@pytest.mark.parametrize(
    "rows,hidden,scale,row_pad",
    [
        pytest.param(1, 32, 1.0, 0, id="r1-h32"),
        pytest.param(7, 64, 30.0, 0, id="r7-h64-large"),
        pytest.param(128, 128, 1e-3, 0, id="r128-h128-small"),
        pytest.param(333, 512, 2.0, 8, id="r333-h512-strided"),
        pytest.param(128, 1056, 1.0, 0, id="r128-h1056-padded-scales"),
        pytest.param(333, 5376, 2.0, 0, id="r333-h5376"),
        pytest.param(17, 8064, 1.0, 8, id="r17-h8064-strided"),
    ],
)
def test_silu_mul_mxfp8_cuda_matches_triton_byte_exact(
    rows: int, hidden: int, scale: float, row_pad: int
) -> None:
    g = torch.Generator(device=DEVICE).manual_seed(rows * 131 + hidden)
    if row_pad:
        base = (
            torch.randn((rows, 2 * hidden + row_pad), device=DEVICE, generator=g)
            * scale
        ).to(torch.bfloat16)
        x = base[:, : 2 * hidden]
    else:
        x = (torch.randn((rows, 2 * hidden), device=DEVICE, generator=g) * scale).to(
            torch.bfloat16
        )
    assert x.stride(0) % 8 == 0 if row_pad else x.is_contiguous()
    if rows > 1:
        x[0].zero_()
        x[1, :16].zero_()
    assert can_use_silu_mul_mxfp8_cuda(x)
    assert can_use_silu_mul_mxfp8(x)

    cuda_q, cuda_s = silu_mul_mxfp8_cuda(x)
    ref_q, ref_s = silu_mul_mxfp8(x)
    assert cuda_q.shape == ref_q.shape == (rows, hidden)
    assert cuda_s.shape == ref_s.shape
    assert torch.equal(cuda_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(cuda_s.view(torch.uint8), ref_s.view(torch.uint8))


def test_silu_mul_mxfp8_cuda_determinism_and_row_stride() -> None:
    g = torch.Generator(device=DEVICE).manual_seed(17)
    base = (torch.randn((48, 2 * 768 + 16), device=DEVICE, generator=g) * 2).to(
        torch.bfloat16
    )
    x = base[:, : 2 * 768]
    first_q, first_s = silu_mul_mxfp8_cuda(x)
    second_q, second_s = silu_mul_mxfp8_cuda(x)
    assert torch.equal(first_q.view(torch.uint8), second_q.view(torch.uint8))
    assert torch.equal(first_s.view(torch.uint8), second_s.view(torch.uint8))
    ref_q, ref_s = silu_mul_mxfp8(x)
    assert torch.equal(first_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(first_s.view(torch.uint8), ref_s.view(torch.uint8))


def test_silu_mul_mxfp8_cuda_predicate() -> None:
    x = torch.randn(16, 256, dtype=torch.bfloat16, device=DEVICE)
    assert can_use_silu_mul_mxfp8_cuda(x)
    assert not can_use_silu_mul_mxfp8_cuda(x.cpu())
    assert not can_use_silu_mul_mxfp8_cuda(x.float())
    assert not can_use_silu_mul_mxfp8_cuda(x.half())
    assert not can_use_silu_mul_mxfp8_cuda(
        torch.randn(16, 160, dtype=torch.bfloat16, device=DEVICE)
    )
    assert not can_use_silu_mul_mxfp8_cuda(x.view(4, 4, 256))
    assert not can_use_silu_mul_mxfp8_cuda(x[:, ::2])
    assert not can_use_silu_mul_mxfp8_cuda(x.t())

    # Row stride must be a multiple of 8 elements (16 bytes) for vector loads.
    padded = torch.randn(16, 260, dtype=torch.bfloat16, device=DEVICE)
    misaligned = padded[:, :256]
    assert misaligned.stride(0) % 8 != 0
    assert not can_use_silu_mul_mxfp8_cuda(misaligned)
    aligned = torch.randn(16, 264, dtype=torch.bfloat16, device=DEVICE)[:, :256]
    assert aligned.stride(0) % 8 == 0
    assert can_use_silu_mul_mxfp8_cuda(aligned)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
