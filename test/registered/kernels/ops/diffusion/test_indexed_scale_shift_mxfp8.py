"""The indexed scale-shift MXFP8 producer against ``flashinfer.mxfp8_quantize`` of
the bf16 tensor the unfused kernel stores: payload and the swizzled E8M0 scale
buffer, padding included, byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import indexed_scale_shift_bf16_
from sglang.kernels.ops.diffusion.modulate.indexed_scale_shift_mxfp8_triton import (
    indexed_scale_shift_mxfp8_,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.mxfp8 import assert_matches_flashinfer_mxfp8

register_cuda_ci(est_time=2, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

ROWS, HIDDEN = 333, 5376  # rows and scale columns both need padding


@pytest.mark.parametrize("keep_bf16", [True, False])
def test_indexed_scale_shift_mxfp8_is_byte_exact(keep_bf16: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn((ROWS, HIDDEN), device="cuda", generator=g).to(torch.bfloat16)
    shift = torch.randn((3, HIDDEN), device="cuda", generator=g).to(torch.bfloat16)
    scale = torch.randn((3, HIDDEN), device="cuda", generator=g).to(torch.bfloat16)
    indices = torch.randint(0, 3, (ROWS,), device="cuda", generator=g)
    ref = indexed_scale_shift_bf16_(x.clone(), shift, scale, indices)
    kept, q, s = indexed_scale_shift_mxfp8_(
        x, shift, scale, indices, keep_bf16=keep_bf16
    )
    assert_matches_flashinfer_mxfp8((q, s), ref)
    assert (kept is x and torch.equal(x, ref)) if keep_bf16 else kept is None


@pytest.mark.parametrize(
    "value,scale_value,shift_value",
    [
        (1.0, torch.nan, 0.0),
        (torch.nan, 0.0, 0.0),
        (0.0, torch.inf, 0.0),
        (torch.inf, 0.0, -torch.inf),
    ],
)
def test_nonfinite_modulation(value, scale_value, shift_value) -> None:
    x = torch.ones((1, 64), dtype=torch.bfloat16, device="cuda")
    shift = torch.zeros_like(x)
    scale = torch.zeros_like(x)
    x[0, 0], scale[0, 0], shift[0, 0] = value, scale_value, shift_value
    indices = torch.zeros(1, dtype=torch.int32, device="cuda")
    expected = x * (1 + scale) + shift
    unfused = indexed_scale_shift_bf16_(x.clone(), shift, scale, indices)

    kept, _, scales = indexed_scale_shift_mxfp8_(
        x, shift, scale, indices, keep_bf16=True
    )

    torch.testing.assert_close(unfused, expected, equal_nan=True)
    torch.testing.assert_close(kept, expected, equal_nan=True)
    assert scales[:2].tolist() == [0xFF, 119]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
