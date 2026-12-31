# SPDX-License-Identifier: Apache-2.0
"""MXFP8 producers must quantize scale-underflow groups to signed zeros."""

import math
import sys

import pytest
import torch

from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import silu_mul_mxfp8
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"


def _expected_underflow_byte(value: float) -> int:
    return 0x80 if math.copysign(1.0, value) < 0 else 0x00


# Below 448 * 2**-127, the E8M0 scale byte is zero and the payload is signed zero.
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(0.0, id="pos-zero"),
        pytest.param(-0.0, id="neg-zero"),
        pytest.param(2.0**-133, id="min-subnormal"),
        pytest.param(-(2.0**-133), id="neg-min-subnormal"),
        pytest.param(2.0**-127, id="subnormal-2e-127"),
        pytest.param(-(2.0**-127), id="neg-subnormal-2e-127"),
        pytest.param(2.0**-120, id="subnormal-2e-120"),
        pytest.param(-(2.0**-120), id="neg-subnormal-2e-120"),
        pytest.param(2.0**-119, id="below-scale-threshold"),
        pytest.param(-(2.0**-119), id="neg-below-scale-threshold"),
    ],
)
def test_triton_quantizer_underflow_is_signed_zero(value: float) -> None:
    x = torch.full((1, 128), value, dtype=torch.bfloat16, device=DEVICE)
    q, scales = mxfp8_quantize_swizzled(x)
    expected = _expected_underflow_byte(value)
    assert (scales == 0).all()
    assert (q.view(torch.uint8) == expected).all()


def test_triton_quantizer_underflow_only_affects_its_group() -> None:
    x = torch.ones((1, 128), dtype=torch.bfloat16, device=DEVICE)
    x[0, :32] = 2.0**-124
    q, scales = mxfp8_quantize_swizzled(x)
    # Row 0 group 0 has a zero scale byte; group 1 (offset 1) stays normal.
    assert int(scales[0]) == 0
    assert int(scales[1]) != 0
    assert (q.view(torch.uint8)[0, :32] == 0).all()
    assert (q.view(torch.uint8)[0, 32:] != 0).any()


@pytest.mark.parametrize(
    "values,expected_scale,expected_head",
    [
        pytest.param(
            [1.0, -1.0, float("inf"), 2.0], 254, [0, 128, 127, 0], id="inf-mix"
        ),
        pytest.param(
            [1.0, -1.0, float("-inf"), 2.0], 254, [0, 128, 127, 0], id="ninf-mix"
        ),
        pytest.param(
            [1.0, -1.0, float("nan"), 2.0],
            120,
            [112, 240, 127, 120],
            id="nan-mix",
        ),
    ],
)
def test_triton_quantizer_nonfinite_matches_cuda_contract(
    values: list[float], expected_scale: int, expected_head: list[int]
) -> None:
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device=DEVICE)
    for i, value in enumerate(values):
        x[0, i] = value
    q, scales = mxfp8_quantize_swizzled(x)
    assert int(scales[0]) == expected_scale
    assert q.view(torch.uint8)[0, :4].tolist() == expected_head
    assert (q.view(torch.uint8)[0, 4:] == 0).all()


@pytest.mark.parametrize(
    "value,expected_scale",
    [
        pytest.param(float("nan"), 255, id="all-nan"),
        pytest.param(float("inf"), 254, id="all-inf"),
        pytest.param(float("-inf"), 254, id="all-n-inf"),
    ],
)
def test_triton_quantizer_whole_group_nonfinite(
    value: float, expected_scale: int
) -> None:
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device=DEVICE)
    x[0, :32] = value
    q, scales = mxfp8_quantize_swizzled(x)
    assert int(scales[0]) == expected_scale
    assert (q.view(torch.uint8)[0, :32] == 0x7F).all()
    assert (q.view(torch.uint8)[0, 32:] == 0).all()


def test_silu_mul_mxfp8_underflow_is_signed_zero() -> None:
    rows, hidden = 4, 128
    gate = 2.0**-60
    x = torch.empty((rows, 2 * hidden), dtype=torch.bfloat16, device=DEVICE)
    x[0, :hidden] = gate
    x[0, hidden:] = gate
    x[1, :hidden] = gate
    x[1, hidden:] = -gate
    x[2, :hidden] = -gate
    x[2, hidden:] = gate
    x[3, :hidden] = 0.0
    x[3, hidden:] = 1.0

    q, scales = silu_mul_mxfp8(x)
    assert (scales == 0).all()
    q_bytes = q.view(torch.uint8)
    assert (q_bytes[0] == 0x00).all()
    assert (q_bytes[1] == 0x80).all()
    assert (q_bytes[2] == 0x80).all()
    assert (q_bytes[3] == 0x00).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
