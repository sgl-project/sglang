# SPDX-License-Identifier: Apache-2.0
"""MXFP8 producers on scale-underflow, non-finite, and rounding edge inputs."""

import math
import sys

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.activation.silu_mul_mxfp8_cuda import (
    can_use_silu_mul_mxfp8_cuda,
    silu_mul_mxfp8_cuda,
)
from sglang.kernels.ops.activation.swiglu_mxfp8_swizzled import (
    silu_mul_mxfp8,
    swiglu_oai_mxfp8,
)
from sglang.kernels.ops.diffusion.modulate.indexed_scale_shift_mxfp8_triton import (
    indexed_scale_shift_mxfp8_,
)
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    _mx_e8m0_from_amax,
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


@triton.jit
def _probe_e8m0_helper(amax_ptr, sbyte_ptr, inv_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    amax = tl.load(amax_ptr + offs, mask=mask, other=0.0)
    sbyte, inv = _mx_e8m0_from_amax(amax)
    tl.store(sbyte_ptr + offs, sbyte, mask=mask)
    tl.store(inv_ptr + offs, inv, mask=mask)


@pytest.mark.parametrize(
    "amax,sbyte,inv",
    [
        pytest.param(0.0, 0, 0.0, id="zero"),
        pytest.param(2.0**-133, 0, 0.0, id="min-subnormal"),
        pytest.param(448.0 * 2.0**-127, 0, 0.0, id="at-underflow-threshold"),
        pytest.param(448.0 * 2.0**-127 * 1.01, 1, 2.0**126, id="above-underflow"),
        pytest.param(1.0, 119, 2.0**8, id="unit"),
        pytest.param(448.0, 127, 1.0, id="unit-scale"),
        pytest.param(449.0, 128, 0.5, id="above-unit-scale"),
        pytest.param(3.3e38, 247, 2.0**-120, id="large-finite"),
        pytest.param(float("inf"), 254, 0.0, id="inf"),
        pytest.param(float("nan"), 255, 0.0, id="nan"),
    ],
)
def test_e8m0_helper_edges(amax: float, sbyte: int, inv: float) -> None:
    values = torch.tensor([amax], dtype=torch.float32, device=DEVICE)
    got_sbyte = torch.empty(1, dtype=torch.int32, device=DEVICE)
    got_inv = torch.empty(1, dtype=torch.float32, device=DEVICE)
    _probe_e8m0_helper[(1,)](values, got_sbyte, got_inv, 1, BLOCK=32, num_warps=1)
    assert int(got_sbyte[0]) == sbyte
    expected_inv = torch.tensor([inv], dtype=torch.float32).view(torch.int32).item()
    assert int(got_inv.view(torch.int32)[0]) == expected_inv


def test_silu_mul_mxfp8_nonfinite_inputs() -> None:
    hidden = 128
    gate = torch.ones((4, hidden), dtype=torch.bfloat16, device=DEVICE)
    gate[0] = float("nan")
    gate[1] = float("inf")
    gate[2] = float("-inf")
    up = torch.ones_like(gate)
    q, scales = silu_mul_mxfp8(torch.cat((gate, up), dim=-1))
    assert [int(scales[r * 16]) for r in range(4)] == [255, 254, 255, 118]
    q_bytes = q.view(torch.uint8)
    assert q_bytes[0, :4].tolist() == [0x7F] * 4
    assert q_bytes[1, :4].tolist() == [0x7F] * 4
    assert q_bytes[2, :4].tolist() == [0x7F] * 4
    assert q_bytes[3, :4].tolist() == [0x7C] * 4

    up = torch.ones_like(gate)
    up[0] = float("nan")
    up[1] = float("inf")
    up[2] = float("-inf")
    gate = torch.ones_like(gate)
    q, scales = silu_mul_mxfp8(torch.cat((gate, up), dim=-1))
    assert [int(scales[r * 16]) for r in range(4)] == [255, 254, 254, 118]
    q_bytes = q.view(torch.uint8)
    assert q_bytes[0, :4].tolist() == [0x7F] * 4
    assert q_bytes[1, :4].tolist() == [0x7F] * 4
    assert q_bytes[2, :4].tolist() == [0x7F] * 4


def _row_scales(scales: torch.Tensor, rows: int, groups: int = 4) -> list[list[int]]:
    return [[int(scales[r * 16 + g]) for g in range(groups)] for r in range(rows)]


def test_silu_mul_mxfp8_cuda_nonfinite_inputs() -> None:
    hidden = 128
    gate = torch.ones((4, hidden), dtype=torch.bfloat16, device=DEVICE)
    gate[0] = float("nan")
    gate[1] = float("inf")
    gate[2] = float("-inf")
    up = torch.ones_like(gate)
    x = torch.cat((gate, up), dim=-1)
    assert can_use_silu_mul_mxfp8_cuda(x)
    cuda_q, cuda_s = silu_mul_mxfp8_cuda(x)
    triton_q, triton_s = silu_mul_mxfp8(x)
    assert torch.equal(cuda_q.view(torch.uint8), triton_q.view(torch.uint8))
    assert torch.equal(cuda_s, triton_s)
    assert _row_scales(cuda_s, 4) == [[255] * 4, [254] * 4, [255] * 4, [118] * 4]
    assert [int(cuda_q.view(torch.uint8)[r, 0]) for r in range(4)] == [
        0x7F,
        0x7F,
        0x7F,
        0x7C,
    ]

    gate = torch.ones((4, hidden), dtype=torch.bfloat16, device=DEVICE)
    up = torch.ones_like(gate)
    up[0] = float("nan")
    up[1] = float("inf")
    up[2] = float("-inf")
    x = torch.cat((gate, up), dim=-1)
    cuda_q, cuda_s = silu_mul_mxfp8_cuda(x)
    triton_q, triton_s = silu_mul_mxfp8(x)
    assert torch.equal(cuda_q.view(torch.uint8), triton_q.view(torch.uint8))
    assert torch.equal(cuda_s, triton_s)
    assert _row_scales(cuda_s, 4) == [[255] * 4, [254] * 4, [254] * 4, [118] * 4]

    # Mixed NaN and finite values inside one 32-element group: the finite max
    # wins, while the all-NaN group keeps scale byte 255.
    gate = torch.ones((1, hidden), dtype=torch.bfloat16, device=DEVICE)
    gate[0, :32] = float("nan")
    gate[0, 32:48] = float("nan")
    gate[0, 96:] = 0.0
    x = torch.cat((gate, torch.ones_like(gate)), dim=-1)
    cuda_q, cuda_s = silu_mul_mxfp8_cuda(x)
    triton_q, triton_s = silu_mul_mxfp8(x)
    assert torch.equal(cuda_q.view(torch.uint8), triton_q.view(torch.uint8))
    assert torch.equal(cuda_s, triton_s)
    assert cuda_s[:4].tolist() == [255, 118, 118, 0]
    q_bytes = cuda_q.view(torch.uint8)
    assert (q_bytes[0, :32] == 0x7F).all()
    assert (q_bytes[0, 32:48] == 0x7F).all()
    assert (q_bytes[0, 48:64] == 0x7C).all()
    assert (q_bytes[0, 64:96] == 0x7C).all()
    assert (q_bytes[0, 96:] == 0).all()


def test_swiglu_oai_mxfp8_nonfinite_inputs() -> None:
    hidden = 128
    x = torch.ones((4, 2 * hidden), dtype=torch.bfloat16, device=DEVICE)
    x[0, :hidden] = float("nan")
    x[1, :hidden] = float("inf")  # clamped to limit -> finite
    x[2, :hidden] = float("-inf")  # -inf * sigmoid(-inf) -> NaN
    x[3, :hidden] = 1.0
    x[3, hidden:] = float("inf")  # up clamped to limit -> finite
    q, scales = swiglu_oai_mxfp8(x, 1.702, 7.0)
    assert [int(scales[r * 16]) for r in range(4)] == [255, 122, 255, 121]
    q_bytes = q.view(torch.uint8)
    assert [int(q_bytes[r, 0]) for r in range(4)] == [0x7F, 0x7E, 0x7F, 0x7E]


def test_indexed_scale_shift_mxfp8_nonfinite_inputs() -> None:
    hidden = 128
    x = torch.ones((2, hidden), dtype=torch.bfloat16, device=DEVICE)
    x[0] = float("nan")
    x[1] = float("inf")
    shift = torch.zeros((1, hidden), dtype=torch.bfloat16, device=DEVICE)
    scale = torch.zeros((1, hidden), dtype=torch.bfloat16, device=DEVICE)
    indices = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    _, q, scales = indexed_scale_shift_mxfp8_(
        x.clone(), shift, scale, indices, keep_bf16=False
    )
    assert scales[:4].tolist() == [255] * 4
    assert scales[16:20].tolist() == [254] * 4
    assert int(q.view(torch.uint8)[0, 0]) == 0x7F
    assert int(q.view(torch.uint8)[1, 0]) == 0x7F

    out_bf16, _, _ = indexed_scale_shift_mxfp8_(
        x.clone(), shift, scale, indices, keep_bf16=True
    )
    assert torch.isnan(out_bf16[0]).all()
    assert torch.isinf(out_bf16[1]).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
