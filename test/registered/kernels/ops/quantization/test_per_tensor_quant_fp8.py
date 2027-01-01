import itertools
import math
import sys
from functools import partial
from typing import Optional, Tuple

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.quantization.per_tensor_quant_fp8 import (
    _jit_per_tensor_absmax_fp8_module,
    per_tensor_absmax_fp8,
    per_tensor_quant_fp8,
    per_tensor_quant_fp8_module,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=55, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-small")

try:
    from sglang.srt.utils import is_hip

    _is_hip = is_hip()
except ImportError:
    _is_hip = False

fp8_type_ = torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    quant_builders = (
        partial(per_tensor_quant_fp8_module, is_static, dtype)
        for is_static, dtype in itertools.product((False, True), DTYPES)
    )
    absmax_builders = (
        partial(_jit_per_tensor_absmax_fp8_module, dtype) for dtype in DTYPES
    )
    parallel_compile(itertools.chain(quant_builders, absmax_builders))


def sglang_scaled_fp8_quant(
    input: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fp8_type_: torch.dtype = torch.float8_e4m3fn
    output = torch.empty_like(input, device=input.device, dtype=fp8_type_)
    is_static = True
    if scale is None:
        scale = torch.zeros(1, device=input.device, dtype=torch.float32)
        is_static = False
    per_tensor_quant_fp8(input, output, scale, is_static)

    return output, scale


def torch_scaled_fp8_quant(tensor, inv_scale):
    finfo = torch.finfo(torch.float8_e4m3fn)
    scale = inv_scale.reciprocal()
    qweight = (tensor.to(torch.float32) * scale).clamp(min=finfo.min, max=finfo.max)
    qweight = qweight.to(torch.float8_e4m3fn)
    return qweight


PER_TENSOR_QUANT_CASES = get_ci_test_range(
    list(
        itertools.product(
            [38, 39, 128, 256, 512, 1392],
            [512, 1536, 2048, 4096, 7168],
        )
    ),
    [(38, 7168), (39, 1536), (128, 512), (512, 4096), (1392, 1536)],
)


@pytest.mark.parametrize("num_tokens,hidden_dim", PER_TENSOR_QUANT_CASES)
def test_jit_per_tensor_quant_compare_implementations(
    num_tokens: int,
    hidden_dim: int,
):
    device = torch.device("cuda")
    x = torch.rand((num_tokens, hidden_dim), dtype=torch.float16, device=device)

    sglang_out, sglang_scale = sglang_scaled_fp8_quant(x)
    torch_out = torch_scaled_fp8_quant(x, sglang_scale)

    torch.testing.assert_close(
        sglang_out.float(), torch_out.float(), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("shape", [(4, 8, 64), (2, 16, 128), (19260817, 1, 1)])
def test_jit_per_tensor_quant_supports_3d(shape):
    device = torch.device("cuda")
    x = torch.rand(shape, dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x, device=x.device, dtype=fp8_type_)
    scale = torch.zeros(1, device=x.device, dtype=torch.float32)

    per_tensor_quant_fp8(x, out, scale, is_static=False)

    x_2d = x.flatten(0, -2)
    out_ref_2d = torch_scaled_fp8_quant(x_2d, scale)
    out_ref = out_ref_2d.reshape(shape)

    torch.testing.assert_close(out.float(), out_ref.float(), rtol=1e-3, atol=1e-3)

    scale = torch.rand(1, dtype=torch.float32, device=device)
    sglang_out, _ = sglang_scaled_fp8_quant(x, scale)
    torch_out = torch_scaled_fp8_quant(x, scale)

    torch.testing.assert_close(
        sglang_out.float(), torch_out.float(), rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 128), (1, 5), (2, 13)])
def test_jit_per_tensor_quant_all_zero_input(dtype, shape):
    """All-zero inputs must keep signed zero in dynamic and static zero-scale modes."""
    device = torch.device("cuda")
    pos_zero = torch.zeros(shape, dtype=dtype, device=device)
    neg_zero = -pos_zero
    expected = torch.zeros(shape, dtype=torch.float32, device=device)

    for inp, expected_neg in ((pos_zero, False), (neg_zero, True)):
        out_dyn = torch.ones(shape, dtype=torch.float32, device=device).to(fp8_type_)
        scale_dyn = torch.zeros(1, dtype=torch.float32, device=device)
        per_tensor_quant_fp8(inp, out_dyn, scale_dyn, is_static=False)
        assert scale_dyn.item() == 0.0
        assert torch.equal(out_dyn.float(), expected)
        assert torch.equal(
            torch.signbit(out_dyn.float()),
            torch.full(shape, expected_neg, dtype=torch.bool, device=device),
        )

    for scale_val, expected_neg in ((0.0, True), (-0.0, False)):
        out_static = torch.ones(shape, dtype=torch.float32, device=device).to(fp8_type_)
        zero_scale = torch.tensor([scale_val], dtype=torch.float32, device=device)
        per_tensor_quant_fp8(neg_zero, out_static, zero_scale, is_static=True)
        assert torch.equal(out_static.float(), expected)
        assert torch.equal(
            torch.signbit(out_static.float()),
            torch.full(shape, expected_neg, dtype=torch.bool, device=device),
        )

    scale_absmax = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_absmax_fp8(pos_zero, scale_absmax)
    assert scale_absmax.item() == 0.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_jit_per_tensor_quant_static_zero_scale_mixed(dtype):
    """Static +/-0 scale must saturate non-zeros to signed +/-448 while keeping +/-0 signed."""
    device = torch.device("cuda")
    pattern = [-1.0, -0.0, 0.0, 1.0, float("nan")]
    for repeats in (1, 4):
        x_mixed = torch.tensor(pattern * repeats, dtype=dtype, device=device)
        for scale_val, exp_vals, exp_zero_signs in (
            (
                0.0,
                [-448.0, -0.0, 0.0, 448.0, 448.0],
                [True, True, False, False, False],
            ),
            (
                -0.0,
                [448.0, 0.0, -0.0, -448.0, 448.0],
                [False, False, True, True, False],
            ),
        ):
            out_mixed = torch.ones_like(x_mixed, dtype=torch.float32).to(fp8_type_)
            zero_scale = torch.tensor([scale_val], dtype=torch.float32, device=device)
            per_tensor_quant_fp8(x_mixed, out_mixed, zero_scale, is_static=True)
            assert torch.equal(
                out_mixed.float(),
                torch.tensor(exp_vals * repeats, dtype=torch.float32, device=device),
            )
            assert torch.equal(
                torch.signbit(out_mixed.float()),
                torch.tensor(exp_zero_signs * repeats, dtype=torch.bool, device=device),
            )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("repeats", [1, 5])
def test_jit_per_tensor_quant_subnormal_scale_dynamic(dtype, repeats):
    """Tiny non-zero dynamic scales must clamp to denorm_min and avoid reciprocal overflow."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    denorm_min = math.ldexp(1.0, -149)
    pattern = [1e-38, 0.0, -1e-38, 5e-39]
    x = torch.tensor(pattern * repeats, dtype=dtype, device=device)
    expected = torch.tensor(
        [448.0, 0.0, -448.0, 224.0] * repeats, dtype=torch.float32, device=device
    )
    expected_scale = max(x.abs().float().amax().item() / fp8_max, denorm_min)

    out = torch.ones_like(x, dtype=torch.float32).to(fp8_type_)
    scale = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x, out, scale, is_static=False)
    torch.testing.assert_close(
        scale,
        torch.tensor([expected_scale], dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=0.0,
    )
    assert torch.equal(out.float(), expected)

    # Normal inputs whose amax / 448 is subnormal ([2^-125, 2^-126]) must preserve 2:1 ratio.
    x_small_norm = torch.tensor(
        [math.ldexp(1.0, -125), math.ldexp(1.0, -126)] * repeats,
        dtype=dtype,
        device=device,
    )
    out_small_norm = torch.ones_like(x_small_norm, dtype=torch.float32).to(fp8_type_)
    scale_small_norm = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(
        x_small_norm, out_small_norm, scale_small_norm, is_static=False
    )
    torch.testing.assert_close(
        scale_small_norm,
        torch.tensor(
            [math.ldexp(1.0, -125) / fp8_max], dtype=torch.float32, device=device
        ),
        rtol=1e-4,
        atol=0.0,
    )
    assert torch.equal(
        out_small_norm.float(),
        torch.tensor([448.0, 224.0] * repeats, dtype=torch.float32, device=device),
    )

    if dtype == torch.float32:
        # Deep fp32 subnormals where amax / 448 underflows to 0 must clamp scale to 2^-149.
        x_min = torch.tensor(
            [denorm_min, 0.0, -denorm_min, -0.0] * repeats,
            dtype=torch.float32,
            device=device,
        )
        out_min = torch.ones_like(x_min, dtype=torch.float32).to(fp8_type_)
        scale_min = torch.zeros(1, dtype=torch.float32, device=device)
        per_tensor_quant_fp8(x_min, out_min, scale_min, is_static=False)
        assert scale_min.item() == denorm_min
        assert torch.equal(
            out_min.float(),
            torch.tensor(
                [1.0, 0.0, -1.0, -0.0] * repeats, dtype=torch.float32, device=device
            ),
        )
        assert torch.equal(
            torch.signbit(out_min.float()),
            torch.tensor(
                [False, False, True, True] * repeats, dtype=torch.bool, device=device
            ),
        )

        scale_absmax_min = torch.zeros(1, dtype=torch.float32, device=device)
        per_tensor_absmax_fp8(x_min, scale_absmax_min)
        assert scale_absmax_min.item() == denorm_min


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_jit_per_tensor_quant_subnormal_scale_dynamic_scalar_tail(dtype):
    """The scalar tail must divide tiny inputs without overflowing the reciprocal."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    denorm_min = math.ldexp(1.0, -149)
    x_tail = torch.tensor([1e-38, 0.0, -1e-38], dtype=dtype, device=device)
    out, scale = sglang_scaled_fp8_quant(x_tail)
    expected_scale = max(x_tail.abs().float().amax().item() / fp8_max, denorm_min)
    torch.testing.assert_close(
        scale,
        torch.tensor([expected_scale], dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=0.0,
    )
    assert out.float().tolist() == [448.0, 0.0, -448.0]


def test_jit_per_tensor_quant_subnormal_scale_dynamic_scalar_tail_at_scale_floor():
    """The minimum positive scale must also apply when absmax reads only a scalar tail."""
    denorm_min = math.ldexp(1.0, -149)
    x = torch.tensor(
        [100.0 * denorm_min, 50.0 * denorm_min, -100.0 * denorm_min],
        dtype=torch.float32,
        device="cuda",
    )
    out, scale = sglang_scaled_fp8_quant(x)
    assert scale.item() == denorm_min
    assert out.float().tolist() == [96.0, 48.0, -96.0]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("repeats", [1, 4])
def test_jit_per_tensor_quant_subnormal_scale_static(dtype, repeats):
    """Static scales whose reciprocal overflows fp32 must keep signed +/-0 and NaN -> +448."""
    device = torch.device("cuda")
    if dtype == torch.float16:
        pattern = [0.0, -0.0, 1e-4, float("nan")]
        expected_pos = [0.0, -0.0, 448.0, 448.0]
        expected_pos_signs = [False, True, False, False]
        expected_neg = [-0.0, 0.0, -448.0, 448.0]
        expected_neg_signs = [True, False, True, False]
    else:
        pattern = [0.0, -0.0, 2.24e-38, 1e-37, float("nan")]
        expected_pos = [0.0, -0.0, 224.0, 448.0, 448.0]
        expected_pos_signs = [False, True, False, False, False]
        expected_neg = [-0.0, 0.0, -224.0, -448.0, 448.0]
        expected_neg_signs = [True, False, True, True, False]

    x = torch.tensor(pattern * repeats, dtype=dtype, device=device)
    for scale_val, expected_pat, expected_signs in (
        (1e-40, expected_pos, expected_pos_signs),
        (-1e-40, expected_neg, expected_neg_signs),
    ):
        out = torch.ones_like(x, dtype=torch.float32).to(fp8_type_)
        scale = torch.tensor([scale_val], dtype=torch.float32, device=device)
        per_tensor_quant_fp8(x, out, scale, is_static=True)
        assert torch.equal(
            out.float(),
            torch.tensor(expected_pat * repeats, dtype=torch.float32, device=device),
        )
        assert torch.equal(
            torch.signbit(out.float()),
            torch.tensor(expected_signs * repeats, dtype=torch.bool, device=device),
        )

    if dtype == torch.float32:
        denorm_min = math.ldexp(1.0, -149)
        x_denorm = torch.tensor(
            [denorm_min, 0.0, -0.0, -denorm_min, 448.0 * denorm_min, float("nan")]
            * repeats,
            dtype=torch.float32,
            device=device,
        )
        out_denorm = torch.ones_like(x_denorm, dtype=torch.float32).to(fp8_type_)
        scale_denorm = torch.tensor([denorm_min], dtype=torch.float32, device=device)
        per_tensor_quant_fp8(x_denorm, out_denorm, scale_denorm, is_static=True)
        assert torch.equal(
            out_denorm.float(),
            torch.tensor(
                [1.0, 0.0, -0.0, -1.0, 448.0, 448.0] * repeats,
                dtype=torch.float32,
                device=device,
            ),
        )
        assert torch.equal(
            torch.signbit(out_denorm.float()),
            torch.tensor(
                [False, False, True, True, False, False] * repeats,
                dtype=torch.bool,
                device=device,
            ),
        )


@pytest.mark.parametrize("scale_sign", [1, -1])
def test_jit_per_tensor_quant_subnormal_scale_rounding(scale_sign):
    """A quotient above an FP8 midpoint rounds up and large inputs saturate."""
    denorm_min = math.ldexp(1.0, -149)
    value = 1582681 * denorm_min
    scale_value = scale_sign * 1489582 * denorm_min
    huge = torch.finfo(torch.float32).max
    fp8_max = torch.finfo(fp8_type_).max
    # A CPU float32 division supplies the rounding reference. The first and last
    # elements exercise the same quotient in the vector loop and scalar tail.
    x = torch.tensor(
        [
            value,
            -value,
            huge,
            -huge,
            float("inf"),
            -float("inf"),
            float("nan"),
            -0.0,
            value,
        ],
        dtype=torch.float32,
    )
    scale = torch.tensor([scale_value], dtype=torch.float32)
    quotient = x / scale
    expected = quotient.clamp(-fp8_max, fp8_max).nan_to_num(nan=fp8_max)
    expected = expected.to(fp8_type_).float()
    assert expected.tolist() == [
        scale_sign * 1.125,
        -scale_sign * 1.125,
        scale_sign * fp8_max,
        -scale_sign * fp8_max,
        scale_sign * fp8_max,
        -scale_sign * fp8_max,
        fp8_max,
        0.0,
        scale_sign * 1.125,
    ]

    out, _ = sglang_scaled_fp8_quant(x.cuda(), scale.cuda())
    actual = out.float().cpu()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 128), (0,)])
def test_jit_per_tensor_quant_empty_tensor(dtype, shape):
    """Zero-element tensors (including offset empty slices) must be a no-op."""
    device = torch.device("cuda")
    x = torch.empty(shape, dtype=dtype, device=device)
    out = torch.empty(shape, dtype=fp8_type_, device=device)
    x_offset_empty = torch.empty(16, dtype=dtype, device=device)[1:1]
    out_offset_empty = torch.empty(16, dtype=fp8_type_, device=device)[1:1]

    for inp, out_t in ((x, out), (x_offset_empty, out_offset_empty)):
        for is_static in (False, True):
            scale = torch.tensor([1.5], dtype=torch.float32, device=device)
            per_tensor_quant_fp8(inp, out_t, scale, is_static=is_static)
            torch.cuda.synchronize()
            assert scale.item() == 1.5

        scale_absmax = torch.tensor([1.5], dtype=torch.float32, device=device)
        per_tensor_absmax_fp8(inp, scale_absmax)
        torch.cuda.synchronize()
        assert scale_absmax.item() == 1.5


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("is_static", [False, True], ids=["dynamic", "static"])
def test_jit_per_tensor_quant_rejects_unaligned_input(dtype, is_static):
    """Vector-sized unaligned inputs must fail on the host before quantization."""
    device = torch.device("cuda")
    unaligned_x = torch.ones(65, dtype=dtype, device=device)[1:]
    out = torch.empty(64, dtype=fp8_type_, device=device)
    scale_value = 1.0 if is_static else 0.0
    scale = torch.full((1,), scale_value, dtype=torch.float32, device=device)
    with pytest.raises(
        RuntimeError, match="input data pointer must be 16-byte aligned"
    ):
        per_tensor_quant_fp8(unaligned_x, out, scale, is_static=is_static)
    assert scale.item() == scale_value


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16", "fp32"])
def test_jit_per_tensor_absmax_rejects_unaligned_input(dtype):
    """The absmax-only launch must reject vector-sized unaligned inputs on the host."""
    unaligned_x = torch.ones(65, dtype=dtype, device="cuda")[1:]
    scale = torch.zeros(1, dtype=torch.float32, device="cuda")
    with pytest.raises(
        RuntimeError, match="input data pointer must be 16-byte aligned"
    ):
        per_tensor_absmax_fp8(unaligned_x, scale)
    assert scale.item() == 0.0


@pytest.mark.parametrize("is_static", [False, True], ids=["dynamic", "static"])
@pytest.mark.parametrize(
    "dtype,offset,alignment",
    [
        pytest.param(torch.float16, 1, 8, id="fp16-out_1b"),
        pytest.param(torch.bfloat16, 1, 8, id="bf16-out_1b"),
        pytest.param(torch.float32, 1, 4, id="fp32-out_1b"),
        pytest.param(torch.float16, 4, 8, id="fp16-out_4b"),
        pytest.param(torch.bfloat16, 4, 8, id="bf16-out_4b"),
    ],
)
def test_jit_per_tensor_quant_rejects_unaligned_output(
    dtype, offset, alignment, is_static
):
    """An unaligned vector output must fail on the host before absmax or quantization."""
    device = torch.device("cuda")
    x = torch.ones(64, dtype=dtype, device=device)
    out = torch.empty(64 + offset, dtype=fp8_type_, device=device)[offset:]
    scale_value = 1.0 if is_static else 0.0
    scale = torch.full((1,), scale_value, dtype=torch.float32, device=device)
    with pytest.raises(
        RuntimeError, match=f"output_q data pointer must be {alignment}-byte aligned"
    ):
        per_tensor_quant_fp8(x, out, scale, is_static=is_static)
    assert scale.item() == scale_value


def test_jit_per_tensor_quant_accepts_fp32_output_aligned_to_four_bytes():
    """Four-byte alignment suffices for FP8 output vectors from float32 input."""
    x = torch.ones(64, dtype=torch.float32, device="cuda")
    out = torch.empty(68, dtype=fp8_type_, device="cuda")[4:]
    scale = torch.zeros(1, dtype=torch.float32, device="cuda")
    per_tensor_quant_fp8(x, out, scale, is_static=False)
    expected_scale = (x.abs().amax() / torch.finfo(fp8_type_).max).reshape(1)
    torch.testing.assert_close(scale, expected_scale, rtol=1e-5, atol=1e-6)
    expected = torch_scaled_fp8_quant(x, expected_scale)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16", "fp32"])
def test_jit_per_tensor_quant_accepts_unaligned_scalar_views(dtype):
    """Scalar-only views need no vector alignment for quantization or absmax."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    scalar_x_base = torch.tensor(
        [99.0, -2.0, 0.5, 4.0, -99.0], dtype=dtype, device=device
    )
    scalar_x = scalar_x_base[1:4]
    scalar_out = torch.empty(5, dtype=fp8_type_, device=device)[1:4]
    scalar_scale = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(scalar_x, scalar_out, scalar_scale, is_static=False)
    torch.cuda.synchronize()
    expected_scalar_scale = (scalar_x.abs().float().amax() / fp8_max).reshape(1)
    torch.testing.assert_close(
        scalar_scale, expected_scalar_scale, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        scalar_out.float(),
        torch_scaled_fp8_quant(scalar_x, expected_scalar_scale).float(),
        rtol=1e-3,
        atol=1e-3,
    )

    static_scalar_scale = torch.tensor([0.5], dtype=torch.float32, device=device)
    scalar_out_static = torch.empty(5, dtype=fp8_type_, device=device)[1:4]
    per_tensor_quant_fp8(
        scalar_x, scalar_out_static, static_scalar_scale, is_static=True
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(
        scalar_out_static.float(),
        torch_scaled_fp8_quant(scalar_x, static_scalar_scale).float(),
        rtol=1e-3,
        atol=1e-3,
    )

    scalar_absmax_scale = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_absmax_fp8(scalar_x, scalar_absmax_scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        scalar_absmax_scale, expected_scalar_scale, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(3, 13), (3,)])
def test_jit_per_tensor_quant_remainder_and_nan_parity(dtype, shape):
    """Scalar tails match the reference and NaNs map to +448 without affecting absmax."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    numel = 1
    for dim in shape:
        numel *= dim
    x = torch.linspace(-3.5, 2.75, numel, dtype=dtype, device=device).reshape(shape)
    expected_scale = (x.abs().float().amax() / fp8_max).reshape(1)

    out_dyn = torch.empty_like(x, dtype=fp8_type_)
    scale_dyn = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x, out_dyn, scale_dyn, is_static=False)
    torch.testing.assert_close(scale_dyn, expected_scale, rtol=1e-5, atol=1e-6)
    ref_dyn = torch_scaled_fp8_quant(x, expected_scale)
    torch.testing.assert_close(out_dyn.float(), ref_dyn.float(), rtol=1e-3, atol=1e-3)

    scale_absmax = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_absmax_fp8(x, scale_absmax)
    torch.testing.assert_close(scale_absmax, expected_scale, rtol=1e-5, atol=1e-6)

    static_scale = torch.tensor([0.25], dtype=torch.float32, device=device)
    out_static = torch.empty_like(x, dtype=fp8_type_)
    per_tensor_quant_fp8(x, out_static, static_scale, is_static=True)
    ref_static = torch_scaled_fp8_quant(x, static_scale)
    torch.testing.assert_close(
        out_static.float(), ref_static.float(), rtol=1e-3, atol=1e-3
    )

    x_mixed = x.clone()
    x_mixed.view(-1)[0] = float("nan")
    x_mixed.view(-1)[-1] = float("nan")
    out_mixed = torch.empty_like(x_mixed, dtype=fp8_type_)
    scale_mixed = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x_mixed, out_mixed, scale_mixed, is_static=False)
    nan_mask = torch.isnan(x_mixed)
    expected_mixed_scale = (x_mixed[~nan_mask].abs().float().amax() / fp8_max).reshape(
        1
    )
    torch.testing.assert_close(scale_mixed, expected_mixed_scale, rtol=1e-5, atol=1e-6)
    assert torch.equal(
        out_mixed[nan_mask].float(),
        torch.full((2,), fp8_max, dtype=torch.float32, device=device),
    )
    ref_mixed = torch_scaled_fp8_quant(x_mixed, expected_mixed_scale)
    torch.testing.assert_close(
        out_mixed[~nan_mask].float(), ref_mixed[~nan_mask].float(), rtol=1e-3, atol=1e-3
    )

    x_all_nan = torch.full(shape, float("nan"), dtype=dtype, device=device)
    out_all_nan_dyn = torch.empty_like(x_all_nan, dtype=fp8_type_)
    scale_all_nan_dyn = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x_all_nan, out_all_nan_dyn, scale_all_nan_dyn, is_static=False)
    assert scale_all_nan_dyn.item() == 0.0
    assert torch.equal(
        out_all_nan_dyn.float(),
        torch.full(shape, fp8_max, dtype=torch.float32, device=device),
    )

    out_all_nan_static = torch.empty_like(x_all_nan, dtype=fp8_type_)
    per_tensor_quant_fp8(x_all_nan, out_all_nan_static, static_scale, is_static=True)
    assert torch.equal(
        out_all_nan_static.float(),
        torch.full(shape, fp8_max, dtype=torch.float32, device=device),
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=["fp16", "bf16", "fp32"])
def test_jit_per_tensor_quant_infinity(dtype):
    """An infinite absmax zeros finite values while a finite static scale saturates infinities."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    x_inf = torch.tensor(
        [float("-inf"), -1.0, 0.0, 1.0, float("inf")], dtype=dtype, device=device
    )
    out_inf_dyn = torch.ones_like(x_inf, dtype=torch.float32).to(fp8_type_)
    scale_inf_dyn = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x_inf, out_inf_dyn, scale_inf_dyn, is_static=False)
    assert math.isinf(scale_inf_dyn.item()) and scale_inf_dyn.item() > 0.0
    assert torch.equal(
        out_inf_dyn.float(),
        torch.tensor(
            [fp8_max, -0.0, 0.0, 0.0, fp8_max], dtype=torch.float32, device=device
        ),
    )
    assert torch.equal(
        torch.signbit(out_inf_dyn.float()),
        torch.tensor(
            [False, True, False, False, False], dtype=torch.bool, device=device
        ),
    )

    for s_val, exp_inf in (
        (0.25, [-fp8_max, -4.0, 0.0, 4.0, fp8_max]),
        (-0.25, [fp8_max, 4.0, -0.0, -4.0, -fp8_max]),
    ):
        out_inf_static = torch.ones_like(x_inf, dtype=torch.float32).to(fp8_type_)
        s_t = torch.tensor([s_val], dtype=torch.float32, device=device)
        per_tensor_quant_fp8(x_inf, out_inf_static, s_t, is_static=True)
        assert torch.equal(
            out_inf_static.float(),
            torch.tensor(exp_inf, dtype=torch.float32, device=device),
        )
        assert torch.signbit(out_inf_static.float())[2].item() == (s_val < 0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_jit_per_tensor_quant_multiblock_absmax_reduction(dtype):
    """Multi-block absmax reduction must pick the global max from a later block and tail."""
    device = torch.device("cuda")
    fp8_max = torch.finfo(fp8_type_).max
    num_elements = 256 * 8 * 3 + 1
    x = torch.full((num_elements,), 0.5, dtype=dtype, device=device)
    x[0] = 1.0
    x[2500] = -2.0
    x[5000] = -8.0
    x[-1] = 16.0
    expected_scale = torch.tensor([16.0 / fp8_max], dtype=torch.float32, device=device)

    out_dyn = torch.empty_like(x, dtype=fp8_type_)
    scale_dyn = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_quant_fp8(x, out_dyn, scale_dyn, is_static=False)
    torch.testing.assert_close(scale_dyn, expected_scale, rtol=1e-5, atol=1e-6)
    ref_dyn = torch_scaled_fp8_quant(x, expected_scale)
    torch.testing.assert_close(out_dyn.float(), ref_dyn.float(), rtol=1e-3, atol=1e-3)

    scale_absmax = torch.zeros(1, dtype=torch.float32, device=device)
    per_tensor_absmax_fp8(x, scale_absmax)
    torch.testing.assert_close(scale_absmax, expected_scale, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
