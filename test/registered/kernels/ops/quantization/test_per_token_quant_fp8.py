import sys

import pytest
import torch
from sgl_kernel import sgl_per_token_quant_fp8 as aot_per_token_quant_fp8

from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=16, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=16, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _run_impl(input: torch.Tensor, *, use_jit: bool):
    output = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    scale = torch.empty((input.shape[0], 1), dtype=torch.float32, device="cuda")
    if use_jit:
        per_token_quant_fp8(input, output, scale)
    else:
        aot_per_token_quant_fp8(input, output, scale)
    return output, scale


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor):
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def _warp_dispatch_num_tokens() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count * 16


def _persistent_num_tokens() -> int:
    # Large enough that every persistent CTA candidate loops over several
    # tokens; +5 leaves a final token group that is not a multiple of 8.
    return torch.cuda.get_device_properties(0).multi_processor_count * 128 + 5


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("dispatch", "hidden_dim"),
    [
        ("cta", 1076),
        ("warp", 1076),
        ("cta", 1368),
        ("warp", 1368),
        ("cta", 7168),
        ("cta", 24576),
        ("cta", 70000),
    ],
)
def test_per_token_quant_fp8_is_bit_exact(dtype, dispatch, hidden_dim):
    """Register-cached tiers and the two-pass fallback must match AOT bit-for-bit."""
    torch.manual_seed(0)
    num_tokens = 39 if dispatch == "cta" else _warp_dispatch_num_tokens()
    input = torch.randn((num_tokens, hidden_dim), dtype=dtype, device="cuda")

    actual_output, actual_scale = _run_impl(input, use_jit=True)
    expected_output, expected_scale = _run_impl(input, use_jit=False)

    _assert_bitwise_equal(actual_scale, expected_scale)
    _assert_bitwise_equal(actual_output, expected_output)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("dispatch", "hidden_dim"), [("cta", 512), ("warp", 512), ("cta", 70000)]
)
def test_per_token_quant_fp8_zero_rows_are_bit_exact(dtype, dispatch, hidden_dim):
    """All-zero rows must emit zero FP8 codes and zero scale on every kernel path."""
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    input = torch.zeros((num_tokens, hidden_dim), dtype=dtype, device="cuda")

    output, scale = _run_impl(input, use_jit=True)

    _assert_bitwise_equal(scale, torch.zeros_like(scale))
    _assert_bitwise_equal(output, torch.zeros_like(output))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
def test_per_token_quant_fp8_midpoints_are_bit_exact(dtype, dispatch):
    """FP8 rounding ties must select the same representable value as AOT."""
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    midpoint_values = torch.tensor(
        [448.0, 1.0625, 1.1875, 1.375, -1.0625, -1.1875, -1.375],
        dtype=dtype,
        device="cuda",
    )
    input = midpoint_values.repeat(num_tokens, 512 // midpoint_values.numel() + 1)[
        :, :512
    ].contiguous()

    actual_output, actual_scale = _run_impl(input, use_jit=True)
    expected_output, expected_scale = _run_impl(input, use_jit=False)

    _assert_bitwise_equal(actual_scale, expected_scale)
    _assert_bitwise_equal(actual_output, expected_output)


@pytest.mark.parametrize("hidden_dim", [1024, 1536])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_per_token_quant_fp8_persistent_paths_are_bit_exact(hidden_dim, dtype):
    """Large batches must use the persistent kernels and stay bit-exact with AOT.

    hidden_dim 1024 exercises the SAIL AIU load path; 1536 exercises cp.async.
    """
    num_tokens = _persistent_num_tokens()
    input = torch.randn((num_tokens, hidden_dim), dtype=dtype, device="cuda")

    actual_output, actual_scale = _run_impl(input, use_jit=True)
    expected_output, expected_scale = _run_impl(input, use_jit=False)

    _assert_bitwise_equal(actual_scale, expected_scale)
    _assert_bitwise_equal(actual_output, expected_output)


@pytest.mark.parametrize("large_batch", [False, True])
def test_per_token_quant_fp8_fp16_tiny_rows_avoid_scale_overflow(large_batch):
    """scale_inv beyond the fp16 finite range must not saturate values or emit NaNs."""
    hidden_dim = 1024
    num_tokens = _persistent_num_tokens() if large_batch else 1
    tiny_values = torch.tensor(
        [2**-10, -(2**-11), 0.0, 2**-11], dtype=torch.float16, device="cuda"
    )
    input = tiny_values.repeat(num_tokens, hidden_dim // tiny_values.numel())

    output, scale = _run_impl(input, use_jit=True)

    expected_codes = torch.tensor(
        [448.0, -224.0, 0.0, 224.0], dtype=torch.float32, device="cuda"
    ).repeat(num_tokens, hidden_dim // tiny_values.numel())
    assert torch.equal(output.float(), expected_codes)
    torch.testing.assert_close(
        scale,
        torch.full_like(scale, (2**-10) / 448.0),
        rtol=1e-6,
        atol=0,
    )


def test_scaled_fp8_quant_accepts_padded_outputs():
    """Dynamic per-token quantization supports the serving padding contract."""
    input = torch.rand((1, 512), dtype=torch.float16, device="cuda")

    output, scale = scaled_fp8_quant(
        input, num_token_padding=17, use_per_token_if_dynamic=True
    )
    expected_output, expected_scale = _run_impl(input, use_jit=False)

    assert output.shape == (17, 512)
    assert scale.shape == (17, 1)
    _assert_bitwise_equal(output[:1], expected_output)
    _assert_bitwise_equal(scale[:1], expected_scale)


def test_per_token_quant_fp8_preserves_padded_tail():
    input = torch.rand((1, 512), dtype=torch.float16, device="cuda")
    output = torch.full((17, 512), 1.0, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.full((17, 1), 2.0, dtype=torch.float32, device="cuda")

    per_token_quant_fp8(input, output, scale)

    assert torch.all(output[1:].float() == 1.0)
    assert torch.all(scale[1:] == 2.0)


def test_per_token_quant_fp8_16b_aligned_view_is_bit_exact():
    """16B-aligned views must fall back cleanly from 32B Blackwell loads."""
    torch.manual_seed(0)
    num_tokens, hidden_dim = 17, 512
    input = torch.randn(
        num_tokens * hidden_dim + 8, dtype=torch.bfloat16, device="cuda"
    )[8:].view(num_tokens, hidden_dim)
    assert input.data_ptr() % 32 == 16

    actual_output, actual_scale = _run_impl(input, use_jit=True)
    expected_output, expected_scale = _run_impl(input, use_jit=False)

    _assert_bitwise_equal(actual_scale, expected_scale)
    _assert_bitwise_equal(actual_output, expected_output)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
@pytest.mark.parametrize("hidden_dim", [1536, 1544, 1540])
def test_aot_per_token_quant_fp8_rejects_unaligned_input(dtype, dispatch, hidden_dim):
    """A contiguous offset view must raise before a misaligned CUDA load (#53579)."""
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    storage = torch.rand(num_tokens * hidden_dim + 1, dtype=dtype, device="cuda")
    input = storage[1:].view(num_tokens, hidden_dim)
    output = torch.full(input.shape, 1.0, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.full((num_tokens, 1), 2.0, dtype=torch.float32, device="cuda")
    assert input.is_contiguous()

    with pytest.raises(RuntimeError, match="input must be .*byte aligned"):
        aot_per_token_quant_fp8(input, output, scale)

    # A host-side rejection must leave both the CUDA context and outputs intact.
    torch.cuda.synchronize()
    assert torch.all(output.float() == 1.0)
    assert torch.all(scale == 2.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
def test_aot_per_token_quant_fp8_rejects_unaligned_output(dtype, dispatch):
    """An aligned input must not allow an unaligned uint4 output store."""
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    input = torch.rand((num_tokens, 1536), dtype=dtype, device="cuda")
    storage = torch.full(
        (input.numel() + 2,), 1.0, dtype=torch.float8_e4m3fn, device="cuda"
    )
    output = storage[1:-1].view_as(input)
    scale = torch.full((num_tokens, 1), 2.0, dtype=torch.float32, device="cuda")
    assert output.is_contiguous()

    with pytest.raises(RuntimeError, match="output_q must be 16-byte aligned"):
        aot_per_token_quant_fp8(input, output, scale)

    torch.cuda.synchronize()
    assert torch.all(storage.float() == 1.0)
    assert torch.all(scale == 2.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dispatch", ["cta", "warp"])
@pytest.mark.parametrize(
    "hidden_dim,input_alignment,output_offset",
    [(1536, 16, 16), (1544, 16, 1), (1540, 8, 1)],
)
def test_aot_per_token_quant_fp8_accepts_aligned_offset_views(
    dtype, dispatch, hidden_dim, input_alignment, output_offset
):
    """Valid offset views retain bit-exact quantization and preserve storage guards."""
    num_tokens = 1 if dispatch == "cta" else _warp_dispatch_num_tokens()
    # FP32 uses float4 loads even when only four elements are processed at a time.
    if dtype == torch.float32:
        input_alignment = 16
    input_offset = input_alignment // torch.empty((), dtype=dtype).element_size()
    storage = torch.rand(
        num_tokens * hidden_dim + input_offset, dtype=dtype, device="cuda"
    )
    input = storage[input_offset:].view(num_tokens, hidden_dim)
    output_storage = torch.full(
        (input.numel() + output_offset + 1,),
        1.0,
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    output = output_storage[output_offset:-1].view_as(input)
    scale_storage = torch.full(
        (num_tokens + 2, 1), 2.0, dtype=torch.float32, device="cuda"
    )
    scale = scale_storage[1:-1]

    expected_output, expected_scale = _run_impl(input.clone(), use_jit=False)
    aot_per_token_quant_fp8(input, output, scale)
    torch.cuda.synchronize()

    _assert_bitwise_equal(output, expected_output)
    _assert_bitwise_equal(scale, expected_scale)
    assert torch.all(output_storage[:output_offset].float() == 1.0)
    assert output_storage[-1].float().item() == 1.0
    assert scale_storage[0].item() == 2.0
    assert scale_storage[-1].item() == 2.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
