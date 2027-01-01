import sys

import pytest
import torch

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
        values = input.float()
        limit = torch.full((), 448.0, device=input.device)
        amax = values.abs().amax(dim=1, keepdim=True)
        if torch.cuda.get_device_capability(input.device) == (9, 0):
            scale.copy_(amax * (1.0 / 448.0))
        else:
            scale.copy_(amax / limit)
        output.copy_((values * scale.reciprocal()).clamp(-448, 448))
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
    """Register-cached tiers and the two-pass fallback must match the reference bit-for-bit."""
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
    """FP8 rounding ties must select the same representable value as the reference."""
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
    """Large batches must use the persistent kernels and stay bit-exact.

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
    expected_q, expected_s = _run_impl(input, use_jit=False)
    _assert_bitwise_equal(output[:1], expected_q)
    _assert_bitwise_equal(scale[:1], expected_s)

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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
