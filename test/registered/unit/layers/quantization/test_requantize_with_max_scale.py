"""CPU tests for merging per-tensor FP8 checkpoint scales."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.quantization import utils as quant_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _reference_quantize(weight, scale):
    # Test scale handling independently of device-specific quantization kernels.
    limit = torch.finfo(torch.float8_e4m3fn).max
    quantized = (weight.float() / scale).clamp(-limit, limit)
    return quantized.to(torch.float8_e4m3fn), scale


@pytest.mark.parametrize(
    "scales,logical_widths",
    [
        pytest.param(0.125, [7], id="scalar"),
        pytest.param([0.125], [7], id="single"),
        pytest.param([0.125, 0.125], [4, 3], id="gate_up"),
        pytest.param([0.125, 0.125, 0.125], [4, 2, 1], id="qkv"),
    ],
)
def test_identical_scales_skip_requantization(scales, logical_widths):
    weight = torch.arange(1, 29, device="cpu").reshape(7, 4).to(torch.float8_e4m3fn)
    original_bytes = weight.view(torch.uint8).clone()
    scales = torch.tensor(scales, dtype=torch.float32, device="cpu")

    with patch.object(
        quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize
    ) as quantize:
        max_scale, result = quant_utils.requantize_with_max_scale(
            weight, scales, logical_widths
        )

    quantize.assert_not_called()
    assert result is weight
    torch.testing.assert_close(max_scale, scales.max(), rtol=0, atol=0)
    torch.testing.assert_close(result.view(torch.uint8), original_bytes, rtol=0, atol=0)


@pytest.mark.parametrize(
    "scales,logical_widths,expected_max",
    [
        pytest.param([1.0, 0.5], [4, 3], 1.0, id="gate_up"),
        pytest.param([0.25, 0.5, 0.125], [4, 2, 1], 0.5, id="qkv"),
    ],
)
def test_different_scales_requantize_each_shard(scales, logical_widths, expected_max):
    weight = torch.arange(1, 29, device="cpu").reshape(7, 4).to(torch.float8_e4m3fn)
    scales = torch.tensor(scales, dtype=torch.float32, device="cpu")
    row_scales = scales.repeat_interleave(torch.tensor(logical_widths, device="cpu"))
    expected_weight = weight.float() * row_scales[:, None]

    with patch.object(quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize):
        max_scale, result = quant_utils.requantize_with_max_scale(
            weight, scales, logical_widths
        )

    torch.testing.assert_close(
        max_scale, scales.new_tensor(expected_max), rtol=0, atol=0
    )
    # Power-of-two scales make the conversion exact, including shard boundaries.
    torch.testing.assert_close(
        result.float() * max_scale, expected_weight, rtol=0, atol=0
    )


@pytest.mark.parametrize("logical_widths", [[4, 3], [4, 2, 1]], ids=["gate_up", "qkv"])
def test_fused_checkpoint_skips_requantization(logical_widths):
    weight = torch.arange(1, 29, device="cpu").reshape(7, 4).to(torch.float8_e4m3fn)
    original_bytes = weight.view(torch.uint8).clone()
    scales = torch.full(
        (len(logical_widths),),
        torch.finfo(torch.float32).min,
        dtype=torch.float32,
        device="cpu",
    )
    scales[0] = 0.125

    with patch.object(
        quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize
    ) as quantize:
        max_scale, result = quant_utils.requantize_with_max_scale(
            weight, scales, logical_widths
        )

    quantize.assert_not_called()
    torch.testing.assert_close(max_scale, scales[0], rtol=0, atol=0)
    torch.testing.assert_close(result.view(torch.uint8), original_bytes, rtol=0, atol=0)


@pytest.mark.parametrize(
    "logical_widths", [[7], [4, 3], [4, 2, 1]], ids=["single", "gate_up", "qkv"]
)
def test_small_identical_scales_preserve_fp8_bytes(logical_widths):
    tiny = 2.0**-9  # Smallest positive E4M3 value.
    weight = torch.tensor([tiny, -tiny, 1.0, -1.0], device="cpu")
    weight = weight.repeat(7, 1).to(torch.float8_e4m3fn)
    original_bytes = weight.view(torch.uint8).clone()
    scales = torch.full((len(logical_widths),), 1e-5, dtype=torch.float32, device="cpu")
    # A redundant FP16 dequantization would erase the first two columns.
    assert torch.count_nonzero(weight[:, :2].half() * scales[0]).item() == 0

    with patch.object(quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize):
        max_scale, result = quant_utils.requantize_with_max_scale(
            weight, scales, logical_widths
        )

    torch.testing.assert_close(max_scale, scales[0], rtol=0, atol=0)
    torch.testing.assert_close(result.view(torch.uint8), original_bytes, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
