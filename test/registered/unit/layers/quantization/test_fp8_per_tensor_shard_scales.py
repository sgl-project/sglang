"""CPU tests: per-tensor FP8 linear layers whose GEMM takes one weight scale per
output channel keep each fused shard's stored weights and scale."""

from unittest.mock import patch

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationStrategy
from torch.nn import Parameter

from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization import utils as quant_utils
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8 as ct_fp8,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

WIDTHS = [8, 4, 4]  # q, k, v rows
K = 16
SCALES = [0.25, 0.5, 0.125]


def _reference_quantize(weight, scale):
    # Test scale handling independently of device-specific quantization kernels.
    limit = torch.finfo(torch.float8_e4m3fn).max
    quantized = (weight.float() / scale).clamp(-limit, limit)
    return quantized.to(torch.float8_e4m3fn), scale


def _layer(scales):
    # E4M3 codes 0x01..0x6f with both signs: finite, and most of them change when
    # a shard is requantized to a larger scale
    codes = torch.arange(sum(WIDTHS) * K) % 0x6F + 1
    codes = codes | ((torch.arange(sum(WIDTHS) * K) % 2) << 7)
    layer = torch.nn.Module()
    weight = codes.to(torch.uint8).view(torch.float8_e4m3fn).reshape(sum(WIDTHS), K)
    layer.weight = Parameter(weight, requires_grad=False)
    layer.weight_scale = Parameter(
        torch.tensor(scales, dtype=torch.float32), requires_grad=False
    )
    layer.input_scale = Parameter(torch.tensor([0.5, 0.25, 0.5]), requires_grad=False)
    layer.logical_widths = WIDTHS
    return layer


def _row_scales(scales):
    return torch.tensor(scales).repeat_interleave(torch.tensor(WIDTHS))


@pytest.mark.parametrize(
    "scales,differ",
    [
        pytest.param(0.25, False, id="scalar"),
        pytest.param([0.25], False, id="single"),
        pytest.param([0.25, 0.25, 0.25], False, id="equal"),
        pytest.param(SCALES, True, id="different"),
        pytest.param([0.25, torch.finfo(torch.float32).min], False, id="fused"),
    ],
)
def test_shard_scales_differ(scales, differ):
    scales = torch.tensor(scales, dtype=torch.float32)
    assert quant_utils.shard_scales_differ(scales) is differ


def _ct_scheme():
    return ct_fp8.CompressedTensorsW8A8Fp8(
        weight_quant=QuantizationArgs(
            num_bits=8, type="float", strategy=QuantizationStrategy.TENSOR
        ),
        is_static_input_scheme=True,
    )


def _run_ct(layer, cutlass=True, capability=(9, 0)):
    with (
        patch.object(ct_fp8, "_is_cpu", False),
        patch.object(ct_fp8, "cutlass_fp8_supported", return_value=cutlass),
        patch.object(ct_fp8, "get_device_capability", return_value=capability),
        patch.object(ct_fp8, "is_fp8_fnuz", return_value=False),
        patch.object(
            quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize
        ) as quantize,
    ):
        _ct_scheme().process_weights_after_loading(layer)
    return quantize


def test_compressed_tensors_keeps_each_shard_scale_on_cutlass():
    layer = _layer(SCALES)
    stored = layer.weight.view(torch.uint8).clone()
    quantize = _run_ct(layer)

    quantize.assert_not_called()
    assert layer.weight.shape == (K, sum(WIDTHS))
    torch.testing.assert_close(
        layer.weight.t().view(torch.uint8), stored, rtol=0, atol=0
    )
    torch.testing.assert_close(
        layer.weight_scale.reshape(-1), _row_scales(SCALES), rtol=0, atol=0
    )
    torch.testing.assert_close(layer.input_scale, torch.tensor(0.5), rtol=0, atol=0)


@pytest.mark.parametrize(
    "cutlass,capability",
    [
        pytest.param(False, (9, 0), id="no_cutlass"),
        pytest.param(True, (12, 0), id="sm120"),
    ],
)
def test_compressed_tensors_requantizes_for_one_scale(cutlass, capability):
    layer = _layer(SCALES)
    quantize = _run_ct(layer, cutlass=cutlass, capability=capability)

    assert quantize.call_count == len(WIDTHS)
    torch.testing.assert_close(layer.weight_scale, torch.tensor(0.5), rtol=0, atol=0)


def _modelopt_method(cutlass=True, flashinfer_bmm=False):
    with (
        patch.object(modelopt_quant, "is_cuda", return_value=False),
        patch.object(modelopt_quant, "cutlass_fp8_supported", return_value=cutlass),
        patch.object(
            modelopt_quant,
            "flashinfer_per_tensor_fp8_supported",
            return_value=flashinfer_bmm,
        ),
    ):
        return modelopt_quant.ModelOptFp8LinearMethod(
            modelopt_quant.ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
        )


def _run_modelopt(layer, cutlass=True, flashinfer_bmm=True):
    with patch.object(
        quant_utils, "scaled_fp8_quant", side_effect=_reference_quantize
    ) as quantize:
        _modelopt_method(cutlass, flashinfer_bmm).process_weights_after_loading(layer)
    return quantize


def test_modelopt_keeps_each_shard_scale_on_cutlass():
    # FlashInfer's BMM takes one weight scale, so this layer runs CUTLASS
    layer = _layer(SCALES)
    stored = layer.weight.view(torch.uint8).clone()
    quantize = _run_modelopt(layer)

    quantize.assert_not_called()
    assert not layer.use_flashinfer_bmm
    torch.testing.assert_close(
        layer.weight.t().view(torch.uint8), stored, rtol=0, atol=0
    )
    torch.testing.assert_close(
        layer.weight_scale.reshape(-1), _row_scales(SCALES), rtol=0, atol=0
    )


def test_modelopt_without_cutlass_requantizes_for_one_scale():
    layer = _layer(SCALES)
    quantize = _run_modelopt(layer, cutlass=False)

    assert layer.use_flashinfer_bmm
    assert quantize.call_count == len(WIDTHS)
    torch.testing.assert_close(layer.weight_scale, torch.tensor(0.5), rtol=0, atol=0)


def test_modelopt_equal_scales_keep_flashinfer_bmm():
    layer = _layer([0.25, 0.25, 0.25])
    stored = layer.weight.view(torch.uint8).clone()
    quantize = _run_modelopt(layer)

    quantize.assert_not_called()
    assert layer.use_flashinfer_bmm
    torch.testing.assert_close(
        layer.weight.t().view(torch.uint8), stored, rtol=0, atol=0
    )
    torch.testing.assert_close(layer.weight_scale, torch.tensor(0.25), rtol=0, atol=0)
