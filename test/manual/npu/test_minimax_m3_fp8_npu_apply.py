"""Single-NPU regression for the real MiniMax channelwise-FP8 Linear method."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="requires PyTorch")
pytest.importorskip("torch_npu", reason="requires the Ascend NPU runtime")
pytest.importorskip("sgl_kernel_npu", reason="requires the Ascend NPU kernels")
from torch.nn import Parameter

import sglang.srt.layers.quantization as quantization  # isort: skip
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    NPUFP8PerChannelLinearMethod,
)
from sglang.srt.utils import is_npu


@pytest.mark.skipif(not is_npu(), reason="requires one Ascend NPU")
def test_real_fp8_linear_method_apply_uses_e4m3_and_channel_scales():
    device = torch.device("npu")
    rows, input_size, output_size = 32, 64, 48
    generator = torch.Generator(device="cpu").manual_seed(20261224)
    weight_values = torch.randn(output_size, input_size, generator=generator) * 0.2
    weight = weight_values.to(torch.float8_e4m3fn).to(device)
    channel_scale = (
        torch.linspace(0.5, 1.5, output_size, dtype=torch.float32)
        .reshape(output_size, 1)
        .to(device)
    )
    layer = SimpleNamespace(
        weight=Parameter(weight, requires_grad=False),
        weight_scale=Parameter(channel_scale, requires_grad=False),
    )
    method = NPUFP8PerChannelLinearMethod(
        quantization.Mxfp4W4A4Config(is_checkpoint_mxfp4_serialized=True)
    )
    method.process_weights_after_loading(layer)

    x = torch.randn(rows, input_size, generator=generator, dtype=torch.float32)
    x = (x * 0.4).to(device=device, dtype=torch.bfloat16)
    output = method.apply(layer, x)

    # Build an independent CPU dequantized GEMM reference from the actual E4M3
    # operands and scales. All device synchronization stays in the test.
    qx, token_scale = __import__(
        "sgl_kernel_npu.operators", fromlist=["quant"]
    ).quant.dynamic_quant(x, dst_type=torch.float8_e4m3fn)
    qx_cpu = qx.float().cpu()
    token_scale_cpu = token_scale.reshape(-1, 1).float().cpu()
    weight_cpu = layer.weight.float().cpu()
    scale_cpu = layer.weight_scale.float().reshape(1, -1).cpu()
    reference = (qx_cpu * token_scale_cpu) @ (weight_cpu * scale_cpu)
    torch.testing.assert_close(
        output.float().cpu(), reference, atol=0.02, rtol=0.02
    )
