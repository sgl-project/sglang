# SPDX-License-Identifier: Apache-2.0
"""Check SM120 residual and packed FP4 outputs at partial scale-buffer tiles."""

import pytest
import torch

from sglang.kernels.kda_kernels.norm_scale_shift_jit import (
    _supports_nvfp4_resnorm,
    try_fused_scale_residual_norm_scale_shift_nvfp4,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    ScaleResidualLayerNormScaleShift,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    _get_fp4_quantize_op,
)


@pytest.mark.parametrize(
    ("capability", "cuda_version", "separate_bias", "expected"),
    [
        ((12, 0), None, False, False),
        ((12, 0), "13.0", False, True),
        ((12, 0), "13.0", True, False),
        ((10, 3), "13.0", False, False),
        ((10, 3), "13.0", True, True),
        ((9, 0), "13.0", False, False),
    ],
)
def test_nvfp4_resnorm_device_dispatch(
    monkeypatch, capability, cuda_version, separate_bias, expected
):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.version, "cuda", cuda_version)
    monkeypatch.setattr(torch.version, "hip", None)
    assert _supports_nvfp4_resnorm(torch.device("cuda"), separate_bias) is expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [13, 129])
def test_sm120_qwen_nvfp4_resnorm_without_separate_bias(rows, monkeypatch):
    if torch.version.cuda is None or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires the SM120 no-bias path")
    generator = torch.Generator(device="cuda").manual_seed(rows)
    hidden = 3072
    eps = 1e-6

    def sample(shape):
        return torch.randn(
            shape, device="cuda", dtype=torch.bfloat16, generator=generator
        )

    x = sample((1, rows, hidden))
    residual = sample(x.shape)
    gate, shift, scale = (sample((1, 1, hidden)) for _ in range(3))
    inv_scale = torch.tensor(16.0, device="cuda")
    layer = ScaleResidualLayerNormScaleShift(
        hidden, eps=eps, elementwise_affine=False, dtype=x.dtype
    ).to(x.device)
    normalized, expected_residual = layer.forward_cuda(residual, x, gate, shift, scale)
    expected_values, expected_scales = _get_fp4_quantize_op()(
        normalized.flatten(0, 1), inv_scale
    )

    def fused(input_bias):
        return try_fused_scale_residual_norm_scale_shift_nvfp4(
            residual,
            x,
            input_bias,
            gate,
            None,
            None,
            scale,
            shift,
            inv_scale,
            "layer",
            eps,
        )

    (values, scales), residual_out = fused(None)
    assert torch.equal(residual_out, expected_residual)
    assert torch.equal(values.view(torch.uint8), expected_values.view(torch.uint8))
    assert torch.equal(
        scales.flatten().view(torch.uint8), expected_scales.flatten().view(torch.uint8)
    )
    assert fused(shift) is None
    monkeypatch.setenv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH", "1")
    assert fused(None) is None
