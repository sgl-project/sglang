# SPDX-License-Identifier: Apache-2.0

import sys
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.kernels.ops.diffusion.modulate import scale_shift_triton
from sglang.multimodal_gen.runtime.layers import layernorm
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNormScaleShift,
    ScaleResidualLayerNormScaleShift,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=23, suite="base-a-test-cpu")

H = 256

_CASES = [
    (LayerNormScaleShift, 3),
    (RMSNormScaleShift, 3),
    (ScaleResidualLayerNormScaleShift, 5),
]


def _make_inputs(num_inputs: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    # Fixed inputs: the fallback runs under torch.compile, which rounds bf16
    # differently from the eager reference, and about 1 in 1000 random draws
    # put one element just over the tolerance.
    torch.manual_seed(0)
    x = torch.randn(1, 4, H, dtype=dtype)
    shift = torch.randn(1, 1, H, dtype=torch.float32)
    scale = torch.randn(1, 1, H, dtype=torch.float32)
    if num_inputs == 3:
        return (x, shift, scale)
    residual = torch.randn(1, 4, H, dtype=dtype)
    gate = torch.randn(1, 1, H, dtype=torch.float32)
    return (residual, x, gate, shift, scale)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layer_cls,num_inputs", _CASES)
def test_missing_cpu_op_falls_back_to_native_and_preserves_dtype(
    monkeypatch, dtype, layer_cls, num_inputs
):
    monkeypatch.setattr(layernorm, "_has_sgl_kernel_op", lambda name: False)
    monkeypatch.setattr(scale_shift_triton, "_HAS_FUSED_SCALE_SHIFT_CPU", False)
    monkeypatch.setattr(
        layernorm,
        "fuse_scale_shift_kernel",
        scale_shift_triton._fuse_scale_shift_kernel_cpu,
    )

    layer = layer_cls(H, dtype=torch.float32)
    # On a CUDA CI host RMSNorm dispatches to sgl_kernel.rmsnorm (CUDA-only) even for CPU tensors.
    monkeypatch.setattr(layer.norm, "_forward_method", layer.norm.forward_native)
    inputs = _make_inputs(num_inputs, dtype)
    tol = {"rtol": 1e-2, "atol": 1e-2} if dtype == torch.bfloat16 else {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = layer.forward_cpu(*inputs)

    assert not any("lru_cache" in str(w.message) for w in caught)
    if num_inputs == 3:
        x, shift, scale = inputs
        expected = (layer.norm(x) * (1 + scale) + shift).to(dtype)
        assert out.dtype == dtype
        torch.testing.assert_close(out, expected, **tol)
    else:
        residual, x, gate, shift, scale = inputs
        res = residual + x * gate
        expected_mod = (layer.norm(res) * (1 + scale) + shift).to(dtype)
        modulated, residual_out = out
        assert modulated.dtype == dtype and residual_out.dtype == dtype
        torch.testing.assert_close(modulated, expected_mod, **tol)
        torch.testing.assert_close(residual_out, res.to(dtype), **tol)


def test_has_sgl_kernel_op_probes_and_warns_once(monkeypatch):
    mock_logger = MagicMock()
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.logging_utils.init_logger",
        lambda name: mock_logger,
    )
    layernorm._has_sgl_kernel_op.cache_clear()
    try:
        assert layernorm._has_sgl_kernel_op("sglang_test_missing_op") is False
        assert layernorm._has_sgl_kernel_op("sglang_test_missing_op") is False
        mock_logger.warning.assert_called_once()

        monkeypatch.setitem(sys.modules, "sgl_kernel", SimpleNamespace())
        monkeypatch.setattr(
            torch.ops.sgl_kernel,
            "sglang_test_present_op",
            lambda *a: None,
            raising=False,
        )
        assert layernorm._has_sgl_kernel_op("sglang_test_present_op") is True
        assert mock_logger.warning.call_count == 1
    finally:
        layernorm._has_sgl_kernel_op.cache_clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
