"""Unit tests for NPU MoE weight format restore lifecycle.

Tests the real ``NPUUnquantMoEMethod.restore_weights_before_loading`` and
``UnquantizedFusedMoEMethod`` dispatch by patching ``_is_npu`` and
``npu_format_cast`` so the tests run on CPU without NPU hardware.
"""

import unittest

import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")

# Initialize the quantization package before the NPU backend to avoid its
# base_config / linear_method_npu circular import on a cold interpreter.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
    NPUW4A8MXFP4MoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.test.test_utils import CustomTestCase


def _make_layer(w13_shape=(2, 4, 8), w2_shape=(2, 8, 4)):
    """Create a minimal layer with w13/w2 weights and kernel slots."""
    layer = nn.Module()
    layer.w13_weight = nn.Parameter(torch.randn(*w13_shape))
    layer.w2_weight = nn.Parameter(torch.randn(*w2_shape))
    layer.num_local_experts = 2
    layer.hidden_size = 4
    layer.intermediate_size_per_partition = 8
    layer.moe_runner_config = MagicMock()
    return layer


def _attach_unquant_kernels(layer):
    """Attach NPUUnquantMoEMethod kernels to the layer."""
    layer.w13_kernel = NPUUnquantMoEMethod()
    layer.w2_kernel = NPUUnquantMoEMethod()
    return layer


def _attach_quantized_kernels(layer):
    """Attach a quantized _NPUMoEMethodBase kernel to the layer."""
    layer.w13_kernel = NPUW4A8MXFP4MoEMethod()
    layer.w2_kernel = NPUW4A8MXFP4MoEMethod()
    return layer


class TestRestoreWeightsBeforeLoadingUnquant(CustomTestCase):
    """Tests for NPUUnquantMoEMethod.restore_weights_before_loading."""

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_restores_both_prefixes(self, mock_format_cast):
        """When dispatched for w13 and w2, npu_format_cast is called for both."""
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel")
            kernel.restore_weights_before_loading(layer, prefix)

        assert mock_format_cast.call_count == 2

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_w13_only(self, mock_format_cast):
        """Calling with only w13 should not touch w2."""
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        assert mock_format_cast.call_count == 1

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_numel_guard_skips_empty(self, mock_format_cast):
        """A zero-element weight should be skipped."""
        layer = _make_layer(w13_shape=(0,), w2_shape=(0,))
        _attach_unquant_kernels(layer)

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        assert mock_format_cast.call_count == 0

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_assigns_new_tensor(self, mock_format_cast):
        """When npu_format_cast returns a new tensor, weight.data is reassigned."""
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        new_tensor = layer.w13_weight.data.clone()
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: new_tensor

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        # weight.data is now the tensor returned by npu_format_cast
        assert layer.w13_weight.data.data_ptr() == new_tensor.data_ptr()


class TestRestoreWeightsBeforeLoadingQuantized(CustomTestCase):
    """Tests that quantized _NPUMoEMethodBase kernels no-op safely."""

    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_quantized_kernel_noop(self):
        """Quantized kernels should not raise and should do nothing."""
        layer = _make_layer()
        _attach_quantized_kernels(layer)

        # Should not raise TypeError (2-arg signature on _NPUMoEMethodBase)
        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel")
            kernel.restore_weights_before_loading(layer, prefix)

    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_quantized_kernel_preserves_weights(self):
        """Quantized kernel no-op should not modify weights."""
        layer = _make_layer()
        _attach_quantized_kernels(layer)

        w13_before = layer.w13_weight.data.clone()
        w2_before = layer.w2_weight.data.clone()

        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel")
            kernel.restore_weights_before_loading(layer, prefix)

        assert torch.equal(layer.w13_weight.data, w13_before)
        assert torch.equal(layer.w2_weight.data, w2_before)


class TestRestoreDispatchLoop(CustomTestCase):
    """Tests for the UnquantizedFusedMoEMethod dispatch."""

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.layers.quantization.unquant._is_npu", True)
    def test_dispatch_calls_both_kernels(self, mock_format_cast):
        """The real UnquantizedFusedMoEMethod dispatch should call both kernels."""
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        method = UnquantizedFusedMoEMethod()
        method.restore_weights_before_loading(layer)

        assert mock_format_cast.call_count == 2

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.layers.quantization.unquant._is_npu", True)
    def test_missing_kernel_skipped(self, mock_format_cast):
        """If w2_kernel is None, the dispatch should skip it gracefully."""
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t
        layer = _make_layer()
        _attach_unquant_kernels(layer)
        layer.w2_kernel = None

        method = UnquantizedFusedMoEMethod()
        method.restore_weights_before_loading(layer)

        # Only w13_kernel was called
        assert mock_format_cast.call_count == 1


if __name__ == "__main__":
    unittest.main()
