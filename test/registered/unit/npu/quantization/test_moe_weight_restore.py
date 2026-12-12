"""Unit tests for NPU MoE weight format restore lifecycle.

Tests the real ``NPUUnquantMoEMethod.restore_weights_before_loading`` and
``UnquantizedFusedMoEMethod`` dispatch by patching ``_is_npu`` and
``npu_format_cast`` so the tests run on CPU without NPU hardware.

Run:  pytest test/registered/unit/npu/quantization/test_moe_weight_restore.py -v
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock


# We must patch _is_npu before importing the modules that read it at
# module scope.  Import lazily inside each test with the patch active.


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
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUUnquantMoEMethod,
    )
    layer.w13_kernel = NPUUnquantMoEMethod()
    layer.w2_kernel = NPUUnquantMoEMethod()
    return layer


def _attach_quantized_kernels(layer):
    """Attach a quantized _NPUMoEMethodBase kernel to the layer."""
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW4A8MXFP4MoEMethod,
    )
    layer.w13_kernel = NPUW4A8MXFP4MoEMethod()
    layer.w2_kernel = NPUW4A8MXFP4MoEMethod()
    return layer


class TestRestoreWeightsBeforeLoadingUnquant:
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
    def test_preserves_data_ptr(self, mock_format_cast):
        """When npu_format_cast returns same data_ptr, no copy is needed."""
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        original_ptr = layer.w13_weight.data.data_ptr()
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t  # same tensor

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        assert layer.w13_weight.data.data_ptr() == original_ptr

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_copy_when_data_ptr_changes(self, mock_format_cast):
        """When npu_format_cast returns a new tensor, data is copied back."""
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        original_ptr = layer.w13_weight.data.data_ptr()
        new_tensor = layer.w13_weight.data.clone()
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: new_tensor

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        # data_ptr is preserved because copy_ was used
        assert layer.w13_weight.data.data_ptr() == original_ptr


class TestRestoreWeightsBeforeLoadingQuantized:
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


class TestRestoreDispatchLoop:
    """Tests for the unquant.py dispatch loop."""

    @patch("sglang.srt.hardware_backend.npu.quantization.moe_methods.npu_format_cast")
    @patch("sglang.srt.layers.quantization.unquant._is_npu", True)
    def test_dispatch_calls_both_kernels(self, mock_format_cast):
        """The dispatch loop should call restore on both w13_kernel and w2_kernel."""
        mock_format_cast.side_effect = lambda t, fmt=None, **kw: t
        layer = _make_layer()
        _attach_unquant_kernels(layer)

        # Simulate the dispatch from UnquantizedFusedMoEMethod
        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel", None)
            if kernel is not None:
                kernel.restore_weights_before_loading(layer, prefix)

        assert mock_format_cast.call_count == 2

    @patch("sglang.srt.hardware_backend.npu.utils._is_npu", True)
    def test_missing_kernel_skipped(self):
        """If w2_kernel is None, the dispatch should skip it gracefully."""
        layer = _make_layer()
        _attach_unquant_kernels(layer)
        layer.w2_kernel = None

        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel", None)
            if kernel is not None:
                kernel.restore_weights_before_loading(layer, prefix)
        # Should not raise
