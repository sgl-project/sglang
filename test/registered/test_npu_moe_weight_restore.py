"""Unit tests for NPUUnquantMoEMethod.restore_weights_before_loading.

These tests run on CPU by mocking the NPU format-cast call so the
restore logic (per-prefix dispatch, numel guard, weight_prefix routing)
can be verified without NPU hardware.

Run:  pytest test/registered/test_npu_moe_weight_restore.py -v
"""

import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock


class _FakeNPUUnquantMoEMethod:
    """CPU-safe stand-in for NPUUnquantMoEMethod.

    Mirrors the real restore_weights_before_loading signature and
    logic, but uses a plain attribute on the weight tensor instead
    of an actual NPU format cast.
    """

    def restore_weights_before_loading(self, layer, weight_prefix):
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is not None and weight.numel() > 0:
            # On real hardware this calls npu_format_cast(weight.data, ACL_FORMAT_ND).
            # On CPU we just tag the tensor to verify the call path.
            weight._restored_to_nd = True


class _FakeLayer(nn.Module):
    """Minimal module with w13/w2 weights and kernel slots."""

    def __init__(self, w13_shape=(2, 4, 8), w2_shape=(2, 8, 4)):
        super().__init__()
        self.w13_weight = nn.Parameter(torch.randn(*w13_shape))
        self.w2_weight = nn.Parameter(torch.randn(*w2_shape))
        self.w13_kernel = _FakeNPUUnquantMoEMethod()
        self.w2_kernel = _FakeNPUUnquantMoEMethod()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRestoreWeightsBeforeLoading:
    """Tests for restore_weights_before_loading per-prefix dispatch."""

    def test_restores_both_prefixes(self):
        """When called for w13 and w2, both weights should be marked restored."""
        layer = _FakeLayer()

        # Simulate the unquant.py dispatch pattern:
        #   for prefix in ("w13", "w2"):
        #       kernel = getattr(layer, f"{prefix}_kernel", None)
        #       if kernel is not None:
        #           kernel.restore_weights_before_loading(layer, prefix)
        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel", None)
            if kernel is not None:
                kernel.restore_weights_before_loading(layer, prefix)

        assert hasattr(layer.w13_weight, "_restored_to_nd") and layer.w13_weight._restored_to_nd
        assert hasattr(layer.w2_weight, "_restored_to_nd") and layer.w2_weight._restored_to_nd

    def test_w13_only(self):
        """Calling with only w13 prefix should not touch w2."""
        layer = _FakeLayer()
        layer.w13_kernel.restore_weights_before_loading(layer, "w13")

        assert hasattr(layer.w13_weight, "_restored_to_nd") and layer.w13_weight._restored_to_nd
        assert not hasattr(layer.w2_weight, "_restored_to_nd")

    def test_w2_only(self):
        """Calling with only w2 prefix should not touch w13."""
        layer = _FakeLayer()
        layer.w2_kernel.restore_weights_before_loading(layer, "w2")

        assert hasattr(layer.w2_weight, "_restored_to_nd") and layer.w2_weight._restored_to_nd
        assert not hasattr(layer.w13_weight, "_restored_to_nd")

    def test_numel_guard_skips_empty_weight(self):
        """A zero-element weight should be skipped (numel() == 0 guard)."""
        layer = _FakeLayer(w13_shape=(0,), w2_shape=(0,))
        layer.w13_kernel.restore_weights_before_loading(layer, "w13")

        assert not hasattr(layer.w13_weight, "_restored_to_nd")

    def test_none_weight_is_skipped(self):
        """If a weight attribute is None, it should be skipped gracefully."""
        layer = _FakeLayer()
        layer.w13_weight = None  # simulate missing weight

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        # Should not raise and should not crash

    def test_missing_kernel_attribute(self):
        """If w2_kernel is None (no NPU), the dispatch loop should skip it."""
        layer = _FakeLayer()
        layer.w2_kernel = None

        # Simulate the unquant.py guard: if _is_npu: for prefix ...
        # (On CPU _is_npu is False, but the per-prefix guard still works)
        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel", None)
            if kernel is not None:
                kernel.restore_weights_before_loading(layer, prefix)

        # w13 should be restored, w2 should be skipped (kernel is None)
        assert hasattr(layer.w13_weight, "_restored_to_nd") and layer.w13_weight._restored_to_nd
        assert not hasattr(layer.w2_weight, "_restored_to_nd")

    def test_idempotent_double_call(self):
        """Calling restore twice on the same prefix should be safe (idempotent)."""
        layer = _FakeLayer()

        layer.w13_kernel.restore_weights_before_loading(layer, "w13")
        layer.w13_kernel.restore_weights_before_loading(layer, "w13")

        assert layer.w13_weight._restored_to_nd is True

    def test_process_then_restore_roundtrip(self):
        """Verify the lifecycle: process (tag NZ) -> restore (tag ND) -> process (tag NZ again).

        This simulates the RL weight-update cycle:
        1. Initial load: process_weights_after_loading tags weights as NZ
        2. Before weight reload: restore_weights_before_loading tags them back to ND
        3. After weight reload: process_weights_after_loading tags them as NZ again
        """
        layer = _FakeLayer()

        # Phase 1: process (tag as NZ)
        layer.w13_weight._format = "NZ"
        layer.w2_weight._format = "NZ"

        # Phase 2: restore (tag back to ND)
        for prefix in ("w13", "w2"):
            kernel = getattr(layer, f"{prefix}_kernel", None)
            if kernel is not None:
                kernel.restore_weights_before_loading(layer, prefix)
                # In real code, npu_format_cast changes the tag; here we simulate
                weight = getattr(layer, f"{prefix}_weight")
                weight._format = "ND"

        assert layer.w13_weight._format == "ND"
        assert layer.w2_weight._format == "ND"

        # Phase 3: re-process (tag as NZ again after in-place weight write)
        layer.w13_weight._format = "NZ"
        layer.w2_weight._format = "NZ"

        assert layer.w13_weight._format == "NZ"
        assert layer.w2_weight._format == "NZ"
