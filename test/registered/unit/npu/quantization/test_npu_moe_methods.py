"""Value-assertion coverage for the Ascend 950 DeepEP MXFP8 dispatch path.

Guards the two behaviors the DeepEP low-latency MXFP8 dispatch change adds
to ``NPUMXFP8MoEMethod``:

- ``process_weights_after_loading``: on arch35 with a DeepEP backend, the
  dispatcher receives both dispatch-mode dtypes in a single quant-config
  write (normal=bf16, low-latency=mxfp8); non-arch35 (or dispatcher-less
  layers) keep the base single-key bf16 selection.
- ``apply_fused_gmm1_swiglu``: flat MXFP8 activation scales — 1D as
  returned by the default DeepEP low-latency dispatch, or 2D from a plain
  per-token quant — are pair-split into the ``[T, K // 64, 2]``
  grouped-matmul layout with element order preserved; already pair-split
  scales (``normalize_mxfp_scale`` on the standard Ascend routing path)
  pass through untouched.

All assertions are on tensor shape, element order, tensor identity, config
dict values, or layer state per the upstream unit-test admission criteria.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Initialize the quantization package first: base_config / linear_method_npu
# otherwise hit a circular import on a cold interpreter.
import sglang.srt.layers.quantization  # noqa: F401
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

from sglang.srt.hardware_backend.npu.quantization import (  # isort: skip
    moe_methods as moe_mod,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (  # isort: skip
    NPUMXFP8MoEMethod,
)

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class _Layer(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.moe_tp_size = 1
        self.moe_tp_rank = 0
        for key, value in kwargs.items():
            setattr(self, key, value)


def _runtime_patches():
    return (
        patch.object(moe_mod, "npu_format_cast", MagicMock(side_effect=lambda t: t)),
        patch.object(moe_mod, "GroupedMatmul", MagicMock()),
        patch.object(moe_mod, "GroupedMatmulSwigluQuant", MagicMock()),
        patch.object(
            moe_mod,
            "HiddenStatesDynamicQuant",
            MagicMock(return_value=MagicMock(return_value=("q", "s"))),
        ),
        patch.object(
            moe_mod, "_require_e8m0_dtype", MagicMock(return_value=torch.uint8)
        ),
    )


class _PatchRuntime:
    def __enter__(self):
        self._patches = _runtime_patches()
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


_T, _K = 4, 128  # tokens, hidden dim -> pair-split scale is [_T, _K // 64, 2]


def _make_method():
    with _PatchRuntime():
        return NPUMXFP8MoEMethod("w13")


def _gmm1_x_scale(method):
    """The x_scale the grouped matmul received (extracted outside asserts)."""
    return method.matmul.forward.call_args.kwargs["x_scale"]


def _deepep_patched(arch35: bool):
    return (
        patch(
            "sglang.srt.layers.moe.get_moe_a2a_backend",
            return_value=SimpleNamespace(is_deepep=lambda: True),
        ),
        patch.object(moe_mod, "is_npu_arch35", MagicMock(return_value=arch35)),
    )


class TestGmm1ScaleLayout(CustomTestCase):
    """Flat DeepEP scales pair-split in order; split scales pass through."""

    def _run_gmm1(self, method, hidden_states, pertoken_scale):
        with _PatchRuntime():
            method.apply_fused_gmm1_swiglu(
                SimpleNamespace(w13_weight_scale="s"),
                hidden_states,
                torch.zeros(_T),
                pertoken_scale,
                0,
            )

    def test_missing_scale_uses_quantizer_output(self):
        # DeepEP *normal* dispatch hands over unquantised states; the
        # quantizer's (hidden_states, scale) pair must reach the gmm.
        method = _make_method()
        quant_scale = torch.arange(_T * 2 * 2, dtype=torch.float32).view(_T, 2, 2)
        quant_hidden = torch.zeros(_T, _K)
        method.hidden_states_quantizer = MagicMock(
            return_value=(quant_hidden, quant_scale)
        )
        self._run_gmm1(method, torch.zeros(_T, _K), None)

        x_scale = _gmm1_x_scale(method)
        sent_hidden = method.matmul.forward.call_args.args[2]
        self.assertIs(x_scale, quant_scale)
        self.assertIs(sent_hidden, quant_hidden)

    def test_flat_1d_deepep_ll_scale_pair_splits_in_order(self):
        # The default DeepEP low-latency dispatch returns a flat 1D e8m0
        # scale; gmm1 must pair-split it to [T, K // 64, 2] without
        # reordering elements (distinct values, not zeros). The gmm must
        # also consume the very same hidden-states tensor: if gmm1 had
        # requantised, it would have passed a different tensor.
        method = _make_method()
        hidden = torch.zeros(_T, _K)
        flat = torch.arange(_T * _K // 32, dtype=torch.float32)
        self._run_gmm1(method, hidden, flat)

        x_scale = _gmm1_x_scale(method)
        sent_hidden = method.matmul.forward.call_args.args[2]
        self.assertIs(sent_hidden, hidden)
        self.assertEqual(tuple(x_scale.shape), (_T, _K // 64, 2))
        self.assertTrue(torch.equal(x_scale, flat.view(_T, _K // 64, 2)))

    def test_flat_2d_scale_pair_splits_in_order(self):
        method = _make_method()
        hidden = torch.zeros(_T, _K)
        flat = torch.arange(_T * _K // 32, dtype=torch.float32).view(_T, _K // 32)
        self._run_gmm1(method, hidden, flat)

        x_scale = _gmm1_x_scale(method)
        sent_hidden = method.matmul.forward.call_args.args[2]
        self.assertIs(sent_hidden, hidden)
        self.assertEqual(tuple(x_scale.shape), (_T, _K // 64, 2))
        self.assertTrue(torch.equal(x_scale, flat.reshape(_T, _K // 64, 2)))

    def test_pair_split_scale_passes_through_untouched(self):
        # normalize_mxfp_scale (standard Ascend routing) already emits the
        # pair-split form; it must reach the gmm as the very same tensor,
        # not a reshaped copy. The input is a non-contiguous view so a
        # silent reshape-to-same-shape cannot satisfy the identity check.
        method = _make_method()
        buf = torch.arange(6 * 8 * 2, dtype=torch.float32).view(6, 8, 2)
        scale = buf[:_T, :2]
        self.assertFalse(scale.is_contiguous())

        self._run_gmm1(method, torch.zeros(_T, _K), scale)
        x_scale = _gmm1_x_scale(method)
        self.assertIs(x_scale, scale)


class TestDispatcherQuantConfig(CustomTestCase):
    """arch35 writes both dispatch modes; others keep the base selection."""

    def _make_layer(self, with_dispatcher=True):
        kwargs = dict(
            w13_weight=torch.nn.Parameter(
                torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros(2, 4, 4, dtype=torch.uint8), requires_grad=False
            ),
        )
        if with_dispatcher:
            kwargs["dispatcher"] = SimpleNamespace(set_quant_config=MagicMock())
        return _Layer(**kwargs)

    def _process(self, method, layer, arch35: bool):
        p1, p2 = _deepep_patched(arch35)
        with _PatchRuntime(), p1, p2:
            method.process_weights_after_loading(layer, "w13")

    def test_arch35_writes_both_dispatch_modes(self):
        method = _make_method()
        layer = self._make_layer()
        self._process(method, layer, arch35=True)

        # One write carries both modes: normal stays BF16 (950 MXFP8 normal
        # dispatch is intranode-only), low latency gets MXFP8 directly.
        set_quant_config = layer.dispatcher.set_quant_config
        config = set_quant_config.call_args.args[0]
        self.assertEqual(
            config,
            {
                "normal_dispatcher_output_dtype": "bf16",
                "low_latency_dispatcher_output_dtype": "mxfp8",
            },
        )
        # The layer attribute stays in sync with the config's normal mode.
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_non_arch35_keeps_base_single_key_selection(self):
        # Non-arch35 keeps the base per-mode selection: only the single-key
        # dispatcher_output_dtype write happens, never the arch35 two-key
        # config (whose low_latency=mxfp8 would requant on SoCs that
        # dispatch BF16).
        method = _make_method()
        layer = self._make_layer()
        self._process(method, layer, arch35=False)

        set_quant_config = layer.dispatcher.set_quant_config
        config = set_quant_config.call_args.args[0]
        self.assertEqual(config, {"dispatcher_output_dtype": "bf16"})
        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_arch35_without_dispatcher_attr_falls_back_cleanly(self):
        # The shared layer stand-in carries no dispatcher attribute; the
        # guarded write must fall back to the base selection instead of
        # raising.
        method = _make_method()
        layer = self._make_layer(with_dispatcher=False)
        self._process(method, layer, arch35=True)

        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_arch35_with_null_dispatcher_falls_back_cleanly(self):
        method = _make_method()
        layer = self._make_layer()
        layer.dispatcher = None

        self._process(method, layer, arch35=True)

        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )

    def test_arch35_with_incomplete_dispatcher_falls_back_cleanly(self):
        method = _make_method()
        layer = self._make_layer()
        layer.dispatcher = SimpleNamespace()

        self._process(method, layer, arch35=True)

        self.assertEqual(
            moe_mod.ascend_dispatch.get_dispatch_dtype(layer).value, "bf16"
        )


if __name__ == "__main__":
    unittest.main()
