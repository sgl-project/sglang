"""Fp8LinearMethod.apply routing to the SM120 small-M block-FP8 GEMV.

A native MXFP8 projection built outside create_weights (MiniMax DSpark's stacked
projection) must not need the GEMV flag, and deterministic modes keep the MXFP8 GEMM
at every row count.
"""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization import fp8  # noqa: E402


def _method(*, use_mxfp8: bool, block_fp8_as_mxfp8: bool):
    method = object.__new__(fp8.Fp8LinearMethod)
    method.use_marlin = False
    method.use_mxfp8 = use_mxfp8
    method.block_fp8_as_mxfp8 = block_fp8_as_mxfp8
    method.mxfp8_prefill_autotune_min_tokens = None
    method.mxfp8_dense_backend = SimpleNamespace(
        is_flashinfer_cutlass=lambda: True,
        is_flashinfer_cutedsl=lambda: False,
        is_deep_gemm=lambda: False,
        is_gfx95=lambda: False,
    )
    method.w8a8_mxfp8_linear = mock.Mock(return_value="mxfp8_gemm")
    return method


def _block_fp8_layer():
    layer = torch.nn.Module()
    layer.weight = torch.zeros(64, 64)
    layer.weight_scale_inv_swizzled = torch.zeros(1)
    layer.block_fp8_mxfp8_ready = True
    layer.sm120_fp8_gemv_ready = True
    return layer


class TestSm120Fp8GemvDispatch(CustomTestCase):
    def test_native_mxfp8_layer_without_gemv_flag(self):
        layer = torch.nn.Module()
        layer.weight = torch.zeros(64, 64)
        layer.weight_scale_inv_swizzled = torch.zeros(1)
        method = _method(use_mxfp8=True, block_fp8_as_mxfp8=False)
        x = (torch.zeros(4, 64), torch.zeros(4, 2))
        self.assertEqual(method.apply(layer, x), "mxfp8_gemm")

    def test_deterministic_mode_keeps_mxfp8_gemm(self):
        method = _method(use_mxfp8=False, block_fp8_as_mxfp8=True)
        x = torch.zeros(4, 64, dtype=torch.bfloat16)
        with mock.patch.object(
            fp8, "_sm120_fp8_gemv_linear", return_value="gemv"
        ) as gemv:
            with mock.patch.object(
                fp8, "batch_invariant_or_deterministic", return_value=True
            ):
                self.assertEqual(method.apply(_block_fp8_layer(), x), "mxfp8_gemm")
            gemv.assert_not_called()
            with mock.patch.object(
                fp8, "batch_invariant_or_deterministic", return_value=False
            ):
                self.assertEqual(method.apply(_block_fp8_layer(), x), "gemv")


if __name__ == "__main__":
    unittest.main()
