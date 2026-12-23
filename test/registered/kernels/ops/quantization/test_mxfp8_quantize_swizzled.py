import sys
import unittest

import pytest
import torch

from sglang.kernels.ops.quantization.mxfp8_quantize_swizzled import (
    _MAX_K_V8,
    _jit_module,
    can_use_mxfp8_quantize_swizzled,
    is_supported_arch,
    mxfp8_quantize_swizzled,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _has_sm100_flashinfer() -> bool:
    if not is_supported_arch():
        return False
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
    except ImportError:
        return False
    return True


class TestMxfp8QuantizeSwizzled(CustomTestCase):
    @unittest.skipUnless(
        _has_sm100_flashinfer(), "Requires SM100/SM103 with FlashInfer"
    )
    def test_v8_and_v32_bit_exact_against_flashinfer(self):
        from flashinfer import mxfp8_quantize as flashinfer_ref

        torch.manual_seed(247)
        for k in (128, 1536, 2048, 6144):
            for m in (1, 4, 7, 16, 129, 511, 512, 513, 1024):
                with self.subTest(m=m, k=k):
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    self.assertTrue(can_use_mxfp8_quantize_swizzled(x, True, 32))
                    q_got, s_got = mxfp8_quantize_swizzled(x)
                    for backend in ("cute-dsl", "cuda"):
                        q_ref, s_ref = flashinfer_ref(x, True, backend=backend)
                        s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)
                        self.assertTrue(
                            torch.equal(
                                q_got.view(torch.uint8), q_ref.view(torch.uint8)
                            ),
                            f"payload mismatch vs backend={backend}",
                        )
                        self.assertTrue(
                            torch.equal(s_got, s_ref_u8),
                            f"scale mismatch vs backend={backend}",
                        )

    @unittest.skipUnless(
        _has_sm100_flashinfer(), "Requires SM100/SM103 with FlashInfer"
    )
    def test_pre_poisoned_padded_scales_zeroed(self):
        from flashinfer import mxfp8_quantize as flashinfer_ref

        torch.manual_seed(248)
        for m in (1, 7, 129, 513):
            with self.subTest(m=m):
                k = 6144
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                padded_rows = ((m + 127) // 128) * 128
                out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device="cuda")
                scales = torch.full(
                    (padded_rows * (k // 32),), 0xA5, dtype=torch.uint8, device="cuda"
                )
                _jit_module(x.device).run(x, out, scales)
                q_ref, s_ref = flashinfer_ref(x, True, backend="cute-dsl")
                self.assertTrue(
                    torch.equal(out.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(
                    torch.equal(scales, s_ref.view(torch.uint8).reshape(-1))
                )

    @unittest.skipUnless(
        _has_sm100_flashinfer(), "Requires SM100/SM103 with FlashInfer"
    )
    def test_edge_values_zero_subnormal_inf_nan(self):
        """All-NaN groups emit UE8M0 NaN (255), matching FlashInfer CUDA; pinned
        FlashInfer cute-dsl clamps all-NaN scales to 254."""
        from flashinfer import mxfp8_quantize as flashinfer_ref

        for m in (4, 512):
            with self.subTest(m=m):
                k = 1024
                x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
                x[0, :32] = 0.0
                x[0, 32:64] = torch.tensor(2**-130, dtype=torch.bfloat16)
                x[0, 64:96] = float("inf")
                x[0, 96:128] = float("-inf")
                x[0, 128:160] = float("nan")
                x[1, :] = 448.0
                q_got, s_got = mxfp8_quantize_swizzled(x)
                q_cuda, s_cuda = flashinfer_ref(x, True, backend="cuda")
                q_cute, s_cute = flashinfer_ref(x, True, backend="cute-dsl")

                s_cuda_u8 = s_cuda.view(torch.uint8).reshape(-1)
                s_cute_u8 = s_cute.view(torch.uint8).reshape(-1)
                self.assertTrue(torch.equal(s_got, s_cuda_u8))

                # Row 0, scale group 4 (elements 128:160) is column block 1, byte 0 -> offset 512.
                nan_sf_offset = 512
                self.assertEqual(int(s_got[nan_sf_offset].item()), 255)
                self.assertEqual(int(s_cute_u8[nan_sf_offset].item()), 254)
                other_scales = torch.ones_like(s_got, dtype=torch.bool)
                other_scales[nan_sf_offset] = False
                self.assertTrue(
                    torch.equal(s_got[other_scales], s_cute_u8[other_scales])
                )

                finite = torch.isfinite(x)
                self.assertTrue(
                    torch.equal(
                        q_got.view(torch.uint8)[finite],
                        q_cuda.view(torch.uint8)[finite],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        q_got.view(torch.uint8)[finite],
                        q_cute.view(torch.uint8)[finite],
                    )
                )
                self.assertTrue(torch.isnan(q_got.float())[~finite].all().item())
                # Non-finite inputs (inf * 0 and nan * 0) emit canonical FP8 E4M3FN NaN
                # (0x7f) here, whereas FlashInfer clamps non-finite values to 0x7e (448.0).
                self.assertTrue((q_got.view(torch.uint8)[~finite] == 0x7F).all().item())

    @unittest.skipUnless(
        _has_sm100_flashinfer(), "Requires SM100/SM103 with FlashInfer"
    )
    def test_host_rejects_out_of_bounds_launch_shapes(self):
        """Both Python and direct C++ host entry enforce CUDA grid_y and scale bounds."""
        empty = torch.empty((0, 128), device="cuda", dtype=torch.bfloat16)
        q_empty, s_empty = mxfp8_quantize_swizzled(empty)
        self.assertEqual(q_empty.shape, (0, 128))
        self.assertEqual(s_empty.shape, (0,))
        _jit_module(empty.device).run(empty, q_empty, s_empty)

        k_over_v8 = _MAX_K_V8 + 128
        x_wide = torch.empty((1, k_over_v8), device="cuda", dtype=torch.bfloat16)
        self.assertFalse(can_use_mxfp8_quantize_swizzled(x_wide, True, 32))
        with self.assertRaises(ValueError):
            mxfp8_quantize_swizzled(x_wide)
        out_wide = torch.empty((1, k_over_v8), device="cuda", dtype=torch.float8_e4m3fn)
        scales_wide = torch.empty(
            (128 * (k_over_v8 // 32),), device="cuda", dtype=torch.uint8
        )
        with self.assertRaises(RuntimeError):
            _jit_module(x_wide.device).run(x_wide, out_wide, scales_wide)

        x_small = torch.empty((1, 128), device="cuda", dtype=torch.bfloat16)
        out_small = torch.empty((1, 128), device="cuda", dtype=torch.float8_e4m3fn)
        short_scales = torch.empty((100,), device="cuda", dtype=torch.uint8)
        with self.assertRaises(RuntimeError):
            _jit_module(x_small.device).run(x_small, out_small, short_scales)

        x_bad_k = torch.empty((1, 192), device="cuda", dtype=torch.bfloat16)
        out_bad_k = torch.empty((1, 192), device="cuda", dtype=torch.float8_e4m3fn)
        scales_bad_k = torch.empty((128 * 6,), device="cuda", dtype=torch.uint8)
        with self.assertRaises(RuntimeError):
            _jit_module(x_bad_k.device).run(x_bad_k, out_bad_k, scales_bad_k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
