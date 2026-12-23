import sys
import unittest

import pytest
import torch

from sglang.kernels.ops.layernorm.norm import (
    can_use_dual_rmsnorm_mxfp8_g32,
    can_use_rmsnorm_mxfp8_g32,
    fused_add_rmsnorm,
    fused_add_rmsnorm_mxfp8_g32,
    fused_dual_rmsnorm_mxfp8_g32,
    rmsnorm,
    rmsnorm_mxfp8_g32,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _has_sm100_flashinfer() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return False
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
    except ImportError:
        return False
    return True


class TestRMSNormMxfp8G32(CustomTestCase):
    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_rmsnorm_and_fused_add_mxfp8_g32_bit_exact(self):
        # Lazy: fp8_utils defines flashinfer_mxfp8_quantize only on Blackwell with FlashInfer.
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        torch.manual_seed(176)
        for dim in (2048, 6144):
            self.assertTrue(can_use_rmsnorm_mxfp8_g32(dim, torch.bfloat16))
            w = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
            for rows in (1, 4, 7, 16, 129, 1024):
                with self.subTest(mode="plain", dim=dim, rows=rows):
                    x = torch.randn((rows, dim), device="cuda", dtype=torch.bfloat16)
                    out_got = torch.empty_like(x)
                    q_got, s_got = rmsnorm_mxfp8_g32(x, w, out_got, 1e-6)
                    out_ref = torch.empty_like(x)
                    rmsnorm(x, w, out_ref, 1e-6)
                    q_ref, s_ref = flashinfer_mxfp8_quantize(out_ref, True)
                    s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)
                    self.assertTrue(torch.equal(out_got, out_ref))
                    self.assertTrue(
                        torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s_got, s_ref_u8))

                for use_addend in (False, True):
                    with self.subTest(
                        mode="fused_add", dim=dim, rows=rows, addend=use_addend
                    ):
                        x = torch.randn(
                            (rows, dim), device="cuda", dtype=torch.bfloat16
                        )
                        res = torch.randn(
                            (rows, dim), device="cuda", dtype=torch.bfloat16
                        )
                        add = (
                            torch.randn(
                                (rows, dim), device="cuda", dtype=torch.bfloat16
                            )
                            if use_addend
                            else None
                        )
                        x_ref, res_ref = x.clone(), res.clone()
                        q_got, s_got = fused_add_rmsnorm_mxfp8_g32(
                            x, res, w, 1e-6, addend=add
                        )
                        fused_add_rmsnorm(x_ref, res_ref, w, 1e-6, addend=add)
                        q_ref, s_ref = flashinfer_mxfp8_quantize(x_ref, True)
                        s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)
                        self.assertTrue(torch.equal(x, x_ref))
                        self.assertTrue(torch.equal(res, res_ref))
                        self.assertTrue(
                            torch.equal(
                                q_got.view(torch.uint8), q_ref.view(torch.uint8)
                            )
                        )
                        self.assertTrue(torch.equal(s_got, s_ref_u8))

    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_dual_rmsnorm_mxfp8_g32_bit_exact(self):
        # Lazy: fp8_utils defines flashinfer_mxfp8_quantize only on Blackwell with FlashInfer.
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        self.assertTrue(can_use_dual_rmsnorm_mxfp8_g32(2048, 512, torch.bfloat16))
        torch.manual_seed(177)
        qw = torch.randn(2048, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        kw = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        for rows in (1, 4, 16, 129, 2048):
            with self.subTest(rows=rows):
                qx = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
                kx = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
                qo = torch.empty_like(qx)
                ko = torch.empty_like(kx)
                q_fp8, q_sf = fused_dual_rmsnorm_mxfp8_g32(
                    qx, qw, qo, 1e-6, kx, kw, ko, 1e-6
                )
                qo_ref = torch.empty_like(qx)
                ko_ref = torch.empty_like(kx)
                rmsnorm(qx, qw, qo_ref, 1e-6)
                rmsnorm(kx, kw, ko_ref, 1e-6)
                q_ref, s_ref = flashinfer_mxfp8_quantize(qo_ref, True)
                s_ref_u8 = s_ref.view(torch.uint8).reshape(-1)
                self.assertTrue(torch.equal(qo, qo_ref))
                self.assertTrue(torch.equal(ko, ko_ref))
                self.assertTrue(
                    torch.equal(q_fp8.view(torch.uint8), q_ref.view(torch.uint8))
                )
                self.assertTrue(torch.equal(q_sf, s_ref_u8))

    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_pre_poisoned_padded_scales_zeroed(self):
        from sglang.kernels.ops.layernorm.norm import (
            RMSNormMode,
            _jit_dual_rmsnorm_mxfp8_g32_module,
            precompile_rmsnorm,
        )

        # Lazy: fp8_utils defines flashinfer_mxfp8_quantize only on Blackwell with FlashInfer.
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        torch.manual_seed(178)
        w = torch.randn(6144, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        qw = torch.randn(2048, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        kw = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        dispatch = precompile_rmsnorm(
            6144, torch.bfloat16, RMSNormMode.PLAIN, False, mxfp8_g32=True
        )
        dual_mod = _jit_dual_rmsnorm_mxfp8_g32_module(2048, 512, torch.bfloat16)
        for rows in (1, 7, 129):
            with self.subTest(rows=rows):
                padded_rows = ((rows + 127) // 128) * 128
                x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
                out = torch.empty_like(x)
                q_out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
                scales = torch.full(
                    (padded_rows * (6144 // 32),),
                    0xA5,
                    dtype=torch.uint8,
                    device="cuda",
                )
                dispatch(rows).rmsnorm_ext(
                    x, w, out, None, None, 1e-6, None, q_out, scales
                )
                _, s_ref = flashinfer_mxfp8_quantize(out, True)
                self.assertTrue(
                    torch.equal(scales, s_ref.view(torch.uint8).reshape(-1))
                )

                qx = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
                kx = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
                qo = torch.empty_like(qx)
                ko = torch.empty_like(kx)
                q_fp8 = torch.empty_like(qx, dtype=torch.float8_e4m3fn)
                q_sf = torch.full(
                    (padded_rows * (2048 // 32),),
                    0xA5,
                    dtype=torch.uint8,
                    device="cuda",
                )
                dual_mod.run(qx, qw, qo, q_fp8, q_sf, 1e-6, kx, kw, ko, 1e-6)
                _, qs_ref = flashinfer_mxfp8_quantize(qo, True)
                self.assertTrue(torch.equal(q_sf, qs_ref.view(torch.uint8).reshape(-1)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
