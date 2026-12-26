import sys
import unittest

import pytest
import torch

from sglang.kernels.ops.layernorm.norm import (
    can_use_dual_rmsnorm_mxfp8_g32,
    can_use_rmsnorm_mxfp8_g32,
    fused_add_rmsnorm,
    fused_add_rmsnorm_mega_g32,
    fused_add_rmsnorm_mxfp8_g32,
    fused_dual_rmsnorm_mxfp8_g32,
    rmsnorm,
    rmsnorm_mxfp8_g32,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def _has_sm100_flashinfer() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return False
    try:
        from flashinfer import mxfp8_quantize  # noqa: F401
    except ImportError:
        return False
    return True


def _eq_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8).reshape(-1), b.view(torch.uint8).reshape(-1))


class TestRMSNormMxfp8G32(CustomTestCase):
    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_rmsnorm_dual_and_skip_bf16_bit_exact(self):
        from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

        torch.manual_seed(176)
        self.assertTrue(can_use_rmsnorm_mxfp8_g32(6144, torch.bfloat16))
        self.assertTrue(can_use_dual_rmsnorm_mxfp8_g32(2048, 512, torch.bfloat16))
        w = torch.randn(6144, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        qw = torch.randn(2048, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
        kw = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

        for rows in (1, 129):
            x = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
            out_got, out_ref = torch.empty_like(x), torch.empty_like(x)
            q_got, s_got = rmsnorm_mxfp8_g32(x, w, out_got, 1e-6)
            q_skip, s_skip = rmsnorm_mxfp8_g32(x, w, None, 1e-6, skip_bf16_out=True)
            rmsnorm(x, w, out_ref, 1e-6)
            q_ref, s_ref = flashinfer_mxfp8_quantize(out_ref, True)
            self.assertTrue(
                torch.equal(out_got, out_ref)
                and _eq_bytes(q_got, q_ref)
                and _eq_bytes(s_got, s_ref)
            )
            self.assertTrue(_eq_bytes(q_skip, q_got) and torch.equal(s_skip, s_got))

            res = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
            add = torch.randn((rows, 6144), device="cuda", dtype=torch.bfloat16)
            x_ref, res_ref, x_got, res_got = (
                x.clone(),
                res.clone(),
                x.clone(),
                res.clone(),
            )
            qa_got, sa_got = fused_add_rmsnorm_mxfp8_g32(
                x_got, res_got, w, 1e-6, addend=add
            )
            fused_add_rmsnorm(x_ref, res_ref, w, 1e-6, addend=add)
            qa_ref, sa_ref = flashinfer_mxfp8_quantize(x_ref, True)
            self.assertTrue(torch.equal(x_got, x_ref) and torch.equal(res_got, res_ref))
            self.assertTrue(_eq_bytes(qa_got, qa_ref) and _eq_bytes(sa_got, sa_ref))

            qx = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
            kx = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
            qo, ko, ko_skip = (
                torch.empty_like(qx),
                torch.empty_like(kx),
                torch.empty_like(kx),
            )
            qd_fp8, qd_sf = fused_dual_rmsnorm_mxfp8_g32(
                qx, qw, qo, 1e-6, kx, kw, ko, 1e-6
            )
            qs_fp8, qs_sf = fused_dual_rmsnorm_mxfp8_g32(
                qx, qw, None, 1e-6, kx, kw, ko_skip, 1e-6, skip_q_out=True
            )
            qo_ref, ko_ref = torch.empty_like(qx), torch.empty_like(kx)
            rmsnorm(qx, qw, qo_ref, 1e-6)
            rmsnorm(kx, kw, ko_ref, 1e-6)
            qd_ref, sd_ref = flashinfer_mxfp8_quantize(qo_ref, True)
            self.assertTrue(
                torch.equal(qo, qo_ref)
                and torch.equal(ko, ko_ref)
                and torch.equal(ko_skip, ko_ref)
            )
            self.assertTrue(_eq_bytes(qd_fp8, qd_ref) and _eq_bytes(qd_sf, sd_ref))
            self.assertTrue(_eq_bytes(qs_fp8, qd_fp8) and torch.equal(qs_sf, qd_sf))

    @unittest.skipUnless(_has_sm100_flashinfer(), "Requires SM100+ GPU with FlashInfer")
    def test_fused_add_rmsnorm_mega_g32_bit_exact(self):
        from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
            sigmoid_topk_mega_pre_dispatch,
        )

        d = torch.device("cuda")
        torch.manual_seed(179)
        w_h, bias = (
            torch.randn(6144, dtype=torch.bfloat16, device=d),
            torch.randn(256, dtype=torch.float32, device=d),
        )

        for m, sb in ((0, 0), (16, 64), (513, 128)):
            x0, r0 = (
                torch.randn((m, 6144), dtype=torch.bfloat16, device=d),
                torch.randn((m, 6144), dtype=torch.bfloat16, device=d),
            )
            logits = torch.randn((m, 256), dtype=torch.float32, device=d)
            max_m, sf_cols = max(m, 128), 6144 // 128
            bx_ref, bsf_ref = (
                torch.empty((max_m, 6144), dtype=torch.float8_e4m3fn, device=d),
                torch.empty((max_m, sf_cols), dtype=torch.int32, device=d),
            )
            idx_ref, tw_ref = (
                torch.empty((max_m, 8), dtype=torch.int64, device=d),
                torch.empty((max_m, 8), dtype=torch.float32, device=d),
            )
            sf_rows = (
                (max_m + sb - 1) // sb * ((sb + 127) // 128 * 128) if sb > 0 else 0
            )
            sh_ref = (
                torch.full((sf_cols, sf_rows), -1, dtype=torch.int32, device=d).t()
                if sb > 0
                else None
            )
            sh_cand = (
                torch.full((sf_cols, sf_rows), -1, dtype=torch.int32, device=d).t()
                if sb > 0
                else None
            )

            kw = dict(
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_scale=True,
                topk_weight_scale=1.0,
                shared_block_m=sb,
            )
            x_ref, r_ref = x0.clone(), r0.clone()
            fused_add_rmsnorm(x_ref, r_ref, w_h, 1e-6)
            sigmoid_topk_mega_pre_dispatch(
                logits,
                bias,
                x_ref,
                bx_ref,
                bsf_ref,
                idx_ref,
                tw_ref,
                shared_x_sf=sh_ref,
                skip_quant=False,
                **kw,
            )

            x_cand, r_cand = x0.clone(), r0.clone()
            bx_cand, bsf_cand, idx_cand, tw_cand = (
                torch.empty_like(t) for t in (bx_ref, bsf_ref, idx_ref, tw_ref)
            )
            fused_add_rmsnorm_mega_g32(
                x_cand,
                r_cand,
                w_h,
                bx_cand,
                bsf_cand,
                1e-6,
                shared_x_sf=sh_cand,
                shared_block_m=sb,
            )
            sigmoid_topk_mega_pre_dispatch(
                logits,
                bias,
                x_cand,
                bx_cand,
                bsf_cand,
                idx_cand,
                tw_cand,
                shared_x_sf=sh_cand,
                skip_quant=True,
                **kw,
            )
            self.assertTrue(torch.equal(x_cand, x_ref) and torch.equal(r_cand, r_ref))
            if m > 0:
                self.assertTrue(
                    _eq_bytes(bx_cand[:m], bx_ref[:m])
                    and torch.equal(bsf_cand[:m], bsf_ref[:m])
                )
            self.assertTrue(
                torch.equal(idx_cand, idx_ref) and torch.equal(tw_cand, tw_ref)
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
