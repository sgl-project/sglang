"""The ROCm Muse Spark dense-FP8 copies use the arch's FP8 format.

aiter's CK a8w8 GEMM (prefill pooler / unpooler / Ulysses QKV / O) accepts only
e4m3fnuz on gfx94x, and gfx942 has native MFMA only for fnuz; e4m3fn operands
there either raise in CK or compile to an emulated f16 MFMA. Every producer and
consumer of the per-row / per-channel copies must therefore agree with the
platform helper (``fp8_kernel.fp8_dtype`` / ``fp8_max``). CPU only: the fnuz
branch is exercised by pinning the module constants to the gfx942 answer.
"""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.kernels.ops.gemm import fp8_prefill_gemm as prefill
from sglang.kernels.ops.gemm import fp8w_small_m_gemm as small
from sglang.kernels.ops.quantization import fp8_kernel
from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import fused_norm_residual

FNUZ = torch.float8_e4m3fnuz
FNUZ_MAX = 224.0


def _import_router_pooler_topk():
    """The module imports one aiter Triton helper at load; stub it where aiter is absent (CPU CI)."""
    try:
        import aiter  # noqa: F401
    except ImportError:
        name = "aiter.ops.triton._triton_kernels.quant.quant"
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sys.modules.setdefault(
                ".".join(parts[:i]), types.ModuleType(".".join(parts[:i]))
            )
        sys.modules[name]._mxfp4_quant_op = None
    from sglang.kernels.ops.moe import router_pooler_topk

    return router_pooler_topk


def _pin_fnuz():
    """Patch every module-level binding of the FP8 format to the gfx942 values."""
    return [
        patch.object(small, "F8", FNUZ),
        patch.object(small, "F8_MAX", FNUZ_MAX),
        patch.object(prefill, "F8", FNUZ),
        patch.object(prefill, "F8_MAX", FNUZ_MAX),
    ]


class TestMuseSparkFp8Dtype(CustomTestCase):
    def test_follows_platform_helper(self):
        self.assertIs(small.F8, fp8_kernel.fp8_dtype)
        self.assertEqual(small.F8_MAX, fp8_kernel.fp8_max)
        self.assertIs(prefill.F8, small.F8)
        self.assertEqual(prefill.F8_MAX, small.F8_MAX)
        self.assertIs(fused_norm_residual.F8, small.F8)
        self.assertEqual(fused_norm_residual.F8_MAX, small.F8_MAX)

    def test_fnuz_weight_and_row_quantization(self):
        torch.manual_seed(0)
        w = (torch.randn(256, 512) * 0.02).to(torch.bfloat16)
        w[3, 7] = 3.0  # an outlier sets that channel's scale
        x = torch.randn(48, 512).to(torch.bfloat16)
        patches = _pin_fnuz()
        for p in patches:
            p.start()
        try:
            wq, ws = small.quantize_weight(w)
            xq, xs = small.quantize_rows(x)
        finally:
            for p in patches:
                p.stop()
        for q, s, ref in ((wq, ws, w), (xq, xs, x)):
            self.assertIs(q.dtype, FNUZ)
            qf = q.float()
            self.assertFalse(torch.isnan(qf).any())
            self.assertLessEqual(qf.abs().max().item(), FNUZ_MAX)
            # every row reaches the format's max: the full fnuz range is used
            torch.testing.assert_close(
                qf.abs().amax(1), torch.full((q.shape[0],), FNUZ_MAX)
            )
            deq = qf * s[:, None]
            rel = (deq - ref.float()).norm() / ref.float().norm()
            self.assertLess(rel.item(), 0.05)

    def test_admission_accepts_only_the_arch_format(self):
        rp = _import_router_pooler_topk()
        other = torch.float8_e4m3fn if fp8_kernel.fp8_dtype is FNUZ else FNUZ
        packed = torch.empty(4608, 8192, dtype=torch.bfloat16)
        for dtype in (torch.float8_e4m3fn, FNUZ):
            with (
                self.subTest(dtype=dtype),
                patch.object(rp, "_fp8_joint_runs_here", return_value=True),
                patch.object(rp, "F8", dtype),
            ):
                pooler = (torch.empty(4096, 8192, dtype=dtype), torch.empty(4096))
                xq = torch.empty(48, 8192, dtype=dtype)
                self.assertTrue(rp.joint_router_pooler_fp8_applies(xq, packed, pooler))
                self.assertTrue(
                    rp.joint_router_pooler_fp8_applies(xq, packed, pooler[0])
                )
                other_dtype = (
                    FNUZ if dtype is torch.float8_e4m3fn else torch.float8_e4m3fn
                )
                self.assertFalse(
                    rp.joint_router_pooler_fp8_applies(
                        torch.empty(48, 8192, dtype=other_dtype), packed, pooler
                    )
                )
                bad_pooler = (
                    torch.empty(4096, 8192, dtype=other_dtype),
                    torch.empty(4096),
                )
                self.assertFalse(
                    rp.joint_router_pooler_fp8_applies(xq, packed, bad_pooler)
                )
                self.assertFalse(
                    rp.joint_router_pooler_fp8_applies(xq, packed, bad_pooler[0])
                )
        weight = (torch.empty(4096, 8192, dtype=small.F8), torch.empty(4096))
        self.assertTrue(
            prefill.fp8_prefill_gemm_applies(
                torch.empty(4096, 8192, dtype=small.F8), weight
            )
        )
        self.assertFalse(
            prefill.fp8_prefill_gemm_applies(
                torch.empty(4096, 8192, dtype=other), weight
            )
        )

    def test_joint_arch_gate_supports_validated_gpus(self):
        rp = _import_router_pooler_topk()
        for arch, enabled in (
            (a, e)
            for a in ("gfx941", "gfx942", "gfx943", "gfx950", None)
            for e in (False, True)
        ):
            with (
                self.subTest(arch=arch, enabled=enabled),
                envs.SGLANG_ROCM_GFX942_JOINT_FP8.override(enabled),
            ):
                hip = types.SimpleNamespace(gcn_arch=arch) if arch else None
                with patch.object(
                    rp, "current_arch", return_value=types.SimpleNamespace(hip=hip)
                ):
                    self.assertEqual(
                        rp._fp8_joint_runs_here.__wrapped__(),
                        arch == "gfx950" or (arch == "gfx942" and enabled),
                    )

    def test_fnuz_admission_when_pinned(self):
        with patch.object(prefill, "F8", FNUZ):
            weight = (torch.empty(4096, 8192, dtype=FNUZ), torch.empty(4096))
            self.assertTrue(
                prefill.fp8_prefill_gemm_applies(
                    torch.empty(2048, 8192, dtype=FNUZ), weight
                )
            )
            self.assertFalse(
                prefill.fp8_prefill_gemm_applies(
                    torch.empty(2048, 8192, dtype=torch.float8_e4m3fn), weight
                )
            )


if __name__ == "__main__":
    unittest.main()
