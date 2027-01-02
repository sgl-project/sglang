"""Fused 1x128 FP8 input quant (RMSNorm, SiLU-and-mul and Qwen3.5's output gates)
vs the unfused path that feeds the gfx95 bpreshuffle block-FP8 GEMM: bf16 norm /
activation / gate, then aiter's per-1x128 quant."""

import itertools
import os
import unittest

os.environ.setdefault("SGLANG_USE_AITER", "1")

import torch

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

M_VALUES = (1, 8, 32, 64, 256, 512)
# Qwen3-14B and Qwen3-1.7B hidden / intermediate sizes, and their per-rank
# intermediate sizes at TP8 / TP4 (17 / 12 groups: a partial last program).
HIDDEN_SIZES = (5120, 2048)
INTERMEDIATE_SIZES = (17408, 6144, 2176, 1536)
FP8 = torch.float8_e4m3fn

# The fused norm runs a different RMSNorm kernel than the unfused one, so the
# normalized value can land on the other side of a rounding boundary: allow
# one e4m3 step on a small fraction of elements, and a scale within the bf16
# rounding of the group amax. The fused SiLU-and-mul rounds like SiluAndMul,
# so its fp8 output and scales must match exactly. Qwen3.5's output gates give
# aiter's scales, but multiply by 448 / amax where aiter multiplies by the inverse
# of the scale, which moves about 0.1 % of the elements by one step.
NORM_MAX_MISMATCH = 0.05
SILU_MAX_MISMATCH = 0.0
GATE_MAX_MISMATCH = 0.005
SCALE_RTOL = 2**-7


def _e4m3_ulp(x: torch.Tensor) -> torch.Tensor:
    _, exp = torch.frexp(x.abs())
    return torch.ldexp(torch.ones_like(x), exp - 4).clamp_min(2.0**-9)


def _ref_quant(x: torch.Tensor):
    from sglang.srt.layers.quantization.fp8_utils import (
        aiter_per1x128_quant,
        emit_transposed_bpreshuffle_scale,
        materialize_bpreshuffle_fp8_scale,
        view_aiter_fused_rms_transposed_fp8_scale,
    )

    transpose = emit_transposed_bpreshuffle_scale(x.shape[0], on_bpreshuffle_gfx95=True)
    q, s = aiter_per1x128_quant(x, quant_dtype=FP8, transpose_scale=transpose)
    if transpose:
        return q, view_aiter_fused_rms_transposed_fp8_scale(s)
    return q, materialize_bpreshuffle_fp8_scale(s)


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "gfx95 + aiter only",
)
class TestFusedNormActFp8GroupQuant(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization import fp8_utils

        # The fusion only engages on the bpreshuffle GEMM path (ROCm >= 7.2).
        if not fp8_utils._use_aiter_bpreshuffle_gfx95:
            raise unittest.SkipTest("aiter bpreshuffle block-FP8 path is off")

    def _compare(self, name, q, s, q_ref, s_ref, max_mismatch):
        self.assertEqual(q.shape, q_ref.shape)
        self.assertEqual(s.shape, s_ref.shape)
        # The row stride of a one-row scale is arbitrary.
        self.assertEqual(s.stride(1), s_ref.stride(1))
        qf, qr = q.float(), q_ref.float()
        q_mismatch = (q.view(torch.uint8) != q_ref.view(torch.uint8)).float().mean()
        s_mismatch = (s != s_ref).float().mean()
        step = (qf - qr).abs() / _e4m3_ulp(torch.maximum(qf.abs(), qr.abs()))
        print(
            f"{name}: fp8 mismatch {q_mismatch.item():.5f}, max steps "
            f"{step.max().item():.2f}, scale mismatch {s_mismatch.item():.5f}, "
            f"max scale rel diff {((s - s_ref).abs() / s_ref).max().item():.3e}"
        )
        torch.testing.assert_close(s, s_ref, rtol=SCALE_RTOL, atol=0)
        self.assertLessEqual(q_mismatch.item(), max_mismatch)
        self.assertLessEqual(step.max().item(), 1.0)

    def test_rmsnorm_fp8_group_quant(self):
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            _update_and_read_residual_aiter_fp8_group,
        )
        from sglang.srt.layers.layernorm import RMSNorm

        for hidden in HIDDEN_SIZES:
            norm = RMSNorm(hidden, eps=1e-6, weight_dtype=torch.bfloat16).cuda()
            with torch.no_grad():
                norm.weight.normal_(1.0, 0.1)
            for m, with_residual in itertools.product(M_VALUES, (True, False)):
                with self.subTest(hidden=hidden, m=m, residual=with_residual):
                    torch.manual_seed(m)
                    x = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
                    res = torch.randn_like(x) * 4 if with_residual else None
                    if with_residual:
                        y, res_ref = norm(x.clone(), res.clone())
                    else:
                        y, res_ref = norm(x.clone()), x
                    q_ref, s_ref = _ref_quant(y)

                    (q, s), res_out = _update_and_read_residual_aiter_fp8_group(
                        norm, x.clone(), None if res is None else res.clone(), None
                    )

                    self.assertTrue(torch.equal(res_out, res_ref))
                    self._compare(
                        f"norm h={hidden} m={m} res={with_residual}",
                        q,
                        s,
                        q_ref,
                        s_ref,
                        NORM_MAX_MISMATCH,
                    )

    def test_silu_mul_fp8_group_quant(self):
        from sglang.kernels.ops.activation.silu_mul_fp8_group_quant import (
            silu_mul_fp8_group_quant,
        )
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.quantization.fp8_utils import (
            emit_transposed_bpreshuffle_scale,
            materialize_bpreshuffle_fp8_scale,
            view_aiter_fused_rms_transposed_fp8_scale,
        )

        act = SiluAndMul()
        for d in INTERMEDIATE_SIZES:
            for m in M_VALUES:
                with self.subTest(d=d, m=m):
                    torch.manual_seed(m)
                    x = 2 * torch.randn(m, 2 * d, dtype=torch.bfloat16, device="cuda")
                    q_ref, s_ref = _ref_quant(act(x))

                    transpose = emit_transposed_bpreshuffle_scale(
                        m, on_bpreshuffle_gfx95=True
                    )
                    q, s = silu_mul_fp8_group_quant(x, transpose_scale=transpose)
                    s = (
                        view_aiter_fused_rms_transposed_fp8_scale(s)
                        if transpose
                        else materialize_bpreshuffle_fp8_scale(s)
                    )
                    self._compare(
                        f"silu d={d} m={m}", q, s, q_ref, s_ref, SILU_MAX_MISMATCH
                    )
                    self.assertTrue(torch.equal(s, s_ref))

                    # Both scale layouts carry the same values.
                    q_row, s_row = silu_mul_fp8_group_quant(x, transpose_scale=False)
                    self.assertTrue(
                        torch.equal(q_row.view(torch.uint8), q.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(s_row, s))

    def test_qwen35_output_gates_fp8_group_quant(self):
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

        fused = {"block_fp8_quant": True, "scale_transposed": True}
        # 3 tokens: scale columns padded to a multiple of 4 would need a copy.
        # 1, 16 and 64 tokens run the norm with 1, 2 and 4 rows a block on 256 CUs.
        for dim, m in itertools.product((4096, 6144, 8192), (1, 3, 16, 64, 2048)):
            torch.manual_seed(m)
            x = torch.randn(m, dim, dtype=torch.bfloat16, device="cuda")
            packed = torch.randn(m, 2 * dim, dtype=torch.bfloat16, device="cuda")

            with self.subTest("GDN norm", dim=dim, m=m):
                heads = dim // 128
                weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
                args = (x.view(-1, 128), weight, None, 1e-6)
                kwargs = {"z": packed[:, dim:].unflatten(1, (heads, 128))}
                kwargs |= {"is_rms_norm": True, "activation": "silu"}
                y = _layer_norm_fwd(*args, **kwargs)[0].view(m, dim)
                q, s = _layer_norm_fwd(
                    *args, **kwargs, quant_heads=heads, return_stats=False, **fused
                )[0]
                self._compare(
                    f"gdn d={dim} m={m}", q, s, *_ref_quant(y), GATE_MAX_MISMATCH
                )

            with self.subTest("attention gate", dim=dim, m=m):
                gate = packed.unflatten(1, (dim // 256, 512))[..., 256:]
                q, s = fused_sigmoid_mul(x, gate, **fused)
                y = fused_sigmoid_mul(x, gate)
                self._compare(
                    f"gate d={dim} m={m}", q, s, *_ref_quant(y), GATE_MAX_MISMATCH
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
