"""Qwen-Image-2.1 XPU fast path: Q/K RMSNorm + RoPE in one sgl-kernel-xpu launch.

The op computes in fp32 and rounds once at the store, where the eager chain rounds after
every op. It is therefore not bit-exact with eager; it is checked against an fp64
evaluation of the same operands with a bound derived from its rounding points (see
``_BF16_U`` below), must be reached for the shapes the model uses (batch 1 and more),
and must stand down for the ``exact`` quality level and for operands the op does not take.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

# Unit roundoff of the output dtypes (round-to-nearest: |rounded - x| <= u * |x|).
_BF16_U = 2.0**-8
_FP16_U = 2.0**-11
# fp16 has subnormals below 2**-14: the store of a tiny output is off by up to half the
# spacing 2**-24, which the relative unit roundoff does not cover. bf16 shares fp32's range.
_FP16_SUBNORMAL = 2.0**-25
# fp32 envelope of the kernel, relative to the magnitude of the operands of the last
# op: Q/K norm + RoPE reduces over 128 elements, then multiplies and adds a few times
# (about 5 * 2**-24 worst case; 1e-5 leaves a safe margin).
_FP32_QKNORM = 1e-5

_MODULE = "sglang.multimodal_gen.runtime.models.dits.qwen_image21"
_CONTEXT = "sglang.multimodal_gen.runtime.managers.forward_context._forward_context"


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _context(quality: str):
    batch = SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))
    return SimpleNamespace(forward_batch=batch)


@unittest.skipUnless(_has_xpu(), "requires an Intel XPU")
class TestQwenImage21XPUFusions(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        import sglang.multimodal_gen.runtime.models.dits.qwen_image21 as module

        self.module = module
        patcher = patch(_CONTEXT, _context("lossless"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _norm(self, dtype=torch.bfloat16):
        from sglang.srt.layers.layernorm import RMSNorm

        norm = RMSNorm(128, 1e-6, cast_x_before_out_mul=True, force_native=True)
        norm.weight.data = (torch.randn(128) * 0.5 + 1).to(dtype)
        return norm.to("xpu")

    def _rope(self, seq_len):
        angle = torch.rand(seq_len, 64, device="xpu") * 6.28
        return torch.polar(torch.ones_like(angle), angle)

    @staticmethod
    def _reference_fp64(x, norm, rope):
        """RMSNorm + complex RoPE in fp64 from the same bf16/fp16 operands and fp32 table.

        Returns ``(value, pair_magnitude)``; the magnitude is that of the (a, b) pair the
        RoPE rotates, which bounds the rounding error of both rotated outputs.
        """
        value = x.double()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        value = value * norm.weight.double()
        pairs = torch.view_as_complex(value.reshape(*value.shape[:-1], -1, 2))
        rotated = pairs * rope.to(torch.complex128)[None, :, None]
        magnitude = pairs.abs().repeat_interleave(2, dim=-1)
        return torch.view_as_real(rotated).flatten(-2), magnitude

    def test_qk_norm_rope_within_fp64_bound_and_uses_kernel(self):
        # Rounding points of the kernel: fp32 arithmetic (mean(x^2) over 128 elements,
        # weight multiply, two-term rotation: all within ~1e-5 of the pair magnitude)
        # and one round-to-nearest at the store (<= _BF16_U / _FP16_U of the output, plus the
        # fp16 subnormal spacing for tiny outputs).
        # The eager chain rounds after the norm, after the weight and after the RoPE.
        module = self.module
        for dtype, unit, floor in (
            (torch.bfloat16, _BF16_U, 0.0),
            (torch.float16, _FP16_U, _FP16_SUBNORMAL),
        ):
            for batch, heads, seq_len in ((1, 32, 3680), (1, 4, 19), (2, 8, 257)):
                norm_q, norm_k = self._norm(dtype), self._norm(dtype)
                rope = self._rope(seq_len)
                q = torch.randn(batch, seq_len, heads, 128, dtype=dtype, device="xpu")
                k = torch.randn(batch, seq_len, heads, 128, dtype=dtype, device="xpu")
                q_ref = module.apply_qk_norm_rope(q.clone(), norm_q, rope)
                k_ref = module.apply_qk_norm_rope(k.clone(), norm_k, rope)
                q_true, q_mag = self._reference_fp64(q, norm_q, rope)
                k_true, k_mag = self._reference_fp64(k, norm_k, rope)
                with patch(
                    f"{_MODULE}.fused_inplace_qknorm_rope",
                    wraps=module.fused_inplace_qknorm_rope,
                ) as op:
                    out = module.apply_qk_norm_rope_xpu(q, k, norm_q, norm_k, rope)
                with self.subTest(
                    dtype=dtype, batch=batch, heads=heads, seq_len=seq_len
                ):
                    op.assert_called_once()
                    self.assertIs(out[0], q)
                    self.assertIs(out[1], k)
                    for fused, eager, truth, magnitude in (
                        (out[0], q_ref, q_true, q_mag),
                        (out[1], k_ref, k_true, k_mag),
                    ):
                        bound = unit * truth.abs() + _FP32_QKNORM * magnitude + floor
                        fused_err = (fused.double() - truth).abs()
                        self.assertTrue(
                            bool((fused_err <= bound).all()),
                            f"max error / bound {(fused_err / bound).max().item():.3f}",
                        )
                        eager_err = (eager.double() - truth).abs()
                        self.assertLessEqual(
                            fused_err.mean().item(), eager_err.mean().item()
                        )

    def test_qk_norm_rope_stands_down(self):
        module = self.module
        norm_q, norm_k = self._norm(), self._norm()
        q = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16, device="xpu")
        k = torch.randn_like(q)
        rope = self._rope(16)
        before = q.clone(), k.clone()
        cases = {
            "non_contiguous": (q.transpose(1, 2).contiguous().transpose(1, 2), k, rope),
            "float32": (q.float(), k.float(), rope),
            "rope_rows": (q, k, self._rope(15)),
            "rope_dtype": (q, k, rope.to(torch.complex128)),
        }
        for name, (qq, kk, rr) in cases.items():
            with (
                self.subTest(name),
                patch(f"{_MODULE}.fused_inplace_qknorm_rope") as op,
            ):
                self.assertIsNone(
                    module.apply_qk_norm_rope_xpu(qq, kk, norm_q, norm_k, rr)
                )
                op.assert_not_called()
        with (
            self.subTest("exact"),
            patch(_CONTEXT, _context("exact")),
            patch(f"{_MODULE}.fused_inplace_qknorm_rope") as op,
        ):
            self.assertIsNone(module.apply_qk_norm_rope_xpu(q, k, norm_q, norm_k, rope))
            op.assert_not_called()
        with (
            self.subTest("wheel_without_op"),
            patch(f"{_MODULE}.fused_inplace_qknorm_rope", None),
        ):
            self.assertIsNone(module.apply_qk_norm_rope_xpu(q, k, norm_q, norm_k, rope))
        torch.testing.assert_close(q, before[0], rtol=0, atol=0)
        torch.testing.assert_close(k, before[1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
