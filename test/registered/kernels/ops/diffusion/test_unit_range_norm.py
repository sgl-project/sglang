"""Fused decoding unit-range normalize against the eager ``div_/add_/clamp_`` chain."""

import unittest

import torch

from sglang.kernels.ops.diffusion import (
    can_use_unit_range_norm,
    unit_range_norm,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import decoding
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


class TestUnitRangeNorm(CustomTestCase):
    def test_kernel_bit_exact_vs_eager(self):
        torch.manual_seed(0)
        dev = "cuda"
        special = [0.0, -0.0, 0.5, 1.0, 1.5, 2.0, -1.5, 0.9999, 1e-40, 1e30]
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in ((14,), (1, 3, 1, 1328, 1328), (1, 3, 5, 480, 832)):
                x = torch.randn(shape, device=dev, dtype=dtype) * 3
                if x.ndim == 1:
                    x[: len(special)] = torch.tensor(special, device=dev, dtype=dtype)
                ref_oof = (x / 2 + 0.5).clamp(0, 1)
                ref_ip = x.clone()
                ref_ip.div_(2).add_(0.5).clamp_(0, 1)
                self.assertTrue(_bit_equal(ref_oof, ref_ip))
                out = unit_range_norm(x)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), tuple(shape))
                self.assertTrue(_bit_equal(out, ref_oof))
                inplace = x.clone()
                ret = unit_range_norm(inplace, out=inplace)
                self.assertIs(ret, inplace)
                self.assertTrue(_bit_equal(inplace, ref_ip))

    def test_inplace_rejects_unsupported(self):
        x = torch.zeros(16, dtype=torch.bfloat16)
        self.assertFalse(can_use_unit_range_norm(x))
        x = torch.zeros(4, 8, device="cuda", dtype=torch.bfloat16).t()
        self.assertFalse(can_use_unit_range_norm(x))
        x = torch.zeros(4, 8, device="cuda", dtype=torch.float64)
        self.assertFalse(can_use_unit_range_norm(x))
        ok = torch.zeros(4, 8, device="cuda", dtype=torch.bfloat16)
        self.assertTrue(can_use_unit_range_norm(ok))
        grad = torch.zeros(
            4, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        with torch.enable_grad():
            self.assertFalse(can_use_unit_range_norm(grad))

    def test_decoding_bitexact_for_inference_tensors(self):
        torch.manual_seed(1)
        dev = "cuda"
        # Fresh shapes avoid reusing another test's verified signature.
        with torch.inference_mode():
            image = torch.randn(1, 3, 2, 33, 65, device=dev, dtype=torch.bfloat16) * 2
            ref = image.clone().div_(2).add_(0.5).clamp_(0, 1)
            out = decoding._to_unit_range(image, in_place=True)
            self.assertIs(out, image)
            self.assertTrue(_bit_equal(out, ref))
            self.assertTrue(
                decoding._UNIT_RANGE_GATE.is_verified((out.dtype, out.shape))
            )
            # The steady-state call keeps using the fused path and stays exact.
            again = torch.randn(1, 3, 2, 33, 65, device=dev, dtype=torch.bfloat16)
            ref2 = again.clone().div_(2).add_(0.5).clamp_(0, 1)
            out2 = decoding._to_unit_range(again, in_place=True)
            self.assertIs(out2, again)
            self.assertTrue(_bit_equal(out2, ref2))
        plain = torch.randn(1, 3, 2, 17, 19, device=dev, dtype=torch.float16)
        ref_oof = (plain / 2 + 0.5).clamp(0, 1)
        out_oof = decoding._to_unit_range(plain)
        self.assertIsNot(out_oof, plain)
        self.assertTrue(_bit_equal(out_oof, ref_oof))

    def test_verification_oom_falls_back_to_eager(self):
        dev = "cuda"
        image = torch.randn(1, 3, 2, 9, 11, device=dev, dtype=torch.bfloat16) * 2
        ref = image.clone().div_(2).add_(0.5).clamp_(0, 1)
        gate = decoding._UNIT_RANGE_GATE
        saved = (gate.disabled, gate.verified, set(gate.verified_sigs))
        gate.disabled = False
        gate.verified = False
        gate.verified_sigs = set()

        def oom(*args, **kwargs):
            raise torch.OutOfMemoryError("simulated OOM in verification copy")

        try:
            orig_clone = torch.Tensor.clone
            torch.Tensor.clone = oom
            try:
                out = decoding._to_unit_range(image, in_place=True)
            finally:
                torch.Tensor.clone = orig_clone
            self.assertIs(out, image)
            self.assertTrue(_bit_equal(out, ref))
            self.assertTrue(gate.disabled)
        finally:
            gate.disabled, gate.verified, gate.verified_sigs = saved


if __name__ == "__main__":
    unittest.main()
