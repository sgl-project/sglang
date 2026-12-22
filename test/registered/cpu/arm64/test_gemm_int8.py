"""Arm64 INT8 i8mm weight pre-pack tests."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="extra-test-cpu-arm64")

import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.utils import host_cpu_has_i8mm
from sglang.test.test_utils import CustomTestCase

kernel = torch.ops.sgl_kernel

torch.manual_seed(129)


HAS_I8MM_PREPACK = host_cpu_has_i8mm() and hasattr(kernel, "convert_weight_packed_i8mm")
requires_i8mm_prepack = unittest.skipUnless(
    HAS_I8MM_PREPACK, "requires an Arm64 host with FEAT_I8MM and the prepack kernel"
)


def _ref_pack(w: torch.Tensor) -> torch.Tensor:
    oc, ic = w.shape[-2], w.shape[-1]
    rows = w.numel() // ic
    return (
        w.view(rows // 8, 4, 2, ic // 16, 2, 8)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(w.shape)
    )


@requires_i8mm_prepack
class TestConvertWeightPackedI8mm(CustomTestCase):
    def test_exact_bytes_2d(self):
        w = torch.randint(-128, 128, (64, 32), dtype=torch.int8)
        packed = kernel.convert_weight_packed_i8mm(w)
        self.assertEqual(packed.shape, w.shape)
        self.assertEqual(packed.dtype, w.dtype)
        self.assertTrue(torch.equal(packed, _ref_pack(w)))

    def test_exact_bytes_3d_moe(self):
        w = torch.randint(-128, 128, (4, 32, 32), dtype=torch.int8)  # [E, 2N, K]
        packed = kernel.convert_weight_packed_i8mm(w)
        self.assertEqual(packed.shape, w.shape)
        self.assertTrue(torch.equal(packed, _ref_pack(w)))

    def test_rejects_bad_k(self):
        w = torch.randint(-128, 128, (8, 17), dtype=torch.int8)  # K % 16 != 0
        with self.assertRaises(RuntimeError):
            kernel.convert_weight_packed_i8mm(w)

    def test_rejects_bad_oc(self):
        w = torch.randint(-128, 128, (4, 16), dtype=torch.int8)  # OC % 8 != 0
        with self.assertRaises(RuntimeError):
            kernel.convert_weight_packed_i8mm(w)


if __name__ == "__main__":
    unittest.main()
