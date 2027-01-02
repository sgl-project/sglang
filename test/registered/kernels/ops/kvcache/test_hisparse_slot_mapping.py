"""Portable HiSparse logical-to-physical slot translation kernel checks."""

import unittest
import weakref

import torch

from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

DEVICE = get_device()


class TestHiSparseSlotMapping(CustomTestCase):
    def test_accepts_weak_mapping_used_by_pool(self):
        from sglang.kernels.ops.kvcache.hisparse_slot_mapping import (
            translate_padded_hisparse_locations as translate,
        )

        mapping = torch.arange(32, dtype=torch.int64, device=DEVICE) + 100
        locations = torch.tensor([17, -1, 18], device=DEVICE)

        actual = translate(weakref.proxy(mapping), locations)

        torch.testing.assert_close(actual, torch.tensor([117, -1, 118], device=DEVICE))

    def test_fused_slot_mapping_matches_padded_gather(self):
        from sglang.kernels.ops.kvcache.hisparse_slot_mapping import (
            translate_padded_hisparse_locations as translate,
        )

        for map_dtype in (torch.int32, torch.int64):
            mapping = torch.arange(257, dtype=map_dtype, device=DEVICE) * 3 + 1
            for loc_dtype in (torch.int32, torch.int64):
                for count in (0, 1, 3, 127, 129, 1024):
                    for stride in (1, 2):
                        with self.subTest(
                            map_dtype=map_dtype,
                            loc_dtype=loc_dtype,
                            count=count,
                            stride=stride,
                        ):
                            locations = (
                                torch.arange(
                                    count * stride, dtype=loc_dtype, device=DEVICE
                                )[::stride]
                                % 257
                            )
                            if stride == 2:
                                storage = torch.zeros(
                                    count * 2, dtype=loc_dtype, device=DEVICE
                                )
                                storage[::2] = locations
                                locations = storage[::2]
                            locations[::3] = -1
                            locations[1::7] = -2
                            original = locations.clone()
                            expected = torch.where(
                                locations >= 0,
                                mapping[locations.clamp_min(0)],
                                locations,
                            )
                            actual = translate(mapping, locations)
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            torch.testing.assert_close(
                                locations, original, rtol=0, atol=0
                            )

    def test_nd_and_out_dtype_translation(self):
        from sglang.kernels.ops.kvcache.hisparse_slot_mapping import (
            translate_padded_hisparse_locations as translate,
        )

        mapping = torch.arange(512, dtype=torch.int64, device=DEVICE) * 2 + 5
        # 2D contiguous, 2D column-sliced non-contiguous, 2D transposed, and 3D
        base2d = (
            torch.arange(64 * 16, dtype=torch.int32, device=DEVICE).view(64, 16) % 512
        )
        base2d[:, 3::4] = -1
        cases = [
            base2d,
            base2d[:, :10],  # non-contiguous 2D slice
            base2d.t(),  # transposed 2D
            base2d.view(4, 16, 16),  # 3D contiguous
            base2d.view(4, 16, 16)[:, :, ::2],  # 3D non-contiguous
            torch.empty((0, 8), dtype=torch.int32, device=DEVICE),
        ]
        for loc in cases:
            for out_dtype in (None, torch.int32, torch.int64):
                with self.subTest(
                    shape=tuple(loc.shape),
                    contig=loc.is_contiguous(),
                    out_dtype=out_dtype,
                ):
                    expected_dtype = (
                        torch.promote_types(mapping.dtype, loc.dtype)
                        if out_dtype is None
                        else out_dtype
                    )
                    expected = torch.where(
                        loc >= 0, mapping[loc.clamp_min(0)], loc.to(mapping.dtype)
                    ).to(expected_dtype)
                    actual = translate(mapping, loc, out_dtype=out_dtype)
                    self.assertEqual(actual.dtype, expected_dtype)
                    self.assertEqual(actual.shape, loc.shape)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
