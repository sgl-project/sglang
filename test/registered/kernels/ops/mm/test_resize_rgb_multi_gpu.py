# SPDX-License-Identifier: Apache-2.0
"""GPU RGB resampling launches on the input's device, not the current one."""

import unittest

import numpy as np
import torch

from sglang.kernels.ops.mm.process.resize import resize_rgb
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@unittest.skipUnless(torch.cuda.device_count() >= 2, "needs two GPUs")
class TestResizeRGBInputDevice(CustomTestCase):
    def test_input_on_a_device_other_than_the_current_one(self):
        """A processor thread on GPU 0 may resize an image that lives on GPU 1."""
        array = np.random.default_rng(3).integers(
            0, 256, (1080, 1920, 3), dtype=np.uint8
        )
        options = dict(
            filter="bicubic", reference="torchvision", mean=(0.5,) * 3, std=(0.5,) * 3
        )
        with torch.cuda.device(1):
            expected = resize_rgb(
                torch.from_numpy(array).cuda(1), 448, 812, **options
            ).cpu()
        with torch.cuda.device(0):
            output = resize_rgb(torch.from_numpy(array).cuda(1), 448, 812, **options)
            self.assertEqual(output.device, torch.device("cuda", 1))
            self.assertTrue(torch.equal(output.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
