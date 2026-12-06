import importlib.util
import io
import unittest

import numpy as np
import torch
from PIL import Image

from sglang.srt.utils.nvjpeg_decoder import decode_jpeg_with_fancy_upsampling
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("nvidia.nvimgcodec"),
    "needs CUDA and nvImageCodec",
)
class TestNvJpegDecoder(CustomTestCase):
    def test_a_decoded_image_can_be_dropped_with_work_queued_on_it(self):
        """Callers resize a decoded image and drop it before the resize runs."""
        y, x = np.mgrid[0:1080, 0:1920]
        jpegs = []
        for i in range(32):
            pixels = np.stack(
                [np.sin(x / (40 + i)), np.cos(y / (30 + i)), np.sin((x + y) / 50)], -1
            )
            buffer = io.BytesIO()
            Image.fromarray(((pixels + 1) * 127).astype(np.uint8)).save(
                buffer, format="JPEG", quality=95
            )
            jpegs.append(buffer.getvalue())
        expected = []
        for jpeg in jpegs:
            image = decode_jpeg_with_fancy_upsampling(jpeg)
            torch.cuda.synchronize()
            expected.append(image.cpu())
        for _ in range(3):
            copies = [decode_jpeg_with_fancy_upsampling(j).clone() for j in jpegs]
            for copy, image in zip(copies, expected):
                self.assertTrue(torch.equal(copy.cpu(), image))


if __name__ == "__main__":
    unittest.main()
