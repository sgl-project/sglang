"""Unit tests for MiniCPM-V 4.6 / 4.7 multimodal preprocessing and video decode."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.minicpmv4_6 import (
    MiniCPMV4_6ImageProcessor,
    MiniCPMV4_6MultimodalProcessor,
)
from sglang.srt.multimodal.processors.minicpmv4_7 import MiniCPMV4_7MultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMiniCPMV4_6Processor(CustomTestCase):
    def test_gpu_video_decode_disabled(self):
        self.assertFalse(MiniCPMV4_6MultimodalProcessor.gpu_image_decode)
        self.assertFalse(MiniCPMV4_6MultimodalProcessor.gpu_video_decode)
        self.assertFalse(MiniCPMV4_7MultimodalProcessor.gpu_image_decode)
        self.assertFalse(MiniCPMV4_7MultimodalProcessor.gpu_video_decode)

        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_video",
            return_value=[],
        ) as mock_load_video:
            MiniCPMV4_7MultimodalProcessor._load_single_item(
                "dummy.mp4", Modality.VIDEO
            )
            mock_load_video.assert_called_once_with("dummy.mp4", use_gpu=False)

    def test_preprocess_consistent_across_cpu_input_types(self):
        proc = MiniCPMV4_6ImageProcessor(max_slice_nums=4, scale_resolution=224)
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        chw_tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        hwc_tensor = torch.from_numpy(arr)

        out_pil = proc.preprocess([pil_img])
        out_np = proc.preprocess([arr])
        out_chw = proc.preprocess([chw_tensor])
        out_hwc = proc.preprocess([hwc_tensor])

        self.assertEqual(out_pil["tgt_sizes"], out_np["tgt_sizes"])
        self.assertEqual(out_pil["tgt_sizes"], out_chw["tgt_sizes"])
        self.assertEqual(out_pil["tgt_sizes"], out_hwc["tgt_sizes"])
        for a, b in zip(out_pil["pixel_values"][0], out_chw["pixel_values"][0]):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))
        for a, b in zip(out_np["pixel_values"][0], out_hwc["pixel_values"][0]):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_normalize_aligns_mean_std_to_input_device(self):
        proc = MiniCPMV4_6ImageProcessor()
        meta_tensor = torch.empty((3, 28, 28), dtype=torch.float32, device="meta")
        out = proc._normalize(meta_tensor)
        self.assertEqual(out.device, meta_tensor.device)
        self.assertEqual(out.dtype, meta_tensor.dtype)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_preprocess_cuda_video_frames(self):
        proc = MiniCPMV4_6ImageProcessor(max_slice_nums=4, scale_resolution=224)
        rng = np.random.default_rng(7)
        frames_np = [
            rng.integers(0, 256, (180, 240, 3), dtype=np.uint8) for _ in range(3)
        ]
        frames_cpu = [
            torch.from_numpy(f).permute(2, 0, 1).contiguous() for f in frames_np
        ]
        frames_cuda = [f.cuda() for f in frames_cpu]

        out_cpu = proc.preprocess(frames_cpu)
        out_cuda = proc.preprocess(frames_cuda)

        self.assertEqual(out_cpu["tgt_sizes"], out_cuda["tgt_sizes"])
        self.assertEqual(out_cpu["grids"], out_cuda["grids"])
        for pvs_cpu, pvs_cuda in zip(out_cpu["pixel_values"], out_cuda["pixel_values"]):
            for t_cpu, t_cuda in zip(pvs_cpu, pvs_cuda):
                self.assertEqual(t_cuda.device.type, "cuda")
                self.assertEqual(t_cuda.shape, t_cpu.shape)
                # Bicubic antialiased resize differs slightly between CPU and CUDA
                self.assertTrue(torch.allclose(t_cpu, t_cuda.cpu(), atol=1e-3))

        # Exact equivalence for _normalize itself
        sample = frames_cpu[0].float()
        self.assertTrue(
            torch.allclose(
                proc._normalize(sample),
                proc._normalize(sample.cuda()).cpu(),
                atol=1e-6,
            )
        )


if __name__ == "__main__":
    unittest.main()
