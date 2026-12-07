"""Exact CUDA Qwen2-VL image preprocessing must reproduce HF's CPU output."""

import copy
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

from sglang.srt.multimodal.qwen_vl_exact_image_preprocess import (
    ExactGpuQwen2VLImageProcessor,
    with_exact_gpu_image_preprocess,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

# Qwen3.5/3.6 (patch 16, mean/std 0.5) and Qwen2/2.5-VL (patch 14, CLIP mean/std).
_CONFIGS = {
    "qwen3.6": dict(
        size={"longest_edge": 16777216, "shortest_edge": 65536},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    ),
    "qwen2.5": dict(
        min_pixels=3136,
        max_pixels=12845056,
        patch_size=14,
        temporal_patch_size=2,
        merge_size=2,
    ),
}


def _natural_image(height: int, width: int) -> np.ndarray:
    """Gradients, hard edges and high-frequency texture, where float resizes drift."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / (width / 7.3))
        + 50 * np.cos(2 * np.pi * yy / (height / 5.1))
    )
    edges = 255.0 * ((xx // 9 + yy // 7) % 2)
    texture = 30.0 * np.sin(xx * 12.9898 + yy * 78.233)
    image = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + texture), 0, 255)
    return np.stack(
        [image, np.roll(image, 13, axis=0), np.roll(image, 29, axis=1)], axis=-1
    ).astype(np.uint8)


def _exact_image_processor(config: dict):
    processor = SimpleNamespace(image_processor=Qwen2VLImageProcessor(**config))
    image_processor = with_exact_gpu_image_preprocess(processor).image_processor
    assert type(image_processor) is ExactGpuQwen2VLImageProcessor
    return image_processor


def _images() -> dict:
    noise = np.random.default_rng(3).integers(0, 256, (1001, 1003, 3), dtype=np.uint8)
    rgba = np.concatenate(
        [_natural_image(301, 457), _natural_image(301, 457)[..., :1]], axis=-1
    )
    return {
        "upscale_odd_37x53": Image.fromarray(_natural_image(37, 53)),
        "portrait_1921x1079": Image.fromarray(_natural_image(1921, 1079)),
        "1080p": Image.fromarray(_natural_image(1080, 1920)),
        "4k": Image.fromarray(_natural_image(2160, 3840)),
        "noise_1001x1003": Image.fromarray(noise),
        "rgba": Image.fromarray(rgba, mode="RGBA"),
        "gray": Image.fromarray(_natural_image(333, 777)[..., 0], mode="L"),
        "numpy_hwc": _natural_image(777, 333),
    }


_FLOAT_BILINEAR_CHECK = """
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from sglang.srt.multimodal.qwen_vl_exact_image_preprocess import (
    with_exact_gpu_image_preprocess,
)

assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
image = Image.fromarray(
    np.random.default_rng(5).integers(0, 256, (333, 457, 3), dtype=np.uint8)
)
processor = SimpleNamespace(image_processor=Qwen2VLImageProcessor())
exact = with_exact_gpu_image_preprocess(processor).image_processor
options = dict(return_tensors="pt", resample=Image.Resampling.BILINEAR)
expected = Qwen2VLImageProcessor()([image], device="cpu", **options)
actual = exact([image], device="cuda", **options)
assert torch.equal(expected["pixel_values"], actual["pixel_values"].cpu())
"""


class TestQwenVLExactGpuPreprocess(CustomTestCase):
    def _assert_same_features(self, expected, actual):
        self.assertTrue(
            torch.equal(expected["image_grid_thw"], actual["image_grid_thw"])
        )
        self.assertEqual(expected["pixel_values"].dtype, actual["pixel_values"].dtype)
        self.assertTrue(
            torch.equal(expected["pixel_values"], actual["pixel_values"].cpu())
        )

    def test_cuda_output_equals_hf_cpu_output(self):
        images = _images()
        for name, config in _CONFIGS.items():
            reference = Qwen2VLImageProcessor(**config)
            exact = _exact_image_processor(config)
            for resample in (Image.Resampling.BICUBIC, Image.Resampling.BILINEAR):
                options = dict(return_tensors="pt", resample=resample)
                for label, image in images.items():
                    with self.subTest(config=name, resample=resample, image=label):
                        expected = reference([image], device="cpu", **options)
                        actual = exact([image], device="cuda", **options)
                        self.assertTrue(actual["pixel_values"].is_cuda)
                        self._assert_same_features(expected, actual)
                # One call with several images exercises the per-image row offsets.
                with self.subTest(config=name, resample=resample, image="batch"):
                    batch = list(images.values())
                    self._assert_same_features(
                        reference(batch, device="cpu", **options),
                        exact(batch, device="cuda", **options),
                    )

    def test_resample_without_exact_kernel_runs_hf_cpu_path(self):
        image = Image.fromarray(_natural_image(301, 457))
        reference = Qwen2VLImageProcessor(**_CONFIGS["qwen3.6"])
        exact = _exact_image_processor(_CONFIGS["qwen3.6"])
        for resample in (Image.Resampling.LANCZOS, Image.Resampling.NEAREST):
            with self.subTest(resample=resample):
                options = dict(return_tensors="pt", resample=resample)
                actual = exact([image], device="cuda", **options)
                self.assertFalse(actual["pixel_values"].is_cuda)
                self._assert_same_features(
                    reference([image], device="cpu", **options), actual
                )

    def test_bilinear_matches_a_cpu_that_resizes_it_in_float(self):
        """With ATEN_CPU_CAPABILITY=default, torchvision's CPU bilinear runs in float32."""
        result = subprocess.run(
            [sys.executable, "-c", _FLOAT_BILINEAR_CHECK],
            env={**os.environ, "ATEN_CPU_CAPABILITY": "default"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])

    def test_only_a_private_copy_of_the_hf_class_is_replaced(self):
        tokenizer = object()
        shared = SimpleNamespace(
            image_processor=Qwen2VLImageProcessor(**_CONFIGS["qwen3.6"]),
            tokenizer=tokenizer,
        )
        private = with_exact_gpu_image_preprocess(shared)
        # The shared processor keeps its class: other consumers match it by name.
        self.assertIs(type(shared.image_processor), Qwen2VLImageProcessor)
        self.assertIs(private.tokenizer, tokenizer)
        # Processor worker threads use deep copies of the private processor.
        self.assertIs(
            type(copy.deepcopy(private).image_processor),
            ExactGpuQwen2VLImageProcessor,
        )

        class CustomPatchify(Qwen2VLImageProcessor):
            pass

        custom = SimpleNamespace(image_processor=CustomPatchify(**_CONFIGS["qwen3.6"]))
        self.assertIs(with_exact_gpu_image_preprocess(custom), custom)
        self.assertIs(type(custom.image_processor), CustomPatchify)


if __name__ == "__main__":
    unittest.main()
