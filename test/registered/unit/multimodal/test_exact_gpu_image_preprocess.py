"""Exact CUDA image preprocessing must reproduce each HF processor's CPU output."""

import copy
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from transformers.models.glm4v.image_processing_glm4v import Glm4vImageProcessor
from transformers.models.glm5_next.image_processing_glm5_next import (
    Glm5NextImageProcessor,
)
from transformers.models.glm46v.image_processing_glm46v import Glm46VImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.deferred_image_preprocess import (
    DEFERRED_IMAGE_PREPROCESS_KEY,
)
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    ExactGpuGlm4vImageProcessor,
    ExactGpuGlm5NextImageProcessor,
    ExactGpuGlm46VImageProcessor,
    ExactGpuQwen2VLImageProcessor,
    plan_deferred_exact_gpu_images,
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.packed_pixels import materialize_pixel_features
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

_CONFIGS = {
    # Qwen3.5/3.6: patch 16, mean/std 0.5.
    "qwen3.6": (
        Qwen2VLImageProcessor,
        dict(
            size={"longest_edge": 16777216, "shortest_edge": 65536},
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        ),
    ),
    # Qwen2/2.5-VL: patch 14, CLIP mean/std.
    "qwen2.5": (
        Qwen2VLImageProcessor,
        dict(min_pixels=3136, max_pixels=12845056, patch_size=14),
    ),
    "glm-4.1v": (Glm4vImageProcessor, {}),
    "glm-4.6v": (Glm46VImageProcessor, {}),
    # GLM-5.3-Flash: resizes to fit an aligned canvas of 16 to 8000 tokens, pads the rest.
    "glm-5.3-flash": (
        Glm5NextImageProcessor,
        dict(min_image_tokens=16, max_image_tokens=8000),
    ),
}
_EXACT_CLASSES = {
    Qwen2VLImageProcessor: ExactGpuQwen2VLImageProcessor,
    Glm4vImageProcessor: ExactGpuGlm4vImageProcessor,
    Glm46VImageProcessor: ExactGpuGlm46VImageProcessor,
    Glm5NextImageProcessor: ExactGpuGlm5NextImageProcessor,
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


def _exact_image_processor(name: str):
    hf_class, config = _CONFIGS[name]
    processor = SimpleNamespace(image_processor=hf_class(**config))
    image_processor = with_exact_gpu_image_preprocess(processor).image_processor
    assert type(image_processor) is _EXACT_CLASSES[hf_class]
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

from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)

assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
image = Image.fromarray(
    np.random.default_rng(5).integers(0, 256, (333, 457, 3), dtype=np.uint8)
)
processor = SimpleNamespace(image_processor=Qwen2VLImageProcessor())
exact = with_exact_gpu_image_preprocess(processor).image_processor
options = dict(return_tensors="pt", resample=Image.Resampling.BILINEAR)
expected = Qwen2VLImageProcessor()([image], device="cuda", **options)
actual = exact([image], device="cuda", **options)
assert torch.equal(expected["pixel_values"], actual["pixel_values"])
"""


class TestExactGpuImagePreprocess(CustomTestCase):
    def _assert_same_features(self, expected, actual):
        self.assertTrue(
            torch.equal(expected["image_grid_thw"], actual["image_grid_thw"].cpu())
        )
        self.assertEqual(expected["pixel_values"].dtype, actual["pixel_values"].dtype)
        self.assertTrue(
            torch.equal(expected["pixel_values"], actual["pixel_values"].cpu())
        )

    def test_cuda_output_equals_hf_cpu_output(self):
        images = _images()
        for name, (hf_class, config) in _CONFIGS.items():
            reference = hf_class(**config)
            exact = _exact_image_processor(name)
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

    def test_resample_without_exact_kernel_keeps_hf_cuda_path(self):
        image = Image.fromarray(_natural_image(301, 457))
        for name in ("qwen3.6", "glm-5.3-flash"):
            hf_class, config = _CONFIGS[name]
            reference = hf_class(**config)
            exact = _exact_image_processor(name)
            for resample in (Image.Resampling.LANCZOS, Image.Resampling.NEAREST):
                with self.subTest(config=name, resample=resample):
                    options = dict(return_tensors="pt", resample=resample)
                    actual = exact([image], device="cuda", **options)
                    self.assertTrue(actual["pixel_values"].is_cuda)
                    self._assert_same_features(
                        reference([image], device="cuda", **options).to("cpu"), actual
                    )

    def test_bilinear_keeps_hf_cuda_path_where_cpu_resizes_it_in_float(self):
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
        for name, (hf_class, config) in _CONFIGS.items():
            with self.subTest(config=name):
                tokenizer = object()
                shared = SimpleNamespace(
                    image_processor=hf_class(**config), tokenizer=tokenizer
                )
                private = with_exact_gpu_image_preprocess(shared)
                # The shared processor keeps its class: other consumers match it by name.
                self.assertIs(type(shared.image_processor), hf_class)
                self.assertIs(private.tokenizer, tokenizer)
                # Processor worker threads use deep copies of the private processor.
                self.assertIs(
                    type(copy.deepcopy(private).image_processor),
                    _EXACT_CLASSES[hf_class],
                )

                custom_class = type("CustomPatchify", (hf_class,), {})
                custom = SimpleNamespace(image_processor=custom_class(**config))
                self.assertIs(with_exact_gpu_image_preprocess(custom), custom)
                self.assertIs(type(custom.image_processor), custom_class)

    def test_deferred_cuda_materialization_equals_eager_and_hf_cpu_bitwise(self):
        """Deferred uint8 staging + vision-rank mm.resize_rgb matches eager exact GPU bit-for-bit."""
        images = _images()
        # Add LA, palette (P), and CUDA CHW uint8 tensor inputs to exercise every staging path.
        images["la"] = Image.fromarray(
            np.dstack(
                [
                    _natural_image(301, 457)[..., 0],
                    _natural_image(301, 457)[..., 1],
                ]
            ),
            mode="LA",
        )
        images["palette"] = Image.fromarray(_natural_image(257, 389)).quantize(64)
        images["cuda_chw"] = (
            torch.from_numpy(_natural_image(333, 517))
            .permute(2, 0, 1)
            .contiguous()
            .cuda()
        )
        device = torch.device("cuda")

        for name in _CONFIGS:
            exact = _exact_image_processor(name)
            for resample in (Image.Resampling.BICUBIC, Image.Resampling.BILINEAR):
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    options = dict(return_tensors="pt", resample=resample)
                    batch = list(images.values())
                    planned = plan_deferred_exact_gpu_images(
                        exact,
                        batch,
                        {"resample": resample},
                        mm_feature_transport="cpu",
                        processor_device="cuda:0",
                        transport_dtype=dtype,
                        packed_uint8=False,
                    )
                    # Every test image except possibly heavily downscaled 4K should defer;
                    # test both deferred items and mixed deferred+eager batches.
                    items = []
                    expected_parts = []
                    for label, image, staged in zip(images, batch, planned):
                        eager = exact([image], device="cuda", **options)
                        eager_pv = eager["pixel_values"].to(dtype)
                        expected_parts.append(eager_pv.cpu())
                        if staged is not None:
                            raw_cpu, grid, spec = staged
                            self.assertEqual(raw_cpu.device.type, "cpu")
                            self.assertEqual(raw_cpu.dtype, torch.uint8)
                            self.assertTrue(
                                torch.equal(
                                    grid.unsqueeze(0), eager["image_grid_thw"].cpu()
                                )
                            )
                            items.append(
                                MultimodalDataItem(
                                    modality=Modality.IMAGE,
                                    feature=raw_cpu,
                                    model_specific_data={
                                        "image_grid_thw": grid.unsqueeze(0),
                                        DEFERRED_IMAGE_PREPROCESS_KEY: spec,
                                    },
                                )
                            )
                        else:
                            items.append(
                                MultimodalDataItem(
                                    modality=Modality.IMAGE,
                                    feature=eager_pv.cpu(),
                                    model_specific_data={
                                        "image_grid_thw": eager["image_grid_thw"].cpu()
                                    },
                                )
                            )
                    self.assertTrue(
                        any(
                            DEFERRED_IMAGE_PREPROCESS_KEY in it.model_specific_data
                            for it in items
                        ),
                        f"Expected deferred items for {name}/{resample}/{dtype}",
                    )
                    with self.subTest(config=name, resample=resample, dtype=dtype):
                        actual = materialize_pixel_features(
                            items, device=device, dtype=dtype
                        )
                        expected = torch.cat(expected_parts, dim=0)
                        self.assertTrue(
                            torch.equal(actual.cpu(), expected),
                            f"Bitwise mismatch for {name}/{resample}/{dtype}",
                        )

        # Also check do_rescale=False, do_normalize=False (lut=None, uint8 kernel output).
        exact_qwen = _exact_image_processor("qwen3.6")
        sample = images["1080p"]
        eager_raw = exact_qwen(
            [sample],
            device="cuda",
            return_tensors="pt",
            do_rescale=False,
            do_normalize=False,
        )
        (staged,) = plan_deferred_exact_gpu_images(
            exact_qwen,
            [sample],
            {"do_rescale": False, "do_normalize": False},
            mm_feature_transport="cpu",
            processor_device="cuda:0",
            transport_dtype=torch.bfloat16,
            packed_uint8=False,
        )
        self.assertIsNotNone(staged)
        raw_cpu, grid, spec = staged
        self.assertIsNone(spec.lut_bytes)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=raw_cpu,
            model_specific_data={
                "image_grid_thw": grid.unsqueeze(0),
                DEFERRED_IMAGE_PREPROCESS_KEY: spec,
            },
        )
        actual_raw = materialize_pixel_features(
            [item], device=device, dtype=torch.bfloat16
        )
        self.assertTrue(
            torch.equal(
                actual_raw.cpu(), eager_raw["pixel_values"].to(torch.bfloat16).cpu()
            )
        )


if __name__ == "__main__":
    unittest.main()
