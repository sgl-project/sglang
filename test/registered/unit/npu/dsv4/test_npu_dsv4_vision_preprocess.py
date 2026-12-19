"""Unit tests for DeepSeek-V4 on-device vision preprocessing."""

import inspect
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

# Loaded before the NPU stubs below so transformers sees a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.dsv4.dsv4_vision import (  # noqa: E402
    ENV_ON_DEVICE_PREPROCESS,
    is_npu_dsv4_on_device_preprocess_enabled,
    materialize_image_npu,
    prepare_image_npu,
    preprocess_image_npu,
)
from sglang.srt.hf_transformers import processor as hf_processor  # noqa: E402
from sglang.srt.multimodal.deepseek_v41_image_processing import (  # noqa: E402
    patchify_image,
)
from sglang.srt.multimodal.processors.deepseek_v41 import (  # noqa: E402
    DeepseekV41ImageProcessor,
)
from sglang.srt.runtime_context import get_context  # noqa: E402


class TestNpuDsv4VisionPreprocess(CustomTestCase):
    def test_hf_transformers_lazy_import_no_quantization(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import sglang.srt.hf_transformers; "
                "print('sglang.srt.layers.quantization' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")
        self.assertIn(
            "from sglang.srt.configs.deepseek_v4 import has_dsv4_vision",
            inspect.getsource(hf_processor._get_processor),
        )

    def test_env_toggle(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_ON_DEVICE_PREPROCESS, None)
            self.assertTrue(is_npu_dsv4_on_device_preprocess_enabled())
            for value in ("1", "0", "false", "off"):
                with self.subTest(value=value):
                    os.environ[ENV_ON_DEVICE_PREPROCESS] = value
                    self.assertEqual(
                        is_npu_dsv4_on_device_preprocess_enabled(), value == "1"
                    )

    def test_preprocess_image_npu_matches_pil_across_aspect_ratios(self):
        args = SimpleNamespace(
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=384,
            vision_min_pixels=147456,
            vision_max_wh_ratio=8,
        )
        sizes = [
            (448, 448),
            (640, 480),
            (1120, 140),
            (140, 1120),
            (1, 64),
            (64, 1),
            (1280, 960),
        ]
        for index, (width, height) in enumerate(sizes):
            with self.subTest(size=(width, height)):
                rng = np.random.default_rng(1426 + index)
                pixels = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
                image = Image.fromarray(pixels, mode="RGB")
                p_npu, n_vit_h, n_vit_w, n_llm_h, n_llm_w = preprocess_image_npu(
                    image, args
                )
                p_pil, pil_vit_h, pil_vit_w, pil_llm_h, pil_llm_w = patchify_image(
                    image, args
                )
                self.assertEqual(
                    (n_vit_h, n_vit_w, n_llm_h, n_llm_w),
                    (pil_vit_h, pil_vit_w, pil_llm_h, pil_llm_w),
                )
                self.assertEqual(p_npu.dtype, torch.bfloat16)
                self.assertEqual(p_npu.shape, p_pil.shape)
                max_error = (p_npu.float() - p_pil.float()).abs().max().item()
                self.assertLessEqual(max_error, 0.01171875)

    def test_materialize_image_npu_validation_errors(self):
        args = SimpleNamespace(
            vision_patch_size=14,
            vision_downsample_ratio=3,
            vision_max_n_token=384,
            vision_min_pixels=147456,
            vision_max_wh_ratio=8,
        )
        image = Image.new("RGB", (448, 448), color=(17, 93, 201))
        pixels, plan, _, _ = prepare_image_npu(image, args)
        for invalid in (pixels[0], pixels[:1].expand(4, -1, -1)):
            with self.subTest(shape=tuple(invalid.shape)):
                with self.assertRaises(ValueError):
                    materialize_image_npu(invalid, plan)

    def test_materialize_image_npu_single_pixel_dimensions(self):
        height, width = 3, 4
        for shape in ((3, height, 1), (3, 1, width)):
            with self.subTest(shape=shape):
                pixels = torch.arange(3 * height * width, dtype=torch.float32).reshape(
                    3, height, width
                )[:, : shape[1], : shape[2]]
                plan = {
                    "resize_h": height,
                    "resize_w": width,
                    "height": height,
                    "width": width,
                    "top": 0,
                    "left": 0,
                    "patch_size": 1,
                }
                patches = materialize_image_npu(pixels, plan, dtype=torch.float32)
                expected = pixels.expand(3, height, width).mul(1.0 / 127.5).sub(1.0)
                self.assertEqual(patches.shape, (height * width, 3, 1, 1))
                torch.testing.assert_close(
                    patches,
                    expected.reshape(3, height, 1, width, 1)
                    .permute(1, 3, 0, 2, 4)
                    .reshape(height * width, 3, 1, 1),
                    rtol=0,
                    atol=0,
                )

    def test_get_processor_non_dsv4_vision_uses_auto_tokenizer(self):
        config = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=0,
            language_model_only=True,
        )
        sentinel = object()
        with (
            patch.object(hf_processor, "is_mistral_model", return_value=False),
            patch.object(
                hf_processor.AutoConfig,
                "from_pretrained",
                return_value=config,
            ),
            patch.object(
                hf_processor.AutoTokenizer,
                "from_pretrained",
                return_value=sentinel,
            ) as auto_tokenizer,
            patch.object(hf_processor, "get_tokenizer") as get_tokenizer,
            patch.object(
                hf_processor.AutoProcessor, "from_pretrained"
            ) as auto_processor,
        ):
            result = hf_processor._get_processor("deepseek-ai/DeepSeek-V4")
        self.assertIs(result, sentinel)
        auto_tokenizer.assert_called_once()
        get_tokenizer.assert_not_called()
        auto_processor.assert_not_called()

    def test_processor_selects_npu_backend_and_respects_env_disable(self):
        tokenizer = SimpleNamespace(
            convert_ids_to_tokens=lambda ids: (
                "<image>" if isinstance(ids, int) else ["<image>" for _ in ids]
            ),
            encode=lambda text, allowed_special=None: [],
        )
        hf_config = SimpleNamespace(image_token_id=1)
        npu = SimpleNamespace(is_available=lambda: True)
        for device, value, expected in (
            ("npu", "1", "npu"),
            ("npu:0", "1", "npu"),
            ("npu", "0", "cpu"),
        ):
            with self.subTest(device=device, value=value):
                with (
                    get_context().override_server_args(
                        device=device,
                        image_processor_backend="auto",
                        base_gpu_id=0,
                        mm_process_config={},
                    ) as server_args,
                    patch.dict(os.environ, {ENV_ON_DEVICE_PREPROCESS: value}),
                    patch(
                        "sglang.srt.multimodal.processors.deepseek_v41.torch",
                        wraps=torch,
                    ) as processor_torch,
                    patch(
                        "sglang.srt.multimodal.processors.deepseek_v41.load_rust_extension",
                        side_effect=ImportError("Rust extension unavailable"),
                    ),
                ):
                    # CPU-only PyTorch cannot construct an NPU device. Keep the
                    # mock local to the processor and check the requested index.
                    processor_torch.npu = npu
                    processor_torch.device.return_value = SimpleNamespace(
                        type="npu", index=0
                    )
                    processor = DeepseekV41ImageProcessor(
                        hf_config, server_args, tokenizer, "ipc", skip_mm_pool=True
                    )
                    try:
                        self.assertEqual(processor.preprocess_backend, expected)
                        processor_torch.device.reset_mock()
                        self.assertIs(
                            processor._feature_device,
                            processor_torch.device.return_value,
                        )
                        processor_torch.device.assert_called_once_with("npu", 0)
                    finally:
                        processor.io_executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
