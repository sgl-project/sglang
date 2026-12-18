"""Unit tests for sglang.srt.hardware_backend.npu.modules.glm5_next_processor."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu.modules import (  # noqa: E402
    glm5_next_processor as mod,
)


class TestImagePatchify(CustomTestCase):
    def setUp(self):
        self.flatten = MagicMock(return_value=("flat", 1, 5, 7))
        patcher = patch.object(mod, "flatten_patches", self.flatten)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_returns_flattened_hw_and_unsqueezes_images(self):
        images = torch.zeros(2, 3, 4, 4)
        result = mod._npu_image_patchify(None, images, 2, 1, 1)
        self.assertEqual(result, ("flat", 5, 7))
        args, kwargs = self.flatten.call_args
        self.assertEqual(args[0].shape, (2, 1, 3, 4, 4))
        self.assertEqual(kwargs["patch_size"], 2)
        self.assertEqual(kwargs["merge_size"], 1)
        self.assertEqual(kwargs["temporal_patch_size"], 1)

    def test_more_than_one_temporal_grid_raises(self):
        self.flatten.return_value = ("flat", 2, 5, 7)
        with self.assertRaisesRegex(ValueError, "one temporal image grid"):
            mod._npu_image_patchify(None, torch.zeros(1, 3, 4, 4), 2, 1, 1)


class TestVideoPatchify(CustomTestCase):
    def test_delegates_to_flatten_patches(self):
        videos = torch.zeros(1, 2, 3, 4, 4)
        with patch.object(
            mod, "flatten_patches", return_value=("flat", 1, 5, 7)
        ) as flatten:
            result = mod._npu_video_patchify(None, videos, 2, 1, 1)
        self.assertEqual(result, ("flat", 1, 5, 7))
        self.assertIs(flatten.call_args.args[0], videos)


class TestApplyPatch(CustomTestCase):
    def test_instance_classes_are_patched(self):
        class ImageProcessor:
            def patchify(self):
                return "original"

        class VideoProcessor:
            def patchify(self):
                return "original"

        processor = SimpleNamespace(
            image_processor=ImageProcessor(), video_processor=VideoProcessor()
        )
        mod.npu_apply_glm5_next_preprocess_patch(processor)
        self.assertIs(type(processor.image_processor).patchify, mod._npu_image_patchify)
        self.assertIs(type(processor.video_processor).patchify, mod._npu_video_patchify)


if __name__ == "__main__":
    unittest.main()
