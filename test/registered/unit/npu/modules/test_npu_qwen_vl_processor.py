"""Unit tests for sglang.srt.hardware_backend.npu.modules.qwen_vl_processor."""

import unittest
from unittest.mock import patch

import torch
from transformers.image_utils import SizeDict

from sglang.srt.hardware_backend.npu.modules import qwen_vl_processor as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _FakeImageProcessor:
    def rescale_and_normalize(
        self, images, do_rescale, rescale_factor, do_normalize, mean, std
    ):
        return images


class TestTransformPatches(CustomTestCase):
    def test_shape_and_flattening(self):
        patches = torch.arange(64, dtype=torch.float32).reshape(1, 2, 2, 4, 4)
        out = mod.transform_patches_to_flatten(
            patches,
            batch_size=1,
            grid_t=1,
            temporal_patch_size=2,
            channel=2,
            grid_h=2,
            grid_w=2,
            patch_size=2,
            merge_size=2,
        )
        expected = (
            patches.reshape(1, 1, 2, 2, 1, 2, 2, 1, 2, 2)
            .permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
            .reshape(1, 4, 16)
        )
        self.assertEqual(out.shape, (1, 4, 16))
        self.assertTrue(torch.equal(out, expected))


class TestImageWrapper(CustomTestCase):
    def _call(self, do_resize=False):
        wrapped = mod.npu_wrapper_preprocess(None)
        images = [torch.zeros(3, 4, 4)]
        with (
            patch.object(mod, "smart_resize_image", return_value=(4, 4)),
            patch.object(
                mod.TorchvisionBackend, "resize", return_value=torch.zeros(1, 3, 4, 4)
            ) as resize,
        ):
            out = wrapped(
                _FakeImageProcessor(),
                images,
                do_resize=do_resize,
                size=SizeDict(shortest_edge=16, longest_edge=64),
                resample=None,
                do_rescale=False,
                rescale_factor=1.0,
                do_normalize=False,
                image_mean=None,
                image_std=None,
                patch_size=2,
                temporal_patch_size=1,
                merge_size=1,
                disable_grouping=True,
                return_tensors="pt",
            )
        return out, resize

    def test_without_resize(self):
        out, resize = self._call(do_resize=False)
        resize.assert_not_called()
        self.assertEqual(out["pixel_values"].shape[-2:], (4, 12))

    def test_with_resize(self):
        out, resize = self._call(do_resize=True)
        resize.assert_called_once()
        self.assertEqual(out["pixel_values"].shape[-2:], (4, 12))


class TestVideoWrapper(CustomTestCase):
    def _call(self, do_resize=False, frames=1, temporal_patch_size=1):
        wrapped = mod.npu_wrapper_video_preprocess(None)
        videos = [torch.zeros(frames, 3, 4, 4)]
        with (
            patch.object(mod, "smart_resize_video", return_value=(4, 4)),
            patch.object(
                mod.TorchvisionBackend,
                "resize",
                return_value=torch.zeros(frames, 3, 4, 4),
            ) as resize,
        ):
            out = wrapped(
                _FakeImageProcessor(),
                videos,
                do_resize=do_resize,
                size=SizeDict(shortest_edge=16, longest_edge=64),
                resample=None,
                do_rescale=False,
                rescale_factor=1.0,
                do_normalize=False,
                image_mean=None,
                image_std=None,
                patch_size=2,
                temporal_patch_size=temporal_patch_size,
                merge_size=1,
                return_tensors="pt",
            )
        return out, resize

    def test_without_resize(self):
        out, resize = self._call(do_resize=False)
        resize.assert_not_called()
        self.assertEqual(out["pixel_values_videos"].shape[-2:], (4, 12))

    def test_with_resize_and_temporal_padding(self):
        out, resize = self._call(do_resize=True, frames=3, temporal_patch_size=2)
        resize.assert_called_once()
        # 3 frames are padded to temporal_patch_size=2 -> grid_t=2.
        self.assertEqual(out["video_grid_thw"].tolist(), [[2, 2, 2]])


class TestApplyPatch(CustomTestCase):
    def setUp(self):
        mod._npu_preprocess_patched = False
        self.addCleanup(setattr, mod, "_npu_preprocess_patched", False)

    def test_patch_is_applied_once(self):
        with patch.object(mod, "apply_module_patch") as apply:
            mod.npu_apply_qwen_image_preprocess_patch()
            mod.npu_apply_qwen_image_preprocess_patch()
        self.assertEqual(apply.call_count, 2)
        self.assertTrue(mod._npu_preprocess_patched)


if __name__ == "__main__":
    unittest.main()
