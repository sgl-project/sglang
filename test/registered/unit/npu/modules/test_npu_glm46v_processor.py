"""Unit tests for sglang.srt.hardware_backend.npu.modules.glm46v_processor."""

import unittest
from unittest.mock import patch

import torch
from transformers.image_utils import SizeDict

from sglang.srt.hardware_backend.npu.modules import glm46v_processor as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _FakeProcessor:
    def __init__(self):
        self.resize_calls = []

    def resize(self, image, size=None, resample=None):
        self.resize_calls.append((tuple(image.shape), size, resample))
        return image

    def rescale_and_normalize(
        self, images, do_rescale, rescale_factor, do_normalize, mean, std
    ):
        return images


class TestImageWrapper(CustomTestCase):
    def _call(self, do_resize=False):
        proc = _FakeProcessor()
        wrapped = mod.npu_wrapper_glm46v_preprocess(None)
        with patch.object(mod, "smart_resize", return_value=(4, 4)):
            out = wrapped(
                proc,
                [torch.zeros(3, 4, 4)],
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
        return out, proc

    def test_without_resize(self):
        out, proc = self._call(do_resize=False)
        self.assertEqual(proc.resize_calls, [])
        self.assertEqual(out["pixel_values"].shape[-2:], (4, 12))

    def test_with_resize(self):
        out, proc = self._call(do_resize=True)
        self.assertEqual(len(proc.resize_calls), 1)
        self.assertEqual(out["image_grid_thw"].tolist(), [[1, 2, 2]])


class TestVideoWrapper(CustomTestCase):
    def _call(self, do_resize=False, frames=1, temporal_patch_size=1):
        wrapped = mod.npu_wrapper_glm46v_video_preprocess(None)
        with patch.object(mod, "smart_resize", return_value=(4, 4)):
            return wrapped(
                _FakeProcessor(),
                [torch.zeros(frames, 3, 4, 4)],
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

    def test_without_resize(self):
        out = self._call(do_resize=False)
        self.assertEqual(out["pixel_values_videos"].shape[-2:], (4, 12))

    def test_temporal_padding(self):
        out = self._call(do_resize=True, frames=3, temporal_patch_size=2)
        self.assertEqual(out["video_grid_thw"].tolist(), [[2, 2, 2]])


class TestApplyPatch(CustomTestCase):
    def setUp(self):
        mod._npu_glm46v_preprocess_patched = False
        self.addCleanup(setattr, mod, "_npu_glm46v_preprocess_patched", False)

    def test_patch_applied_once(self):
        with patch.object(mod, "apply_module_patch") as apply:
            mod.npu_apply_glm46v_image_preprocess_patch()
            mod.npu_apply_glm46v_image_preprocess_patch()
        self.assertEqual(apply.call_count, 2)
        self.assertTrue(mod._npu_glm46v_preprocess_patched)


if __name__ == "__main__":
    unittest.main()
