"""Unit tests for sglang.srt.hardware_backend.npu.modules.minimax_m3_processor."""

import unittest

import torch
from transformers.image_utils import SizeDict

from sglang.srt.hardware_backend.npu.modules import minimax_m3_processor as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _FakeProcessor:
    def __init__(self):
        self.resize_calls = []

    def resize(self, image, size=None, resample=None):
        self.resize_calls.append((size.height, size.width) if size else None)
        return image

    def rescale_and_normalize(
        self, images, do_rescale, rescale_factor, do_normalize, mean, std
    ):
        return images


class TestHelpers(CustomTestCase):
    def test_factor_helpers(self):
        self.assertEqual(mod._round_by_factor(11, 4), 12)
        self.assertEqual(mod._ceil_by_factor(10, 4), 12)
        self.assertEqual(mod._floor_by_factor(10, 4), 8)

    def test_smart_resize_rounds_to_factor(self):
        self.assertEqual(mod._smart_resize(100, 100, factor=28), (112, 112))

    def test_aspect_ratio_limit(self):
        with self.assertRaisesRegex(ValueError, "absolute aspect ratio"):
            mod._smart_resize(1000, 4)

    def test_max_pixels_clamps_down(self):
        self.assertEqual(
            mod._smart_resize(1000, 1000, factor=28, max_pixels=1000), (28, 28)
        )

    def test_min_pixels_clamps_up(self):
        self.assertEqual(
            mod._smart_resize(10, 10, factor=28, min_pixels=3136), (56, 56)
        )


class TestImageWrapper(CustomTestCase):
    def _call(self, do_resize=False):
        proc = _FakeProcessor()
        wrapped = mod.npu_wrapper_minimax_m3_image_preprocess(None)
        out = wrapped(
            proc,
            [torch.zeros(3, 56, 56)],
            do_resize=do_resize,
            size=SizeDict(shortest_edge=16, longest_edge=64),
            resample=None,
            do_rescale=False,
            rescale_factor=1.0,
            do_normalize=False,
            image_mean=None,
            image_std=None,
            patch_size=28,
            temporal_patch_size=1,
            merge_size=1,
            max_pixels=10000,
            disable_grouping=True,
            return_tensors="pt",
        )
        return out, proc

    def test_without_resize(self):
        out, proc = self._call(do_resize=False)
        self.assertEqual(proc.resize_calls, [])
        self.assertEqual(out["pixel_values"].shape[-2:], (4, 3 * 28 * 28))

    def test_with_resize(self):
        out, proc = self._call(do_resize=True)
        self.assertEqual(proc.resize_calls, [(56, 56)])
        self.assertEqual(out["image_grid_thw"].tolist(), [[1, 2, 2]])


class TestVideoWrapper(CustomTestCase):
    def _call(self, do_resize=False, frames=1, temporal_patch_size=1):
        wrapped = mod.npu_wrapper_minimax_m3_video_preprocess(None)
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
            min_pixels=16,
            max_pixels=64,
            return_tensors="pt",
        )

    def test_without_resize(self):
        out = self._call(do_resize=False)
        self.assertEqual(out["pixel_values_videos"].shape[-2:], (4, 12))

    def test_temporal_padding(self):
        out = self._call(do_resize=True, frames=3, temporal_patch_size=2)
        self.assertEqual(out["video_grid_thw"].tolist(), [[2, 2, 2]])


class TestApplyPatch(CustomTestCase):
    def test_image_patch_is_idempotent(self):
        class Processor:
            def _preprocess(self):
                return "original"

        original = Processor._preprocess
        mod.npu_apply_minimax_m3_image_preprocess_patch(Processor())
        patched = Processor._preprocess
        self.assertIsNot(patched, original)
        mod.npu_apply_minimax_m3_image_preprocess_patch(Processor())
        self.assertIs(Processor._preprocess, patched)

    def test_video_patch_is_idempotent(self):
        class Processor:
            def _preprocess(self):
                return "original"

        original = Processor._preprocess
        mod.npu_apply_minimax_m3_video_preprocess_patch(Processor())
        patched = Processor._preprocess
        self.assertIsNot(patched, original)
        mod.npu_apply_minimax_m3_video_preprocess_patch(Processor())
        self.assertIs(Processor._preprocess, patched)


if __name__ == "__main__":
    unittest.main()
