"""Unit tests for sglang.srt.hardware_backend.npu.modules.qwen_vl_processor."""

import unittest
from unittest.mock import patch

import torch
from transformers.image_utils import SizeDict

from sglang.srt.hardware_backend.npu.modules import qwen_vl_processor as mod
from sglang.srt.utils import is_npu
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

    def test_fixed_point_bicubic_matches_torchvision(self):
        from torchvision.transforms.v2.functional import InterpolationMode, resize

        from sglang.srt.hardware_backend.npu.modules.qwen_vl_resize import (
            resize_bicubic_u8,
        )

        rng = torch.Generator().manual_seed(42)
        devices = ("cpu", "npu") if is_npu() else ("cpu",)
        shapes = [(96, 64), (97, 64), (96, 65), (93, 65), (192, 128), (193, 65)]
        for h, w in shapes:
            x = torch.randint(256, (2, 3, h, w), generator=rng, dtype=torch.uint8)
            ref = resize(x, [96, 64], InterpolationMode.BICUBIC, antialias=True)
            for device in devices:
                with self.subTest(h=h, w=w, device=device):
                    inputs = x.to(device, copy=True)
                    actual = resize_bicubic_u8(inputs, 96, 64)
                    self.assertEqual(actual.device.type, device)
                    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=0)
                    self.assertTrue(torch.equal(inputs.cpu(), x))

    def test_grouped_image_processor_parity(self):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )

        processor = Qwen2VLImageProcessor(
            patch_size=16,
            size={"shortest_edge": 32 * 32, "longest_edge": 96 * 96},
            image_mean=[0.5] * 3,
            image_std=[0.5] * 3,
        )
        rng = torch.Generator().manual_seed(0)
        images = [
            torch.randint(256, (3, h, w), dtype=torch.uint8, generator=rng)
            for h, w in [(95, 64), (65, 97), (384, 384), (95, 64)]
        ]
        refs = [processor(x, return_tensors="pt") for x in images]
        devices = ("cpu", "npu") if is_npu() else ("cpu",)
        with (
            mod.envs.SGLANG_USE_NPU_QWEN_VL_FIXED_POINT_RESIZE.override(True),
            patch.object(
                Qwen2VLImageProcessor,
                "_preprocess",
                mod.npu_wrapper_preprocess(Qwen2VLImageProcessor._preprocess),
            ),
        ):
            for device in devices:
                actual = processor(
                    images, device=device, disable_grouping=False, return_tensors="pt"
                )
                for key in ("image_grid_thw", "pixel_values"):
                    with self.subTest(device=device, key=key):
                        torch.testing.assert_close(
                            actual[key].cpu(),
                            torch.cat([ref[key] for ref in refs]),
                            rtol=0,
                            atol=0,
                        )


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
