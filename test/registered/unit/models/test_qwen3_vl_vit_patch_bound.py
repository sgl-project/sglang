"""Regression tests for the Qwen3-VL ViT patch bound (sgl-project/sglang#55738).

`Qwen3VLForConditionalGeneration._get_visual_feature` used to encode every
uncached image of a prefill step in a single ViT forward, so ViT activation
memory scaled with the step's total patch count and a burst of concurrent
large images OOMed the scheduler. The ViT now runs in groups of at most
`SGLANG_VIT_MAX_PATCHES` pre-merge patches per forward; these tests pin
that bound (and the exact single-call behaviour at or below it) on CPU.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _CallLoggingVisual:
    """A fake ViT that records every forward call.

    CPU device (unlike _RecordingVisual's meta device in
    test_qwen3_vl_feature_materialization.py) so the test can compare
    returned feature values against expected tensors.
    """

    device = torch.device("cpu")
    dtype = torch.bfloat16

    def __init__(self):
        self.calls = []

    def __call__(self, pixel_values, *, grid_thw):
        self.calls.append((pixel_values, grid_thw))
        return pixel_values


class TestQwen3VLVitPatchBound(CustomTestCase):
    def setUp(self):
        # The transport decision is read from the `mm` bag.
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    @staticmethod
    def _model(visual, *, use_data_parallel):
        model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.visual = visual
        model.use_data_parallel = use_data_parallel
        return model

    @staticmethod
    def _image_item(patches, value, *, grid):
        # One grid row of prod(grid) pre-merge patches; the feature rows are
        # filled with `value` so output order across ViT calls is observable.
        return SimpleNamespace(
            feature=torch.full((patches, 3), float(value)),
            image_grid_thw=torch.tensor([grid]),
        )

    def test_two_large_images_are_split_across_vit_calls(self):
        # Regression test for sgl-project/sglang#55738: two images whose
        # combined patch count exceeds SGLANG_VIT_MAX_PATCHES must not be
        # encoded in a single ViT forward (that OOMs the scheduler).
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            self._image_item(4, 0.0, grid=[1, 2, 2]),
            self._image_item(4, 1.0, grid=[1, 2, 2]),
        ]
        with envs.SGLANG_VIT_MAX_PATCHES.override(4):
            output = model.get_image_feature(items)

        self.assertEqual(len(visual.calls), 2)
        for pixel_values, grid_thw in visual.calls:
            self.assertEqual(pixel_values.shape, (4, 3))
            self.assertTrue(torch.equal(grid_thw, torch.tensor([[1, 2, 2]])))
        # Outputs are concatenated in item order.
        self.assertEqual(output.shape, (8, 3))
        self.assertTrue(
            torch.equal(output[:4], torch.zeros(4, 3, dtype=torch.bfloat16))
        )
        self.assertTrue(torch.equal(output[4:], torch.ones(4, 3, dtype=torch.bfloat16)))

    def test_single_oversized_image_runs_alone(self):
        # An item above the cap is encoded on its own instead of being
        # dropped or merged with its neighbours.
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [self._image_item(8, 2.0, grid=[1, 2, 4])]
        with envs.SGLANG_VIT_MAX_PATCHES.override(4):
            output = model.get_image_feature(items)

        self.assertEqual(len(visual.calls), 1)
        self.assertEqual(visual.calls[0][0].shape, (8, 3))
        self.assertTrue(
            torch.equal(output, torch.full((8, 3), 2.0, dtype=torch.bfloat16))
        )

    def test_mixed_sizes_split_at_the_cap(self):
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            self._image_item(3, 0.0, grid=[1, 1, 3]),
            self._image_item(3, 1.0, grid=[1, 1, 3]),
            self._image_item(3, 2.0, grid=[1, 1, 3]),
        ]
        with envs.SGLANG_VIT_MAX_PATCHES.override(6):
            output = model.get_image_feature(items)

        self.assertEqual(len(visual.calls), 2)
        self.assertEqual(visual.calls[0][0].shape, (6, 3))
        self.assertEqual(visual.calls[1][0].shape, (3, 3))
        self.assertEqual(output.shape, (9, 3))
        self.assertTrue(
            torch.equal(output[6:], torch.full((3, 3), 2.0, dtype=torch.bfloat16))
        )

    def test_small_batch_keeps_a_single_vit_call(self):
        # At or below the cap the behaviour is exactly the old single call.
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            self._image_item(2, 0.0, grid=[1, 1, 2]),
            self._image_item(2, 1.0, grid=[1, 1, 2]),
        ]
        with envs.SGLANG_VIT_MAX_PATCHES.override(4):
            output = model.get_image_feature(items)

        self.assertEqual(len(visual.calls), 1)
        self.assertEqual(visual.calls[0][0].shape, (4, 3))
        self.assertTrue(
            torch.equal(visual.calls[0][1], torch.tensor([[1, 1, 2], [1, 1, 2]]))
        )
        self.assertEqual(output.shape, (4, 3))

    def test_zero_cap_restores_a_single_vit_call(self):
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            self._image_item(4, 0.0, grid=[1, 2, 2]),
            self._image_item(4, 1.0, grid=[1, 2, 2]),
        ]
        with envs.SGLANG_VIT_MAX_PATCHES.override(0):
            output = model.get_image_feature(items)

        self.assertEqual(len(visual.calls), 1)
        self.assertEqual(output.shape, (8, 3))

    def test_two_large_videos_are_split_across_vit_calls(self):
        # The same bound applies to the video path.
        visual = _CallLoggingVisual()
        model = self._model(visual, use_data_parallel=False)
        items = [
            SimpleNamespace(
                feature=torch.zeros(4, 3, dtype=torch.bfloat16),
                video_grid_thw=torch.tensor([[1, 2, 2]]),
            ),
            SimpleNamespace(
                feature=torch.ones(4, 3, dtype=torch.bfloat16),
                video_grid_thw=torch.tensor([[1, 2, 2]]),
            ),
        ]
        with envs.SGLANG_VIT_MAX_PATCHES.override(4):
            output = model.get_video_feature(items)

        self.assertEqual(len(visual.calls), 2)
        self.assertEqual(output.shape, (8, 3))
        self.assertTrue(
            torch.equal(output[:4], torch.zeros(4, 3, dtype=torch.bfloat16))
        )
        self.assertTrue(torch.equal(output[4:], torch.ones(4, 3, dtype=torch.bfloat16)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
