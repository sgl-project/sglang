"""Cosmos3-Edge packed image and video boundaries for SigLIP2 and its projector."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.models.cosmos3_edge import (
    Cosmos3EdgeForConditionalGeneration,
    Cosmos3EdgeVisionProjector,
)
from sglang.srt.models.siglip2 import Siglip2VisionTransformer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCosmos3EdgeVision(CustomTestCase):
    def setUp(self):
        model = Cosmos3EdgeForConditionalGeneration
        self.model = model.__new__(model)
        torch.nn.Module.__init__(self.model)
        self.model.visual = SimpleNamespace(
            device=torch.device("cpu"), dtype=torch.float32
        )

    def test_image_and_video_boundaries(self):
        image = SimpleNamespace(
            feature=torch.arange(8).view(-1, 1), image_grid_thw=[[1, 2, 4]]
        )
        video = SimpleNamespace(
            feature=torch.arange(8, 16).view(-1, 1), video_grid_thw=[[2, 2, 2]]
        )
        pixels, shapes, offsets, longest = self.model._pack_visual_items([image, video])
        self.assertEqual(shapes.tolist(), [[2, 4], [2, 2], [2, 2]])
        self.assertEqual(offsets.dtype, torch.int32)
        self.assertEqual(offsets.tolist(), [0, 8, 12, 16])
        self.assertEqual(longest.item(), 8)

        encoder = Mock(return_value=pixels)
        tower = SimpleNamespace(
            embeddings=Mock(return_value=pixels),
            encoder=encoder,
            post_layernorm=None,
            config=SimpleNamespace(num_hidden_layers=1),
        )
        features = Siglip2VisionTransformer.forward(
            tower, pixels, shapes, offsets, longest
        )
        metadata = encoder.call_args.kwargs["forward_metadata"]
        self.assertEqual(metadata.actual_seq_lengths_cpu, [8, 12, 16])
        self.assertEqual(metadata.seq_lens.tolist(), [8, 4, 4])
        self.assertEqual(metadata.max_seqlen, 8)
        torch.testing.assert_close(metadata.cu_seqlens, offsets)

        merged = Cosmos3EdgeVisionProjector._spatial_merge(
            SimpleNamespace(spatial_merge_size=2), features, shapes
        )
        self.assertEqual(
            merged.tolist(),
            [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        )

    def test_padded_tiles_exclude_padding(self):
        item = SimpleNamespace(
            spatial_shapes=[[2, 2], [2, 4]],
            feature=torch.arange(16).view(2, 8, 1),
            pixel_attention_mask=torch.tensor([[1, 0] * 4, [1] * 8]),
        )
        pixels, _, offsets, _ = self.model._pack_visual_items([item])
        self.assertEqual(offsets.tolist(), [0, 4, 12])
        self.assertEqual(pixels.flatten().tolist(), [0, 2, 4, 6, *range(8, 16)])

    def test_bad_grid_rejected(self):
        item = SimpleNamespace(spatial_shapes=[[2, 4]], feature=torch.zeros(7, 1))
        with self.assertRaisesRegex(ValueError, "packed pixel count"):
            self.model._pack_visual_items([item])


if __name__ == "__main__":
    unittest.main()
