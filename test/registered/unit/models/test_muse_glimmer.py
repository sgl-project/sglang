import unittest

import torch
import torch.nn.functional as F

from sglang.srt.configs.muse_glimmer import MuseGlimmerVisionConfig
from sglang.srt.models.muse_glimmer import MuseGlimmerVisionModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMuseGlimmerPixelShuffle(CustomTestCase):
    def test_channel_and_frame_order(self):
        # The adapter expects each channel's 2x2 patch offsets together.
        config = MuseGlimmerVisionConfig(
            hidden_size=16, num_attention_heads=1, num_hidden_layers=0, merge_size=2
        )
        model = MuseGlimmerVisionModel(config)
        for grids in ([[2, 4, 6]], [[1, 2, 4], [2, 4, 2]]):
            with self.subTest(grids=grids):
                patches, expected = [], []
                for i, (frames, height, width) in enumerate(grids):
                    x = torch.arange(frames * height * width * 3, dtype=torch.float32)
                    x = x.view(frames, height, width, 3) + i * 1000
                    patches.append(x.flatten(0, 2))
                    tokens = F.pixel_unshuffle(x.movedim(-1, 1), 2)
                    expected.append(tokens.movedim(1, -1).flatten(0, 2))
                actual = model.pixel_shuffle(torch.cat(patches), torch.tensor(grids))
                torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
