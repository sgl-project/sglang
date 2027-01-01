import sys

import pytest
import torch

from sglang.srt.configs.muse_glimmer_processing import MuseGlimmerImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_image_normalizes_contiguous_color_planes():
    class CheckLayout(MuseGlimmerImageProcessor):
        def rescale_and_normalize(self, images, *args, **kwargs):
            assert images.is_contiguous()
            return super().rescale_and_normalize(images, *args, **kwargs)

    image = torch.arange(28 * 56 * 3, dtype=torch.uint8).view(28, 56, 3)
    chw = image.permute(2, 0, 1)
    expected = MuseGlimmerImageProcessor()(
        images=[chw.contiguous()], disable_grouping=True, return_tensors="pt"
    )
    result = CheckLayout()(images=[chw], disable_grouping=True, return_tensors="pt")
    assert torch.equal(result.pixel_values, expected.pixel_values)
    assert torch.equal(result.image_grid_thw, expected.image_grid_thw)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
