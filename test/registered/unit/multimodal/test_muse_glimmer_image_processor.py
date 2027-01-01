import sys

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.configs.muse_glimmer_processing import MuseGlimmerImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("temporal_patch_size", [1, 2, 4])
def test_image_temporal_patches_share_storage(temporal_patch_size):
    # Still images supply one frame. Only the final patch matrix needs copies.
    materialized_frames = []

    class TrackFrames(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.ndim == 5 and out.shape[1] > 1:
                if out.stride(1) != 0:
                    materialized_frames.append(func)
            return out

    image = torch.arange(3 * 28 * 56).view(3, 28, 56).float()
    processor = MuseGlimmerImageProcessor(temporal_patch_size=temporal_patch_size)
    with TrackFrames():
        result = processor(
            images=[image, image + 1],
            do_resize=False,
            do_rescale=False,
            do_normalize=False,
            disable_grouping=False,
            return_tensors="pt",
        )

    expected = torch.stack([image, image + 1]).view(2, 3, 2, 14, 4, 14)
    expected = expected.permute(0, 2, 4, 1, 3, 5).reshape(16, -1)
    assert torch.equal(result.pixel_values, expected.repeat(1, temporal_patch_size))
    assert result.image_grid_thw.tolist() == [[1, 2, 4], [1, 2, 4]]
    assert not materialized_frames


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
