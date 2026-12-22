import sys

import pytest
import sgl_kernel  # noqa: F401
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=10, suite="extra-test-cpu-arm64")


@pytest.mark.parametrize(
    "patch_size,temporal_patch_size,merge_size",
    [(0, 1, 1), (16, 0, 1), (16, 1, 0), (-16, 1, 1)],
)
def test_image_preprocess_cpu_rejects_non_positive_patch_sizes(
    patch_size, temporal_patch_size, merge_size
):
    image = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="must be positive"):
        torch.ops.sgl_kernel.image_preprocess_cpu(
            [image],
            True,
            True,
            16,
            64,
            "bicubic",
            True,
            1 / 255,
            True,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            patch_size,
            temporal_patch_size,
            merge_size,
            True,
            torch.float32,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
