import sys

import pytest
import torch

from sglang.kernels.ops.diffusion.common.fallback_torch import (
    apply_rotary_embedding_native,
)
from sglang.kernels.ops.diffusion.rope.rotary_triton import apply_rotary_embedding
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("layout", ["packed", "step", "transpose", "unbatched"])
def test_rotary_embedding_views(layout):
    batch, tokens, heads, dim = 2, 17, 3, 64
    if layout == "packed":
        # Image tokens from a packed image/text buffer, with a gap between batches.
        x = torch.randn(batch, tokens + 8, heads, dim, device="cuda")[:, :tokens]
    elif layout == "step":
        x = torch.randn(batch, tokens, heads, 2 * dim, device="cuda")[..., ::2]
    elif layout == "transpose":
        x = torch.randn(batch, tokens, dim, heads, device="cuda").transpose(-1, -2)
    else:
        x = torch.randn(tokens, heads, dim, device="cuda")

    angles = torch.randn(tokens, dim // 2, device="cuda")
    cos, sin = angles.cos(), angles.sin()
    expected = apply_rotary_embedding_native(x, cos, sin, interleaved=True)
    actual = apply_rotary_embedding(x, cos, sin, interleaved=True)
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
