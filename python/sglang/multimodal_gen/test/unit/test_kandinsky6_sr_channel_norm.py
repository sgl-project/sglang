# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kandinsky_channel_norm_rounds_like_native(dtype):
    from sglang.kernels.ops.diffusion.norm.channel_rmsnorm_preserve_reduction import (
        channel_rmsnorm_preserve_reduction,
    )

    x = torch.arange(2 * 32 * 4 * 8, device="cuda").reshape(2, 32, 1, 4, 8)
    x = ((x % 19 - 9).to(dtype) / 3).contiguous()
    x[:, :, :, 0, 0] = -0.0
    x[:, 0, :, 1, 0] = float("nan")
    x[:, 0, :, 2, 0] = float("inf")
    x[:, 1, :, 3, 0] = -float("inf")
    gamma = (torch.arange(32, device="cuda") % 7 - 3).to(dtype).view(32, 1, 1, 1)
    scale = 32**0.5
    ref = F.normalize(x.float(), dim=1).to(dtype) * scale * gamma + 0.0
    actual = channel_rmsnorm_preserve_reduction(x, gamma, scale, propagate_nan=True)
    assert torch.equal(actual.isnan(), ref.isnan())
    finite = ref.isfinite()
    assert torch.equal(actual[finite].view(torch.int16), ref[finite].view(torch.int16))

    # Existing callers omit the keyword. The same finite values and signed zero
    # must continue to match across both modes.
    x.nan_to_num_(0.0, posinf=1.0, neginf=-1.0)
    legacy = channel_rmsnorm_preserve_reduction(x, gamma, scale)
    strict = channel_rmsnorm_preserve_reduction(x, gamma, scale, propagate_nan=True)
    assert torch.equal(legacy.view(torch.int16), strict.view(torch.int16))
