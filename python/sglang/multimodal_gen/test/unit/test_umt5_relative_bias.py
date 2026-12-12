# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.multimodal_gen.runtime.models.encoders.t5 import T5Attention
from sglang.multimodal_gen.runtime.platforms import current_platform


@pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda()),
    reason="requires CUDA",
)
@pytest.mark.parametrize("length", [1, 257, 512])
def test_masked_relative_bias_matches_embedding_and_fill(length):
    from sglang.kernels.ops.diffusion.attention.umt5_relative_bias import (
        masked_relative_bias,
    )

    torch.manual_seed(3)
    mask = torch.randint(0, 2, (2, length * 2), device="cuda")[:, ::2]
    mask[0] = 0
    weight = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(length, device="cuda")
    distances = positions[None, :] - positions[:, None]
    full_buckets = T5Attention._relative_position_bucket(distances)
    offsets = torch.arange(1 - length, length, device="cuda")
    compact_buckets = T5Attention._relative_position_bucket(offsets)
    expected = weight[full_buckets].permute(2, 0, 1).repeat(2, 1, 1, 1)
    expected.masked_fill_(mask[:, None, None, :] == 0, torch.finfo(weight.dtype).min)
    torch.testing.assert_close(
        masked_relative_bias(weight, compact_buckets, mask), expected, rtol=0, atol=0
    )
