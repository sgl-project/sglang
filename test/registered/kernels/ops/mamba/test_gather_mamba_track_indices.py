"""gather_mamba_track_indices against the clamp, index and where it replaces."""

import sys

import pytest
import torch

from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
    gather_mamba_track_indices,
)
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: _gather_mamba_track_indices takes the kernel on ROCm only
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize("mapping_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
# 65 and 100 need more than the kernel's smallest block
@pytest.mark.parametrize("num_reqs", [1, 2, 17, 64, 65, 100])
def test_gather_matches_index_and_where(mapping_dtype, index_dtype, num_reqs):
    gen = torch.Generator(device="cuda").manual_seed(num_reqs)
    mapping = torch.randint(
        1, 1000, (300, 4), dtype=mapping_dtype, device="cuda", generator=gen
    )
    req_pool_indices = torch.randperm(300, device="cuda", generator=gen)[:num_reqs]
    # -1: the request has no track position and gets the reserved slot 0
    positions = torch.randint(
        -1, 4, (num_reqs,), dtype=index_dtype, device="cuda", generator=gen
    )
    positions[0] = -1
    expected = torch.where(
        positions >= 0, mapping[req_pool_indices, positions.clamp(min=0).long()], 0
    )
    actual = gather_mamba_track_indices(
        mapping, req_pool_indices.to(index_dtype), positions
    )
    assert actual.dtype == expected.dtype
    assert torch.equal(expected, actual)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
