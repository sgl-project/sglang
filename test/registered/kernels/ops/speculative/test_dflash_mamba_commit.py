"""_prepare_dflash_mamba_commit must write the commit indices of DFlashWorkerV2's torch path."""

import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the kernel's ROCm build, which the worker's is_hip() gate newly reaches
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize("len_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("has_track", [False, True])
def test_commit_metadata_at_track_boundary(len_dtype, has_track):
    # End just before, exactly at, and two tokens beyond the track boundary.
    prefix = torch.tensor([60, 63, 62], dtype=len_dtype, device="cuda")
    commit = torch.tensor([3, 1, 4], dtype=len_dtype, device="cuda")
    # The fourth entry is padding in the kernel's power-of-two block.
    last = torch.full((4,), -7, dtype=torch.int64, device="cuda")
    track = torch.full_like(last, -7)
    _prepare_dflash_mamba_commit(
        prefix, commit, last[:3], track[:3], 64 if has_track else 1, has_track
    )
    assert last.tolist() == [2, 0, 3, -7]
    assert track.tolist() == ([-1, 0, 1, -7] if has_track else [-7] * 4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
