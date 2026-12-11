"""_prepare_dflash_mamba_commit (the DFLASH Mamba commit indices in one launch)
against the torch arithmetic DFlashWorkerV2 runs without it."""

import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: registered where the kernel is taken without its switch
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

TRACK_INTERVAL = 64


def _reference_track_steps(prefix_lens, commit_lens):
    """The step whose state lands on a track boundary this commit crosses, or -1."""
    post = prefix_lens + commit_lens
    crossed = prefix_lens // TRACK_INTERVAL != post // TRACK_INTERVAL
    step = torch.clamp(post // TRACK_INTERVAL * TRACK_INTERVAL - prefix_lens - 1, min=0)
    reachable = crossed & (step < commit_lens.to(step.dtype))
    return torch.where(reachable, step.to(torch.int64), -1)


@pytest.mark.parametrize("len_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("has_track", [False, True])
# 17 is not a power of two: the kernel pads its block
@pytest.mark.parametrize("batch", [1, 2, 17, 48])
def test_commit_metadata_matches_torch(len_dtype, has_track, batch):
    gen = torch.Generator(device="cuda").manual_seed(batch)
    # prefixes around track boundaries, so some commits cross one and some do not
    prefix_lens = torch.randint(
        TRACK_INTERVAL - 9,
        4 * TRACK_INTERVAL,
        (batch,),
        dtype=len_dtype,
        device="cuda",
        generator=gen,
    )
    commit_lens = torch.randint(
        1, 9, (batch,), dtype=len_dtype, device="cuda", generator=gen
    )
    prefix_lens[0], commit_lens[0] = TRACK_INTERVAL - 1, 1  # lands on the boundary
    last_steps = torch.full((batch + 1,), -7, dtype=torch.int64, device="cuda")
    track_steps = torch.full((batch + 1,), -7, dtype=torch.int64, device="cuda")

    _prepare_dflash_mamba_commit(
        prefix_lens,
        commit_lens,
        last_steps[:batch],
        track_steps[:batch],
        TRACK_INTERVAL if has_track else 1,
        has_track,
    )

    assert torch.equal(last_steps[:batch], commit_lens.to(torch.int64) - 1)
    if has_track:
        expected = _reference_track_steps(prefix_lens, commit_lens)
        assert expected[0] == 0
        assert torch.equal(track_steps[:batch], expected)
    else:
        assert (track_steps[:batch] == -7).all()
    # nothing past the batch is written
    assert last_steps[batch] == -7 and track_steps[batch] == -7


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
