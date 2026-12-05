"""The shared Engram commit kernel respects live rows and the commit gate."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gated_kernel_skips_dead_rows_and_closed_gate():
    from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history

    dev = "cuda"
    history = torch.arange(4 * 3, dtype=torch.int32, device=dev).view(4, 3)
    tokens = torch.arange(100, 112, dtype=torch.int64, device=dev).view(2, 6)
    slots = torch.tensor([1, 3], device=dev)
    commit = torch.tensor([2, 4], dtype=torch.int32, device=dev)
    ungated = history.clone()
    engram_commit_history(ungated, tokens, slots, commit)

    gated = history.clone()
    live = torch.tensor([6, 0], device=dev)  # row 1 is a padded capture row
    gate = torch.ones(1, dtype=torch.int32, device=dev)
    engram_commit_history(gated, tokens, slots, commit, live_rows=live, gate=gate)
    assert torch.equal(gated[1], ungated[1])
    assert torch.equal(gated[3], history[3])

    closed = history.clone()
    engram_commit_history(
        closed, tokens, slots, commit, live_rows=torch.full_like(live, 6), gate=gate * 0
    )
    assert torch.equal(closed, history)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
