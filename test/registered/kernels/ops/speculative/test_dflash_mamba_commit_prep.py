import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

BLOCK = 16


def _rows(interval):
    prefixes, commits = [], []
    for base in (0, interval, 3 * interval):
        for prefix in range(max(base - BLOCK - 1, 0), base + 2):
            for commit in range(1, BLOCK + 1):
                prefixes.append(prefix)
                commits.append(commit)
    return torch.tensor(prefixes), torch.tensor(commits, dtype=torch.int32)


def _expected_track_steps(prefixes, commits, interval):
    """The last accepted step whose state ends on the grid, or -1."""
    steps = []
    for prefix, commit in zip(prefixes.tolist(), commits.tolist()):
        on_grid = [j for j in range(commit) if (prefix + j + 1) % interval == 0]
        steps.append(on_grid[-1] if on_grid else -1)
    return steps


@pytest.mark.parametrize("interval", [4, 64, 256])
def test_track_steps_land_on_the_grid(interval):
    prefixes, commits = _rows(interval)
    n = prefixes.numel()
    last = torch.empty(n, dtype=torch.int64, device="cuda")
    track = torch.empty(n, dtype=torch.int64, device="cuda")
    _prepare_dflash_mamba_commit(
        prefixes.cuda(), commits.cuda(), last, track, interval, True
    )
    assert track.tolist() == _expected_track_steps(prefixes, commits, interval)
    assert last.tolist() == (commits - 1).tolist()


def test_captured_graph_reads_the_refilled_grid():
    """A graph captured at one grid commits on the grid the device buffer holds at replay."""
    prefixes, commits = _rows(256)
    n = prefixes.numel()
    prefixes, commits = prefixes.cuda(), commits.cuda()
    interval = torch.ones(1, dtype=torch.int64, device="cuda")
    last = torch.empty(n, dtype=torch.int64, device="cuda")
    track = torch.empty(n, dtype=torch.int64, device="cuda")
    _prepare_dflash_mamba_commit(prefixes, commits, last, track, interval, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _prepare_dflash_mamba_commit(prefixes, commits, last, track, interval, True)
    for grid in (64, 256):
        interval.fill_(grid)
        track.fill_(-2)
        graph.replay()
        torch.cuda.synchronize()
        assert track.tolist() == _expected_track_steps(prefixes.cpu(), commits, grid)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
