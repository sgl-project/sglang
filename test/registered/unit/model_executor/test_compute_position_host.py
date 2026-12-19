"""Positions built from host lengths must match the device-tensor computation."""

import random

import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import (
    compute_position_host,
    compute_position_torch,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cases():
    yield [], []
    yield [0], [7]
    yield [5], [1]
    yield [0, 3, 0], [4, 0, 2]
    rng = random.Random(0)
    for _ in range(50):
        bs = rng.randint(1, 32)
        yield (
            [rng.choice([0, rng.randint(1, 4096)]) for _ in range(bs)],
            [rng.randint(0, 300) for _ in range(bs)],
        )


@pytest.mark.parametrize("prefix_lens,seq_lens", list(_cases()))
def test_matches_compute_position_torch(prefix_lens, seq_lens):
    positions, start_loc = compute_position_host(prefix_lens, seq_lens, "cpu")
    expected_positions, expected_start_loc = compute_position_torch(
        torch.tensor(prefix_lens, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        sum(seq_lens),
    )
    assert positions.dtype == expected_positions.dtype == torch.int64
    assert start_loc.dtype == expected_start_loc.dtype == torch.int32
    assert torch.equal(positions, expected_positions)
    assert torch.equal(start_loc, expected_start_loc)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
