import sys

import pytest
import torch

from sglang.kernels.ops.sampling.seeded_multinomial import seeded_multinomial
from sglang.srt.layers.sampler import _multinomial_with_seed_torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# murmur_hash32(SEED, POSITION, U1_COLUMN) == 0xFFFFFFFF
SEED, POSITION, U1_COLUMN = 6469398791980356130, 7371, 248146


def _check(logprobs: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor):
    expected = _multinomial_with_seed_torch(logprobs, seeds, positions).view(-1)
    actual = seeded_multinomial(logprobs, seeds, positions)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("vocab_size", [1000, 32000, 151936])
# 0 keeps every block near the row's best score; 30 leaves one candidate.
@pytest.mark.parametrize("scale", [0.0, 1.0, 8.0, 30.0])
def test_matches_full_fp64_draw(dtype, vocab_size, scale) -> None:
    generator = torch.Generator("cuda").manual_seed(0)
    logits = torch.randn(256, vocab_size, device="cuda", generator=generator)
    logprobs = torch.log_softmax(logits * scale, dim=-1).to(dtype)
    # Row i keeps its first i + 1 columns, as a filter over sorted ranks does.
    columns = torch.arange(vocab_size, device="cuda")
    logprobs[:128].masked_fill_(
        columns > torch.arange(128, device="cuda")[:, None], -float("inf")
    )
    seeds = torch.randint(
        -(2**63), 2**63 - 1, (256,), device="cuda", generator=generator
    )
    positions = torch.randint(0, 2**20, (256,), device="cuda", generator=generator)
    _check(logprobs, seeds, positions)


def test_edge_rows_match_full_fp64_draw() -> None:
    logprobs = torch.full((5, 248320), -float("inf"), device="cuda")
    logprobs[1] = 0.0
    logprobs[2, [5, 9000]] = float("nan")
    logprobs[3, U1_COLUMN] = -40.0
    logprobs[4] = 0.0
    logprobs[4, U1_COLUMN] = -40.0
    seeds = torch.full((5,), SEED, device="cuda")
    positions = torch.full((5,), POSITION, device="cuda")
    _check(logprobs, seeds, positions)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
