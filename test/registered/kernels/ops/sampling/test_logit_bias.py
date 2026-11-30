import sys

import pytest
import torch

from sglang.kernels.ops.sampling.logit_bias import add_logit_bias
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

VOCAB_SIZE = 5000
BITS = {
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
}


def _entries(num_requests: int, generator: torch.Generator) -> LogitBiasRows:
    """Up to 40 entries per request with distinct token ids; the first request has
    none, so one request alone gives an empty entry list."""
    counts = torch.randint(0, 41, (num_requests,), generator=generator)
    counts[:1] = 0
    rows = torch.repeat_interleave(torch.arange(num_requests), counts)
    perms = torch.rand(num_requests, VOCAB_SIZE, generator=generator).argsort(dim=1)
    token_ids = perms[:, :40][torch.arange(40) < counts[:, None]]
    values = torch.randn(rows.numel(), generator=generator) * 8
    return LogitBiasRows(rows, token_ids, values)


@pytest.mark.parametrize("dtype", list(BITS))
@pytest.mark.parametrize("rows_per_request", [1, 3, 8])
@pytest.mark.parametrize("num_requests", [1, 37])
@pytest.mark.parametrize("padded", [False, True])
def test_add_logit_bias_matches_torch(
    dtype, rows_per_request, num_requests, padded
) -> None:
    generator = torch.Generator().manual_seed(rows_per_request * 100 + num_requests)
    entries = _entries(num_requests, generator)
    expected = (
        torch.randn(num_requests * rows_per_request, VOCAB_SIZE, generator=generator)
        .mul(20)
        .to(dtype)
    )
    # A padded buffer makes the row stride wider than the vocab.
    width = VOCAB_SIZE + 64 if padded else VOCAB_SIZE
    logits = torch.empty(expected.shape[0], width, dtype=dtype, device="cuda")
    logits = logits[:, :VOCAB_SIZE].copy_(expected)
    # The reference is the torch path, which a CPU tensor takes.
    entries.apply(expected, rows_per_request)
    add_logit_bias(logits, *(t.cuda() for t in entries), rows_per_request)
    assert torch.equal(logits.cpu().view(BITS[dtype]), expected.view(BITS[dtype]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
