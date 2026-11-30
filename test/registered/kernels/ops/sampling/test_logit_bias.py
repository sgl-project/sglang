import sys

import numpy as np
import pytest
import torch

from sglang.kernels.ops.sampling.logit_bias import add_logit_bias, gather_logit_bias
from sglang.srt.sampling.logit_bias import (
    LogitBiasEntries,
    LogitBiasRows,
    LogitBiasStore,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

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


def _random_entries(rng: np.random.Generator):
    """None (no logit_bias), empty, or up to 600 entries: more than one block."""
    kind = rng.random()
    if kind < 0.3:
        return None
    count = 0 if kind < 0.4 else int(rng.integers(1, 600 if kind > 0.95 else 8))
    keys = rng.choice(VOCAB_SIZE, count, replace=False)
    return LogitBiasEntries.parse(
        {str(k): float(v) for k, v in zip(keys, rng.standard_normal(count) * 8)}
    )


def test_gather_logit_bias_matches_torch() -> None:
    # 300 batch rows span more than one block of the counts before a row.
    num_slots = 300
    rng = np.random.default_rng(0)
    store = LogitBiasStore(num_slots, "cpu")
    # A rewrite of half the slots leaves dead runs between the live ones, and the
    # batch takes the slots out of order: offsets skip and do not follow the rows.
    store.write(
        list(range(num_slots)), [_random_entries(rng) for _ in range(num_slots)]
    )
    rewritten = rng.choice(num_slots, (num_slots + 1) // 2, replace=False).tolist()
    store.write(rewritten, [_random_entries(rng) for _ in rewritten])
    slots = rng.permutation(num_slots)
    offsets = torch.tensor(store.offsets_host[slots], dtype=torch.int32)
    counts = torch.tensor(store.counts_host[slots], dtype=torch.int32)
    # The reference is the torch path, which CPU tensors take.
    expected = store.gather(slots, offsets, counts)
    actual = gather_logit_bias(
        store.buffer.cuda(), offsets.cuda(), counts.cuda(), int(counts.sum())
    )
    for out, ref in zip(actual, expected):
        assert out.dtype == ref.dtype
        assert torch.equal(out.cpu().view(torch.uint8), ref.view(torch.uint8))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
