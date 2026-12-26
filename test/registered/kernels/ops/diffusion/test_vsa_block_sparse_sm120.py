# SPDX-License-Identifier: Apache-2.0
import math
import sys

import pytest
import torch

from sglang.kernels.ops.diffusion import vsa_block_sparse_sm120
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)

BLOCK = 64


def _reference(q, k, v, idx, counts, sizes):
    """Masked FP32 attention, chunked in Q to bound the dense score matrix."""
    n = sizes.numel()
    valid = torch.arange(BLOCK, device=q.device) < sizes[:, None]
    # Scatter the unused list entries into one extra column, then discard it.
    unused = torch.arange(idx.shape[1], device=q.device) >= counts[:, None]
    mask = torch.zeros(counts.numel(), n + 1, dtype=torch.bool, device=q.device)
    mask.scatter_(1, idx.masked_fill(unused, n).long(), True)
    visible = (mask[:, :n].reshape(-1, n, n, 1) & valid).flatten(2)

    shape = q.shape
    q, k, v = (x.flatten(0, 1).float() for x in (q, k, v))
    out = torch.empty_like(q)
    for start in range(0, n, 8):
        rows = slice(start * BLOCK, (start + 8) * BLOCK)
        keep = visible[:, start : start + 8].repeat_interleave(BLOCK, dim=1)
        scores = q[:, rows] @ k.transpose(1, 2) / math.sqrt(q.shape[-1])
        scores.masked_fill_(~keep, -torch.inf)
        # Softmax of a fully masked row is undefined. The kernel returns zero.
        out[:, rows] = scores.softmax(-1).nan_to_num_() @ v
    out.masked_fill_(~valid.reshape(-1, 1), 0)
    return out.view(shape)


@pytest.mark.parametrize("batch,heads,n,prefix", [(2, 3, 7, 0), (1, 2, 193, 2)])
def test_matches_masked_reference(batch, heads, n, prefix):
    """Check ragged sparse rows and long dense prefixes on the caller's stream."""
    with torch.cuda.stream(torch.cuda.Stream()):
        rng = torch.Generator(device="cuda").manual_seed(42)
        shape = (batch, heads, n * BLOCK, 128)
        q, k, v = (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
            for _ in range(3)
        )
        sizes = torch.full((n,), BLOCK, device="cuda", dtype=torch.int32)
        sizes[:7] = torch.tensor([64, 1, 0, 32, 33, 7, 63], device="cuda")
        rows = batch * heads * n
        width = n if prefix else 5
        idx = torch.full((rows, width), -1, device="cuda", dtype=torch.int32)
        picks = torch.rand(rows, n, device="cuda", generator=rng).topk(5).indices
        idx[:, :5] = picks.sort(dim=1).values
        counts = torch.randint(1, 6, (rows,), device="cuda", generator=rng).int()
        if prefix:
            idx.view(-1, n, width)[:, :prefix] = torch.arange(n, device="cuda")
            counts.view(-1, n)[:, :prefix] = n
        # Both rows have valid queries. One sees no keys, the other only padding.
        counts[-1] = 0
        counts[-2] = 1
        idx[-2, 0] = 2

        out = torch.full_like(q, torch.nan)
        vsa_block_sparse_sm120(q, k, v, idx, counts, sizes, out, prefix)
        actual = out.float()
        expected = _reference(q, k, v, idx, counts, sizes)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        assert torch.all(actual[-1, -1, -2 * BLOCK :] == 0)
        valid = torch.arange(BLOCK, device=q.device) < sizes[:, None]
        assert torch.all(actual[:, :, ~valid.flatten()] == 0)


def test_rejects_unaligned_output():
    shape = (1, 1, BLOCK, 128)
    q = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
    out = q.new_empty(q.numel() + 1)[1:].view(shape)
    idx = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    counts = idx.new_ones(1)
    sizes = idx.new_full((1,), BLOCK)
    with pytest.raises(RuntimeError, match="not aligned to 16 bytes"):
        vsa_block_sparse_sm120(q, q, q, idx, counts, sizes, out, 0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
