"""A learnable attention sink adds exp(sink) to each head's softmax denominator
exactly once. Under DCP every rank holds a partial over its KV stripe for all of
the group's gathered heads, so the sink must enter exactly one partial."""

import math
import sys
import unittest

import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_dcp import fold_attention_sink
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.dcp import lse_weighted_combine_cpu

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _sink_softmax(logits, values, valid, sink):
    """Unsharded reference: [rows, heads, keys] logits, [keys, D] values."""
    logits = logits.masked_fill(~valid[:, None, :], -math.inf)
    weights = torch.exp(logits - sink[None, :, None])
    denom = 1.0 + weights.sum(-1, keepdim=True)
    return torch.einsum("rhk,kd->rhd", weights / denom, values)


def _partial(logits, values, valid):
    """One rank's sink-free partial as the TRT-LLM kernel returns it: zero output
    and -inf LSE for rows without keys, base-2 LSE otherwise."""
    logits = logits.masked_fill(~valid[:, None, :], -math.inf)
    lse = torch.logsumexp(logits, dim=-1)
    empty = torch.isinf(lse)
    probs = torch.exp(logits - lse.masked_fill(empty, 0.0)[..., None])
    out = torch.einsum("rhk,kd->rhd", probs, values).masked_fill(empty[..., None], 0)
    return out, lse / math.log(2.0)


class TestDcpAttentionSink(unittest.TestCase):
    def test_owner_rank_fold_matches_unsharded_sink_softmax(self):
        generator = torch.Generator().manual_seed(0)
        rows, local_heads, keys, dim = 4, 3, 13, 8
        values = torch.randn(keys, dim, generator=generator, dtype=torch.float64)
        # Row 0 has one key, so every other rank's stripe is empty; row 3 has none.
        lengths = torch.tensor([1, 5, keys, 0])
        valid = torch.arange(keys)[None, :] < lengths[:, None]
        for dcp_size in (1, 2, 4):
            heads = local_heads * dcp_size
            logits = 3 * torch.randn(
                rows, heads, keys, generator=generator, dtype=torch.float64
            )
            sink = 2 * torch.randn(heads, generator=generator, dtype=torch.float64)
            outputs, lses = [], []
            for rank in range(dcp_size):
                stripe = torch.arange(keys) % dcp_size == rank
                out, lse = _partial(logits, values, valid & stripe[None, :])
                fold_attention_sink(
                    out,
                    lse,
                    sink[rank * local_heads : (rank + 1) * local_heads],
                    head_offset=rank * local_heads,
                )
                outputs.append(out)
                lses.append(lse)
            merged = lse_weighted_combine_cpu(
                torch.stack(outputs), torch.stack(lses), is_lse_base_on_e=False
            )
            with self.subTest(dcp_size=dcp_size):
                torch.testing.assert_close(
                    merged.double(),
                    _sink_softmax(logits, values, valid, sink),
                    atol=1e-5,
                    rtol=1e-5,
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
