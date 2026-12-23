"""Precomputing a loop message bank must match the inline per-side calls bit for bit."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.inkling2_attn_res_triton import (
    attn_res_fused,
    attn_res_rows_fused,
)
from sglang.srt.models.inkling_common.inkling2_loop import LoopMessageBank
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

WIDTH = 2304
RANK = 64
LAYERS = 2


@pytest.mark.parametrize("tokens", [1, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("normalize_values", [False, True])
def test_attn_res_rows_fused_matches_per_row(tokens, dtype, normalize_values):
    """Directly cover the pre-Hopper Triton kernel on any CUDA runner."""
    torch.manual_seed(tokens)
    blocks = tuple(
        torch.randn(tokens, WIDTH, device="cuda").mul(0.25).to(dtype) for _ in range(2)
    )
    queries = torch.randn(4, WIDTH, device="cuda").mul(0.02)
    got = attn_res_rows_fused(blocks, queries, normalize_values=normalize_values)
    ref = torch.stack(
        [
            attn_res_fused(
                blocks,
                None,
                queries[row : row + 1].contiguous(),
                normalize_values=normalize_values,
            )[0]
            for row in range(queries.shape[0])
        ]
    )
    assert torch.equal(got, ref)


@pytest.mark.parametrize("tokens", [1, 8])
def test_loop_message_bank_precompute_matches_inline(tokens):
    torch.manual_seed(tokens)
    blocks = tuple(
        torch.randn(tokens, WIDTH, device="cuda").mul(0.25).bfloat16() for _ in range(2)
    )
    queries = torch.randn(LAYERS, 4, WIDTH, device="cuda").mul(0.02)
    bank = LoopMessageBank(blocks, queries)

    inline = {
        (layer, side): bank._messages(layer, side)
        for layer in range(LAYERS)
        for side in ("attn", "mlp")
    }
    for layer in range(LAYERS):
        for side in ("attn", "mlp"):
            assert len(inline[layer, side]) == (3 if side == "attn" else 1)

    streams = [torch.cuda.Stream() for _ in range(LAYERS)]
    starts = [torch.cuda.Event() for _ in range(LAYERS)]
    dones = [torch.cuda.Event() for _ in range(LAYERS)]
    bank.precompute(streams, starts, dones)

    for layer in range(LAYERS):
        for slot, side in enumerate(("attn", "mlp")):
            got = bank.precomputed[layer][slot]
            ref = inline[layer, side]
            assert len(got) == len(ref)
            for a, b in zip(got, ref, strict=True):
                assert torch.equal(a, b)

    weights = tuple(
        tuple(
            torch.randn(4, *shape, device="cuda", dtype=torch.bfloat16).mul(0.02)
            for shape in ((RANK, 2 * WIDTH), (WIDTH, RANK), (WIDTH, RANK))
        )
        for _ in range(LAYERS)
    )
    destinations = {
        (layer, side): tuple(
            torch.randn(tokens, WIDTH, device="cuda").mul(0.25)
            for _ in range(3 if side == "attn" else 1)
        )
        for layer in range(LAYERS)
        for side in ("attn", "mlp")
    }
    inline_bank = LoopMessageBank(blocks, queries)
    for layer in range(LAYERS):
        for side in ("attn", "mlp"):
            got = bank.mix(layer, destinations[layer, side], weights[layer], side)
            ref = inline_bank.mix(
                layer, destinations[layer, side], weights[layer], side
            )
            assert torch.equal(got, ref)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
