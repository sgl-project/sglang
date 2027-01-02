"""The fused large-token loop controller must match the unfused prefill chain.

Prefill previously materialized T-sized FP32 AttnRes / controller temporaries.
This kernel writes BF16 outputs from CHUNK-token slices; a regression that
reintroduces the unfused mix, drops a source, or mishandles a chunk boundary
shows up as a mismatch against that chain.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
from sglang.kernels.ops.elementwise.inkling2_loop import message_controllers
from sglang.kernels.ops.layernorm.inkling2_loop_large import (
    LOOP_LARGE_CHUNK,
    can_use_loop_large_sm120,
    loop_large_ctrl_rmsnorm,
)
from sglang.kernels.ops.layernorm.inkling2_norm_ctrl_sm120 import (
    NORM_CTRL_LOOP_MAX_TOKENS,
)
from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires an SM12x GPU",
)

WIDTH, RANK = 2304, 64
# Small (just above the verify kernel), medium, both sides of the 256-token
# chunk, a 32-token tile edge, and a multi-chunk prefill length.
TOKENS = (
    NORM_CTRL_LOOP_MAX_TOKENS + 1,
    64,
    LOOP_LARGE_CHUNK - 1,
    LOOP_LARGE_CHUNK,
    LOOP_LARGE_CHUNK + 1,
    512,
    1024,
)


def _rand_bf16(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).bfloat16()


def _weights(streams):
    down = _rand_bf16(streams, RANK, 2 * WIDTH, scale=0.02)
    gain = _rand_bf16(streams, WIDTH, RANK, scale=0.2)
    forget = _rand_bf16(streams, WIDTH, RANK, scale=0.2)
    return down, gain, forget


def _reference(blocks, partial, addend, dest_q, prev_blocks, cross_q, weights, norm_w):
    dest_q = dest_q.unsqueeze(0) if dest_q.ndim == 1 else dest_q
    norm_w = norm_w.unsqueeze(0) if norm_w.ndim == 1 else norm_w
    sources = [x.contiguous() for x in (*blocks, partial)]
    dests = attn_res(
        sources,
        None if addend is None else addend.contiguous(),
        dest_q.contiguous(),
        normalize_values=True,
    )
    messages = attn_res(
        [x.contiguous() for x in prev_blocks],
        None,
        cross_q.contiguous(),
        normalize_values=True,
    )
    nq = cross_q.shape[0]
    if len(dests) == 1 and nq > 1:
        dests = dests * nq
    mixed = message_controllers(tuple(dests), tuple(messages), *weights)
    outs = []
    for i in range(nq):
        weight = norm_w[0] if norm_w.shape[0] == 1 else norm_w[i]
        outs.append(
            rms_norm(mixed[i], weight.contiguous(), 1e-6, output_dtype=torch.bfloat16)
        )
    return torch.stack(outs)


def _assert_close(actual, expected):
    diff = (actual.float() - expected.float()).abs()
    scale = expected.float().abs().max().clamp_min(1e-3)
    assert diff.max() < 0.05 * scale, diff.max().item()
    assert diff.mean() < 1e-3 * expected.float().abs().mean().clamp_min(1e-6)


def _run_case(tokens, n_blocks, streams, dest_queries, shared_norm, addend):
    torch.manual_seed(tokens + 17 * n_blocks + 31 * streams)
    blocks = [_rand_bf16(tokens, WIDTH) for _ in range(n_blocks)]
    partial = _rand_bf16(tokens, WIDTH)
    add = _rand_bf16(tokens, WIDTH) if addend else None
    prev = (_rand_bf16(tokens, WIDTH), _rand_bf16(tokens, WIDTH))
    dest_q = torch.randn(dest_queries, WIDTH, device="cuda", dtype=torch.float32) * (
        WIDTH**-0.5
    )
    if dest_queries == 1:
        dest_q = dest_q[0]
    cross_q = torch.randn(streams, WIDTH, device="cuda", dtype=torch.float32) * (
        WIDTH**-0.5
    )
    weights = _weights(streams)
    norm_w = (
        _rand_bf16(WIDTH, scale=0.5).add_(1)
        if shared_norm
        else _rand_bf16(streams, WIDTH, scale=0.5).add_(1)
    )
    assert can_use_loop_large_sm120(
        blocks,
        partial,
        prev,
        dest_q,
        cross_q,
        weights,
        norm_w,
        RANK,
        normalize_values=True,
        addend=add,
    )
    actual = loop_large_ctrl_rmsnorm(
        blocks, partial, add, dest_q, prev, cross_q, weights, norm_w
    )
    expected = _reference(blocks, partial, add, dest_q, prev, cross_q, weights, norm_w)
    assert actual.shape == (streams, tokens, WIDTH)
    assert actual.dtype == torch.bfloat16
    _assert_close(actual, expected)


@pytest.mark.parametrize("tokens", TOKENS)
def test_loop_large_matches_unfused_chain(tokens):
    _run_case(
        tokens,
        n_blocks=2,
        streams=3,
        dest_queries=3,
        shared_norm=False,
        addend=False,
    )


@pytest.mark.parametrize("n_blocks", [1, 3, 4])
@pytest.mark.parametrize("addend", [False, True])
def test_loop_large_block_and_addend_shapes(n_blocks, addend):
    _run_case(
        LOOP_LARGE_CHUNK + 1,
        n_blocks=n_blocks,
        streams=3,
        dest_queries=3,
        shared_norm=False,
        addend=addend,
    )


def test_loop_large_local_attn_replicates_one_dest_query():
    _run_case(
        96,
        n_blocks=2,
        streams=3,
        dest_queries=1,
        shared_norm=True,
        addend=False,
    )


def test_loop_large_mlp_single_stream_with_addend():
    _run_case(
        80,
        n_blocks=3,
        streams=1,
        dest_queries=1,
        shared_norm=True,
        addend=True,
    )


def test_loop_large_rejects_verify_sized_batches():
    tokens = NORM_CTRL_LOOP_MAX_TOKENS
    blocks = [_rand_bf16(tokens, WIDTH)]
    partial = _rand_bf16(tokens, WIDTH)
    prev = (_rand_bf16(tokens, WIDTH), _rand_bf16(tokens, WIDTH))
    dest_q = torch.randn(3, WIDTH, device="cuda", dtype=torch.float32)
    cross_q = torch.randn(3, WIDTH, device="cuda", dtype=torch.float32)
    weights = _weights(3)
    norm_w = _rand_bf16(3, WIDTH)
    assert not can_use_loop_large_sm120(
        blocks,
        partial,
        prev,
        dest_q,
        cross_q,
        weights,
        norm_w,
        RANK,
        normalize_values=True,
    )


def test_loop_large_rejects_wrong_dtype_and_width():
    tokens = 64
    blocks = [_rand_bf16(tokens, WIDTH)]
    partial = _rand_bf16(tokens, WIDTH)
    prev = (_rand_bf16(tokens, WIDTH), _rand_bf16(tokens, WIDTH))
    dest_q = torch.randn(3, WIDTH, device="cuda", dtype=torch.float32)
    cross_q = torch.randn(3, WIDTH, device="cuda", dtype=torch.float32)
    weights = _weights(3)
    norm_w = _rand_bf16(3, WIDTH)
    assert not can_use_loop_large_sm120(
        blocks,
        partial.float(),
        prev,
        dest_q,
        cross_q,
        weights,
        norm_w,
        RANK,
        normalize_values=True,
    )
    wide = _rand_bf16(tokens, WIDTH + 8)
    assert not can_use_loop_large_sm120(
        [wide],
        wide,
        (wide, wide),
        dest_q,
        cross_q,
        weights,
        norm_w,
        RANK,
        normalize_values=True,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
