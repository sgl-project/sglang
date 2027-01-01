"""torch.compile launches causal_conv1d_update on the views KDA, GDN and Mamba pass.

The compiled step must write the real conv-state pool and conv-window scratch in place
and return the output layout its callers view, exactly as eager does.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

BATCH, DRAFT, DIM, WIDTH, SLOTS = 2, 4, 256, 4, 9


@pytest.fixture
def conv():
    torch.manual_seed(0)
    return {
        "weight": torch.randn(DIM, WIDTH, device="cuda", dtype=torch.bfloat16),
        "bias": torch.randn(DIM, device="cuda", dtype=torch.bfloat16),
        "indices": torch.tensor([3, 7], device="cuda", dtype=torch.int32),
    }


def _randn(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _assert_compiled_matches_eager(step, *buffers):
    expected = [b.clone() for b in buffers]
    expected_out = step(*expected)
    torch._dynamo.reset()
    out = torch.compile(step, fullgraph=True)(*buffers)
    torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
    for actual, want in zip(buffers, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)


def test_kda_decode_writes_the_conv_state_pool(conv):
    x = _randn(BATCH, DIM)
    pool = _randn(SLOTS, WIDTH - 1, DIM)

    def step(pool):
        return causal_conv1d_update(
            x,
            pool.transpose(-1, -2),
            conv["weight"],
            conv["bias"],
            "silu",
            conv_state_indices=conv["indices"],
        )

    _assert_compiled_matches_eager(step, pool)


def test_kda_decode_reads_a_projection_slice_with_an_unbacked_token_count(conv):
    """Whether the decode input, a slice of a wider projection, is contiguous
    depends on the token count, which capture leaves unbacked."""
    projection = _randn(BATCH, DIM + 64)
    torch._dynamo.decorators.mark_unbacked(projection, 0)
    pool = _randn(SLOTS, WIDTH - 1, DIM)

    def step(projection, pool):
        return causal_conv1d_update(
            projection[:, :DIM],
            pool.transpose(-1, -2),
            conv["weight"],
            conv["bias"],
            "silu",
            conv_state_indices=conv["indices"],
        )

    _assert_compiled_matches_eager(step, projection, pool)


def test_gdn_verify_output_is_viewed_as_tokens(conv):
    mixed_qkv = _randn(BATCH * DRAFT, DIM)
    pool = _randn(SLOTS, DIM, WIDTH - 1)
    window = _randn(SLOTS, DRAFT, DIM, WIDTH - 1)

    def step(pool, window):
        out = causal_conv1d_update(
            mixed_qkv.view(BATCH, DRAFT, DIM).transpose(1, 2),
            pool,
            conv["weight"],
            conv["bias"],
            "silu",
            conv_state_indices=conv["indices"],
            intermediate_conv_window=window,
            intermediate_state_indices=conv["indices"],
        )
        return out.transpose(1, 2).view(BATCH * DRAFT, DIM)

    _assert_compiled_matches_eager(step, pool, window)


def test_mamba2_verify_slice_output_is_viewed_as_tokens(conv):
    """Mamba2 splits the conv channels out of a wider projection."""
    projection = _randn(BATCH * DRAFT, DIM + 64)
    pool = _randn(SLOTS, DIM, WIDTH - 1)
    window = _randn(SLOTS, DRAFT, DIM, WIDTH - 1)

    def step(pool, window):
        channels = projection[:, 32 : 32 + DIM]
        out = causal_conv1d_update(
            channels.view(BATCH, DRAFT, DIM).transpose(1, 2),
            pool,
            conv["weight"],
            conv["bias"],
            "silu",
            conv_state_indices=conv["indices"],
            intermediate_conv_window=window,
            intermediate_state_indices=conv["indices"],
        )
        return out.transpose(1, 2).view(BATCH * DRAFT, DIM)

    _assert_compiled_matches_eager(step, pool, window)


def test_kda_verify_writes_the_conv_window_scratch(conv):
    mixed_qkv = _randn(BATCH, DRAFT, DIM)
    pool = _randn(SLOTS, WIDTH - 1, DIM)
    window = _randn(SLOTS, DRAFT, WIDTH - 1, DIM)

    def step(pool, window):
        out = causal_conv1d_update(
            mixed_qkv.transpose(1, 2),
            pool.transpose(-1, -2),
            conv["weight"],
            conv["bias"],
            "silu",
            conv_state_indices=conv["indices"],
            intermediate_conv_window=window.transpose(-1, -2),
            intermediate_state_indices=conv["indices"],
        )
        return out.transpose(1, 2).reshape(BATCH * DRAFT, DIM)

    _assert_compiled_matches_eager(step, pool, window)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
