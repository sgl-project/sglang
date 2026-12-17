"""Regression tests for the PyTorch and UNO top-p cutoffs."""

import sys
from inspect import unwrap

import pytest
import torch

from sglang.srt.layers.sampler import (
    top_k_top_p_min_p_filter_sorted_probs_torch,
    top_p_normalize_probs_torch,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=3, stage="base-b", runner_config="1-gpu-small")

_EPSILON = 2.0**-25


def _filter_sorted(probs, top_ps, *, min_ps=None):
    filtered = probs.clone()
    top_ks = torch.full((probs.shape[0],), max(1, probs.shape[1]), dtype=torch.int32)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        filtered,
        top_ks,
        top_ps,
        torch.zeros_like(top_ps) if min_ps is None else min_ps,
        need_min_p_sampling=min_ps is not None,
    )
    return filtered


@pytest.mark.parametrize(
    "weights, top_p, kept",
    [
        pytest.param((0.5, 0.375, 0.125), 0.5, 1, id="exact-cutoff"),
        # Naive (cdf - p) >= top_p rounds up to the cutoff and drops rank 1.
        pytest.param(
            (3 / 8, 3 / 8 - _EPSILON, 1 / 4 + _EPSILON),
            3 / 8 + _EPSILON,
            2,
            id="subtraction-rounds-up",
        ),
        # Reconstructing the previous CDF as cdf - p rounds below the cutoff.
        pytest.param(
            (1 / 2, 1 / 4 + _EPSILON, 1 / 4 - _EPSILON),
            1 / 2,
            1,
            id="subtraction-rounds-down",
        ),
        pytest.param((0.625, 0.375, 2.0**-27), 1.0, 3, id="disabled-keeps-tiny-tail"),
    ],
)
def test_torch_top_p_support(weights, top_p, kept):
    probs = torch.tensor([weights], dtype=torch.float32)
    top_ps = torch.tensor([top_p], dtype=torch.float32)
    expected = probs.clone()
    expected[:, kept:] = 0

    torch.testing.assert_close(_filter_sorted(probs, top_ps), expected, rtol=0, atol=0)

    # The standalone normalizer must scatter back to the original token order.
    order = [2, 0, 1]
    normalized = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(
        top_p_normalize_probs_torch(probs[:, order], top_ps),
        normalized[:, order],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("width", [0, 1])
def test_torch_top_p_narrow_support(width):
    probs = torch.ones((2, width), dtype=torch.float32)
    top_ps = torch.tensor([0.5, 1.0], dtype=torch.float32)
    # Exercise min-p too: it must not index column zero of an empty support.
    filtered = _filter_sorted(probs, top_ps, min_ps=torch.full_like(top_ps, 0.5))
    torch.testing.assert_close(filtered, probs, rtol=0, atol=0)
    torch.testing.assert_close(
        top_p_normalize_probs_torch(probs, top_ps), probs, rtol=0, atol=0
    )


@pytest.fixture
def uno(monkeypatch):
    # UNO imports FlashInfer, but the compact renormalizer only needs PyTorch.
    pytest.importorskip("flashinfer")
    from sglang.srt.speculative import uno_utils

    # Exercise the adjustment math without starting the compiler for these rows.
    adjust = unwrap(uno_utils._adjust_top_p_for_top_k)
    monkeypatch.setattr(uno_utils, "_adjust_top_p_for_top_k", adjust)
    return uno_utils


def test_uno_sparse_top_p_at_adjusted_cutoff(uno):
    logits = torch.zeros((1, 4), dtype=torch.float32)
    # Two out of four tokens survive top-k. The global cutoff of 1/4 becomes
    # 1/2 on the normalized support, exactly the first token's probability.
    probs = uno._normalize_sparse_topk_probs(
        logits[:, :3],
        logits,
        logits.new_ones((1, 1)),
        torch.tensor([[True, True, False]]),
        logits.new_tensor([[0.25]]),
    )
    expected = logits.new_tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(probs, expected, rtol=0, atol=0)


def test_uno_sparse_top_p_disabled_by_either_cutoff(uno, monkeypatch):
    below_one = 1.0 - 2.0**-24
    logits = torch.tensor([[0.0, 0.0, -24.0, -25.0]], dtype=torch.float32).expand(3, -1)
    args = (
        logits[:, :3],
        logits,
        logits.new_ones((3, 1)),
        torch.ones((3, 3), dtype=torch.bool),
    )
    top_ps = logits.new_tensor([[1.0], [below_one], [below_one]])
    adjusted_top_ps = logits.new_tensor([[below_one], [1.0], [below_one]])
    # Isolate the two cutoff guards from platform-specific adjustment rounding.
    monkeypatch.setattr(uno, "_adjust_top_p_for_top_k", lambda *_: adjusted_top_ps)
    unfiltered = uno._normalize_sparse_topk_probs(*args, top_ps=None)
    assert torch.all(unfiltered[:, -1] > 0)

    # Exercise both the lazy adjustment path and the precomputed adjusted_top_ps path.
    for precomputed in (None, adjusted_top_ps):
        probs = uno._normalize_sparse_topk_probs(
            *args, top_ps=top_ps, adjusted_top_ps=precomputed
        )
        torch.testing.assert_close(probs[:2], unfiltered[:2], rtol=0, atol=0)
        torch.testing.assert_close(
            probs[2], logits.new_tensor([0.5, 0.5, 0.0]), rtol=0, atol=0
        )


@pytest.mark.parametrize("width", [0, 1])
def test_uno_sparse_top_p_narrow_support(uno, width):
    logits = torch.zeros((1, 3), dtype=torch.float32)
    probs = uno._normalize_sparse_topk_probs(
        logits[:, :width],
        logits,
        logits.new_ones((1, 1)),
        torch.ones((1, width), dtype=torch.bool),
        logits.new_tensor([[0.25]]),
    )
    torch.testing.assert_close(probs, logits.new_ones((1, width)), rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
