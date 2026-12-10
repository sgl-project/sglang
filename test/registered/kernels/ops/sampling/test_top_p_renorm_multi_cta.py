"""The multi-CTA AIR top-p renorm must reproduce FlashInfer's
``top_p_renorm_probs(is_deterministic=True)`` bit for bit: the split apply step keeps
the one-CTA kernel's per-thread partial sums and block reduction, so any change to its
summation order, threshold test or flush-to-zero behavior shows up as differing bits."""

import functools
import sys

import pytest
import torch
from flashinfer.sampling import top_p_renorm_probs

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.sampling.top_p_renorm_multi_cta import (
    _jit_module,
    air_top_p_renorm_multi_cta,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# A GLM-5-class vocabulary: 4-float aligned rows, 152 stripes of 1024.
VOCAB = 154_880
# MTP verify rows: requests x 7 draft tokens.
ROWS = [7, 14, 28, 56, 84, 112]


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(
        functools.partial(_jit_module, vec_size, True) for vec_size in (4, 2, 1)
    )


def _probs(rows: int, vocab: int, kind: str, seed: int) -> torch.Tensor:
    """Softmax rows. "dense": unit-scale logits, mass spread over most of the vocabulary.
    "peaked": a per-row logit scale up to 24, so top-p keeps a few tokens and the tail
    holds subnormals and zeros, which the fast-math build flushes."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, vocab, device="cuda", generator=gen)
    if kind == "peaked":
        scale = torch.exp(
            torch.empty(rows, 1, device="cuda").uniform_(0.0, 3.2, generator=gen)
        )
        logits = logits * scale
    return torch.softmax(logits, dim=-1)


def _assert_bitwise(probs: torch.Tensor, top_p) -> None:
    expected = top_p_renorm_probs(probs, top_p, is_deterministic=True)
    actual = air_top_p_renorm_multi_cta(probs, top_p, deterministic=True)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("kind", ["dense", "peaked"])
@pytest.mark.parametrize("top_p", [0.95, 0.5, 1.0])
def test_matches_flashinfer(rows, kind, top_p):
    probs = _probs(rows, VOCAB, kind, seed=rows)
    _assert_bitwise(probs, torch.full((rows,), top_p, device="cuda"))


@pytest.mark.parametrize("rows", [7, 112])
def test_per_row_and_scalar_top_p(rows):
    """Per-row thresholds go through the top_p array; a Python float through a filled one."""
    probs = _probs(rows, VOCAB, "peaked", seed=rows + 1)
    per_row = torch.tensor([0.95, 0.5, 1.0, 0.8, 0.3, 0.99, 0.7], device="cuda")
    _assert_bitwise(probs, per_row.repeat(rows // 7))
    _assert_bitwise(probs, 0.95)


@pytest.mark.parametrize(
    "vocab",
    [154_882, 154_881, 2048],
    ids=["two-float-loads", "one-float-loads", "smallest-air-vocab"],
)
def test_vocab_widths(vocab):
    probs = _probs(14, vocab, "peaked", seed=vocab)
    _assert_bitwise(probs, torch.full((14,), 0.95, device="cuda"))


def test_unaligned_rows():
    """Rows starting 4 B past a 16 B boundary take the scalar-load path."""
    rows = 7
    storage = torch.empty(rows * VOCAB + 1, device="cuda")
    probs = storage[1:].view(rows, VOCAB)
    probs.copy_(_probs(rows, VOCAB, "dense", seed=3))
    _assert_bitwise(probs, torch.full((rows,), 0.95, device="cuda"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
