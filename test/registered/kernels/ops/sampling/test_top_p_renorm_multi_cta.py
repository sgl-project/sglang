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
    applies,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# test_applies and test_cuda_graph_replay run only on SM 10.x
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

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


_SM10 = torch.cuda.get_device_capability()[0] == 10


@pytest.mark.skipif(not _SM10, reason="the split apply step is gated to SM 10.x")
def test_applies():
    """Taken on fp32 rows from 128000 entries up whose partial-sum slice fits in shared
    memory; FlashInfer's one-CTA apply step everywhere else."""
    probs = _probs(7, VOCAB, "dense", seed=5)
    assert applies(probs)
    assert applies(_probs(7, 128_000, "dense", seed=5))
    assert not applies(_probs(7, 127_999, "dense", seed=5))
    assert not applies(_probs(7, 32_000, "dense", seed=5))
    assert not applies(probs.to(torch.bfloat16))
    # 1024 stripes x 64 floats = 256 KiB of shared memory per partial-sum CTA
    assert not applies(_probs(1, 1 << 20, "dense", seed=5))


@pytest.mark.skipif(not _SM10, reason="the split apply step is gated to SM 10.x")
def test_cuda_graph_replay():
    """As in the EAGLE post-verify graphs: an eager round builds the kernels, then a
    thread-local capture into a shared pool (the workspace is a pool temporary), whose
    replays renormalize new rows in the captured buffers bit for bit."""
    rows = 28
    probs = _probs(rows, VOCAB, "peaked", seed=11)
    top_p = torch.full((rows,), 0.9, device="cuda")
    air_top_p_renorm_multi_cta(probs, top_p, deterministic=True)
    pool = torch.cuda.graph_pool_handle()
    graphs, outputs = [], []
    # two graphs in one pool, the second captured over the first's freed temporaries
    for _ in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, capture_error_mode="thread_local"):
            assert applies(probs)
            outputs.append(air_top_p_renorm_multi_cta(probs, top_p, deterministic=True))
        graphs.append(graph)
    for seed, kind in ((12, "dense"), (13, "peaked"), (14, "peaked")):
        probs.copy_(_probs(rows, VOCAB, kind, seed=seed))
        top_p.uniform_(0.3, 1.0)
        expected = top_p_renorm_probs(probs, top_p, is_deterministic=True)
        for graph, out in zip(graphs, outputs):
            out.zero_()
            graph.replay()
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
