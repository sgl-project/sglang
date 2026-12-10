import sys

import pytest
import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling.argmax_jit import argmax, can_argmax
from sglang.kernels.ops.sampling.argmax_pairs import (
    local_argmax_pair,
    merge_argmax_pairs,
)
from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _reference(logits: torch.Tensor) -> torch.Tensor:
    # numpy's argmax is defined to return the first maximum, which is the
    # tie-break the kernel promises; torch.argmax only documents it loosely.
    return torch.from_numpy(logits.float().cpu().numpy().argmax(axis=1)).to(torch.int32)


def _check(logits: torch.Tensor, **kwargs) -> None:
    got = argmax(logits, **kwargs)
    assert got.dtype == kwargs.get("index_dtype", torch.int32)
    torch.testing.assert_close(got.cpu().to(torch.int32), _reference(logits))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batch_size,vocab_size", [(1, 262144), (17, 32000)])
def test_argmax_index_dtype(index_dtype, batch_size, vocab_size) -> None:
    """int64 indices, for callers matching torch.argmax's return type."""
    logits = torch.randn(batch_size, vocab_size, dtype=torch.float32, device="cuda")
    _check(logits, index_dtype=index_dtype)
    out = torch.empty(batch_size, dtype=index_dtype, device="cuda")
    assert argmax(logits, out=out) is out
    torch.testing.assert_close(out.cpu().to(torch.int32), _reference(logits))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch_size", [1, 3, 32, 257])
@pytest.mark.parametrize("vocab_size", [32, 1024, 32000, 128256])
def test_argmax_correctness(dtype, batch_size, vocab_size) -> None:
    _check(torch.randn(batch_size, vocab_size, dtype=dtype, device="cuda"))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("batch_size,vocab_size", [(1, 262144), (2, 262144)])
def test_argmax_multi_split(dtype, batch_size, vocab_size) -> None:
    """A tall, narrow batch splits each row across blocks and takes the atomic path."""
    _check(torch.randn(batch_size, vocab_size, dtype=dtype, device="cuda"))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vocab_size,padded", [(1024, 2048), (128256, 151936)])
def test_argmax_padded_rows(dtype, vocab_size, padded) -> None:
    """Rows are read at `stride(0)`, which a padded buffer makes wider than `vocab_size`.

    Deriving the row offset from the width instead reads every row but the first
    from the wrong place, and only a stride > width catches it.
    """
    full = torch.randn(17, padded, dtype=dtype, device="cuda")
    _check(full[:, :vocab_size])


@pytest.mark.parametrize("dtype", DTYPES)
def test_argmax_ties_take_lowest_index(dtype) -> None:
    logits = torch.zeros(4, 4096, dtype=dtype, device="cuda")
    logits[:, 100:200] = 1.0
    got = argmax(logits)
    assert torch.all(got == 100)


@pytest.mark.parametrize("dtype", DTYPES)
def test_argmax_signed_zero_ties_across_splits(dtype) -> None:
    # -0.0 and +0.0 tie; the row is long enough to be split across CTAs.
    logits = torch.full((1, 262144), -1.0, dtype=dtype, device="cuda")
    logits[0, 0] = -0.0
    logits[0, 131072] = 0.0
    _check(logits)


def test_argmax_misaligned_view_falls_back() -> None:
    # Row stride and vocab size are vector multiples, but the base address is not.
    logits = torch.randn(2, 1032, device="cuda")[:, 1:1025]
    assert not can_argmax(logits)
    got = sampling_argmax(logits)
    torch.testing.assert_close(got.cpu().to(torch.int32), _reference(logits))


@pytest.mark.parametrize("dtype", DTYPES)
def test_argmax_all_equal(dtype) -> None:
    got = argmax(torch.full((8, 8192), -2.5, dtype=dtype, device="cuda"))
    assert torch.all(got == 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_argmax_masked_rows(dtype) -> None:
    """Grammar masking drives whole rows to -inf; the one live token must win."""
    logits = torch.full((6, 65536), float("-inf"), dtype=dtype, device="cuda")
    live = torch.arange(6, device="cuda") * 9001 + 5
    logits[torch.arange(6, device="cuda"), live] = 1.0
    torch.testing.assert_close(argmax(logits).cpu(), live.to(torch.int32).cpu())


@pytest.mark.parametrize("dtype", DTYPES)
def test_argmax_all_neg_inf(dtype) -> None:
    got = argmax(torch.full((4, 4096), float("-inf"), dtype=dtype, device="cuda"))
    assert torch.all(got == 0)


def test_argmax_repeated_calls_reuse_workspace() -> None:
    """The finalize kernel must hand each slot back zeroed, or call N+1 sees stale maxima."""
    for _ in range(8):
        _check(torch.randn(2, 262144, dtype=torch.bfloat16, device="cuda"))


def test_argmax_out_param() -> None:
    logits = torch.randn(64, 32000, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(64, dtype=torch.int32, device="cuda")
    assert argmax(logits, out=out) is out
    torch.testing.assert_close(out.cpu(), _reference(logits))


def test_argmax_explicit_workspace() -> None:
    logits = torch.randn(2, 262144, dtype=torch.bfloat16, device="cuda")
    # Zeroed int64 slots, one per row; the kernel hands every slot back zeroed.
    workspace = torch.zeros(2, dtype=torch.int64, device=logits.device)
    for _ in range(3):
        _check(logits, workspace=workspace)
    assert torch.all(workspace == 0)


def _edge_rows(vocab: int) -> torch.Tensor:
    torch.manual_seed(168)
    logits = torch.randn((10, vocab), device="cuda", dtype=torch.bfloat16)
    logits[0].fill_(1)
    logits[1].fill_(-float("inf"))
    logits[2, [0, vocab - 1]] = float("inf")
    logits[3, [1, vocab - 1]] = float("nan")
    logits[4].fill_(float("nan"))
    logits[5].fill_(-float("inf"))
    logits[5, -1] = float("nan")
    logits[6].fill_(-1e30)
    logits[6, -1] = float("nan")
    logits[7].fill_(0)
    logits[7, 0] = 1
    logits[7, -1] = torch.nextafter(logits.new_tensor(1), logits.new_tensor(2))
    return logits


@pytest.mark.parametrize("draft_nan_sentinel", [False, True])
@pytest.mark.parametrize("vocab", [3, 32773])
def test_argmax_pairs_over_four_shards(vocab, draft_nan_sentinel) -> None:
    """Merged shard pairs equal torch.argmax, or draft_topk1_postprocess with the
    sentinel, on ties, +-inf and NaN rows; a shard with no valid column never wins."""
    logits = _edge_rows(vocab)
    if draft_nan_sentinel:
        _, expected = draft_topk1_postprocess(
            logits, torch.zeros(10, device="cuda", dtype=torch.int64)
        )
    else:
        expected = torch.argmax(logits, -1, keepdim=True)
    width = (vocab + 3) // 4
    pairs = []
    for rank in range(4):
        start, end = min(rank * width, vocab), min((rank + 1) * width, vocab)
        # Columns past the valid ones hold NaN, which the mask must skip.
        padded = torch.full((10, width + 3), float("nan"), device="cuda")
        padded[:, : end - start] = logits[:, start:end]
        pairs.append(local_argmax_pair(padded, start, end - start, draft_nan_sentinel))
    actual = merge_argmax_pairs(torch.stack(pairs))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    empty = torch.stack(
        [local_argmax_pair(logits[:0], draft_nan_sentinel=draft_nan_sentinel)] * 4
    )
    assert tuple(merge_argmax_pairs(empty).shape) == (0, 1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
