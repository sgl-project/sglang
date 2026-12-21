import pytest
import torch

from sglang.kernels.ops.attention.fast_topk import fast_topk
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _check_topk_values(score, lengths, indices, topk, row_starts):
    """fast_topk leaves order and tie-breaking unspecified,
    so compare the sorted top-k values rather than index sets."""
    for b in range(score.shape[0]):
        start = int(row_starts[b]) if row_starts is not None else 0
        length = int(lengths[b])
        section = score[b, start : start + length]
        row = indices[b]
        if length <= topk:
            # naive path: identity indices, then -1 fill
            assert torch.equal(
                row[:length].cpu(), torch.arange(length, dtype=torch.int32)
            )
            assert (row[length:] == -1).all()
            continue
        assert (row >= 0).all(), "long rows must fill every slot"
        picked = section[row.long()]
        expected = torch.topk(section, topk).values
        assert torch.equal(
            picked.sort(descending=True).values, expected.sort(descending=True).values
        ), f"row {b}: top-{topk} value multiset mismatch"


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize(
    "batch,length",
    [
        (1, 4096),
        (7, 3000),
        (33, 32768),
        (128, 2050),
    ],
)
def test_fast_topk_long_rows(topk, batch, length):
    torch.manual_seed(0)
    score = torch.randn(batch, length, dtype=torch.float32, device="cuda")
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")

    indices = fast_topk(score, lengths, topk)
    _check_topk_values(score, lengths, indices, topk, None)


@pytest.mark.parametrize("topk", [512, 2048])
def test_fast_topk_short_and_mixed_rows(topk):
    torch.manual_seed(0)
    max_len = topk + 128
    batch = 8
    score = torch.randn(batch, max_len, dtype=torch.float32, device="cuda")
    # rows shorter than k (naive path), exactly k, and longer than k
    lens = [1, topk // 3, topk - 1, topk, topk + 1, topk + 7, 17, max_len]
    lengths = torch.tensor(lens[:batch], dtype=torch.int32, device="cuda")

    indices = fast_topk(score, lengths, topk)
    _check_topk_values(score, lengths, indices, topk, None)


@pytest.mark.parametrize("topk", [512, 2048])
def test_fast_topk_ragged_with_row_starts(topk):
    torch.manual_seed(0)
    batch, width = 16, 8192
    score = torch.randn(batch, width, dtype=torch.float32, device="cuda")
    row_starts = torch.randint(0, 2048, (batch,), dtype=torch.int32, device="cuda")
    lengths = torch.randint(1, 2048, (batch,), dtype=torch.int32, device="cuda")
    lengths = torch.minimum(lengths, width - row_starts).to(torch.int32)
    # ensure some rows are longer than k
    lengths[0] = min(width - int(row_starts[0]), topk + 100)

    indices = fast_topk(score, lengths, topk, row_starts=row_starts)
    _check_topk_values(score, lengths, indices, topk, row_starts)


@pytest.mark.parametrize("topk", [512, 2048])
def test_fast_topk_row_stride(topk):
    torch.manual_seed(0)
    batch, length = 8, 4096
    base = torch.randn(batch, 2 * length, dtype=torch.float32, device="cuda")
    score = base[:, :length]  # stride(0) == 2*length, stride(1) == 1
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")

    indices = fast_topk(score, lengths, topk)
    _check_topk_values(score, lengths, indices, topk, None)


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize(
    "fill",
    [
        "binary",  # only 0s and 1s: extreme duplication at the threshold bin
        "few_levels",  # a handful of distinct levels incl. negatives
        "constant",  # whole rows of one value
    ],
)
def test_fast_topk_duplicate_heavy(topk, fill):
    torch.manual_seed(0)
    batch, length = 16, 8192
    if fill == "binary":
        score = torch.randint(0, 2, (batch, length), dtype=torch.float32, device="cuda")
    elif fill == "few_levels":
        levels = torch.tensor([-5.0, -1.0, 0.0, 0.5, 2.0], device="cuda")
        score = levels[torch.randint(0, 5, (batch, length), device="cuda")]
    else:
        score = torch.full((batch, length), 3.25, dtype=torch.float32, device="cuda")
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")

    indices = fast_topk(score, lengths, topk)
    _check_topk_values(score, lengths, indices, topk, None)


@pytest.mark.parametrize("topk", [512, 2048])
def test_fast_topk_negative_and_zero(topk):
    torch.manual_seed(0)
    batch, length = 8, 16384
    score = torch.randn(batch, length, dtype=torch.float32, device="cuda") * 100
    score[:, : length // 3] = 0.0  # long zero prefix
    score[:, length // 3 : length // 2] = -1e30  # very negative block
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")

    indices = fast_topk(score, lengths, topk)
    _check_topk_values(score, lengths, indices, topk, None)


def _reference_topk(score, lengths, topk, row_starts):
    """Top-k indices in ascending order, ties at the k-th value broken toward lower indices."""
    out = torch.full((score.shape[0], topk), -1, dtype=torch.int32)
    for b in range(score.shape[0]):
        start, length = int(row_starts[b]), int(lengths[b])
        section = score[b, start : start + length].cpu()
        if length <= topk:
            out[b, :length] = torch.arange(length, dtype=torch.int32)
            continue
        order = torch.sort(section, descending=True, stable=True).indices[:topk]
        out[b] = order.sort().values.to(torch.int32)
    return out


@pytest.mark.parametrize("topk", [512, 2048])
def test_fast_topk_deterministic_ties(topk):
    """Exact ties at the k-th value must resolve the same way on every launch;
    the sparse attention consumers accumulate in index order."""
    torch.manual_seed(0)
    batch, width = 64, 4 * topk
    # Few distinct levels put many exact ties at the threshold without overflowing
    # the 4096-entry candidate buffer of the threshold bin.
    score = torch.randint(0, 64, (batch, width), device="cuda").float() / 8
    row_starts = torch.randint(0, topk, (batch,), dtype=torch.int32, device="cuda")
    lengths = (width - row_starts).to(torch.int32)
    lengths[:4] = torch.tensor([topk - 3, topk, topk + 1, topk + 64], dtype=torch.int32)

    expected = _reference_topk(score, lengths, topk, row_starts)
    for _ in range(10):
        indices = fast_topk(
            score, lengths, topk, row_starts=row_starts, deterministic=True
        )
        assert torch.equal(indices.cpu(), expected)


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("fill", ["distinct", "tied"])
def test_fast_topk_threshold_bin_overflow(topk, fill):
    """More than 4096 entries in the threshold's coarse (fp16) bin must still give
    the exact top-k, with ties at the k-th value broken toward lower indices."""
    torch.manual_seed(0)
    batch, width = 8, 16384
    # Every value lies in [1, 1.25), a single coarse bin.
    if fill == "distinct":
        score = 1.0 + torch.rand(batch, width, device="cuda") * 0.2
    else:
        score = 1.0 + torch.randint(0, 64, (batch, width), device="cuda").float() / 512
    row_starts = torch.zeros(batch, dtype=torch.int32, device="cuda")
    lengths = torch.full((batch,), width, dtype=torch.int32, device="cuda")
    lengths[1] = 4097 + topk

    expected = _reference_topk(score, lengths, topk, row_starts)
    for _ in range(5):
        indices = fast_topk(
            score, lengths, topk, row_starts=row_starts, deterministic=True
        )
        assert torch.equal(indices.cpu(), expected)


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("fill", ["distinct", "tied", "overflow"])
@pytest.mark.parametrize("length", [32769, 65537, 131072])
def test_fast_topk_rows_past_the_bitmap(topk, fill, length):
    """Rows longer than the 32768-entry bitmap re-read the input tile by tile: the
    selection and the tie order must stay exact across tiles."""
    torch.manual_seed(length + topk)
    batch = 4
    if fill == "distinct":
        score = torch.randn(batch, length, device="cuda")
    elif fill == "tied":
        score = torch.randint(0, 64, (batch, length), device="cuda").float() / 8
    else:  # more than 4096 entries in the threshold's coarse bin
        score = 1.0 + torch.randint(0, 64, (batch, length), device="cuda").float() / 512
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    lengths[1] = 32768 + 1
    row_starts = torch.zeros(batch, dtype=torch.int32, device="cuda")
    expected = _reference_topk(score, lengths, topk, row_starts)
    for _ in range(3):
        indices = fast_topk(score, lengths, topk, deterministic=True)
        assert torch.equal(indices.cpu(), expected)


def _flashinfer_deterministic_topk(score, lengths, topk, row_starts):
    flashinfer = pytest.importorskip("flashinfer")
    return flashinfer.top_k_ragged_transform(
        score,
        torch.zeros_like(row_starts),
        lengths,
        topk,
        deterministic=True,
        tie_break=flashinfer.TopKTieBreak.SMALL,
        dsa_graph_safe=True,
        row_starts=row_starts,
    )


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("fill", ["distinct", "tied", "signed_zeros", "overflow"])
def test_fast_topk_deterministic_matches_flashinfer(topk, fill):
    """Batch-invariant QSA swaps FlashInfer's deterministic top-k (lowest-index ties)
    for deterministic=True, so the indices and their order must be identical."""
    torch.manual_seed(topk)
    lens = [0, 1, topk - 1, topk, topk + 1, 3000, 4097 + topk, 8192, 32769, 65536]
    width = max(lens) + topk
    if fill == "distinct":
        score = torch.randn(len(lens), width, device="cuda")
    elif fill == "tied":
        score = torch.randint(0, 64, (len(lens), width), device="cuda").float() / 8
    elif fill == "signed_zeros":  # +0.0 ranks above -0.0
        signs = torch.randint(0, 2, (len(lens), width), device="cuda") * 2 - 1
        score = torch.zeros(len(lens), width, device="cuda") * signs
    else:  # more than 4096 entries in the threshold's coarse bin
        score = (
            1.0 + torch.randint(0, 64, (len(lens), width), device="cuda").float() / 512
        )
    row_starts = torch.randint(0, topk, (len(lens),), dtype=torch.int32, device="cuda")
    lengths = torch.tensor(lens, dtype=torch.int32, device="cuda")

    expected = _flashinfer_deterministic_topk(score, lengths, topk, row_starts)
    for _ in range(3):
        indices = fast_topk(
            score, lengths, topk, row_starts=row_starts, deterministic=True
        )
        assert torch.equal(indices, expected)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
