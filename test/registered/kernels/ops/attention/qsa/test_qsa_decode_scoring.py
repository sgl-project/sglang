"""SM100 test of the tcgen05 QSA decode index-scoring kernel."""

import math
import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEAD_DIM = 128
NUM_Q_HEADS = 4
RATIO = 4


def _e4m3_codes(shape, device, generator):
    """Every finite e4m3 code (the NaN codes 0x7f / 0xff excluded), uniformly."""
    codes = torch.randint(0, 254, shape, device=device, generator=generator)
    return (codes + (codes >= 127).int()).to(torch.uint8).view(torch.float8_e4m3fn)


@pytest.mark.parametrize(
    "requests, rows_per_request",
    [(24, 1), (24, 2), (24, 3), (24, 4), (700, 1), (700, 4)],
)
def test_cuda_decode_scoring_equals_tilelang(requests, rows_per_request, monkeypatch):
    """The tcgen05 scorer writes TileLang's fp32 logits bit for bit on every scored
    position and nothing elsewhere, through ``qsa_mqa_decode`` and through a direct
    launch that ends mid-request."""
    from sglang.kernels.ops.attention import qsa_index_score
    from sglang.kernels.ops.attention.qsa_index_score import qsa_index_score_decode
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.qsa import mqa
    from sglang.srt.utils.device import is_sm100_supported

    if not mqa.HAS_TILELANG or not is_sm100_supported():
        pytest.skip("needs TileLang and an SM100 GPU")
    calls = []
    monkeypatch.setattr(
        qsa_index_score,
        "qsa_index_score_decode",
        lambda *a, **k: calls.append(1) or qsa_index_score_decode(*a, **k),
    )
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(29)
    torch.manual_seed(29)
    max_pages, page_size, pool = 4096, 16, 3000
    max_model_len = max_pages * page_size
    # Few long requests, or over 32 groups and 640 rows of short ones (the kernel's
    # chunked group scan and its row loops).
    low, high = (4 * 600, 4 * 12000) if requests <= 32 else (4 * 16, 4 * 600)
    base = torch.randint(low, high, (requests,))
    # Empty rows, lengths around min_scored_len, both sides of a tile edge, and a long
    # tail up to a full page table: over 8 tiles per SM, so each CTA's stage ring wraps.
    base[:9] = torch.tensor(
        [0, 300, 2048, 2051, 4 * 2048 + 5, 4 * 2176 - 9, 4 * 20000, 4 * 40000]
        + [4 * max_model_len - 4]
    )
    seq_lens = (base[:, None] + torch.arange(1, rows_per_request + 1)).reshape(-1)
    lens = (seq_lens // RATIO).to(device=device, dtype=torch.int32)
    rows = lens.numel()
    page_table = torch.randint(
        0, pool, (requests, max_pages), device=device, dtype=torch.int32
    ).repeat_interleave(rows_per_request, dim=0)
    keys = _e4m3_codes((pool, page_size, 1, HEAD_DIM), device, gen)
    keys[: pool // 3] = (
        (
            torch.randn(pool // 3, page_size, 1, HEAD_DIM, device=device, generator=gen)
            * 64
        )
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    tiny = (
        torch.rand(keys[pool // 3 : 2 * pool // 3].shape, device=device, generator=gen)
        < 0.9
    )
    keys[pool // 3 : 2 * pool // 3] = torch.where(
        tiny,
        torch.randn(tiny.shape, device=device, generator=gen) * 2.0**-8,
        torch.randn(tiny.shape, device=device, generator=gen) * 200,
    ).to(torch.float8_e4m3fn)
    q = torch.zeros(rows, 8, HEAD_DIM, device=device, dtype=torch.float8_e4m3fn)
    q[:, :NUM_Q_HEADS] = _e4m3_codes((rows, NUM_Q_HEADS, HEAD_DIM), device, gen)
    q[: rows // 2, :NUM_Q_HEADS] = (
        (
            torch.randn(rows // 2, NUM_Q_HEADS, HEAD_DIM, device=device, generator=gen)
            * 64
        )
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    q[::5] = 0
    columns = torch.arange(max_model_len, device=device)
    part = rows - (rows_per_request - 1)
    for min_scored_len in (0, 512):
        args = (q, keys, page_table, lens, max_model_len)
        kwargs = dict(
            min_scored_len=min_scored_len,
            rows_per_request=rows_per_request,
            num_query_heads=NUM_Q_HEADS,
        )
        ref = mqa.tilelang_qsa_mqa_decode(*args, **kwargs).view(torch.int32)
        with envs.SGLANG_ENABLE_QSA_INDEX_SCORE_DECODE_CUDA.override(True):
            out = mqa.qsa_mqa_decode(*args, **kwargs)
        scored = (columns < lens[:, None]) & (lens[:, None] > min_scored_len)
        assert torch.equal(out.view(torch.int32)[scored], ref[scored])
        if min_scored_len == 0:
            assert torch.isneginf(out[~scored]).all()
        got = torch.full(
            (part, max_model_len), 0x7FBADBAD, dtype=torch.int32, device=device
        )
        qsa_index_score_decode(
            q[:part],
            keys,
            page_table[:part],
            lens[:part],
            got.view(torch.float32),
            math.sqrt(HEAD_DIM),
            group_rows=rows_per_request,
            min_scored_len=min_scored_len,
        )
        assert torch.equal(got[scored[:part]], ref[:part][scored[:part]])
        assert (got[~scored[:part]] == 0x7FBADBAD).all()
    assert len(calls) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
