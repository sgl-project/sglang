# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correctness and CUDA graph tests for JIT FP8 QSA MQA scoring kernels."""

import math
import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.qsa_mqa import (
    qsa_mqa_decode_fp8_jit,
    qsa_mqa_prefill_relative_fp8_jit,
)
from sglang.srt.layers.attention.qsa.mqa import (
    torch_qsa_mqa_decode,
    torch_qsa_mqa_prefill_relative,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(8, 9),
    reason="JIT FP8 QSA MQA requires CUDA SM >= 8.9",
)

HEADS = 4
DIM = 128


def _make_decode_inputs(
    num_reqs: int,
    rows_per_req: int,
    max_model_len: int,
    page_size: int = 16,
    seed: int = 0,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch = num_reqs * rows_per_req
    max_pages = math.ceil(max_model_len / page_size)
    num_pages = num_reqs * max_pages + 4
    q = (torch.randn(batch, HEADS, DIM, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    k_cache = (
        torch.randn(num_pages, page_size, 1, DIM, device="cuda", generator=gen) * 0.5
    ).to(torch.float8_e4m3fn)
    req_pages = torch.randperm(num_pages, device="cuda", generator=gen)[
        : num_reqs * max_pages
    ].reshape(num_reqs, max_pages)
    page_table = (
        req_pages.unsqueeze(1)
        .expand(num_reqs, rows_per_req, max_pages)
        .reshape(batch, max_pages)
        .to(torch.int32)
        .contiguous()
    )
    ctx_lens = []
    for req_idx in range(num_reqs):
        base_len = min(max_model_len - rows_per_req, 19 + req_idx * 47)
        base_len = max(1, base_len)
        for step in range(rows_per_req):
            ctx_lens.append(min(max_model_len, base_len + step))
    context_lens = torch.tensor(ctx_lens, dtype=torch.int32, device="cuda")
    return q, k_cache, page_table, context_lens


@pytest.mark.parametrize("rows_per_request", [1, 2, 3, 4])
@pytest.mark.parametrize("max_model_len", [65, 256])
@pytest.mark.parametrize("min_scored_len", [0, 32])
@torch.inference_mode()
def test_qsa_mqa_decode_fp8_jit_matches_reference(
    rows_per_request, max_model_len, min_scored_len
):
    q, k_cache, page_table, context_lens = _make_decode_inputs(
        num_reqs=4,
        rows_per_req=rows_per_request,
        max_model_len=max_model_len,
        seed=100 + rows_per_request * 10 + max_model_len,
    )
    actual = qsa_mqa_decode_fp8_jit(
        q,
        k_cache,
        page_table,
        context_lens,
        max_model_len,
        rows_per_request=rows_per_request,
        min_scored_len=min_scored_len,
    )
    ref = torch_qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len)
    assert actual.shape == (q.shape[0], max_model_len)
    assert actual.stride(0) % 4 == 0

    for row in range(q.shape[0]):
        ctx_len = int(context_lens[row])
        if ctx_len > min_scored_len:
            torch.testing.assert_close(
                actual[row, :ctx_len], ref[row, :ctx_len], rtol=1e-4, atol=1e-4
            )
            if min_scored_len == 0 and ctx_len < max_model_len:
                assert torch.isneginf(actual[row, ctx_len:]).all()
        elif min_scored_len == 0:
            assert torch.isneginf(actual[row]).all()


@pytest.mark.parametrize("width", [37, 128, 320])
@torch.inference_mode()
def test_qsa_mqa_prefill_relative_fp8_jit_matches_reference(width):
    gen = torch.Generator(device="cuda").manual_seed(200 + width)
    rows = 70
    keys = 384
    q = (torch.randn(rows, HEADS, DIM, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    k = (torch.randn(keys, 1, DIM, device="cuda", generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.empty(rows, dtype=torch.int32, device="cuda")
    for r in range(rows):
        if r < 30:
            starts[r] = 0
            ends[r] = min(width, 1 + r * 5)
        elif r < 55:
            starts[r] = 48
            ends[r] = min(keys, 48 + min(width, 1 + (r - 30) * 9))
        else:
            # Include empty and small ranges.
            starts[r] = 200
            ends[r] = 200 if r == 60 else min(keys, 200 + min(width, (r - 54) * 7))

    actual = qsa_mqa_prefill_relative_fp8_jit(q, k, starts, ends, width)
    ref = torch_qsa_mqa_prefill_relative(q, k, starts, ends, width)
    assert actual.shape == (rows, width)
    assert actual.stride(0) % 4 == 0

    for r in range(rows):
        span = max(0, min(width, int(ends[r]) - int(starts[r])))
        if span > 0:
            torch.testing.assert_close(
                actual[r, :span], ref[r, :span], rtol=1e-4, atol=1e-4
            )


@torch.inference_mode()
def test_qsa_mqa_decode_fp8_jit_cuda_graph_and_empty():
    q_empty = torch.empty((0, HEADS, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    k_cache = torch.empty((1, 16, 1, DIM), device="cuda", dtype=torch.float8_e4m3fn)
    pt_empty = torch.empty((0, 4), device="cuda", dtype=torch.int32)
    ctx_empty = torch.empty((0,), device="cuda", dtype=torch.int32)
    out_empty = qsa_mqa_decode_fp8_jit(q_empty, k_cache, pt_empty, ctx_empty, 64)
    assert out_empty.shape == (0, 64)

    q, k_cache, page_table, context_lens = _make_decode_inputs(
        num_reqs=4, rows_per_req=4, max_model_len=192, seed=77
    )
    eager = qsa_mqa_decode_fp8_jit(
        q, k_cache, page_table, context_lens, 192, rows_per_request=4
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        qsa_mqa_decode_fp8_jit(
            q, k_cache, page_table, context_lens, 192, rows_per_request=4
        )
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = qsa_mqa_decode_fp8_jit(
            q, k_cache, page_table, context_lens, 192, rows_per_request=4
        )
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(eager, replayed)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
