# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-pass paged MQA logits are bit-identical to DeepGEMM's fp8_paged_mqa_logits on every
row's valid positions (the logit is the same UMMA column reduced with the same fp32 FMAs)."""

import sys

import pytest
import torch

from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-b200")

HEADS, HEAD_DIM, PAGE = 32, 128, 64
# The k-pool indexer's index-K pool: one 64-token page is 64 x 128 FP8 keys then 64 fp32 scales.
PAGE_BYTES = PAGE * (HEAD_DIM + 4)


def _make_inputs(context_len: int, batch: int, rows: int, seed: int):
    """Row j of request b has length base_b - rows + 1 + j, as verify rows over a pooled index."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    lens, widths = [], []
    for b in range(batch):
        first = context_len + 997 * b - rows + 1
        lens.append([first + j for j in range(rows)])
        widths.append(-(-lens[-1][-1] // PAGE) + 1)
    width = max(widths)
    num_pages = 2 * width * batch + 64
    kv = torch.empty(num_pages, PAGE_BYTES, dtype=torch.uint8, device="cuda")
    keys = torch.randn(num_pages, PAGE * HEAD_DIM, device="cuda", generator=g) * 0.5
    kv[:, : PAGE * HEAD_DIM] = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.rand(num_pages, PAGE, device="cuda", generator=g) + 0.5
    kv[:, PAGE * HEAD_DIM :] = scales.view(torch.uint8).view(num_pages, PAGE * 4)
    perm = torch.randperm(num_pages, device="cuda", generator=g).to(torch.int32)
    block_table = torch.stack([perm[b * width : (b + 1) * width] for b in range(batch)])
    q = torch.randn(batch, rows, HEADS, HEAD_DIM, device="cuda", generator=g) * 0.5
    weights = torch.randn(batch * rows, HEADS, device="cuda", generator=g)
    context_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return (
        q.to(torch.float8_e4m3fn),
        kv.view(num_pages, PAGE, 1, HEAD_DIM + 4),
        weights,
        context_lens,
        block_table.contiguous(),
        width * PAGE,
    )


def _assert_bitwise_on_valid(out, ref, context_lens):
    for i, length in enumerate(context_lens.view(-1).tolist()):
        a = out[i, :length].contiguous().view(torch.int32)
        b = ref[i, :length].contiguous().view(torch.int32)
        bad = int((a != b).sum())
        assert bad == 0, f"row {i}: {bad} of {length} logits differ"


@pytest.mark.skipif(
    not is_sm100_supported(), reason="tcgen05 kernels need SM100 / SM103"
)
@pytest.mark.parametrize("rows", [5, 6, 7])
@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("context_len", [4096, 131072, 557056])
def test_paged_mqa_logits_one_pass_bitwise(rows, batch, context_len):
    import deep_gemm

    from sglang.kernels.ops.attention.dsa.paged_mqa_logits_one_pass import (
        paged_mqa_logits_one_pass,
        paged_mqa_logits_one_pass_b1,
    )

    q, kv, weights, context_lens, block_table, max_len = _make_inputs(
        context_len, batch, rows, seed=context_len // 1000 + batch + rows
    )
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    meta = deep_gemm.get_paged_mqa_logits_metadata(context_lens, PAGE, num_sms)
    ref = deep_gemm.fp8_paged_mqa_logits(
        q, kv, weights, context_lens, block_table, meta, max_len, clean_logits=False
    )
    out = paged_mqa_logits_one_pass(
        q, kv, weights, context_lens, block_table, meta, max_len
    )
    torch.cuda.synchronize()
    _assert_bitwise_on_valid(out, ref, context_lens)

    if batch == 1:
        for prewait in (False, True):
            # The tile counters are reset by each launch: repeat to cover the reset.
            for _ in range(3):
                out_b1 = paged_mqa_logits_one_pass_b1(
                    q, kv, weights, context_lens, block_table, max_len, prewait=prewait
                )
            torch.cuda.synchronize()
            _assert_bitwise_on_valid(out_b1, ref, context_lens)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
