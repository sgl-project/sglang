# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for SM120 sparse GQA prefill vs Triton."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
    can_use_sparse_gqa_prefill_sm120,
    sparse_gqa_prefill_sm120,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
    pytest.skip("SM120 required", allow_module_level=True)


@pytest.mark.parametrize("seqlens", [[1024], [700, 900]])
@pytest.mark.parametrize("topk", [64, 512])
@torch.inference_mode()
def test_sparse_gqa_prefill_sm120_bit_exact(seqlens: list[int], topk: int):
    torch.manual_seed(42)
    total = sum(seqlens)
    q = torch.randn((total, 16, 256), dtype=torch.bfloat16, device="cuda") * 0.2
    k = torch.randn((total, 2, 256), dtype=torch.bfloat16, device="cuda") * 0.2
    v = torch.randn((total, 2, 256), dtype=torch.bfloat16, device="cuda") * 0.2
    cu = torch.tensor(
        [0] + list(torch.tensor(seqlens).cumsum(0).tolist()),
        dtype=torch.int64,
        device="cuda",
    )

    indices = torch.full((total, topk), -1, dtype=torch.int32, device="cuda")
    offset = 0
    for length in seqlens:
        for row in range(length):
            avail = row + 1
            count = min(avail, topk)
            indices[offset + row, :count] = torch.randperm(
                avail, device="cuda", dtype=torch.int32
            )[:count]
        offset += length

    scale = 256**-0.5
    max_seqlen = max(seqlens)
    assert can_use_sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu)

    actual = sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu, scale)
    expected = sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen, indices, cu, scale)
    assert torch.equal(actual, expected), (
        f"max_diff={(actual - expected).abs().max().item()}"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
