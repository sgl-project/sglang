# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for SM120 sparse GQA prefill vs both Triton fallbacks."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
    can_use_sparse_gqa_prefill_sm120,
    sparse_gqa_prefill_sm120,
)
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)),
    reason="SM120 required",
)


def _kv(total, fp4, gen):
    if not fp4:
        return (torch.randn((total, 2, 256), device="cuda", generator=gen) * 0.2).to(
            torch.bfloat16
        )
    # The FP4 KV path packs dequantized FP4 rows before prefill attention.
    codes = torch.randint(
        0, 256, (total, 2, 128), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = (
        (torch.rand(total, 2, 16, device="cuda", generator=gen) * 0.05 + 0.01)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    return dequantize_compressed_kv_fp4(codes, scales).to(torch.bfloat16).contiguous()


# The BF16 KV path falls back to sparse_gqa_fwd_interface_triton and the FP4 KV
# path to sparse_gqa_fwd_interface_triton_ck; the SM120 kernel must match both.
@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize(
    "seqlens", [[513], [1024], [700, 900], [600, 600, 600, 600], [8192]]
)
@pytest.mark.parametrize("topk", [64, 512, 2048])
@torch.inference_mode()
def test_sparse_gqa_prefill_sm120_bit_exact(seqlens: list[int], topk: int, fp4: bool):
    gen = torch.Generator(device="cuda").manual_seed(42)
    total = sum(seqlens)
    q = (torch.randn((total, 16, 256), device="cuda", generator=gen) * 0.2).to(
        torch.bfloat16
    )
    k, v = _kv(total, fp4, gen), _kv(total, fp4, gen)
    cu = torch.tensor(
        [0] + torch.tensor(seqlens).cumsum(0).tolist(),
        dtype=torch.int64,
        device="cuda",
    )
    indices = torch.full((total, topk), -1, dtype=torch.int32, device="cuda")
    offset = 0
    for length in seqlens:
        for row in range(length):
            count = min(row + 1, topk)
            picked = torch.randperm(row + 1, device="cuda", generator=gen)[:count]
            indices[offset + row, :count] = torch.sort(picked)[0].to(torch.int32)
        offset += length

    scale = 256**-0.5
    max_seqlen = max(seqlens)
    assert can_use_sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu)
    actual = sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu, scale)
    expected = sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen, indices, cu, scale)
    assert torch.equal(actual, expected)
    lengths = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    expected_ck = sparse_gqa_fwd_interface_triton_ck(
        q, k, v, indices, cu, cu, lengths, scale, max_q=max_seqlen
    )
    assert torch.equal(actual, expected_ck)


@torch.inference_mode()
def test_sparse_gqa_prefill_sm120_empty_and_leading_masked_blocks():
    """All-masked rows emit zeros and leading all-(-1) blocks match both Triton fallbacks."""
    gen = torch.Generator(device="cuda").manual_seed(42)
    total, topk = 513, 64
    q = (torch.randn((total, 16, 256), device="cuda", generator=gen) * 0.2).to(
        torch.bfloat16
    )
    k, v = _kv(total, False, gen), _kv(total, False, gen)
    cu = torch.tensor([0, total], dtype=torch.int64, device="cuda")
    lengths = torch.tensor([total], dtype=torch.int32, device="cuda")
    indices = torch.full((total, topk), -1, dtype=torch.int32, device="cuda")
    for row in range(total):
        count = min(row + 1, topk)
        picked = torch.randperm(row + 1, device="cuda", generator=gen)[:count]
        indices[row, :count] = torch.sort(picked)[0].to(torch.int32)

    indices[20, :] = -1
    indices[32, :] = -1
    indices[32, 16:32] = torch.arange(16, dtype=torch.int32, device="cuda")
    indices[48, :] = -1
    indices[48, 32:48] = torch.arange(16, dtype=torch.int32, device="cuda")

    scale = 256**-0.5
    assert can_use_sparse_gqa_prefill_sm120(q, k, v, total, indices, cu)
    actual = sparse_gqa_prefill_sm120(q, k, v, total, indices, cu, scale)
    expected = sparse_gqa_fwd_interface_triton(q, k, v, total, indices, cu, scale)
    expected_ck = sparse_gqa_fwd_interface_triton_ck(
        q, k, v, indices, cu, cu, lengths, scale, max_q=total
    )

    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual[20].view(torch.uint8), torch.zeros_like(actual[20]).view(torch.uint8)
    )
    assert actual[32].abs().sum() > 0
    assert actual[48].abs().sum() > 0
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(actual.view(torch.uint8), expected_ck.view(torch.uint8))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
