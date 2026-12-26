# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM120 SubBlock attention in-place sink scaling and dispatch."""

import pytest
import torch
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _fused_subblock_sink_scale_inplace,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "batch_size,seq_len,heads,dim,non_contig",
    [
        (1, 1024, 8, 128, False),
        (1, 1024, 24, 128, False),
        (2, 512, 8, 128, False),
        (1, 512, 8, 64, False),
        (1, 512, 8, 128, True),
        (1, 0, 8, 128, False),
    ],
)
def test_fused_subblock_sink_scale_inplace_parity(
    batch_size, seq_len, heads, dim, non_contig
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    out = torch.randn(
        (batch_size, seq_len, heads, dim), dtype=torch.bfloat16, device=device
    )
    if non_contig:
        out = out.transpose(1, 2).contiguous().transpose(1, 2)
    lse = (
        torch.randn((batch_size, heads, seq_len), dtype=torch.float32, device=device)
        * 3.0
    )
    sinks = torch.linspace(-2.0, 2.0, heads, dtype=torch.float32, device=device)
    ref = out.clone().mul_(
        torch.sigmoid(lse - sinks.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)
    )
    cand = _fused_subblock_sink_scale_inplace(out.clone(), lse, sinks)
    assert torch.allclose(cand.float(), ref.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sink_scale_length_mismatch_and_non_sm120_dispatch(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        subblock_sparse_attn as mod,
    )

    device = torch.device("cuda")
    out = torch.randn((1, 64, 8, 128), dtype=torch.bfloat16, device=device)
    lse = torch.randn((1, 8, 64), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="must match num_heads"):
        _fused_subblock_sink_scale_inplace(out, lse, torch.zeros(4, device=device))

    monkeypatch.setattr(
        mod,
        "_get_subblock_sparse_attention_runner",
        lambda dev, mode: mod._sm90_sparse_attention,
    )
    q = torch.randn((1, 64, 8, 128), dtype=torch.bfloat16, device=device)
    idx = torch.zeros((1, 8, 1, 1), dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="SM120 only"):
        mod._run_subblock_sparse_attention(
            q, q, q, idx, 1, 128**-0.5, sinks=torch.zeros(8, device=device)
        )
