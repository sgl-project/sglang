"""Unit tests for the ROCm chunked math SDPA VAE attention path."""

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention, AttnProcessor2_0

from sglang.multimodal_gen.runtime.models.vaes.chunked_sdpa import (
    ChunkedAttnProcessor2_0,
    _should_chunk_sdpa,
    chunked_attention,
    install_chunked_attention,
)


def test_should_chunk_sdpa_boundaries():
    q = torch.empty(1, 1, 4096, 512, dtype=torch.bfloat16)
    assert _should_chunk_sdpa(q, None, 0.0, False)
    assert not _should_chunk_sdpa(
        torch.empty(1, 1, 4096, 256, dtype=torch.bfloat16), None, 0.0, False
    )
    assert not _should_chunk_sdpa(
        torch.empty(1, 1, 2048, 512, dtype=torch.bfloat16), None, 0.0, False
    )
    assert not _should_chunk_sdpa(q.float(), None, 0.0, False)
    assert not _should_chunk_sdpa(
        q, torch.zeros(1, 1, 1, 4096, dtype=torch.bfloat16), 0.0, False
    )
    assert not _should_chunk_sdpa(q, None, 0.0, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_chunked_attention_matches_sdpa():
    torch.manual_seed(0)
    q = torch.randn(1, 1, 4096, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref = F.scaled_dot_product_attention(q, k, v)
    out = chunked_attention(q, k, v, chunk_size=512)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_chunked_processor_matches_diffusers_attention():
    torch.manual_seed(1)
    attn = (
        Attention(
            query_dim=512,
            heads=1,
            dim_head=512,
            bias=False,
            processor=AttnProcessor2_0(),
        )
        .cuda()
        .to(torch.bfloat16)
    )
    hidden_states = torch.randn(1, 4096, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref = attn(hidden_states)
    assert install_chunked_attention(attn) == 1
    with torch.no_grad():
        out = attn(hidden_states)
    torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


class _DummyAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8)
        self.to_k = torch.nn.Linear(8, 8)
        self.to_v = torch.nn.Linear(8, 8)
        self.processor = AttnProcessor2_0()


def test_install_chunked_attention_replaces_standard_processor():
    module = torch.nn.Module()
    module.add_module("attn", _DummyAttention())
    assert install_chunked_attention(module) == 1
    assert isinstance(module.attn.processor, ChunkedAttnProcessor2_0)
    assert install_chunked_attention(module) == 0
