"""indexer_front (index-K norm + store and the q quantization / head gate in one
launch, optionally with the layer's MLA KV store) against the launches it replaces,
byte for byte."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.head_gate import (
    indexer_front,
    indexer_q_quant_head_gate,
)
from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache_store
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: only the gfx950 NoPE indexer prologue calls indexer_front
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda"
FP8 = torch.float8_e4m3fn
HEADS, HEAD_DIM = 64, 128


def _bf16(gen, *shape, scale=1.0):
    return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(
        torch.bfloat16
    )


def _random_bytes(gen, *shape):
    return torch.randint(0, 255, shape, dtype=torch.uint8, device=DEVICE, generator=gen)


# Kimi-K3.1 decode / verify: 1 to 24 requests of 6 rows
@pytest.mark.parametrize("tokens", [1, 6, 12, 36, 96, 144])
@pytest.mark.parametrize("scale_fmt", ["ue8m0", None])
@pytest.mark.parametrize("with_kv_store", [False, True])
@pytest.mark.parametrize("strided_query", [False, True])
def test_front_matches_its_launches(tokens, scale_fmt, with_kv_store, strided_query):
    gen = torch.Generator(device=DEVICE).manual_seed(tokens)
    query = _bf16(gen, tokens, HEADS, HEAD_DIM, scale=2.0)
    if strided_query:
        # a column slice of a wider GEMM output: token stride > heads * 128
        query = _bf16(gen, tokens, HEADS * HEAD_DIM + 512, scale=2.0)[:, 512:].view(
            tokens, HEADS, HEAD_DIM
        )
    # strided views, as the merged [wk | weights_proj] GEMM output is split
    gate = _bf16(gen, tokens, HEADS + 8)[:, :HEADS]
    key = _bf16(gen, tokens, HEAD_DIM + 32)[:, :HEAD_DIM]
    norm_weight = torch.randn(HEAD_DIM, device=DEVICE, generator=gen)
    norm_bias = torch.randn(HEAD_DIM, device=DEVICE, generator=gen)
    index_cache = _random_bytes(gen, 40, 64, HEAD_DIM + 4)
    slot = torch.randperm(40 * 64, device=DEVICE, generator=gen)[:tokens].to(
        torch.int64
    )
    slot[0] = -1  # a padded row stores nothing

    kv_cache = _random_bytes(gen, 4096, 1, 512 + 16)
    k_nope = _bf16(gen, tokens, 1, 512, scale=3.0)
    loc = torch.randperm(4095, device=DEVICE, generator=gen)[:tokens] + 1
    loc[0] = 0

    expected_index, expected_kv = index_cache.clone(), kv_cache.clone()
    expected_q8, expected_weights = indexer_q_quant_head_gate(
        query.contiguous(), gate, 0.07, scale_fmt
    )
    index_k_norm_store(
        key, norm_weight, norm_bias, 1e-6, expected_index.view(FP8), slot
    )
    store = None
    if with_kv_store:
        store = dict(
            kv_buffer=kv_cache, loc=loc, k_nope=k_nope, k_rope=None, scale_ue8m0=True
        )
        quantize_k_cache_store(expected_kv, loc, k_nope, None, scale_ue8m0=True)

    q8, weights = indexer_front(
        query,
        gate,
        0.07,
        scale_fmt,
        key,
        norm_weight,
        norm_bias,
        1e-6,
        index_cache.view(FP8),
        slot,
        mla_kv_store=store,
    )
    assert torch.equal(expected_q8.view(torch.uint8), q8.view(torch.uint8))
    assert torch.equal(expected_weights, weights)
    assert torch.equal(expected_index, index_cache)
    assert torch.equal(expected_kv, kv_cache)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
