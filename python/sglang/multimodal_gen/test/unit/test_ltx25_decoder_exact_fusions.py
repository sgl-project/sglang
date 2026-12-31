# SPDX-License-Identifier: Apache-2.0
"""LTX-2.5 diffusion decoder exact fast paths reproduce the eager chain bit for bit.

Two fusions sit in the decoder's attention and SwiGLU modules: ``norm_q ->
*scale -> rope`` for Q and ``norm_k -> rope`` for K in one kernel, and
``silu(gate) * up`` in one kernel. Each mounts behind a per-signature
``BitExactFusionGate``; the oracle is the eager chain built from the same
module's parameters.
"""

import math
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.models.decoders import (
    ltx_2_5_diffusion_decoder as decoder_module,
)
from sglang.multimodal_gen.runtime.models.decoders.ltx_2_5_diffusion_decoder import (
    LTX2VideoVaeNeighborhoodAttention,
    LTX2VideoVaeSwiGLU,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

# ROCm also reports torch.cuda.is_available(); the kernels mount on CUDA only.
cuda_only = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs the CUDA kernels"
)


def _eager_qk(attn, query, key):
    query = attn.norm_q(query)
    key = attn.norm_k(key)
    query = query * attn.scale
    tables = attn.rope._tables(query)
    return attn.rope._apply_rope(query, tables), attn.rope._apply_rope(key, tables)


def _eager_swiglu(mlp, hidden_states):
    batch_size, *token_dims, channels = hidden_states.shape
    num_tokens = math.prod(token_dims)
    if num_tokens <= decoder_module._SWIGLU_TILE_SIZE:
        return mlp.w_down(F.silu(mlp.w_gate(hidden_states)) * mlp.w_up(hidden_states))
    flat = hidden_states.reshape(batch_size, num_tokens, channels)
    out = torch.empty_like(flat)
    for start in range(0, num_tokens, decoder_module._SWIGLU_TILE_SIZE):
        tile = flat[:, start : start + decoder_module._SWIGLU_TILE_SIZE]
        out[:, start : start + decoder_module._SWIGLU_TILE_SIZE] = mlp.w_down(
            F.silu(mlp.w_gate(tile)) * mlp.w_up(tile)
        )
    return out.reshape(hidden_states.shape)


def _attention(dim=128, kernel_size=(3, 3, 3)):
    torch.manual_seed(0)
    return (
        LTX2VideoVaeNeighborhoodAttention(dim, kernel_size)
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )


@cuda_only
def test_attention_qknorm_rope_gate_matches_eager():
    attn = _attention()
    x = torch.randn(1, 5, 7, 7, 128, device="cuda", dtype=torch.bfloat16)
    gate = BitExactFusionGate("test LTX-2.5 decoder QK-norm + RoPE", per_signature=True)
    with (
        torch.no_grad(),
        mock.patch.object(decoder_module, "_LTX25_DECODER_QKNORM_ROPE", gate),
    ):
        q, k, _ = attn.project_qkv(x)
    shape = (1, 5, 7, 7, attn.heads, attn.head_dim)
    with torch.no_grad():
        ref_q, ref_k = _eager_qk(
            attn, attn.to_q(x).view(shape), attn.to_k(x).view(shape)
        )
    assert not gate.disabled
    assert gate.verified_sigs == {(shape, shape)}
    assert torch.equal(q.view(torch.int16), ref_q.view(torch.int16))
    assert torch.equal(k.view(torch.int16), ref_k.view(torch.int16))


@cuda_only
def test_swiglu_gate_matches_eager_for_small_and_tiled_inputs():
    torch.manual_seed(0)
    mlp = LTX2VideoVaeSwiGLU(64, 128).cuda().to(torch.bfloat16).eval()
    gate = BitExactFusionGate("test LTX-2.5 decoder SiLU-mul", per_signature=True)
    num_tokens = decoder_module._SWIGLU_TILE_SIZE + 5
    with (
        torch.no_grad(),
        mock.patch.object(decoder_module, "_LTX25_DECODER_SWIGLU", gate),
    ):
        for shape in ((1, 3, 4, 5, 64), (1, num_tokens, 64)):
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            ref = _eager_swiglu(mlp, x)
            out = mlp(x)
            assert not gate.disabled
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert ((1, decoder_module._SWIGLU_TILE_SIZE, 128)) in gate.verified_sigs


@cuda_only
def test_mismatching_kernels_fall_back_to_eager():
    attn = _attention()
    torch.manual_seed(0)
    mlp = LTX2VideoVaeSwiGLU(64, 128).cuda().to(torch.bfloat16).eval()
    x = torch.randn(1, 5, 7, 7, 128, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(1, 3, 4, 5, 64, device="cuda", dtype=torch.bfloat16)

    def wrong_pair(q, k, *args):
        return torch.zeros_like(q), torch.zeros_like(k)

    def wrong_mul(gate, up):
        return torch.zeros_like(gate)

    qk_gate = BitExactFusionGate(
        "test LTX-2.5 decoder QK-norm + RoPE", per_signature=True
    )
    swiglu_gate = BitExactFusionGate(
        "test LTX-2.5 decoder SiLU-mul", per_signature=True
    )
    with torch.no_grad():
        shape = (1, 5, 7, 7, attn.heads, attn.head_dim)
        ref_q, ref_k = _eager_qk(
            attn, attn.to_q(x).view(shape), attn.to_k(x).view(shape)
        )
        with mock.patch.multiple(
            decoder_module,
            fused_ltx25_decoder_qknorm_rope=wrong_pair,
            _LTX25_DECODER_QKNORM_ROPE=qk_gate,
        ):
            q, k, _ = attn.project_qkv(x)
            assert qk_gate.disabled
            q2, k2, _ = attn.project_qkv(x)
        assert torch.equal(q, ref_q) and torch.equal(k, ref_k)
        assert torch.equal(q2, ref_q) and torch.equal(k2, ref_k)

        ref = _eager_swiglu(mlp, h)
        with mock.patch.multiple(
            decoder_module,
            fused_silu_mul_bitexact=wrong_mul,
            _LTX25_DECODER_SWIGLU=swiglu_gate,
        ):
            out = mlp(h)
            assert swiglu_gate.disabled
            out2 = mlp(h)
        assert torch.equal(out, ref)
        assert torch.equal(out2, ref)
