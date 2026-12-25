# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 CUDA cross-block fusion, BCG packed-seq alignment, and chunked QKNorm+RoPE."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
    H3PackedPrompt,
    align_packed_seq_len,
    live_packed_prompt,
    pad_minimax_h3_prompt_kwargs,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    _signature_kwargs,
)


def _make_h3_call_kwargs(
    *, text_len: int, media_rows: int, seq_len: int, device: str = "cpu"
) -> dict:
    used = text_len + media_rows
    assert seq_len >= used
    cu = torch.tensor([0, used, seq_len], dtype=torch.int32, device=device)
    ref_cu = torch.tensor([0, text_len, text_len], dtype=torch.int32, device=device)
    return {
        "x": torch.randn(1, seq_len, 96, dtype=torch.float32, device=device),
        "audio_x": torch.zeros(1, seq_len, 32, dtype=torch.float32, device=device),
        "img_position_ids": torch.zeros(
            1, seq_len, 3, dtype=torch.float32, device=device
        ),
        "block_token_tags": torch.zeros(seq_len, dtype=torch.long, device=device),
        "inverse_indices": torch.zeros(seq_len, dtype=torch.long, device=device),
        "block_combined_indices": torch.zeros(seq_len, dtype=torch.long, device=device),
        "rope_cache": (
            torch.zeros(seq_len, 96, dtype=torch.bfloat16, device=device),
            torch.arange(seq_len, dtype=torch.long, device=device),
        ),
        "prompt_embeds": torch.randn(text_len, 16, dtype=torch.bfloat16, device=device),
        "refined_prompt_embeds_length": text_len,
        "text_pos_info": {
            "position_ids": torch.arange(text_len, dtype=torch.long, device=device)
        },
        "img_pos_info": {
            "position_ids": torch.arange(
                text_len, used, dtype=torch.long, device=device
            )
        },
        "audio_pos_info": {
            "position_ids": torch.empty(0, dtype=torch.long, device=device)
        },
        "packed_seq_params": {
            "cu_seqlens_q": cu,
            "cu_seqlens_q_host": (0, used, seq_len),
            "max_seqlen_q": used,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": ref_cu,
            "cu_seqlens_q_host": (0, text_len, text_len),
            "max_seqlen_q": text_len,
        },
    }


def test_minimax_h3_bcg_seq_bucket_alignment_matches_warmup_across_prompt_lengths():
    """Warmup buckets capture reachable packed sequence lengths that match all serving prompt lengths."""
    media_rows = 4096
    align = 64
    buckets = (64, 128, 256, 512, 1024)
    dummy_model = SimpleNamespace(_resolved_attention_backend=None)

    # Warmup starts with a short prompt (text_len=8) pre-allocated to bucket 64 (4160)
    warmup_seq = align_packed_seq_len(media_rows, 64, align)
    assert warmup_seq == 4160
    warmup_kw = _make_h3_call_kwargs(
        text_len=8, media_rows=media_rows, seq_len=warmup_seq
    )
    warmup_branch = H3PackedPrompt(
        tuple(warmup_kw["packed_seq_params"]["cu_seqlens_q_host"]),
        8,
        capture_varlen=True,
        seq_bucket_align=align,
    )

    captured_sigs: dict[int, tuple] = {}
    token = live_packed_prompt.set(warmup_branch)
    try:
        for b in buckets:
            padded = pad_minimax_h3_prompt_kwargs(warmup_kw, dummy_model, (b,))
            expected_seq = align_packed_seq_len(media_rows, b, align)
            assert padded["x"].shape == (1, expected_seq, 96)
            assert padded["audio_x"].shape == (1, expected_seq, 32)
            assert padded["img_position_ids"].shape == (1, expected_seq, 3)
            assert padded["block_token_tags"].shape == (expected_seq,)
            assert padded["inverse_indices"].shape == (expected_seq,)
            assert padded["block_combined_indices"].shape == (expected_seq,)
            assert padded["rope_cache"][0].shape == (expected_seq, 96)
            assert padded["rope_cache"][1].shape == (expected_seq,)
            assert padded["prompt_embeds"].shape == (b, 16)
            assert padded["packed_seq_params"]["cu_seqlens_q"].tolist() == [
                0,
                8 + media_rows,
                expected_seq,
            ]
            assert warmup_branch.bounds == (0, 8 + media_rows, expected_seq)
            captured_sigs[b] = _signature_kwargs(padded)

        # Replay of warmup request restores bounds back to bucket 64 (4160)
        replayed = pad_minimax_h3_prompt_kwargs(warmup_kw, dummy_model, buckets)
        assert warmup_branch.bounds == (0, 8 + media_rows, 4160)
        assert _signature_kwargs(replayed) == captured_sigs[64]
    finally:
        live_packed_prompt.reset(token)

    # Serving prompts of arbitrary lengths across every bucket must hit the exact captured signature
    for text_len, expected_bucket in [
        (5, 64),
        (16, 64),
        (17, 64),
        (32, 64),
        (48, 64),
        (64, 64),
        (65, 128),
        (95, 128),
        (128, 128),
        (200, 256),
        (400, 512),
        (800, 1024),
    ]:
        serv_seq = align_packed_seq_len(media_rows, expected_bucket, align)
        serv_kw = _make_h3_call_kwargs(
            text_len=text_len, media_rows=media_rows, seq_len=serv_seq
        )
        serv_branch = H3PackedPrompt(
            tuple(serv_kw["packed_seq_params"]["cu_seqlens_q_host"]),
            text_len,
            capture_varlen=True,
            seq_bucket_align=align,
        )
        tok = live_packed_prompt.set(serv_branch)
        try:
            padded = pad_minimax_h3_prompt_kwargs(serv_kw, dummy_model, buckets)
            assert _signature_kwargs(padded) == captured_sigs[expected_bucket]
            # Serving already allocated at serv_seq: zero sequence buffer copy
            assert padded["x"] is serv_kw["x"]
            assert padded["rope_cache"] is serv_kw["rope_cache"]
        finally:
            live_packed_prompt.reset(tok)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_cross_block_mlp_gated_residual_matches_unfused_bitexact():
    """CUDA cross-block _mlp_gated_residual produces bit-exact residual & next_pre_msa_hidden."""
    from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import (
        indexed_gate_rmsnorm_scale_shift_,
        rmsnorm_indexed_scale_shift,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        _BF16_DTYPE,
        _modulate_gate,
    )

    torch.manual_seed(0)
    seq_len, hidden = 128, 256
    device = torch.device("cuda")
    x = torch.randn(seq_len, hidden, dtype=_BF16_DTYPE, device=device)
    mlp_out = torch.randn(seq_len, hidden, dtype=_BF16_DTYPE, device=device)
    gate = torch.randn(6, hidden, dtype=_BF16_DTYPE, device=device)
    norm_w = torch.randn(hidden, dtype=_BF16_DTYPE, device=device)
    shift = torch.randn(6, hidden, dtype=_BF16_DTYPE, device=device)
    scale = torch.randn(6, hidden, dtype=_BF16_DTYPE, device=device)
    indices = torch.randint(0, 6, (seq_len,), dtype=torch.long, device=device)
    eps = 1e-6

    # Unfused reference: block i gate residual, then block i+1 norm1+scale+shift
    x_ref = x.clone()
    x_ref = _modulate_gate(x_ref, gate, mlp_out, indices, dtype=_BF16_DTYPE)
    h_ref = rmsnorm_indexed_scale_shift(x_ref, norm_w, shift, scale, indices, eps)

    # Fused cross-block kernel
    x_fused = x.clone()
    h_fused = indexed_gate_rmsnorm_scale_shift_(
        x_fused, gate, mlp_out, norm_w, shift, scale, indices, eps
    )

    assert torch.equal(x_fused, x_ref)
    assert torch.equal(h_fused, h_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 17, 2048, 4096, 4160, 4736, 4800])
@pytest.mark.parametrize("num_heads", [56, 3])
def test_chunked_qknorm_rope_half_warp_bitexact(num_tokens, num_heads):
    """Chunked token-major half-warp QKNorm+RoPE matches PyTorch reference and out-of-place QKV."""
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
        fused_inplace_qknorm_rope,
        fused_qknorm_rope_out_of_place_qkv,
    )

    torch.manual_seed(num_tokens * 31 + num_heads)
    device = torch.device("cuda")
    head_dim, rope_dim = 128, 96
    qkv = torch.randn(
        num_tokens, 3, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    qw = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    kw = torch.randn(head_dim, dtype=torch.bfloat16, device=device)
    cs = torch.randn(num_tokens, rope_dim, dtype=torch.bfloat16, device=device)
    pos = torch.arange(num_tokens, dtype=torch.long, device=device)

    # PyTorch reference (FP32 RMSNorm rounded to BF16, then NeoX rotary on [:rope_dim])
    def _ref_one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (xf * rstd * w.float()).to(torch.bfloat16)
        half = rope_dim // 2
        cos = cs[pos, :half].unsqueeze(1)
        sin = cs[pos, half:].unsqueeze(1)
        x1 = xn[..., :half]
        x2 = xn[..., half:rope_dim]
        out_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return torch.cat((out_rot, xn[..., rope_dim:]), dim=-1)

    q_src, k_src, v_src = qkv.unbind(dim=1)
    q_ref = _ref_one(q_src, qw)
    k_ref = _ref_one(k_src, kw)

    # Candidate in-place (chunked token-major half-warp for even heads, fallback for odd)
    qkv_opt = qkv.clone()
    q_opt, k_opt, _ = qkv_opt.unbind(dim=1)
    fused_inplace_qknorm_rope(
        q_opt,
        k_opt,
        qw,
        kw,
        cs,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    torch.testing.assert_close(q_opt, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_opt, k_ref, rtol=1e-2, atol=2e-2)

    # Candidate out-of-place QKV (exercises chunked kCopyV=True path) must be bit-exact with in-place
    q_out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    fused_qknorm_rope_out_of_place_qkv(
        q_src,
        k_src,
        v_src,
        q_out,
        k_out,
        v_out,
        qw,
        kw,
        cs,
        pos,
        is_neox=True,
        eps=1e-6,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    assert torch.equal(q_out, q_opt)
    assert torch.equal(k_out, k_opt)
    assert torch.equal(v_out, v_src)
