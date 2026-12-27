# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextlib import contextmanager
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


@contextmanager
def _packed_prompt(text_len, bucket):
    used = text_len + 4096
    seq_len = align_packed_seq_len(4096, bucket, 64)
    cu = torch.tensor([0, used, seq_len], dtype=torch.int32)
    ref_cu = torch.tensor([0, text_len, text_len], dtype=torch.int32)
    kwargs = {
        "x": torch.randn(1, seq_len, 96),
        "audio_x": torch.zeros(1, seq_len, 32),
        "img_position_ids": torch.zeros(1, seq_len, 3),
        "block_token_tags": torch.zeros(seq_len, dtype=torch.long),
        "inverse_indices": torch.zeros(seq_len, dtype=torch.long),
        "block_combined_indices": torch.zeros(seq_len, dtype=torch.long),
        "rope_cache": (
            torch.zeros(seq_len, 96, dtype=torch.bfloat16),
            torch.arange(seq_len, dtype=torch.long),
        ),
        "prompt_embeds": torch.randn(text_len, 16, dtype=torch.bfloat16),
        "refined_prompt_embeds_length": text_len,
        "text_pos_info": {"position_ids": torch.arange(text_len, dtype=torch.long)},
        "img_pos_info": {
            "position_ids": torch.arange(text_len, used, dtype=torch.long)
        },
        "audio_pos_info": {"position_ids": torch.empty(0, dtype=torch.long)},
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

    branch = H3PackedPrompt(
        (0, used, seq_len), text_len, capture_varlen=True, seq_bucket_align=64
    )
    token = live_packed_prompt.set(branch)
    try:
        yield kwargs, branch
    finally:
        live_packed_prompt.reset(token)


def test_packed_prompts_reuse_warmup_signatures():
    buckets = (64, 128, 256, 512, 1024)
    model = SimpleNamespace(_resolved_attention_backend=None)
    captured = {}
    with _packed_prompt(8, 64) as (kwargs, branch):
        assert kwargs["x"].shape[1] == 4160
        for b in buckets:
            padded = pad_minimax_h3_prompt_kwargs(kwargs, model, (b,))
            expected_seq = 4096 + b
            assert padded["x"].shape == (1, expected_seq, 96)
            assert padded["audio_x"].shape == (1, expected_seq, 32)
            assert padded["img_position_ids"].shape == (1, expected_seq, 3)
            for key in (
                "block_token_tags",
                "inverse_indices",
                "block_combined_indices",
            ):
                assert padded[key].shape == (expected_seq,)
            assert padded["rope_cache"][0].shape == (expected_seq, 96)
            assert padded["rope_cache"][1].shape == (expected_seq,)
            assert padded["prompt_embeds"].shape == (b, 16)
            bounds = (0, 4104, expected_seq)
            assert padded["packed_seq_params"]["cu_seqlens_q"].tolist() == list(bounds)
            assert branch.bounds == bounds
            captured[b] = _signature_kwargs(padded)

        replay = pad_minimax_h3_prompt_kwargs(kwargs, model, buckets)
        assert branch.bounds == (0, 4104, 4160)
        assert _signature_kwargs(replay) == captured[64]

    for length, bucket in [
        (5, 64),
        (64, 64),
        (65, 128),
        (128, 128),
        (200, 256),
        (400, 512),
        (800, 1024),
    ]:
        with _packed_prompt(length, bucket) as (kwargs, _):
            padded = pad_minimax_h3_prompt_kwargs(kwargs, model, buckets)
            assert _signature_kwargs(padded) == captured[bucket]
            assert padded["x"] is kwargs["x"]
            assert padded["rope_cache"] is kwargs["rope_cache"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_cross_block_mlp_gated_residual_matches_unfused_bitexact():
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

    x_ref = _modulate_gate(x.clone(), gate, mlp_out, indices, dtype=_BF16_DTYPE)
    h_ref = rmsnorm_indexed_scale_shift(x_ref, norm_w, shift, scale, indices, eps)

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

    norm_args = (qw, kw, cs, pos)
    options = dict(
        is_neox=True,
        eps=1e-6,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=True,
    )
    qkv_opt = qkv.clone()
    q_opt, k_opt, _ = qkv_opt.unbind(dim=1)
    fused_inplace_qknorm_rope(q_opt, k_opt, *norm_args, **options)
    torch.testing.assert_close(q_opt, q_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(k_opt, k_ref, rtol=1e-2, atol=2e-2)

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
        *norm_args,
        **options,
    )
    assert torch.equal(q_out, q_opt)
    assert torch.equal(k_out, k_opt)
    assert torch.equal(v_out, v_src)
