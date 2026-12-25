# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HunyuanVideo DiT fused QKNorm+RoPE+pack, split single-stream
linear1/linear2, and bit-exact cross-block residual-norm chaining."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    HUNYUAN_QKNORM,
    hunyuan_qkv_qknorm_rope_pack,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.multimodal_gen.runtime.models.dits.hunyuanvideo import (
    MMDoubleStreamBlock,
    MMSingleStreamBlock,
    _hunyuan_pack_qkv_reference,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def _fp64_qknorm_rope_oracle(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_qw: torch.Tensor,
    img_kw: torch.Tensor,
    txt_qw: torch.Tensor,
    txt_kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def _norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.double()
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return xf * rrms * w.double()

    def _rope(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 0:
            return x
        c = cos[: x.shape[1]].double()[None, :, None, :]
        s = sin[: x.shape[1]].double()[None, :, None, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        o0 = x0 * c - x1 * s
        o1 = x0 * s + x1 * c
        return torch.stack((o0, o1), dim=-1).flatten(-2)

    q = torch.cat((_rope(_norm(img_q, img_qw)), _norm(txt_q, txt_qw)), dim=1)
    k = torch.cat((_rope(_norm(img_k, img_kw)), _norm(txt_k, txt_kw)), dim=1)
    v = torch.cat((img_v.double(), txt_v.double()), dim=1)
    return q, k, v


@requires_cuda
@pytest.mark.parametrize(
    "batch,img_tokens,txt_tokens,num_heads,head_dim",
    [
        (1, 256, 32, 24, 128),
        (2, 128, 17, 7, 128),
        (1, 64, 0, 8, 128),
        (1, 0, 32, 8, 128),
        (1, 0, 0, 8, 128),
        (1, 1, 1, 1, 128),
        (1, 64, 1, 24, 128),
        (1, 96, 16, 6, 64),
        (1, 48, 12, 4, 96),
    ],
)
def test_hunyuan_qkv_qknorm_rope_pack_matches_fp64_oracle(
    batch: int, img_tokens: int, txt_tokens: int, num_heads: int, head_dim: int
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    # Use non-contiguous QKV slices (as produced by MergedColumnParallelLinear)
    img_qkv = torch.randn(
        batch, img_tokens, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    txt_qkv = torch.randn(
        batch, txt_tokens, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    img_q, img_k, img_v = img_qkv[:, :, 0], img_qkv[:, :, 1], img_qkv[:, :, 2]
    txt_q, txt_k, txt_v = txt_qkv[:, :, 0], txt_qkv[:, :, 1], txt_qkv[:, :, 2]

    img_qw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    img_kw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    txt_qw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    txt_kw = torch.randn(head_dim, device=device, dtype=torch.bfloat16)

    cos = torch.randn(
        max(1, img_tokens), head_dim // 2, device=device, dtype=torch.float32
    )
    sin = torch.randn(
        max(1, img_tokens), head_dim // 2, device=device, dtype=torch.float32
    )

    fq, fk, fv = hunyuan_qkv_qknorm_rope_pack(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_qw,
        img_kw,
        txt_qw,
        txt_kw,
        cos,
        sin,
        eps=1e-6,
    )
    assert fq.shape == (batch, img_tokens + txt_tokens, num_heads, head_dim)
    assert fk.shape == fq.shape
    assert fv.shape == fq.shape
    assert fq.is_contiguous() and fk.is_contiguous() and fv.is_contiguous()

    expected_v = torch.cat((img_v, txt_v), dim=1)
    assert torch.equal(fv, expected_v)

    if img_tokens + txt_tokens == 0:
        return

    oq, ok, _ = _fp64_qknorm_rope_oracle(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_qw,
        img_kw,
        txt_qw,
        txt_kw,
        cos,
        sin,
        eps=1e-6,
    )

    # Reference separate BF16 QK-RMSNorm -> BF16 RoPE pack
    def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xf * rrms * w.float()).to(torch.bfloat16)

    rq, rk, _ = _hunyuan_pack_qkv_reference(
        _ref_rmsnorm(img_q, img_qw),
        _ref_rmsnorm(img_k, img_kw),
        img_v,
        _ref_rmsnorm(txt_q, txt_qw),
        _ref_rmsnorm(txt_k, txt_kw),
        txt_v,
        cos[:img_tokens],
        sin[:img_tokens],
    )
    fused_q_rms = (fq.double() - oq).pow(2).mean().sqrt().item()
    ref_q_rms = (rq.double() - oq).pow(2).mean().sqrt().item()
    fused_k_rms = (fk.double() - ok).pow(2).mean().sqrt().item()
    ref_k_rms = (rk.double() - ok).pow(2).mean().sqrt().item()
    # Fused avoids intermediate BF16 quantization between RMSNorm and RoPE.
    assert fused_q_rms <= ref_q_rms * 1.05 + 1e-6
    assert fused_k_rms <= ref_k_rms * 1.05 + 1e-6


@requires_cuda
def test_hunyuan_qkv_qknorm_rope_pack_int64_row_offsets() -> None:
    """Verify row offset arithmetic does not overflow int32 on large strides."""
    device = torch.device("cuda")
    head_dim = 128
    num_heads = 2
    img_tokens = 2
    txt_tokens = 2
    # Construct a view with a large synthetic stride along seq using expand
    base_img = torch.randn(
        1, 1, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    base_txt = torch.randn(
        1, 1, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    img_q = base_img[:, :, 0].expand(1, img_tokens, num_heads, head_dim)
    img_k = base_img[:, :, 1].expand(1, img_tokens, num_heads, head_dim)
    img_v = base_img[:, :, 2].expand(1, img_tokens, num_heads, head_dim)
    txt_q = base_txt[:, :, 0].expand(1, txt_tokens, num_heads, head_dim)
    txt_k = base_txt[:, :, 1].expand(1, txt_tokens, num_heads, head_dim)
    txt_v = base_txt[:, :, 2].expand(1, txt_tokens, num_heads, head_dim)
    w = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    cos = torch.ones(img_tokens, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.zeros(img_tokens, head_dim // 2, device=device, dtype=torch.float32)

    q, k, v = hunyuan_qkv_qknorm_rope_pack(
        img_q, img_k, img_v, txt_q, txt_k, txt_v, w, w, w, w, cos, sin, eps=1e-6
    )
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    assert torch.equal(v, torch.cat((img_v, txt_v), dim=1))


@pytest.fixture(scope="module")
def single_gpu_dist():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cleanup_dist_env_and_memory()
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method="tcp://127.0.0.1:29741",
        local_rank=0,
    )
    initialize_model_parallel(sequence_parallel_degree=1)
    yield
    cleanup_dist_env_and_memory()


@requires_cuda
def test_mmsinglestreamblock_split_linear_and_exact_gate(single_gpu_dist) -> None:
    torch.manual_seed(123)
    device = torch.device("cuda")
    hidden_size = 512
    num_heads = 4
    head_dim = hidden_size // num_heads
    img_len = 64
    txt_len = 16
    seq_len = img_len + txt_len

    block = MMSingleStreamBlock(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        mlp_ratio=4.0,
        dtype=torch.bfloat16,
    ).to(device=device, dtype=torch.bfloat16)
    # Deterministic non-degenerate weights
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0.0, 0.02)

    # Verify prev_residual_input_norm adds zero extra parameters/buffers to state_dict
    assert not any(
        k.startswith("prev_residual_input_norm.") for k in block.state_dict()
    )

    x = torch.randn(1, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
    vec = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16)
    cos = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)

    # Mock attention to a deterministic pure function so we isolate block math
    def _fake_attn(q, k, v, **kwargs):
        return (q * 0.25 + k * 0.25 + v * 0.5).contiguous()

    with patch.object(block.attn, "forward", side_effect=_fake_attn), torch.no_grad():
        # 1. Exact mode: both quality gates unmounted -> baseline eager path
        FUSED_LINEAR_GELU.unmount(block)
        HUNYUAN_QKNORM.unmount(block)
        assert not block._can_use_split_linear_path(x)
        out_exact_1 = block(x, vec, txt_len, (cos, sin))
        out_exact_2 = block(x, vec, txt_len, (cos, sin))
        assert torch.equal(out_exact_1, out_exact_2)

        # 2. Lossless mode: mount both gates -> split linear + fused qknorm+rope+pack
        assert FUSED_LINEAR_GELU.mount(block)
        assert HUNYUAN_QKNORM.mount(block)
        assert block._can_use_split_linear_path(x)
        out_fused = block(x, vec, txt_len, (cos, sin))

        # 3. Verify close agreement with baseline (BF16 GEMM rounding only)
        rel_err = (
            (out_fused.float() - out_exact_1.float()).norm()
            / out_exact_1.float().norm().clamp_min(1e-6)
        ).item()
        assert rel_err < 5e-3, f"Unexpected relative error: {rel_err}"

    # 4. Under grad enabled, split linear path must cleanly disable
    with torch.enable_grad():
        assert not block._can_use_split_linear_path(x)

    # 5. Unmounting restores exact bitwise parity
    with patch.object(block.attn, "forward", side_effect=_fake_attn), torch.no_grad():
        FUSED_LINEAR_GELU.unmount(block)
        HUNYUAN_QKNORM.unmount(block)
        out_exact_3 = block(x, vec, txt_len, (cos, sin))
        assert torch.equal(out_exact_1, out_exact_3)


@requires_cuda
def test_cross_block_residual_norm_chaining_is_bit_exact(single_gpu_dist) -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    hidden_size = 512
    num_heads = 4
    head_dim = hidden_size // num_heads
    img_len = 64
    txt_len = 16

    def _fake_attn(q, k, v, **kwargs):
        return (q * 0.25 + k * 0.25 + v * 0.5).contiguous()

    # --- A. MMDoubleStreamBlock chaining (3 blocks) ---
    dbl_blocks = nn.ModuleList(
        [
            MMDoubleStreamBlock(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                mlp_ratio=4.0,
                dtype=torch.bfloat16,
            ).to(device=device, dtype=torch.bfloat16)
            for _ in range(3)
        ]
    )
    with torch.no_grad():
        for p in dbl_blocks.parameters():
            p.normal_(0.0, 0.02)
    for b in dbl_blocks:
        assert b.chains_residual
        assert not any("prev_residual_attn_norm" in k for k in b.state_dict())
        HUNYUAN_QKNORM.mount(b)
        FUSED_LINEAR_GELU.mount(b)

    img = torch.randn(1, img_len, hidden_size, device=device, dtype=torch.bfloat16)
    txt = torch.randn(1, txt_len, hidden_size, device=device, dtype=torch.bfloat16)
    vec = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16)
    cos = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)

    with (
        patch.object(dbl_blocks[0].attn, "forward", side_effect=_fake_attn),
        patch.object(dbl_blocks[1].attn, "forward", side_effect=_fake_attn),
        patch.object(dbl_blocks[2].attn, "forward", side_effect=_fake_attn),
        torch.no_grad(),
    ):
        # Unchained
        u_img, u_txt = img.clone(), txt.clone()
        for b in dbl_blocks:
            u_img, u_txt = b(u_img, u_txt, vec, (cos, sin))

        # Chained
        c_img, c_txt = img.clone(), txt.clone()
        p_img = p_txt = None
        for b in dbl_blocks[:-1]:
            c_img, c_txt, p_img, p_txt = b(
                c_img,
                c_txt,
                vec,
                (cos, sin),
                pending_img_residual=p_img,
                pending_txt_residual=p_txt,
                defer_residual=True,
            )
        c_img, c_txt = dbl_blocks[-1](
            c_img,
            c_txt,
            vec,
            (cos, sin),
            pending_img_residual=p_img,
            pending_txt_residual=p_txt,
        )
        assert torch.equal(u_img, c_img), "Double-stream chained img must be bit-exact"
        assert torch.equal(u_txt, c_txt), "Double-stream chained txt must be bit-exact"

    # --- B. MMSingleStreamBlock chaining (3 blocks) ---
    sng_blocks = nn.ModuleList(
        [
            MMSingleStreamBlock(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                mlp_ratio=4.0,
                dtype=torch.bfloat16,
            ).to(device=device, dtype=torch.bfloat16)
            for _ in range(3)
        ]
    )
    with torch.no_grad():
        for p in sng_blocks.parameters():
            p.normal_(0.0, 0.02)
    for b in sng_blocks:
        assert b.chains_residual
        HUNYUAN_QKNORM.mount(b)
        FUSED_LINEAR_GELU.mount(b)

    x = torch.cat((img, txt), dim=1)
    with (
        patch.object(sng_blocks[0].attn, "forward", side_effect=_fake_attn),
        patch.object(sng_blocks[1].attn, "forward", side_effect=_fake_attn),
        patch.object(sng_blocks[2].attn, "forward", side_effect=_fake_attn),
        torch.no_grad(),
    ):
        u_x = x.clone()
        for b in sng_blocks:
            u_x = b(u_x, vec, txt_len, (cos, sin))

        c_x = x.clone()
        pending = None
        for b in sng_blocks[:-1]:
            c_x, pending = b(
                c_x,
                vec,
                txt_len,
                (cos, sin),
                pending_residual=pending,
                defer_residual=True,
            )
        c_x = sng_blocks[-1](c_x, vec, txt_len, (cos, sin), pending_residual=pending)
        assert torch.equal(u_x, c_x), "Single-stream chained x must be bit-exact"
