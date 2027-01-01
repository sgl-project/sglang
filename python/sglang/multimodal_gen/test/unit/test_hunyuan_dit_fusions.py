# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    HUNYUAN_QKNORM,
    hunyuan_qkv_qknorm_rope_pack,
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
    img_qkv = torch.randn(
        batch, img_tokens, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    txt_qkv = torch.randn(
        batch, txt_tokens, 3, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    img_q, img_k, img_v = img_qkv.unbind(2)
    txt_q, txt_k, txt_v = txt_qkv.unbind(2)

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

    args = (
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
    )
    fq, fk, fv = hunyuan_qkv_qknorm_rope_pack(*args, eps=1e-6)
    assert fq.shape == (batch, img_tokens + txt_tokens, num_heads, head_dim)
    assert fk.shape == fq.shape
    assert fv.shape == fq.shape
    assert fq.is_contiguous() and fk.is_contiguous() and fv.is_contiguous()

    expected_v = torch.cat((img_v, txt_v), dim=1)
    assert torch.equal(fv, expected_v)

    if img_tokens + txt_tokens == 0:
        return

    oq, ok, _ = _fp64_qknorm_rope_oracle(*args, eps=1e-6)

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
    for fused, reference, oracle in [(fq, rq, oq), (fk, rk, ok)]:
        fused_rms = (fused.double() - oracle).square().mean().sqrt()
        ref_rms = (reference.double() - oracle).square().mean().sqrt()
        assert fused_rms <= ref_rms * 1.05 + 1e-6


@requires_cuda
def test_qkv_pack_with_zero_sequence_stride():
    def broadcast_qkv():
        base = torch.randn(1, 1, 3, 2, 128, device="cuda", dtype=torch.bfloat16)
        return base.expand(-1, 2, -1, -1, -1).unbind(2)

    inputs = (*broadcast_qkv(), *broadcast_qkv())
    weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    cos = torch.ones(2, 64, device="cuda", dtype=torch.float32)
    sin = torch.zeros_like(cos)

    def pack(tensors):
        return hunyuan_qkv_qknorm_rope_pack(
            *tensors, weight, weight, weight, weight, cos, sin, eps=1e-6
        )

    q, k, v = pack(inputs)
    q_ref, k_ref, _ = pack([x.contiguous() for x in inputs])
    assert torch.equal(q, q_ref)
    assert torch.equal(k, k_ref)
    assert torch.isfinite(q).all() and torch.isfinite(k).all()
    assert torch.equal(v, torch.cat((inputs[2], inputs[5]), dim=1))


def _attention(q, k, v, **kwargs):
    return (q * 0.25 + k * 0.25 + v * 0.5).contiguous()


def _block(cls, monkeypatch):
    block = cls(
        hidden_size=512, num_attention_heads=4, mlp_ratio=4.0, dtype=torch.bfloat16
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for param in block.parameters():
            param.normal_(0.0, 0.02)
    monkeypatch.setattr(block.attn, "forward", _attention)
    return block


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
def test_mmsinglestreamblock_split_linear_and_exact_gate(monkeypatch):
    torch.manual_seed(123)
    device = torch.device("cuda")
    hidden_size, head_dim = 512, 128
    img_len = 64
    txt_len = 16
    seq_len = img_len + txt_len

    block = _block(MMSingleStreamBlock, monkeypatch)
    assert not any(
        k.startswith("prev_residual_input_norm.") for k in block.state_dict()
    )

    x = torch.randn(1, seq_len, hidden_size, device=device, dtype=torch.bfloat16)
    vec = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16)
    cos = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)

    args = (x, vec, txt_len, (cos, sin))
    with torch.no_grad():
        FUSED_LINEAR_GELU.unmount(block)
        HUNYUAN_QKNORM.unmount(block)
        assert not block._can_use_split_linear_path(x)
        exact = block(*args)
        assert FUSED_LINEAR_GELU.mount(block)
        assert HUNYUAN_QKNORM.mount(block) == (torch.version.cuda is not None)
        with block.linear2.register_forward_hook(lambda *args: None):
            assert not block._can_use_split_linear_path(x)
        assert block._can_use_split_linear_path(x)
        fused = block(*args)
        diff = (fused.float() - exact.float()).norm()
        assert diff / exact.float().norm().clamp_min(1e-6) < 5e-3
        with torch.enable_grad():
            assert not block._can_use_split_linear_path(x)
        FUSED_LINEAR_GELU.unmount(block)
        HUNYUAN_QKNORM.unmount(block)
        assert torch.equal(block(*args), exact)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_cross_block_residual_norm_chaining_is_bit_exact(monkeypatch):
    torch.manual_seed(7)
    device = torch.device("cuda")
    hidden_size, head_dim = 512, 128
    img_len = 64
    txt_len = 16

    if torch.version.hip is not None:
        for cls in (MMDoubleStreamBlock, MMSingleStreamBlock):
            assert not _block(cls, monkeypatch).chains_residual
        return

    def make_chain(cls):
        blocks = nn.ModuleList(_block(cls, monkeypatch) for _ in range(3))
        for block in blocks:
            assert block.chains_residual
            HUNYUAN_QKNORM.mount(block)
            FUSED_LINEAR_GELU.mount(block)
        return blocks

    dbl_blocks = make_chain(MMDoubleStreamBlock)
    for block in dbl_blocks:
        assert not any("prev_residual_attn_norm" in k for k in block.state_dict())

    img = torch.randn(1, img_len, hidden_size, device=device, dtype=torch.bfloat16)
    txt = torch.randn(1, txt_len, hidden_size, device=device, dtype=torch.bfloat16)
    vec = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16)
    cos = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)
    sin = torch.randn(img_len, head_dim // 2, device=device, dtype=torch.float32)

    u_img, u_txt = img.clone(), txt.clone()
    for b in dbl_blocks:
        u_img, u_txt = b(u_img, u_txt, vec, (cos, sin))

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
    assert torch.equal(u_img, c_img)
    assert torch.equal(u_txt, c_txt)

    sng_blocks = make_chain(MMSingleStreamBlock)
    x = torch.cat((img, txt), dim=1)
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
    assert torch.equal(u_x, c_x)
