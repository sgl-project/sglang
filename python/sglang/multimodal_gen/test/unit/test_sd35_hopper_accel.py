# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Stable Diffusion 3 / 3.5 fused CUDA kernels and block fast path."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.attention import JointTransformerBlock

from sglang.kernels.ops.diffusion import (
    sd3_dual_gated_res_layernorm_mod,
    sd3_gated_res_add,
    sd3_gated_res_layernorm_mod,
    sd3_layernorm_dual_mod,
    sd3_layernorm_mod,
    sd3_qkv_rmsnorm_cat,
)
from sglang.multimodal_gen.runtime.models.dits.stablediffusion3 import (
    _pack_qkv_views,
    _try_fused_joint_block,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for SD3 fused kernels"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [1536, 2432])
def test_sd3_layernorm_and_gated_res_kernels(dtype: torch.dtype, dim: int) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    bsz, seq_len = 2, 67
    x = torch.randn(bsz, seq_len, dim, device=device, dtype=dtype)
    y1 = torch.randn(bsz, seq_len, dim, device=device, dtype=dtype)
    y2 = torch.randn(bsz, seq_len, dim, device=device, dtype=dtype)
    sh1 = torch.randn(bsz, dim, device=device, dtype=dtype)
    sc1 = torch.randn(bsz, dim, device=device, dtype=dtype)
    sh2 = torch.randn(bsz, dim, device=device, dtype=dtype)
    sc2 = torch.randn(bsz, dim, device=device, dtype=dtype)
    g1 = torch.randn(bsz, dim, device=device, dtype=dtype)
    g2 = torch.randn(bsz, dim, device=device, dtype=dtype)

    # 1. layernorm_mod vs FP64 oracle
    out = sd3_layernorm_mod(x, sh1, sc1, 1e-6)
    ref_fp64 = (
        F.layer_norm(x.double(), (dim,), eps=1e-6) * (1.0 + sc1.double()[:, None])
        + sh1.double()[:, None]
    )
    pt_ref = (
        F.layer_norm(x.float(), (dim,), eps=1e-6) * (1 + sc1)[:, None].float()
        + sh1[:, None].float()
    ).to(dtype)
    assert (out.double() - ref_fp64).pow(2).mean().sqrt() <= (
        pt_ref.double() - ref_fp64
    ).pow(2).mean().sqrt() * 1.15

    # 2. layernorm_dual_mod
    o1, o2 = sd3_layernorm_dual_mod(x, sh1, sc1, sh2, sc2, 1e-6)
    assert torch.equal(o1, out)
    assert torch.equal(o2, sd3_layernorm_mod(x, sh2, sc2, 1e-6))

    # 3. gated_res_layernorm_mod
    res, norm_out = sd3_gated_res_layernorm_mod(x, y1, g1, sh1, sc1, 1e-6)
    ref_res = x + g1[:, None] * y1
    assert torch.equal(res, ref_res)
    assert torch.equal(norm_out, sd3_layernorm_mod(ref_res, sh1, sc1, 1e-6))

    # 4. dual_gated_res_layernorm_mod
    res_d, norm_d = sd3_dual_gated_res_layernorm_mod(x, y1, g1, y2, g2, sh1, sc1, 1e-6)
    ref_res_d = x + g1[:, None] * y1 + g2[:, None] * y2
    assert torch.equal(res_d, ref_res_d)
    assert torch.equal(norm_d, sd3_layernorm_mod(ref_res_d, sh1, sc1, 1e-6))

    # 5. gated_res_add
    ga = sd3_gated_res_add(x, y1, g1)
    assert torch.equal(ga, ref_res)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("has_norm", [True, False])
@pytest.mark.parametrize("with_txt", [True, False])
def test_sd3_qkv_rmsnorm_cat(head_dim: int, has_norm: bool, with_txt: bool) -> None:
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    bsz, l_img, l_txt, num_heads = 2, 37, 19, 12
    dim = num_heads * head_dim

    img_qkv = torch.randn(bsz, l_img, 3 * dim, device=device, dtype=dtype)
    txt_qkv = (
        torch.randn(bsz, l_txt, 3 * dim, device=device, dtype=dtype)
        if with_txt
        else None
    )
    wq = torch.randn(head_dim, device=device, dtype=dtype) if has_norm else None
    wk = torch.randn(head_dim, device=device, dtype=dtype) if has_norm else None
    waq = (
        torch.randn(head_dim, device=device, dtype=dtype)
        if (has_norm and with_txt)
        else None
    )
    wak = (
        torch.randn(head_dim, device=device, dtype=dtype)
        if (has_norm and with_txt)
        else None
    )

    q, k, v = sd3_qkv_rmsnorm_cat(
        img_qkv, txt_qkv, wq, wk, waq, wak, num_heads, head_dim, 1e-6
    )

    def ref_rmsnorm(t: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        if w is None:
            return t
        var = t.float().pow(2).mean(-1, keepdim=True)
        return (t.float() * torch.rsqrt(var + 1e-6)).to(dtype) * w

    iq, ik, iv = img_qkv.chunk(3, dim=-1)
    iq = ref_rmsnorm(iq.view(bsz, l_img, num_heads, head_dim), wq)
    ik = ref_rmsnorm(ik.view(bsz, l_img, num_heads, head_dim), wk)
    iv = iv.view(bsz, l_img, num_heads, head_dim)
    if with_txt:
        tq, tk, tv = txt_qkv.chunk(3, dim=-1)
        tq = ref_rmsnorm(tq.view(bsz, l_txt, num_heads, head_dim), waq)
        tk = ref_rmsnorm(tk.view(bsz, l_txt, num_heads, head_dim), wak)
        tv = tv.view(bsz, l_txt, num_heads, head_dim)
        rq = torch.cat([iq, tq], dim=1)
        rk = torch.cat([ik, tk], dim=1)
        rv = torch.cat([iv, tv], dim=1)
    else:
        rq, rk, rv = iq, ik, iv

    assert torch.equal(v, rv)
    assert torch.allclose(q, rq, atol=2e-2, rtol=1e-2)
    assert torch.allclose(k, rk, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "use_dual,context_pre_only,qk_norm",
    [
        (False, False, "rms_norm"),
        (True, False, "rms_norm"),
        (False, True, "rms_norm"),
        (False, False, None),
    ],
)
def test_sd3_fused_joint_block_matches_diffusers(
    use_dual: bool, context_pre_only: bool, qk_norm: str | None
) -> None:
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, num_heads, head_dim = 1536, 24, 64
    block = (
        JointTransformerBlock(
            dim=dim,
            num_attention_heads=num_heads,
            attention_head_dim=head_dim,
            context_pre_only=context_pre_only,
            qk_norm=qk_norm,
            use_dual_attention=use_dual,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    h = torch.randn(1, 64, dim, device=device, dtype=dtype)
    c = torch.randn(1, 33, dim, device=device, dtype=dtype)
    t = torch.randn(1, dim, device=device, dtype=dtype)

    # Verify zero-extra-VRAM view packing preserves state_dict identically.
    sd_before = {k: v.clone() for k, v in block.state_dict().items()}
    with torch.no_grad():
        ref_c, ref_h = block(h, c, t)
        res_exact = _try_fused_joint_block(block, h, c, F.silu(t), allow_lossless=False)
        res_lossless = _try_fused_joint_block(
            block, h, c, F.silu(t), allow_lossless=True
        )

    assert res_exact is not None and res_lossless is not None
    sd_after = block.state_dict()
    assert sd_before.keys() == sd_after.keys()
    for k in sd_before:
        assert torch.equal(sd_before[k], sd_after[k]), f"state_dict drift on {k}"

    # Verify packed views share exact underlying storage.
    packed = _pack_qkv_views(
        block.attn.to_q, block.attn.to_k, block.attn.to_v, block.attn, "_sgl_packed_qkv"
    )
    assert packed is not None
    assert block.attn.to_q.weight.data_ptr() == packed[0].data_ptr()

    for cand_c, cand_h in (res_exact, res_lossless):
        assert torch.allclose(cand_h, ref_h, atol=5e-2, rtol=2e-2)
        if context_pre_only:
            assert cand_c is None
        else:
            assert cand_c is not None
            assert torch.allclose(cand_c, ref_c, atol=5e-2, rtol=2e-2)
