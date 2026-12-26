# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 PixelUMM VAE bit-exact norms and paged FA3 fast path."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    can_use_rmsnorm_4096_bitexact,
    residual_add_rmsnorm_4096_bitexact,
    rmsnorm_4096_bitexact,
)
from sglang.multimodal_gen.configs.models.vaes.nomas import (
    NomasVAEArchConfig,
    NomasVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
    vae_fast_path_state,
)
from sglang.multimodal_gen.runtime.models.vaes.nomas import (
    GenExpertArch,
    NomasPixelUMMDecoder,
    RMSNorm,
    _cached_paged_fa3_plan,
    _flex_attention,
    local_attention_layout,
)


def _is_sm90_cuda() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and current_arch().is_sm(9, 0)
    )


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(
        x.dtype
    )


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@pytest.mark.parametrize("rows", [16, 17, 128, 8800])
@pytest.mark.parametrize("eps", [1e-6, 1e-5])
@torch.inference_mode()
def test_rmsnorm_4096_and_residual_bitexact(rows: int, eps: float):
    torch.manual_seed(1234 + rows)
    x = torch.randn(1, rows, 4096, device="cuda", dtype=torch.bfloat16) * 2.0
    delta = torch.randn(1, rows, 4096, device="cuda", dtype=torch.bfloat16) * 0.5
    weight = torch.randn(4096, device="cuda", dtype=torch.bfloat16)

    assert can_use_rmsnorm_4096_bitexact(x, weight, eps)
    assert can_use_rmsnorm_4096_bitexact(x, weight, eps, delta)

    expected_norm = _ref_rmsnorm(x, weight, eps)
    actual_norm = rmsnorm_4096_bitexact(x, weight, eps)
    assert torch.equal(actual_norm.view(torch.int16), expected_norm.view(torch.int16))

    expected_res = x + delta
    expected_res_norm = _ref_rmsnorm(expected_res, weight, eps)
    actual_res, actual_res_norm = residual_add_rmsnorm_4096_bitexact(
        x, delta, weight, eps
    )
    assert torch.equal(actual_res.view(torch.int16), expected_res.view(torch.int16))
    assert torch.equal(
        actual_res_norm.view(torch.int16), expected_res_norm.view(torch.int16)
    )


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@torch.inference_mode()
def test_rmsnorm_4096_validation_rejects_unsupported():
    x_small = torch.randn(1, 15, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    assert not can_use_rmsnorm_4096_bitexact(x_small, w, 1e-6)
    with pytest.raises(ValueError):
        rmsnorm_4096_bitexact(x_small, w, 1e-6)

    x_ok = torch.randn(1, 16, 4096, device="cuda", dtype=torch.bfloat16)
    assert not can_use_rmsnorm_4096_bitexact(x_ok, w, 1e-4)
    assert not can_use_rmsnorm_4096_bitexact(x_ok.float(), w.float(), 1e-6)
    assert not can_use_rmsnorm_4096_bitexact(x_ok, w, 1e-6, x_ok[:, :8])


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@pytest.mark.parametrize(
    "grid,expect_plan",
    [
        ((2, 22, 40), True),  # 3x5 tiles (640x352 spatial grid), all tiles % 16 == 0
        ((2, 44, 80), True),  # 6x10 tiles (1280x704 spatial grid), all tiles % 16 == 0
        ((2, 16, 16), False),  # 2x2 tiles -> full attention (None)
        ((1, 18, 34), False),  # border tile 1x2x2=4 tokens not divisible by 16 -> None
    ],
)
@torch.inference_mode()
def test_paged_fa3_plan_geometry_and_flex_parity(
    grid: tuple[int, int, int], expect_plan: bool
):
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    plan = _cached_paged_fa3_plan(grid, 8, "cuda:0")
    assert (plan is not None) == expect_plan
    if not expect_plan:
        return

    frames, height, width = grid
    n_tokens = frames * height * width
    torch.manual_seed(77)
    q = torch.randn(1, n_tokens, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, n_tokens, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, n_tokens, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5

    perm_f, inv_f, bmask = local_attention_layout(grid, 8, torch.device("cuda:0"))
    out_flex = _flex_attention(
        q[:, perm_f].transpose(1, 2),
        k[:, perm_f].transpose(1, 2),
        v[:, perm_f].transpose(1, 2),
        bmask,
    ).transpose(1, 2)[0, inv_f]

    qp = q[0, plan.perm].contiguous()
    kp = k[0, plan.perm].contiguous().view(-1, plan.page_size, 8, 128)
    vp = v[0, plan.perm].contiguous().view(-1, plan.page_size, 8, 128)
    out_paged = flash_attn_with_kvcache(
        qp,
        kp,
        vp,
        cache_seqlens=plan.cache_seqlens,
        page_table=plan.page_table,
        cu_seqlens_q=plan.cu_seqlens_q,
        max_seqlen_q=plan.max_seqlen_q,
        pack_gqa=True,
    )[plan.inverse]

    diff = (out_flex.float() - out_paged.float()).abs()
    assert diff.max().item() < 2e-3
    assert diff.mean().item() < 1e-4


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@torch.inference_mode()
def test_nomas_pixelumm_quality_gate_and_end_to_end_parity():
    torch.manual_seed(9001)
    arch = NomasVAEArchConfig(
        hidden_size=4096,
        intermediate_size=512,
        num_layers=2,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        local_attention_tile=8,
        num_steps=1,
        temporal_window_latents=2,
        temporal_overlap_latents=0,
    )
    vae = (
        NomasPixelUMMDecoder(NomasVAEConfig(arch_config=arch)).cuda().bfloat16().eval()
    )
    assert vae_fast_path_state(vae) == (False, False)

    # 3x5 tiles (spatial 22x40 tokens -> 11x20 latents)
    latent = torch.randn(1, 32, 2, 11, 20, device="cuda", dtype=torch.bfloat16) * 0.2

    # Default outside scope is exact; quality="exact" must be 100% bit-identical to outside scope.
    out_unscoped = vae.decode(latent, return_dict=False)[0]
    with use_vae_decode_quality(vae, "exact"):
        assert vae_fast_path_state(vae) == (False, False)
        out_exact = vae.decode(latent, return_dict=False)[0]
    assert torch.equal(out_exact, out_unscoped)

    # quality="lossless" activates Hopper paged FA3 and matches exact output tightly.
    with use_vae_decode_quality(vae, "lossless"):
        assert vae_fast_path_state(vae) == (True, False)
        out_lossless = vae.decode(latent, return_dict=False)[0]
    assert vae_fast_path_state(vae) == (False, False)
    diff = (out_exact.float() - out_lossless.float()).abs()
    assert diff.max().item() < 5e-2
    assert diff.mean().item() < 5e-3

    # Full-attention small grid (2x2 tiles -> latent 8x8 -> 16x16 tokens) also matches tightly.
    latent_small = (
        torch.randn(1, 32, 2, 8, 8, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    with use_vae_decode_quality(vae, "exact"):
        small_exact = vae.decode(latent_small, return_dict=False)[0]
    with use_vae_decode_quality(vae, "lossless"):
        small_lossless = vae.decode(latent_small, return_dict=False)[0]
    assert (small_exact.float() - small_lossless.float()).abs().mean().item() < 5e-3

    # Batch > 1 falls back cleanly to exact FlexAttention without error.
    latent_b2 = latent.repeat(2, 1, 1, 1, 1)
    with use_vae_decode_quality(vae, "lossless"):
        out_b2 = vae.decode(latent_b2, return_dict=False)[0]
    assert out_b2.shape == (2, 3, 8, 352, 640)


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@torch.inference_mode()
def test_rmsnorm_module_uses_sm90_bitexact_path():
    torch.manual_seed(55)
    norm = RMSNorm(4096, 1e-6).cuda().bfloat16()
    norm.weight.data.normal_(1.0, 0.2)
    x = torch.randn(1, 64, 4096, device="cuda", dtype=torch.bfloat16)
    expected = _ref_rmsnorm(x, norm.weight, 1e-6)
    actual = norm(x)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _is_sm90_cuda(), reason="requires Hopper SM90 CUDA")
@pytest.mark.parametrize(
    "tokens,heads,batch", [(17, 8, 1), (1025, 32, 1), (2049, 8, 2), (16384, 32, 1)]
)
@torch.inference_mode()
def test_qk_norm_mrope_onepass_bitexact(tokens: int, heads: int, batch: int):
    from sglang.kernels.ops.diffusion import fused_nomas_qk_norm_mrope_onepass
    from sglang.multimodal_gen.runtime.models.vaes.nomas import (
        GenAttention,
        apply_mrope,
    )

    torch.manual_seed(909 + tokens + heads)
    attn = GenAttention(GenExpertArch(hidden_size=128)).cuda().bfloat16()
    attn.q_norm_t.weight.normal_()
    attn.q_norm_hw.weight.normal_()
    x = torch.randn(batch, tokens, heads, 128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(1, tokens, 1, 128, device="cuda")
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()

    t_part, hw_part = x.float().chunk(2, dim=-1)
    norm_t = attn.q_norm_t.weight * (
        t_part * torch.rsqrt(t_part.pow(2).mean(-1, keepdim=True) + attn.q_norm_t.eps)
    )
    norm_hw = attn.q_norm_hw.weight * (
        hw_part
        * torch.rsqrt(hw_part.pow(2).mean(-1, keepdim=True) + attn.q_norm_hw.eps)
    )
    expected = apply_mrope(
        torch.cat((norm_t, norm_hw), dim=-1), cos, sin, (64, 32, 32)
    ).to(x.dtype)
    actual = fused_nomas_qk_norm_mrope_onepass(
        x, attn.q_norm_t.eps, attn.q_norm_t.weight, attn.q_norm_hw.weight, cos, sin
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    # Through GenAttention._prepare_qk on SM90 must also stay bitwise exact.
    via_module = attn._prepare_qk(x, cos, sin, attn.q_norm_t, attn.q_norm_hw, x.dtype)
    assert torch.equal(via_module.view(torch.int16), expected.view(torch.int16))
