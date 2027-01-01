# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wan2.2-S2V CUDA JIT fusions, request caching, and quality-tier gates."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    WAN_S2V_FUSED_OPS,
    wan_s2v_prefix_res_add_seg_ln_mod,
    wan_s2v_qk_rmsnorm_rope,
    wan_s2v_qkv_rmsnorm_rope,
    wan_s2v_res_add_seg_ln_mod,
    wan_s2v_rope_fp64_qk,
    wan_s2v_seg_gate_res,
    wan_s2v_seg_gate_res_adain_prefix,
    wan_s2v_seg_gate_res_affine_ln,
    wan_s2v_seg_gate_res_next_ln_mod,
    wan_s2v_seg_ln_mod,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    FP32LayerNorm,
    LayerNormScaleShift,
    RMSNorm,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.wan_s2v import (
    WanModelS2V,
    rope_apply,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def _eager_seg_ln_mod(norm, x, shift, scale, seg_cut):
    seg_idx = [0, seg_cut, x.size(1)]
    return torch.cat(
        [
            norm(
                x[:, seg_idx[i] : seg_idx[i + 1]],
                shift[:, i : i + 1],
                scale[:, i : i + 1],
            )
            for i in range(2)
        ],
        dim=1,
    )


def _eager_seg_gate_res(x, y, gate, seg_cut):
    seg_idx = [0, seg_cut, x.size(1)]
    ys = torch.cat(
        [
            y[:, seg_idx[i] : seg_idx[i + 1]].float() * gate[:, i : i + 1]
            for i in range(2)
        ],
        dim=1,
    )
    return x + ys.to(dtype=x.dtype)


@requires_cuda
@pytest.mark.parametrize(
    "batch,seq,heads,head_dim", [(1, 257, 8, 128), (2, 128, 4, 64)]
)
@torch.no_grad()
def test_rope_fp64_qk_bit_exact(batch, seq, heads, head_dim):
    torch.manual_seed(0)
    q = torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(batch, seq, head_dim // 2, device="cuda", dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angles), angles).unsqueeze(2)
    cos = freqs.real.squeeze(2).contiguous()
    sin = freqs.imag.squeeze(2).contiguous()

    ref_q = rope_apply(q, None, freqs)
    ref_k = rope_apply(k, None, freqs)
    got_q, got_k = wan_s2v_rope_fp64_qk(q, k, cos, sin, head_dim)
    assert torch.equal(got_q, ref_q)
    assert torch.equal(got_k, ref_k)


@requires_cuda
@pytest.mark.parametrize("seg_cut", [0, 73, 192])
@torch.no_grad()
def test_seg_gate_res_bit_exact(seg_cut):
    torch.manual_seed(1)
    x = torch.randn(2, 192, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(2, 192, 512, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(2, 2, 512, device="cuda", dtype=torch.float32) * 0.25
    ref = _eager_seg_gate_res(x, y, gate, seg_cut)
    got = wan_s2v_seg_gate_res(x, y, gate, seg_cut)
    assert torch.equal(got, ref)


@requires_cuda
@torch.no_grad()
def test_qkv_rmsnorm_rope_fp64_oracle():
    torch.manual_seed(2)
    b, s, h, hd = 2, 193, 8, 128
    d = h * hd
    qkv = torch.randn(b, s, 3 * d, device="cuda", dtype=torch.bfloat16)
    q_in, k_in, v_in = [t.contiguous() for t in qkv.chunk(3, dim=-1)]
    norm_q = RMSNorm(d, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    norm_k = RMSNorm(d, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    norm_q.weight.uniform_(0.5, 1.5)
    norm_k.weight.uniform_(0.5, 1.5)
    angles = torch.randn(b, s, hd // 2, device="cuda", dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angles), angles).unsqueeze(2)
    cos = freqs.real.squeeze(2).contiguous()
    sin = freqs.imag.squeeze(2).contiguous()

    ref_q = rope_apply(norm_q(q_in).view(b, s, h, hd), None, freqs)
    ref_k = rope_apply(norm_k(k_in).view(b, s, h, hd), None, freqs)

    got_q, got_k, got_v = wan_s2v_qkv_rmsnorm_rope(
        qkv, norm_q.weight, norm_k.weight, cos, sin, hd, 1e-6
    )
    got_q2, got_k2 = wan_s2v_qk_rmsnorm_rope(
        q_in, k_in, norm_q.weight, norm_k.weight, cos, sin, hd, 1e-6
    )
    assert torch.equal(got_v, v_in.view(b, s, h, hd))
    assert torch.equal(got_q, got_q2)
    assert torch.equal(got_k, got_k2)

    q64 = q_in.double()
    qn64 = (
        q64
        / torch.sqrt(q64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * norm_q.weight.double()
    ).view(b, s, h, hd)
    oracle_q = torch.view_as_real(
        torch.view_as_complex(qn64.reshape(b, s, h, hd // 2, 2)) * freqs
    ).flatten(3)
    assert_error_no_worse_than_reference(
        reference_fp64=oracle_q,
        baseline=ref_q,
        candidate=got_q,
        label="wan_s2v_qkv_rmsnorm_rope Q",
    )
    k64 = k_in.double()
    kn64 = (
        k64
        / torch.sqrt(k64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        * norm_k.weight.double()
    ).view(b, s, h, hd)
    oracle_k = torch.view_as_real(
        torch.view_as_complex(kn64.reshape(b, s, h, hd // 2, 2)) * freqs
    ).flatten(3)
    assert_error_no_worse_than_reference(
        reference_fp64=oracle_k,
        baseline=ref_k,
        candidate=got_k,
        label="wan_s2v_qkv_rmsnorm_rope K",
    )


@requires_cuda
@torch.no_grad()
def test_segmented_resnorm_kernels_fp64_oracle():
    torch.manual_seed(3)
    b, s, d, seg_cut, nf = 2, 240, 1024, 180, 3
    x = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(b, 2, d, device="cuda", dtype=torch.float32) * 0.2
    scale = torch.randn(b, 2, d, device="cuda", dtype=torch.float32) * 0.2
    gate = torch.randn(b, 2, d, device="cuda", dtype=torch.float32) * 0.2
    norm_ss = LayerNormScaleShift(
        d, eps=1e-6, elementwise_affine=False, dtype=torch.float32
    ).to("cuda")
    norm3 = FP32LayerNorm(d, eps=1e-6, elementwise_affine=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    norm3.weight.uniform_(0.5, 1.5)
    norm3.bias.uniform_(-0.2, 0.2)

    # 1. seg_ln_mod
    base_ln = _eager_seg_ln_mod(norm_ss, x, shift, scale, seg_cut)
    got_ln = wan_s2v_seg_ln_mod(x, shift, scale, seg_cut, 1e-6)
    x64 = x.double()
    m = x64.mean(dim=-1, keepdim=True)
    n64 = (x64 - m) / torch.sqrt((x64 - m).pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    oracle_ln = torch.cat(
        [
            n64[:, :seg_cut] * (1.0 + scale[:, 0:1].double()) + shift[:, 0:1].double(),
            n64[:, seg_cut:] * (1.0 + scale[:, 1:2].double()) + shift[:, 1:2].double(),
        ],
        dim=1,
    )
    assert_error_no_worse_than_reference(
        reference_fp64=oracle_ln,
        baseline=base_ln,
        candidate=got_ln,
        label="wan_s2v_seg_ln_mod",
    )

    # 2. gate_res_affine_ln
    ref_xn = _eager_seg_gate_res(x, y, gate, seg_cut)
    ref_n3 = norm3(ref_xn)
    got_xn, got_n3 = wan_s2v_seg_gate_res_affine_ln(
        x, y, gate, norm3.weight.float(), norm3.bias.float(), seg_cut, 1e-6
    )
    assert torch.equal(got_xn, ref_xn)
    xn64 = ref_xn.double()
    m3 = xn64.mean(dim=-1, keepdim=True)
    oracle_n3 = (xn64 - m3) / torch.sqrt(
        (xn64 - m3).pow(2).mean(dim=-1, keepdim=True) + 1e-6
    ) * norm3.weight.double() + norm3.bias.double()
    assert_error_no_worse_than_reference(
        reference_fp64=oracle_n3,
        baseline=ref_n3,
        candidate=got_n3,
        label="wan_s2v_seg_gate_res_affine_ln",
    )

    # 3. res_add_seg_ln_mod
    ref_x2 = x + y
    ref_n2 = _eager_seg_ln_mod(norm_ss, ref_x2, shift, scale, seg_cut)
    got_x2, got_n2 = wan_s2v_res_add_seg_ln_mod(x, y, shift, scale, seg_cut, 1e-6)
    assert torch.equal(got_x2, ref_x2)
    x2_64 = ref_x2.double()
    m2 = x2_64.mean(dim=-1, keepdim=True)
    n2_64 = (x2_64 - m2) / torch.sqrt(
        (x2_64 - m2).pow(2).mean(dim=-1, keepdim=True) + 1e-6
    )
    oracle_n2 = torch.cat(
        [
            n2_64[:, :seg_cut] * (1.0 + scale[:, 0:1].double())
            + shift[:, 0:1].double(),
            n2_64[:, seg_cut:] * (1.0 + scale[:, 1:2].double())
            + shift[:, 1:2].double(),
        ],
        dim=1,
    )
    assert_error_no_worse_than_reference(
        reference_fp64=oracle_n2,
        baseline=ref_n2,
        candidate=got_n2,
        label="wan_s2v_res_add_seg_ln_mod",
    )

    # 4. gate_res_next_ln_mod
    got_x3, got_nnext = wan_s2v_seg_gate_res_next_ln_mod(
        x, y, gate, shift, scale, seg_cut, 1e-6
    )
    assert torch.equal(got_x3, ref_xn)
    assert torch.allclose(
        got_nnext.float(),
        _eager_seg_ln_mod(norm_ss, ref_xn, shift, scale, seg_cut).float(),
        atol=0.05,
        rtol=1e-2,
    )

    # 5. gate_res_adain_prefix
    adain_sh = torch.randn(b * nf, d, device="cuda", dtype=torch.float32) * 0.2
    adain_sc = torch.randn(b * nf, d, device="cuda", dtype=torch.float32) * 0.2
    got_xa, got_ad = wan_s2v_seg_gate_res_adain_prefix(
        x, y, gate, adain_sh, adain_sc, seg_cut, seg_cut, nf, 1e-5
    )
    assert torch.equal(got_xa, ref_xn)
    inp = ref_xn[:, :seg_cut].reshape(b * nf, seg_cut // nf, d)
    ref_ad = (
        (
            F.layer_norm(inp.float(), (d,), eps=1e-5) * (1.0 + adain_sc[:, None, :])
            + adain_sh[:, None, :]
        )
        .to(torch.bfloat16)
        .view(b, seg_cut, d)
    )
    assert torch.allclose(got_ad.float(), ref_ad.float(), atol=0.05, rtol=1e-2)

    # 6. prefix_res_add_seg_ln_mod
    res_pref = torch.randn(b, seg_cut, d, device="cuda", dtype=torch.bfloat16)
    ref_xp = x.clone()
    ref_xp[:, :seg_cut] = ref_xp[:, :seg_cut] + res_pref
    got_xp, got_np = wan_s2v_prefix_res_add_seg_ln_mod(
        x, res_pref, shift, scale, seg_cut, seg_cut, 1e-6
    )
    assert torch.equal(got_xp, ref_xp)
    assert torch.allclose(
        got_np.float(),
        _eager_seg_ln_mod(norm_ss, ref_xp, shift, scale, seg_cut).float(),
        atol=0.05,
        rtol=1e-2,
    )


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@pytest.mark.parametrize("drop_motion_frames", [True, False])
@torch.no_grad()
def test_mini_wan_s2v_model_lossless_and_cache_invalidation(drop_motion_frames):
    torch.manual_seed(7)
    model = WanModelS2V(
        cond_dim=16,
        audio_dim=64,
        num_audio_token=2,
        enable_adain=True,
        adain_mode="attn_norm",
        audio_inject_layers=(0, 2),
        zero_init=False,
        zero_timestep=True,
        enable_motioner=False,
        add_last_motion=True,
        enable_framepack=True,
        patch_size=(1, 2, 2),
        text_len=16,
        in_dim=16,
        dim=256,
        ffn_dim=512,
        freq_dim=64,
        text_dim=64,
        out_dim=16,
        num_heads=4,
        num_layers=3,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    ).to(device="cuda", dtype=torch.bfloat16)
    model.freqs = model.freqs.to("cuda")
    model.frame_packer.freqs = model.frame_packer.freqs.to("cuda")
    model.frame_packer.zip_frame_buckets = model.frame_packer.zip_frame_buckets.to(
        "cuda"
    )
    for name, param in model.named_parameters():
        if "norm" in name and name.endswith("weight"):
            param.fill_(1.0)
        elif name.endswith("bias"):
            param.zero_()
        else:
            param.normal_(mean=0.0, std=0.02)
    model.eval()
    for blk in model.blocks:
        assert blk.self_attn.maybe_pack_qkv()

    x = [torch.randn(16, 4, 8, 8, device="cuda", dtype=torch.bfloat16)]
    t = torch.tensor([500.0], device="cuda", dtype=torch.float32)
    ctx1 = [torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)]
    ctx2 = [torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)]
    ref = torch.randn(1, 16, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    motion = torch.randn(1, 16, 5, 8, 8, device="cuda", dtype=torch.bfloat16)
    cond = torch.randn(1, 16, 4, 8, 8, device="cuda", dtype=torch.bfloat16)
    aud1 = torch.randn(1, 25, 64, 16, device="cuda", dtype=torch.bfloat16)
    aud2 = torch.zeros_like(aud1)

    def run(ctx, aud):
        with (
            torch.inference_mode(),
            torch.amp.autocast("cuda", dtype=torch.bfloat16),
            set_forward_context(current_timestep=0, attn_metadata=None),
        ):
            return model(
                x,
                t,
                ctx,
                64,
                ref_latents=ref,
                motion_latents=motion,
                cond_states=cond,
                audio_input=aud,
                motion_frames=(5, 2),
                drop_motion_frames=drop_motion_frames,
            )[0]

    # Exact path (fusions unmounted)
    out_exact_1 = run(ctx1, aud1)
    out_exact_1_repeat = run(ctx1, aud1)
    assert torch.equal(out_exact_1, out_exact_1_repeat)

    # Lossless path (fusions mounted)
    assert WAN_S2V_FUSED_OPS.mount(model)
    assert FUSED_LINEAR_GELU.mount(model)
    try:
        out_lossless_1 = run(ctx1, aud1)
        out_lossless_1_repeat = run(ctx1, aud1)
        assert torch.equal(out_lossless_1, out_lossless_1_repeat)
        rel_l2 = (
            (out_lossless_1 - out_exact_1).pow(2).sum().sqrt()
            / out_exact_1.pow(2).sum().sqrt()
        ).item()
        assert rel_l2 < 0.03, f"Unexpected rel_l2={rel_l2}"

        # Cache must NOT return stale output when audio or prompt changes
        out_lossless_2 = run(ctx2, aud2)
        assert not torch.allclose(out_lossless_1, out_lossless_2, atol=1e-3)
    finally:
        WAN_S2V_FUSED_OPS.unmount(model)
        FUSED_LINEAR_GELU.unmount(model)
