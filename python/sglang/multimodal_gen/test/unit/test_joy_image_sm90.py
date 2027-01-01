# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites import joy_image_sm90_site as site
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.joy_image import (
    MMDoubleStreamBlock,
    _joy_complex_freqs,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _require_sm90():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper SM90-only test")


@torch.inference_mode()
def test_sm90_add_gate_layernorm_mod_accuracy_and_cudagraph():
    _require_sm90()
    ops = site._get_ops()
    assert ops is not None

    torch.manual_seed(17)
    device = torch.device("cuda")
    b, l, d = 1, 2048, 4096
    res = torch.randn(b, l, d, device=device, dtype=torch.bfloat16)
    upd = torch.randn(b, l, d, device=device, dtype=torch.bfloat16)
    gate_tbl = torch.randn(1, 6, d, device=device, dtype=torch.bfloat16) * 0.1
    next_tbl = torch.randn(1, 6, d, device=device, dtype=torch.bfloat16) * 0.1
    vec = torch.randn(b, 6, d, device=device, dtype=torch.bfloat16) * 0.1

    ln = LayerNormScaleShift(d, eps=1e-6, elementwise_affine=False).to(device)
    g_mods = [o.squeeze(1) for o in (gate_tbl + vec).chunk(6, dim=1)]
    n_mods = [o.squeeze(1) for o in (next_tbl + vec).chunk(6, dim=1)]
    ref_res = torch.addcmul(res, upd, g_mods[2].unsqueeze(1))
    ref_norm = ln(ref_res, shift=n_mods[0], scale=n_mods[1])

    # FP32 oracle
    ora_res = (
        (res.float() + upd.float() * g_mods[2].float().unsqueeze(1))
        .to(torch.bfloat16)
        .float()
    )
    mean = ora_res.mean(dim=-1, keepdim=True)
    var = ((ora_res - mean) ** 2).mean(dim=-1, keepdim=True)
    ora_norm = (ora_res - mean) * torch.rsqrt(var + 1e-6) * (
        1.0 + n_mods[1].float().unsqueeze(1)
    ) + n_mods[0].float().unsqueeze(1)

    cand_res = res.clone()
    cand_norm = torch.empty_like(res)
    ops.add_gate_layernorm_mod(
        cand_res, upd, gate_tbl, next_tbl, vec, cand_norm, 2, 0, 2, 1e-6
    )

    assert torch.equal(cand_res, ref_res)
    rms_main = (ref_norm.float() - ora_norm).pow(2).mean().sqrt().item()
    rms_cand = (cand_norm.float() - ora_norm).pow(2).mean().sqrt().item()
    assert rms_cand <= rms_main * 1.01

    # CUDA Graph capture & mutated replay
    g_res = res.clone()
    g_upd = upd.clone()
    g_vec = vec.clone()
    g_out = torch.empty_like(res)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops.add_gate_layernorm_mod(
            g_res, g_upd, gate_tbl, next_tbl, g_vec, g_out, 2, 0, 2, 1e-6
        )
    g_res.copy_(res * 0.5)
    g_upd.copy_(upd * -0.25)
    g_vec.copy_(vec * 1.25)
    g.replay()

    exp_res = res * 0.5
    exp_out = torch.empty_like(res)
    ops.add_gate_layernorm_mod(
        exp_res, upd * -0.25, gate_tbl, next_tbl, vec * 1.25, exp_out, 2, 0, 2, 1e-6
    )
    assert torch.equal(g_res, exp_res)
    assert torch.equal(g_out, exp_out)


@torch.inference_mode()
def test_sm90_joint_qkv_qknorm_rope_accuracy():
    _require_sm90()
    ops = site._get_ops()
    assert ops is not None

    torch.manual_seed(23)
    device = torch.device("cuda")
    b, l_img, l_txt, h, hd = 1, 2048, 256, 32, 128
    d = h * hd
    img_qkv = torch.randn(b, l_img, 3 * d, device=device, dtype=torch.bfloat16)
    txt_qkv = torch.randn(b, l_txt, 3 * d, device=device, dtype=torch.bfloat16)
    iqn = RMSNorm(hd, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    ikn = RMSNorm(hd, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    tqn = RMSNorm(hd, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    tkn = RMSNorm(hd, eps=1e-6).to(device=device, dtype=torch.bfloat16)
    for n in (iqn, ikn, tqn, tkn):
        n.weight.data.uniform_(0.5, 1.5)
    vis_cs = torch.randn(l_img, hd, device=device, dtype=torch.float32)

    # Reference
    iq, ik, iv = img_qkv.view(b, l_img, 3, h, hd).unbind(dim=2)
    iq_ref, ik_ref = apply_qk_norm_with_optional_rope(
        q=iq.contiguous(),
        k=ik.contiguous(),
        q_norm=iqn,
        k_norm=ikn,
        head_dim=hd,
        cos_sin_cache=vis_cs,
        freqs_complex=_joy_complex_freqs(vis_cs),
        is_neox=False,
        allow_inplace=True,
    )
    tq, tk, tv = txt_qkv.view(b, l_txt, 3, h, hd).unbind(dim=2)
    tq_ref, tk_ref = apply_qk_norm_with_optional_rope(
        q=tq.contiguous(),
        k=tk.contiguous(),
        q_norm=tqn,
        k_norm=tkn,
        head_dim=hd,
        cos_sin_cache=None,
        freqs_complex=None,
        is_neox=False,
        allow_inplace=True,
    )
    rq = torch.cat([iq_ref, tq_ref], dim=1)
    rk = torch.cat([ik_ref, tk_ref], dim=1)
    rv = torch.cat([iv, tv], dim=1)

    jq = torch.empty_like(rq)
    jk = torch.empty_like(rk)
    jv = torch.empty_like(rv)
    ops.joint_qkv_qknorm_rope(
        img_qkv,
        txt_qkv,
        iqn.weight,
        ikn.weight,
        tqn.weight,
        tkn.weight,
        vis_cs,
        site._get_dummy_f32(device),
        jq,
        jk,
        jv,
        0,
        1e-6,
    )
    assert torch.equal(jv, rv)
    assert (jq.float() - rq.float()).pow(2).mean().sqrt().item() < 1e-4
    assert (jk.float() - rk.float()).pow(2).mean().sqrt().item() < 1e-4


@torch.inference_mode()
def test_sm90_quack_mlp_gelu_and_qkv_accuracy():
    _require_sm90()
    torch.manual_seed(31)
    device = torch.device("cuda")
    m, k, n_mlp = 2048, 4096, 16384
    x = torch.randn(1, m, k, device=device, dtype=torch.bfloat16)

    w_mlp = torch.randn(n_mlp, k, device=device, dtype=torch.bfloat16) * (k**-0.5)
    b_mlp = torch.randn(n_mlp, device=device, dtype=torch.bfloat16) * 0.05
    oracle_mlp = F.gelu(
        F.linear(x.float(), w_mlp.float(), b_mlp.float()), approximate="tanh"
    )
    base_mlp = F.gelu(F.linear(x, w_mlp, b_mlp), approximate="tanh")
    cand_mlp = site._sm90_mlp_fc_in_gelu(x, w_mlp, b_mlp, use_quack=True)
    rms_base = (base_mlp.float() - oracle_mlp).pow(2).mean().sqrt().item()
    rms_cand = (cand_mlp.float() - oracle_mlp).pow(2).mean().sqrt().item()
    assert rms_cand <= rms_base

    out_2d = torch.empty((m, n_mlp), device=device, dtype=torch.bfloat16)
    cand_mlp_pre = site._sm90_mlp_fc_in_gelu(
        x, w_mlp, b_mlp, use_quack=True, out_2d=out_2d
    )
    assert torch.equal(cand_mlp_pre, cand_mlp)


@torch.inference_mode()
@pytest.mark.usefixtures("single_process_model_parallel")
def test_sm90_full_two_block_parity_and_guards():
    _require_sm90()
    torch.manual_seed(7)
    device = torch.device("cuda")

    class _MiniJoy(nn.Module):
        def __init__(self):
            super().__init__()
            self.sp_size = 1
            self.double_blocks = nn.ModuleList(
                [
                    MMDoubleStreamBlock(
                        hidden_size=4096,
                        heads_num=32,
                        mlp_width_ratio=4.0,
                        supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
                    )
                    for _ in range(2)
                ]
            )
            self.norm_out = nn.LayerNorm(4096, elementwise_affine=False, eps=1e-6)

    model = _MiniJoy().to(device=device, dtype=torch.bfloat16).eval()
    for p in model.parameters():
        if p.ndim >= 2:
            nn.init.normal_(p, std=0.01)
        else:
            nn.init.normal_(p, std=0.02)

    img = torch.randn(1, 2048, 4096, device=device, dtype=torch.bfloat16) * 0.5
    txt = torch.randn(1, 128, 4096, device=device, dtype=torch.bfloat16) * 0.5
    vec = torch.randn(1, 6, 4096, device=device, dtype=torch.bfloat16) * 0.1
    vis_cs = torch.randn(2048, 128, device=device, dtype=torch.float32)

    # Guard: allow_lossless=False (quality="exact") returns None
    assert (
        site.try_run_joy_sm90_double_blocks(
            model,
            img.clone(),
            txt.clone(),
            vec,
            vis_cs,
            None,
            sequence_shard_enabled=False,
            allow_lossless=False,
        )
        is None
    )

    # Guard: forward hook returns None
    handle = model.double_blocks[1].txt_attn_proj.register_forward_hook(
        lambda m, i, o: o
    )
    try:
        assert (
            site.try_run_joy_sm90_double_blocks(
                model,
                img.clone(),
                txt.clone(),
                vec,
                vis_cs,
                None,
                sequence_shard_enabled=False,
                allow_lossless=True,
            )
            is None
        )
    finally:
        handle.remove()

    # Reference 2-block pass
    img_ref, txt_ref = img.clone(), txt.clone()
    vis_complex = _joy_complex_freqs(vis_cs)
    with set_forward_context(current_timestep=0, attn_metadata=None):
        for blk in model.double_blocks:
            img_ref, txt_ref = blk(
                img_ref,
                txt_ref,
                vec,
                vis_freqs_cis=vis_cs,
                txt_freqs_cis=None,
                vis_complex_freqs=vis_complex,
                txt_complex_freqs=None,
                num_replicated_suffix=0,
                fuse_image_gelu=False,
            )
        out_ref = model.norm_out(img_ref)

        out_sm90 = site.try_run_joy_sm90_double_blocks(
            model,
            img.clone(),
            txt.clone(),
            vec,
            vis_cs,
            None,
            sequence_shard_enabled=False,
            allow_lossless=True,
        )
    assert out_sm90 is not None
    rms_diff = (out_sm90.float() - out_ref.float()).pow(2).mean().sqrt().item()
    assert rms_diff < 0.02, f"2-block RMS diff too high: {rms_diff}"
