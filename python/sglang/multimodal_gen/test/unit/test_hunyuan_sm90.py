# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites import hunyuan_sm90_site as site
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.hunyuanvideo import (
    MMDoubleStreamBlock,
    MMSingleStreamBlock,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args


def _require_sm90():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper SM90-only test")


@torch.inference_mode()
def test_hunyuan_sm90_cuda_kernels_vs_fp32_oracle():
    _require_sm90()
    ops = site._get_jit_ops()
    assert ops is not None
    torch.manual_seed(17)
    device = torch.device("cuda")
    b, l_img, l_txt, d, h, hd = 1, 2048, 128, 3072, 24, 128
    l_tot = l_img + l_txt

    x = torch.randn(b, l_tot, d, device=device, dtype=torch.bfloat16)
    u = torch.randn(b, l_tot, d, device=device, dtype=torch.bfloat16)
    shift = torch.randn(b, d, device=device, dtype=torch.bfloat16) * 0.2
    scale = torch.randn(b, d, device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn(b, d, device=device, dtype=torch.bfloat16) * 0.2

    # 1. layernorm_mod vs FP32 oracle
    ln_out = torch.empty_like(x)
    ops.layernorm_mod(x, shift, scale, ln_out, 1e-6)
    xf = x.float()
    oracle_ln = F.layer_norm(xf, (d,), eps=1e-6) * (
        1.0 + scale.float().unsqueeze(1)
    ) + shift.float().unsqueeze(1)
    bf16_ln = F.layer_norm(x, (d,), eps=1e-6) * (
        1.0 + scale.unsqueeze(1)
    ) + shift.unsqueeze(1)
    assert (ln_out.float() - oracle_ln).pow(2).mean().sqrt().item() <= (
        bf16_ln.float() - oracle_ln
    ).pow(2).mean().sqrt().item()

    # 2. add_gate_layernorm_mod vs FP32 oracle
    res = x.clone()
    norm_out = torch.empty_like(x)
    ops.add_gate_layernorm_mod(res, u, gate, shift, scale, norm_out, 1, 1e-6)
    res_orc = xf + u.float() * gate.float().unsqueeze(1)
    norm_orc = F.layer_norm(res_orc, (d,), eps=1e-6) * (
        1.0 + scale.float().unsqueeze(1)
    ) + shift.float().unsqueeze(1)
    res_bf16 = x + u * gate.unsqueeze(1)
    norm_bf16 = F.layer_norm(res_bf16, (d,), eps=1e-6) * (
        1.0 + scale.unsqueeze(1)
    ) + shift.unsqueeze(1)
    assert (norm_out.float() - norm_orc).pow(2).mean().sqrt().item() <= (
        norm_bf16.float() - norm_orc
    ).pow(2).mean().sqrt().item()

    # 3. qkv_qknorm_rope_single vs FP32 oracle
    qkv = torch.randn(b, l_tot, 3 * d, device=device, dtype=torch.bfloat16)
    wq = torch.randn(hd, device=device, dtype=torch.bfloat16) + 1.0
    wk = torch.randn(hd, device=device, dtype=torch.bfloat16) + 1.0
    angles = torch.randn(l_img, hd // 2, device=device, dtype=torch.float32)
    cos = torch.cos(angles).contiguous()
    sin = torch.sin(angles).contiguous()
    jq = torch.empty(b, l_tot, h, hd, device=device, dtype=torch.bfloat16)
    jk = torch.empty_like(jq)
    jv = torch.empty_like(jq)
    ops.qkv_qknorm_rope_single(qkv, wq, wk, cos, sin, jq, jk, jv, l_img, 1e-6)

    q_in = qkv[:, :, :d].view(b, l_tot, h, hd)
    k_in = qkv[:, :, d : 2 * d].view(b, l_tot, h, hd)
    v_in = qkv[:, :, 2 * d :].view(b, l_tot, h, hd)
    assert torch.equal(jv, v_in)

    def _ref_rmsnorm(t, w):
        tf = t.float()
        return tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()

    def _ref_rope(tf):
        x0, x1 = tf[..., 0::2], tf[..., 1::2]
        c = cos.unsqueeze(0).unsqueeze(2)
        s = sin.unsqueeze(0).unsqueeze(2)
        return torch.stack((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).flatten(-2)

    q_orc = _ref_rmsnorm(q_in, wq)
    q_orc[:, :l_img] = _ref_rope(q_orc[:, :l_img])
    k_orc = _ref_rmsnorm(k_in, wk)
    k_orc[:, :l_img] = _ref_rope(k_orc[:, :l_img])
    assert (jq.float() - q_orc).pow(2).mean().sqrt().item() < 5e-3
    assert (jk.float() - k_orc).pow(2).mean().sqrt().item() < 5e-3


@torch.inference_mode()
def test_hunyuan_sm90_mlp_gelu_accuracy_and_fallback():
    _require_sm90()
    torch.manual_seed(23)
    device = torch.device("cuda")
    m, d, ffn = 4096, 3072, 12288
    x = torch.randn(1, m, d, device=device, dtype=torch.bfloat16)
    lin = nn.Linear(d, ffn, bias=True, device=device, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=d**-0.5)
    nn.init.normal_(lin.bias, std=0.05)

    oracle = F.gelu(
        F.linear(x.float(), lin.weight.float(), lin.bias.float()), approximate="tanh"
    )
    unfused = F.gelu(lin(x), approximate="tanh")
    sm90 = site.try_hunyuan_sm90_mlp_gelu(x, lin)
    assert sm90 is not None
    assert (sm90.float() - oracle).pow(2).mean().sqrt().item() <= (
        unfused.float() - oracle
    ).pow(2).mean().sqrt().item()

    # Small M falls back cleanly
    x_small = torch.randn(1, 256, d, device=device, dtype=torch.bfloat16)
    assert site.try_hunyuan_sm90_mlp_gelu(x_small, lin) is None


@pytest.mark.usefixtures("single_process_model_parallel")
@torch.inference_mode()
def test_hunyuan_sm90_double_and_single_blocks_accuracy_and_hooks():
    _require_sm90()
    torch.manual_seed(31)
    device = torch.device("cuda")
    sa = ServerArgs(model_path="dummy", attention_backend="fa")
    set_global_server_args(sa)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        dbl_blocks = nn.ModuleList(
            [
                MMDoubleStreamBlock(
                    hidden_size=3072,
                    num_attention_heads=24,
                    mlp_ratio=4.0,
                    dtype=torch.bfloat16,
                    supported_attention_backends={AttentionBackendEnum.FA},
                )
                .to(device=device, dtype=torch.bfloat16)
                .eval()
                for _ in range(2)
            ]
        )
        sgl_blocks = nn.ModuleList(
            [
                MMSingleStreamBlock(
                    hidden_size=3072,
                    num_attention_heads=24,
                    mlp_ratio=4.0,
                    dtype=torch.bfloat16,
                    supported_attention_backends={AttentionBackendEnum.FA},
                )
                .to(device=device, dtype=torch.bfloat16)
                .eval()
                for _ in range(2)
            ]
        )
    finally:
        torch.set_default_dtype(prev_dtype)

    for blocks in (dbl_blocks, sgl_blocks):
        for p in blocks.parameters():
            nn.init.normal_(p, std=0.01 if p.ndim >= 2 else 0.02)

    b, l_img, l_txt, d = 1, 2048, 128, 3072
    img = torch.randn(b, l_img, d, device=device, dtype=torch.bfloat16) * 0.5
    txt = torch.randn(b, l_txt, d, device=device, dtype=torch.bfloat16) * 0.5
    vec = torch.randn(b, d, device=device, dtype=torch.bfloat16) * 0.2
    angles = torch.randn(l_img, 64, device=device, dtype=torch.float32)
    freqs_cis = (torch.cos(angles).contiguous(), torch.sin(angles).contiguous())

    # Guard: forward hook disables double-block SM90 path cleanly
    h_d = dbl_blocks[0].img_attn_proj.register_forward_hook(lambda m, i, o: o)
    try:
        assert (
            site.try_run_hunyuan_sm90_double_blocks(
                dbl_blocks, img, txt, vec, freqs_cis
            )
            is None
        )
    finally:
        h_d.remove()

    # Guard: forward hook disables single-block SM90 path cleanly
    x_cat = torch.cat((img, txt), dim=1)
    h_s = sgl_blocks[0].linear2.register_forward_hook(lambda m, i, o: o)
    try:
        assert (
            site.try_run_hunyuan_sm90_single_blocks(
                sgl_blocks, x_cat, vec, l_txt, freqs_cis
            )
            is None
        )
    finally:
        h_s.remove()

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_img, ref_txt = img.clone(), txt.clone()
        for blk in dbl_blocks:
            ref_img, ref_txt = blk(ref_img, ref_txt, vec, freqs_cis)
        sm90_dbl = site.try_run_hunyuan_sm90_double_blocks(
            dbl_blocks, img, txt, vec, freqs_cis
        )
        assert sm90_dbl is not None
        sm90_img, sm90_txt = sm90_dbl
        img_rms = (sm90_img.float() - ref_img.float()).pow(2).mean().sqrt().item()
        txt_rms = (sm90_txt.float() - ref_txt.float()).pow(2).mean().sqrt().item()
        assert img_rms < 2e-3, f"Double-block img RMS too high: {img_rms}"
        assert txt_rms < 2e-3, f"Double-block txt RMS too high: {txt_rms}"

        ref_x = x_cat.clone()
        for blk in sgl_blocks:
            ref_x = blk(ref_x, vec, l_txt, freqs_cis)
        sm90_x = site.try_run_hunyuan_sm90_single_blocks(
            sgl_blocks, x_cat, vec, l_txt, freqs_cis
        )
        assert sm90_x is not None
        sgl_rms = (sm90_x.float() - ref_x.float()).pow(2).mean().sqrt().item()
        assert sgl_rms < 2e-3, f"Single-block RMS too high: {sgl_rms}"
