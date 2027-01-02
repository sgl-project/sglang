# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites import longcat_sm90_site as site
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.longcat_image import (
    _apply_longcat_qknorm_rope,
    _LongCatJointAttention,
    _SingleTransformerBlock,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args


def _require_sm90():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper SM90-only test")


@torch.inference_mode()
def test_sm90_linear_gelu_and_proj_out_accuracy():
    _require_sm90()
    torch.manual_seed(11)
    device = torch.device("cuda")
    m, d, ffn = 4608, 3072, 12288
    x = torch.randn(1, m, d, device=device, dtype=torch.bfloat16)
    lin = nn.Linear(d, ffn, bias=True, device=device, dtype=torch.bfloat16)
    nn.init.normal_(lin.weight, std=d**-0.5)
    nn.init.normal_(lin.bias, std=0.05)

    oracle = F.gelu(
        F.linear(x.float(), lin.weight.float(), lin.bias.float()), approximate="tanh"
    )
    unfused = F.gelu(lin(x), approximate="tanh")
    sm90 = site.try_longcat_sm90_linear_gelu(x, lin)
    assert sm90 is not None
    rms_unfused = (unfused.float() - oracle).pow(2).mean().sqrt().item()
    rms_sm90 = (sm90.float() - oracle).pow(2).mean().sqrt().item()
    assert rms_sm90 <= rms_unfused

    # Strided postact_out into concat buffer matches dense bit-for-bit
    concat = torch.zeros((m, d + ffn), device=device, dtype=torch.bfloat16)
    sm90_strided = site.try_longcat_sm90_linear_gelu(
        x, lin, postact_out_2d=concat[:, d:]
    )
    assert sm90_strided is not None
    assert torch.equal(sm90_strided, sm90)
    assert torch.equal(concat[:, d:], sm90.view(m, ffn))

    # Small M falls back cleanly (returns None)
    x_small = torch.randn(1, 512, d, device=device, dtype=torch.bfloat16)
    assert site.try_longcat_sm90_linear_gelu(x_small, lin) is None

    # proj_out at large M >= 8192 is bit-exact to cuBLAS
    m_lg = 8192
    h_lg = torch.randn(m_lg, d + ffn, device=device, dtype=torch.bfloat16)
    w_out = torch.randn(d, d + ffn, device=device, dtype=torch.bfloat16) * (
        (d + ffn) ** -0.5
    )
    b_out = torch.randn(d, device=device, dtype=torch.bfloat16) * 0.05
    ref_out = F.linear(h_lg, w_out, b_out)
    out_lg = torch.empty((m_lg, d), device=device, dtype=torch.bfloat16)
    sm90_out = site._sm90_proj_out(h_lg, w_out, b_out, out_lg)
    assert sm90_out is not None
    assert torch.equal(sm90_out, ref_out)


@pytest.mark.usefixtures("single_process_model_parallel")
@torch.inference_mode()
def test_sm90_single_block_body_accuracy_and_hooks():
    _require_sm90()
    torch.manual_seed(19)
    device = torch.device("cuda")
    sa = ServerArgs(model_path="dummy", attention_backend="fa")
    set_global_server_args(sa)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        blk = (
            _SingleTransformerBlock(
                dim=3072,
                num_attention_heads=24,
                attention_head_dim=128,
                mlp_ratio=4.0,
            )
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    for p in blk.parameters():
        nn.init.normal_(p, std=0.01 if p.ndim >= 2 else 0.02)

    b, s, d = 1, 2048, 3072
    norm_hs = torch.randn(b, s, d, device=device, dtype=torch.bfloat16) * 0.5
    cos = torch.randn(s, 128, device=device, dtype=torch.bfloat16)
    sin = torch.randn(s, 128, device=device, dtype=torch.bfloat16)
    cs_cache = torch.cat((cos, sin), dim=-1).contiguous()
    pos = torch.arange(s, device=device, dtype=torch.int64)

    # Guard: forward hook disables SM90 body cleanly
    h_hook = blk.proj_out.register_forward_hook(lambda m, i, o: o)
    try:
        assert (
            site.try_longcat_sm90_single_block_body(
                blk,
                norm_hs,
                image_rotary_emb=(cos, sin),
                cos_sin_cache=cs_cache,
                positions=pos,
                apply_qknorm_rope_fn=_apply_longcat_qknorm_rope,
            )
            is None
        )
    finally:
        h_hook.remove()

    with set_forward_context(current_timestep=0, attn_metadata=None):
        mlp_ref = torch._addmm_activation(
            blk.proj_mlp.bias,
            norm_hs.view(s, d),
            blk.proj_mlp.weight.t(),
            use_gelu=True,
        ).view(b, s, -1)
        attn_ref = blk.attn(
            hidden_states=norm_hs,
            image_rotary_emb=(cos, sin),
            num_replicated_prefix=0,
            cos_sin_cache=cs_cache,
            positions=pos,
        )
        cat_ref = torch.cat([attn_ref, mlp_ref], dim=2)
        out_ref, _ = blk.proj_out(cat_ref)

        ws = {}
        out_sm90 = site.try_longcat_sm90_single_block_body(
            blk,
            norm_hs,
            image_rotary_emb=(cos, sin),
            cos_sin_cache=cs_cache,
            positions=pos,
            apply_qknorm_rope_fn=_apply_longcat_qknorm_rope,
            workspace=ws,
        )
    assert out_sm90 is not None
    rms_diff = (out_sm90.float() - out_ref.float()).pow(2).mean().sqrt().item()
    assert rms_diff < 1e-3, f"Single block RMS diff too high: {rms_diff}"


@pytest.mark.usefixtures("single_process_model_parallel")
@torch.inference_mode()
def test_sm90_joint_attn_bitexact():
    _require_sm90()
    torch.manual_seed(29)
    device = torch.device("cuda")
    sa = ServerArgs(model_path="dummy", attention_backend="fa")
    set_global_server_args(sa)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        attn = (
            _LongCatJointAttention(
                dim=3072, num_attention_heads=24, attention_head_dim=128
            )
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    for p in attn.parameters():
        nn.init.normal_(p, std=0.01 if p.ndim >= 2 else 0.02)

    l_txt, l_img, d = 128, 2048, 3072
    hs = torch.randn(1, l_img, d, device=device, dtype=torch.bfloat16) * 0.5
    enc = torch.randn(1, l_txt, d, device=device, dtype=torch.bfloat16) * 0.5
    cos = torch.randn(l_txt + l_img, 128, device=device, dtype=torch.bfloat16)
    sin = torch.randn(l_txt + l_img, 128, device=device, dtype=torch.bfloat16)
    cs_cache = torch.cat((cos, sin), dim=-1).contiguous()
    pos = torch.arange(l_txt + l_img, device=device, dtype=torch.int64)

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_h, ref_e = attn(
            hs,
            enc,
            image_rotary_emb=(cos, sin),
            cos_sin_cache=cs_cache,
            positions=pos,
            sm90_workspace=None,
        )
        ws = {}
        sm90_h, sm90_e = attn(
            hs,
            enc,
            image_rotary_emb=(cos, sin),
            cos_sin_cache=cs_cache,
            positions=pos,
            sm90_workspace=ws,
        )
    assert torch.equal(sm90_h, ref_h)
    assert torch.equal(sm90_e, ref_e)
