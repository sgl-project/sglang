# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 fused CUDA + CuTe-DSL WGMMA fast paths on Flux1."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.diffusion.sites.flux1_sm90_site import (
    FLUX1_SM90_FUSED,
    _get_jit_ops,
    try_run_flux1_sm90_blocks,
)
from sglang.multimodal_gen.configs.models.dits.flux import FluxConfig
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.flux import FluxTransformer2DModel
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(0) != (9, 0),
        reason="Requires NVIDIA Hopper SM90 GPU",
    ),
    pytest.mark.usefixtures("single_process_model_parallel"),
]


def _make_tiny_flux(device: torch.device) -> FluxTransformer2DModel:
    set_global_server_args(ServerArgs(model_path="dummy", attention_backend="fa"))
    cfg = FluxConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_single_layers = 2
    cfg.arch_config.guidance_embeds = False
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = FluxTransformer2DModel(cfg, {}).eval()
    finally:
        torch.set_default_dtype(prev_dtype)
    return model


def test_flux1_sm90_kernels_fp32_oracle():
    ops = _get_jit_ops()
    assert ops is not None
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. add_gate_layernorm_mod_d3072 vs FP32 oracle
    m, d = 512, 3072
    x = torch.randn(m, d, device=device, dtype=torch.bfloat16)
    delta = torch.randn(m, d, device=device, dtype=torch.bfloat16) * 0.2
    gate = torch.randn(1, d, device=device, dtype=torch.bfloat16) * 0.3
    shift = torch.randn(1, d, device=device, dtype=torch.bfloat16) * 0.2
    scale = torch.randn(1, d, device=device, dtype=torch.bfloat16) * 0.2

    r_f32 = (x.float() + gate.float() * delta.float()).to(torch.bfloat16).float()
    mean = r_f32.mean(dim=-1, keepdim=True)
    var = ((r_f32 - mean) ** 2).mean(dim=-1, keepdim=True)
    out_oracle = (r_f32 - mean) * torch.rsqrt(var + 1e-6) * (
        1.0 + scale.float()
    ) + shift.float()

    r_eager = x + gate * delta
    out_eager = (
        torch.nn.functional.layer_norm(r_eager, (d,), eps=1e-6) * (1.0 + scale) + shift
    )

    r_cand = x.clone()
    out_cand = torch.empty_like(x)
    ops.add_gate_layernorm_mod_d3072(r_cand, delta, gate, shift, scale, out_cand, 1e-6)

    assert (r_cand.float() - r_f32).abs().max().item() == 0.0
    cand_rms = (out_cand.float() - out_oracle).pow(2).mean().sqrt().item()
    eager_rms = (out_eager.float() - out_oracle).pow(2).mean().sqrt().item()
    assert cand_rms <= eager_rms

    # 2. qknorm_rope_double_inplace vs FP32 oracle
    s_txt, s_img = 64, 256
    s_tot = s_txt + s_img
    q = torch.randn(s_tot, 24, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(s_tot, 24, 128, device=device, dtype=torch.bfloat16)
    wtq = torch.randn(128, device=device, dtype=torch.bfloat16)
    wtk = torch.randn(128, device=device, dtype=torch.bfloat16)
    wiq = torch.randn(128, device=device, dtype=torch.bfloat16)
    wik = torch.randn(128, device=device, dtype=torch.bfloat16)
    ang = torch.randn(s_tot, 64, device=device, dtype=torch.float32)
    cos_sin = torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()

    def _ref(t, w_t, w_i):
        tf = t.float()
        inv = torch.rsqrt((tf * tf).mean(dim=-1, keepdim=True) + 1e-6)
        w = torch.empty(s_tot, 1, 128, device=device, dtype=torch.float32)
        w[:s_txt] = w_t.float()
        w[s_txt:] = w_i.float()
        tn = tf * inv * w
        a, b = tn[..., 0::2], tn[..., 1::2]
        c, s = cos_sin[:, None, :64], cos_sin[:, None, 64:]
        out = torch.empty_like(tn)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = b * c + a * s
        return out

    q_oracle = _ref(q, wtq, wiq)
    k_oracle = _ref(k, wtk, wik)
    q_cand, k_cand = q.clone(), k.clone()
    ops.qknorm_rope_double_inplace(
        q_cand.view(s_tot, 3072),
        k_cand.view(s_tot, 3072),
        wtq,
        wtk,
        wiq,
        wik,
        cos_sin,
        s_txt,
        1e-6,
    )
    assert (q_cand.float() - q_oracle).pow(2).mean().sqrt().item() < 0.005
    assert (k_cand.float() - k_oracle).pow(2).mean().sqrt().item() < 0.005


def test_flux1_sm90_blocks_parity_determinism_and_cudagraph():
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model = _make_tiny_flux(device)

    s_txt, s_img = 128, 2048
    s_tot = s_txt + s_img
    img = torch.randn(1, s_img, 3072, device=device, dtype=torch.bfloat16) * 0.1
    txt = torch.randn(1, s_txt, 3072, device=device, dtype=torch.bfloat16) * 0.1
    temb = torch.randn(1, 3072, device=device, dtype=torch.bfloat16) * 0.1
    ang = torch.randn(s_tot, 64, device=device, dtype=torch.float32)
    cs = torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        # Unmounted (quality="exact"): returns None cleanly.
        assert (
            try_run_flux1_sm90_blocks(model, img, txt, temb, cs, cs, None, None, None)
            is None
        )
        e_ref, h_ref = txt.clone(), img.clone()
        for blk in model.transformer_blocks:
            e_ref, h_ref = blk(h_ref, e_ref, temb, freqs_cis=cs)
        for blk in model.single_transformer_blocks:
            e_ref, h_ref = blk(h_ref, e_ref, temb, freqs_cis=cs)

        assert FLUX1_SM90_FUSED.mount(model)
        try:
            out1 = try_run_flux1_sm90_blocks(
                model, img, txt, temb, cs, cs, None, None, None
            )
            assert out1 is not None
            e_c1, h_c1 = out1
            # 10-iteration determinism check
            for _ in range(10):
                out_i = try_run_flux1_sm90_blocks(
                    model, img, txt, temb, cs, cs, None, None, None
                )
                assert out_i is not None
                assert torch.equal(out_i[0], e_c1)
                assert torch.equal(out_i[1], h_c1)

            rel_rms = (
                (h_c1.float() - h_ref.float()).pow(2).mean().sqrt()
                / (h_ref.float().pow(2).mean().sqrt() + 1e-8)
            ).item()
            assert rel_rms < 0.01

            # CUDA Graph capture & replay safety
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                g_out = try_run_flux1_sm90_blocks(
                    model, img, txt, temb, cs, cs, None, None, None
                )
            assert g_out is not None
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(g_out[1], h_c1)
        finally:
            FLUX1_SM90_FUSED.unmount(model)

    # After unmount, must fall back to None again.
    assert (
        try_run_flux1_sm90_blocks(model, img, txt, temb, cs, cs, None, None, None)
        is None
    )


def test_flux1_sm90_guard_rejections():
    device = torch.device("cuda:0")
    model = _make_tiny_flux(device)
    img = torch.randn(1, 128, 3072, device=device, dtype=torch.bfloat16)
    txt = torch.randn(1, 32, 3072, device=device, dtype=torch.bfloat16)
    temb = torch.randn(1, 3072, device=device, dtype=torch.bfloat16)
    cs = torch.zeros(160, 128, device=device, dtype=torch.float32)

    assert FLUX1_SM90_FUSED.mount(model)
    try:
        # ControlNet / non-empty joint_attention_kwargs rejected
        assert (
            try_run_flux1_sm90_blocks(
                model, img, txt, temb, cs, cs, {"attn_mask": None}, None, None
            )
            is None
        )
        assert (
            try_run_flux1_sm90_blocks(model, img, txt, temb, cs, cs, None, [img], None)
            is None
        )
        # Forward hook rejected
        h = model.transformer_blocks[0].register_forward_hook(lambda m, i, o: o)
        try:
            assert (
                try_run_flux1_sm90_blocks(
                    model, img, txt, temb, cs, cs, None, None, None
                )
                is None
            )
        finally:
            h.remove()
        # LoRA attribute rejected
        model.single_transformer_blocks[0].proj_mlp.lora_A = torch.nn.Identity()
        try:
            assert (
                try_run_flux1_sm90_blocks(
                    model, img, txt, temb, cs, cs, None, None, None
                )
                is None
            )
        finally:
            delattr(model.single_transformer_blocks[0].proj_mlp, "lora_A")
    finally:
        FLUX1_SM90_FUSED.unmount(model)
