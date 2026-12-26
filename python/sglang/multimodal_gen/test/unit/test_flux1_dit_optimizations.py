# SPDX-License-Identifier: Apache-2.0
"""Unit tests for FLUX.1 DiT fusions, packed QKV, and 1-segment BCG capture."""

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.dits.flux import FluxConfig
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    rows_of_one_buffer,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.flux import (
    FluxAttention,
    FluxSingleTransformerBlock,
    FluxTransformer2DModel,
    _can_split_single_proj_out,
    _get_or_pack_rows,
    _try_flux_fused_resnorm,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for FLUX.1 DiT unit tests"
    ),
    pytest.mark.usefixtures("single_process_model_parallel"),
]


def _init_module_weights(module: nn.Module, seed: int = 0) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.dim() >= 2:
                nn.init.normal_(param, mean=0.0, std=0.02)
            elif "norm" in name and "weight" in name:
                nn.init.ones_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=0.01)


def _mini_flux_config() -> FluxConfig:
    cfg = FluxConfig()
    cfg.arch_config.num_layers = 2
    cfg.arch_config.num_single_layers = 3
    cfg.arch_config.num_attention_heads = 4
    cfg.arch_config.attention_head_dim = 64
    cfg.arch_config.in_channels = 16
    cfg.arch_config.out_channels = 16
    cfg.arch_config.joint_attention_dim = 32
    cfg.arch_config.pooled_projection_dim = 32
    cfg.arch_config.guidance_embeds = True
    cfg.arch_config.axes_dims_rope = (16, 24, 24)
    return cfg


def test_flux_attention_enables_capture_dense_attention():
    attn = FluxAttention(
        query_dim=256,
        num_heads=4,
        dim_head=64,
        bias=True,
        out_dim=256,
        added_kv_proj_dim=256,
        pre_only=False,
    )
    assert attn.attn.capture_dense_attention is True


def test_get_or_pack_rows_zero_copy_and_guards():
    device = torch.device("cuda:0")
    layers = tuple(
        ColumnParallelLinear(128, 128, bias=True, gather_output=True).to(
            device=device, dtype=torch.bfloat16
        )
        for _ in range(3)
    )
    for idx, layer in enumerate(layers):
        _init_module_weights(layer, seed=10 + idx)
    orig_w = [layer.weight.detach().clone() for layer in layers]
    orig_b = [layer.bias.detach().clone() for layer in layers]

    with torch.no_grad():
        packed = _get_or_pack_rows(layers, device)
    assert packed is not None
    w_cat, b_cat = packed
    assert w_cat.shape == (384, 128)
    assert b_cat is not None and b_cat.shape == (384,)
    assert torch.equal(w_cat, torch.cat(orig_w, dim=0))
    assert torch.equal(b_cat, torch.cat(orig_b, dim=0))
    # Individual layer parameters share the exact packed backing storage.
    assert rows_of_one_buffer([layer.weight.data for layer in layers]) is not None
    for layer, w0, b0 in zip(layers, orig_w, orig_b):
        assert torch.equal(layer.weight.data, w0)
        assert torch.equal(layer.bias.data, b0)

    # Hook guard disables packing.
    handle = layers[0].register_forward_hook(lambda m, i, o: o)
    try:
        assert _get_or_pack_rows(layers, device) is None
    finally:
        handle.remove()

    # Non-ColumnParallelLinear guard disables packing.
    plain = (nn.Linear(128, 128).to(device=device, dtype=torch.bfloat16),)
    assert _get_or_pack_rows(plain, device) is None


def test_double_block_prejoined_qkv_and_batch2_fallback():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    attn = (
        FluxAttention(
            query_dim=256,
            num_heads=4,
            dim_head=64,
            bias=True,
            out_dim=256,
            added_kv_proj_dim=256,
            pre_only=False,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    _init_module_weights(attn, seed=20)

    for bsz in (1, 2):
        txt_s, img_s = 32, 64
        x = torch.randn(bsz, img_s, 256, device=device, dtype=dtype) * 0.1
        e = torch.randn(bsz, txt_s, 256, device=device, dtype=dtype) * 0.1
        cos = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
        sin = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
        freqs = (cos, sin)

        req_exact = Req(prompt="t", height=64, width=64, quality="exact")
        req_lossless = Req(prompt="t", height=64, width=64, quality="lossless")

        with torch.no_grad():
            with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
                ex_img, ex_txt = attn(x, encoder_hidden_states=e, freqs_cis=freqs)
            with set_forward_context(0, attn_metadata=None, forward_batch=req_lossless):
                ls_img, ls_txt = attn(x, encoder_hidden_states=e, freqs_cis=freqs)
            # Re-verify exact path is bit-exact after packing!
            with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
                ex_img2, ex_txt2 = attn(x, encoder_hidden_states=e, freqs_cis=freqs)

        assert torch.equal(ex_img, ex_img2)
        assert torch.equal(ex_txt, ex_txt2)
        torch.testing.assert_close(ls_img, ex_img, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ls_txt, ex_txt, atol=2e-2, rtol=2e-2)


def test_single_block_split_proj_out_and_forward_joined():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    block = (
        FluxSingleTransformerBlock(
            dim=256,
            num_attention_heads=4,
            attention_head_dim=64,
            mlp_ratio=4.0,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    _init_module_weights(block, seed=30)
    txt_s, img_s = 16, 48
    h = torch.randn(1, img_s, 256, device=device, dtype=dtype) * 0.1
    e = torch.randn(1, txt_s, 256, device=device, dtype=dtype) * 0.1
    temb = torch.randn(1, 256, device=device, dtype=dtype) * 0.1
    cos = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
    sin = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
    freqs = (cos, sin)

    req_exact = Req(prompt="t", height=64, width=64, quality="exact")
    req_lossless = Req(prompt="t", height=64, width=64, quality="lossless")

    with torch.no_grad():
        with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
            assert not _can_split_single_proj_out(block.proj_out, h)
            e_ref, h_ref = block(h, e, temb, freqs_cis=freqs)
            joined = torch.cat([e, h], dim=1)
            j_out, _, _ = block.forward_joined(
                joined,
                temb,
                freqs_cis=freqs,
                silu_temb=torch.nn.functional.silu(temb),
            )
            assert torch.equal(j_out[:, :txt_s], e_ref)
            assert torch.equal(j_out[:, txt_s:], h_ref)

        with set_forward_context(0, attn_metadata=None, forward_batch=req_lossless):
            assert _can_split_single_proj_out(block.proj_out, h)
            e_ls, h_ls = block(h, e, temb, freqs_cis=freqs)

    torch.testing.assert_close(e_ls, e_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(h_ls, h_ref, atol=2e-2, rtol=2e-2)


def test_flux_fused_resnorm_guards_and_parity():
    torch.manual_seed(50)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    norm = nn.LayerNorm(256, elementwise_affine=False, eps=1e-6).to(device)
    residual = torch.randn(1, 64, 256, device=device, dtype=dtype)
    x = torch.randn(1, 64, 256, device=device, dtype=dtype)
    gate = torch.randn(1, 256, device=device, dtype=dtype)
    scale = torch.randn(1, 256, device=device, dtype=dtype)
    shift = torch.randn(1, 256, device=device, dtype=dtype)

    req_exact = Req(prompt="t", height=64, width=64, quality="exact")
    req_lossless = Req(prompt="t", height=64, width=64, quality="lossless")

    with torch.no_grad():
        with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
            assert (
                _try_flux_fused_resnorm(residual, x, gate, norm, scale, shift) is None
            )

        with set_forward_context(0, attn_metadata=None, forward_batch=req_lossless):
            out = _try_flux_fused_resnorm(residual, x, gate, norm, scale, shift)
            assert out is not None
            norm_out, resi_out = out
            ref_resi = residual.float() + gate.unsqueeze(1).float() * x.float()
            ref_norm = (
                torch.nn.functional.layer_norm(ref_resi, (256,), eps=1e-6)
                * (1.0 + scale.unsqueeze(1).float())
                + shift.unsqueeze(1).float()
            )
            torch.testing.assert_close(resi_out.float(), ref_resi, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(norm_out.float(), ref_norm, atol=3e-2, rtol=3e-2)

            # Large sequence length (>4608 tokens) bypasses CuTe-DSL resnorm.
            big_r = torch.randn(1, 4609, 256, device=device, dtype=dtype)
            big_x = torch.randn(1, 4609, 256, device=device, dtype=dtype)
            assert (
                _try_flux_fused_resnorm(big_r, big_x, gate, norm, scale, shift) is None
            )


def test_mini_flux_transformer_exact_and_lossless_parity():
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    cfg = _mini_flux_config()
    model = (
        FluxTransformer2DModel(cfg, hf_config={}).to(device=device, dtype=dtype).eval()
    )
    _init_module_weights(model, seed=40)

    txt_s, img_s = 16, 48
    h = torch.randn(1, img_s, 16, device=device, dtype=dtype) * 0.1
    e = torch.randn(1, txt_s, 32, device=device, dtype=dtype) * 0.1
    p = torch.randn(1, 32, device=device, dtype=dtype) * 0.1
    t = torch.tensor([500.0], device=device, dtype=torch.float32)
    g = torch.tensor([3.5], device=device, dtype=dtype)
    cos = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
    sin = torch.randn(txt_s + img_s, 32, device=device, dtype=torch.float32)
    freqs = (cos, sin)

    req_exact = Req(prompt="t", height=64, width=64, quality="exact")
    req_lossless = Req(prompt="t", height=64, width=64, quality="lossless")

    with torch.no_grad():
        with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
            out_exact_before = model(h, e, p, t, g, freqs)

        with set_forward_context(0, attn_metadata=None, forward_batch=req_lossless):
            out_lossless = model(h, e, p, t, g, freqs)

        # After lossless packing, quality="exact" must still be 100% bit-exact!
        with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
            out_exact_after = model(h, e, p, t, g, freqs)

        # ControlNet residual fallback path must also work cleanly.
        ctrl_single = [torch.zeros(1, img_s, 256, device=device, dtype=dtype)] * 3
        with set_forward_context(0, attn_metadata=None, forward_batch=req_exact):
            out_ctrl = model(
                h, e, p, t, g, freqs, controlnet_single_block_samples=ctrl_single
            )

    assert torch.equal(out_exact_before, out_exact_after)
    assert torch.equal(out_exact_before, out_ctrl)
    torch.testing.assert_close(out_lossless, out_exact_before, atol=3e-2, rtol=3e-2)
