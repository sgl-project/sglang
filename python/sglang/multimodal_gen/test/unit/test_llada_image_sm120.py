# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Blackwell SM120 LLaDA-Image DiT fused kernels, CuTe-DSL SwiGLU, and cuDNN FMHA."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.llada_image_sm120_site import (
    LLADA_IMAGE_SM120,
    can_use_llada_sm120_block_ops,
    can_use_llada_sm120_cudnn_attn,
    can_use_llada_sm120_swiglu,
    is_llada_image_sm120_supported,
    llada_sm120_cudnn_attn,
    llada_sm120_fused_qkv_qknorm_rope_v,
    llada_sm120_linear_swiglu,
    llada_sm120_rmsnorm_scale,
    llada_sm120_rmsnorm_tanh_add,
    llada_sm120_rmsnorm_tanh_add_rmsnorm_scale,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.models.dits.llada_image import (
    LLaDAImageRMSNorm,
    apply_rmsnorm_tanh_mul_add,
)

requires_sm120 = pytest.mark.skipif(
    not is_llada_image_sm120_supported(),
    reason="Requires NVIDIA Blackwell SM120 GPU",
)


@requires_sm120
@pytest.mark.parametrize("seq_len", [274, 512])
@pytest.mark.parametrize("has_qk_norm", [True, False])
def test_fused_qkv_qknorm_rope_v_parity(seq_len: int, has_qk_norm: bool):
    torch.manual_seed(0)
    bsz, num_heads, head_dim = 1, 8, 128
    inner_dim = num_heads * head_dim
    qkv = torch.randn(bsz, seq_len, 3 * inner_dim, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(
        bsz, seq_len, head_dim // 2, device="cuda", dtype=torch.float32
    )
    freqs = torch.complex(torch.cos(angles), torch.sin(angles))
    norm_q = (
        LLaDAImageRMSNorm(head_dim, 1e-5).to("cuda", torch.bfloat16)
        if has_qk_norm
        else None
    )
    norm_k = (
        LLaDAImageRMSNorm(head_dim, 1e-5).to("cuda", torch.bfloat16)
        if has_qk_norm
        else None
    )

    with torch.no_grad():
        q_ref, k_ref, v_ref = (
            t.unflatten(-1, (num_heads, head_dim)).contiguous()
            for t in qkv.split([inner_dim] * 3, dim=-1)
        )
        cos_sin = (
            torch.cat([freqs.real.float(), freqs.imag.float()], dim=-1)
            .reshape(-1, head_dim)
            .contiguous()
        )
        positions = torch.arange(cos_sin.shape[0], device="cuda", dtype=torch.long)
        if has_qk_norm:
            q_ref, k_ref = apply_qk_norm_with_optional_rope(
                q=q_ref,
                k=k_ref,
                q_norm=norm_q,
                k_norm=norm_k,
                head_dim=head_dim,
                cos_sin_cache=cos_sin,
                positions=positions,
                is_neox=False,
                allow_inplace=True,
            )
        else:
            q_ref, k_ref = apply_flashinfer_rope_qk_inplace(
                q_ref,
                k_ref,
                cos_sin,
                head_size=head_dim,
                positions=positions,
                is_neox=False,
            )

        q_out, k_out, v_out = llada_sm120_fused_qkv_qknorm_rope_v(
            qkv, norm_q, norm_k, freqs, num_heads, head_dim
        )

    assert torch.equal(v_ref, v_out)
    assert (q_ref - q_out).abs().max().item() <= 0.04
    assert (k_ref - k_out).abs().max().item() <= 0.04


@requires_sm120
@pytest.mark.parametrize("per_token", [False, True])
def test_rmsnorm_fusions_and_fp64_oracle(per_token: bool):
    torch.manual_seed(1)
    bsz, seq_len, dim = 2, 129, 3840
    x = torch.randn(bsz, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(bsz, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    mod_s = seq_len if per_token else 1
    gate = torch.randn(bsz, mod_s, dim, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(bsz, mod_s, dim, device="cuda", dtype=torch.bfloat16)
    n_post = LLaDAImageRMSNorm(dim, 1e-5).to("cuda", torch.bfloat16)
    n_pre = LLaDAImageRMSNorm(dim, 1e-5).to("cuda", torch.bfloat16)
    n_post.weight.data.uniform_(0.5, 1.5)
    n_pre.weight.data.uniform_(0.5, 1.5)

    with torch.no_grad():
        # 1. rmsnorm_scale
        ref_sc = n_pre(x) * (1.0 + scale)
        out_sc = llada_sm120_rmsnorm_scale(x, n_pre, scale)
        assert (ref_sc - out_sc).abs().max().item() <= 0.15

        # 2. rmsnorm_tanh_add
        ref_ta = apply_rmsnorm_tanh_mul_add(x, gate, res, n_post)
        out_ta = llada_sm120_rmsnorm_tanh_add(x, gate, res, n_post)
        assert (ref_ta - out_ta).abs().max().item() <= 0.08

        # 3. cross-block fused rmsnorm_tanh_add_rmsnorm_scale vs eager & FP64 oracle
        ref_nrm = n_pre(ref_ta) * (1.0 + scale)
        out_res, out_nrm = llada_sm120_rmsnorm_tanh_add_rmsnorm_scale(
            x, gate, res, n_post, n_pre, scale
        )
        assert (ref_ta - out_res).abs().max().item() <= 0.08
        assert (ref_nrm - out_nrm).abs().max().item() <= 0.30

        # FP64 ground truth oracle
        x64 = x.double()
        r64 = res.double()
        g64 = gate.double()
        s64 = scale.double()
        wp64 = n_post.weight.double()
        wn64 = n_pre.weight.double()
        inv1 = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        res64 = r64 + torch.tanh(g64) * (x64 * inv1 * wp64)
        inv2 = torch.rsqrt(res64.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        nrm64 = (res64 * inv2 * wn64) * (1.0 + s64)

        rms_res_eager = (ref_ta.double() - res64).pow(2).mean().sqrt().item()
        rms_res_fused = (out_res.double() - res64).pow(2).mean().sqrt().item()
        rms_nrm_eager = (ref_nrm.double() - nrm64).pow(2).mean().sqrt().item()
        rms_nrm_fused = (out_nrm.double() - nrm64).pow(2).mean().sqrt().item()
        assert rms_res_fused < rms_res_eager
        assert rms_nrm_fused < rms_nrm_eager


@requires_sm120
@pytest.mark.parametrize("seq_len", [1024, 4608, 8192])
def test_swiglu_parity_and_fp64_oracle(seq_len: int):
    torch.manual_seed(2)
    dim, hidden = 3840, 10240
    x = torch.randn(1, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    lin = nn.Linear(
        dim, 2 * hidden, bias=False, device="cuda", dtype=torch.bfloat16
    ).eval()
    lin.weight.data.normal_(0.0, 0.02)
    w1, w3 = lin.weight.chunk(2, dim=0)

    with torch.no_grad():
        assert can_use_llada_sm120_swiglu(lin, x)
        out = llada_sm120_linear_swiglu(lin, x)
        eager = F.silu(x @ w1.t()) * (x @ w3.t())
        xs = x[:, :256].double()
        ref64 = F.silu(xs @ w1.double().t()) * (xs @ w3.double().t())

        rms_eager = (eager[:, :256].double() - ref64).pow(2).mean().sqrt().item()
        rms_fused = (out[:, :256].double() - ref64).pow(2).mean().sqrt().item()
        assert (out - eager).abs().max().item() <= 0.35
        assert rms_fused < rms_eager


@requires_sm120
def test_cudnn_attn_parity_and_cudagraph_capture():
    torch.manual_seed(3)
    for seq_len in (274, 512):
        q = torch.randn(1, seq_len, 8, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        with torch.no_grad():
            assert can_use_llada_sm120_cudnn_attn(q, k, v, None)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
            out = llada_sm120_cudnn_attn(q, k, v)
            assert (ref - out).abs().max().item() <= 5e-3

    # Verify CUDA Graph capture & replay matches eager bit-for-bit on new inputs
    q = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with torch.no_grad():
        _ = llada_sm120_cudnn_attn(q, k, v)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = llada_sm120_cudnn_attn(q, k, v)
        torch.cuda.synchronize()
        q.normal_()
        k.normal_()
        v.normal_()
        e_out = llada_sm120_cudnn_attn(q, k, v)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(e_out, g_out)


@requires_sm120
def test_guards_quality_gate_lora_quant_tp_and_arch():
    mod = nn.Module()
    LLADA_IMAGE_SM120.mark(mod)
    assert not LLADA_IMAGE_SM120.is_enabled(mod)
    LLADA_IMAGE_SM120.mount(mod)
    assert LLADA_IMAGE_SM120.is_enabled(mod)
    LLADA_IMAGE_SM120.unmount(mod)
    assert not LLADA_IMAGE_SM120.is_enabled(mod)

    x = torch.randn(1, 1024, 3840, device="cuda", dtype=torch.bfloat16)
    lin = nn.Linear(3840, 20480, bias=False, device="cuda", dtype=torch.bfloat16).eval()

    # Grad enabled disables all SM120 fast paths
    with torch.enable_grad():
        assert not can_use_llada_sm120_block_ops(x)
        assert not can_use_llada_sm120_swiglu(lin, x)

    with torch.no_grad():
        assert can_use_llada_sm120_swiglu(lin, x)

        # Small M falls back
        assert not can_use_llada_sm120_swiglu(lin, x[:, :512])

        # Attention mask present disables cuDNN FMHA fast path
        q = torch.randn(1, 256, 8, 128, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(1, 256, device="cuda", dtype=torch.bool)
        assert not can_use_llada_sm120_cudnn_attn(q, q, q, mask)

        # LoRA / quantization / TP / bias / training guards
        for bad_attr, bad_val in [
            ("quant_config", object()),
            ("tp_size", 2),
            ("base_layer", nn.Linear(4, 4)),
            ("lora_A", {"default": nn.Linear(4, 4)}),
            ("active_adapters", ["default"]),
            ("merged", True),
        ]:
            bad = nn.Linear(
                3840, 20480, bias=False, device="cuda", dtype=torch.bfloat16
            ).eval()
            setattr(bad, bad_attr, bad_val)
            assert not can_use_llada_sm120_swiglu(bad, x), f"Failed guard: {bad_attr}"

        lin_bias = nn.Linear(
            3840, 20480, bias=True, device="cuda", dtype=torch.bfloat16
        ).eval()
        assert not can_use_llada_sm120_swiglu(lin_bias, x)

        lin.train()
        assert not can_use_llada_sm120_swiglu(lin, x)
        lin.eval()

        # Non-SM120 architectures cleanly disabled (Hopper SM90, B200 SM100, and HIP)
        class _FakeArch:
            def __init__(self, cap: tuple[int, int] | None):
                self._cap = cap

            def is_sm(self, major: int, minor: int = 0) -> bool:
                return self._cap == (major, minor)

        for cap in ((9, 0), (10, 0), None):
            fake_arch = _FakeArch(cap)
            with patch(
                "sglang.kernels.ops.diffusion.sites.llada_image_sm120_site.current_arch",
                return_value=fake_arch,
            ):
                assert not is_llada_image_sm120_supported()
                assert not LLADA_IMAGE_SM120.mount(mod)
                assert not LLADA_IMAGE_SM120.is_enabled(mod)
                assert not can_use_llada_sm120_block_ops(x)
                assert not can_use_llada_sm120_swiglu(lin, x)
                assert not can_use_llada_sm120_cudnn_attn(q, q, q, None)
