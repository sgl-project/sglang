# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Blackwell SM120 SANA DiT CuTe-DSL GEMMs, NHWC GLUMBConv, LinearAttn, and LN-Mod."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.sana_sm120_site import (
    SANA_SM120,
    can_use_sana_sm120_blocks,
    is_sana_sm120_supported,
    sana_sm120_add_ln_modulate,
    sana_sm120_conv1x1_bias_silu,
    sana_sm120_conv1x1_linear,
    sana_sm120_linear_attn_d32,
    sana_sm120_ln_modulate,
    sana_sm120_nhwc_dwconv3x3_bias_glu,
    sana_sm120_qkv_gemm,
)

requires_sm120 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sana_sm120_supported()),
    reason="Requires NVIDIA Blackwell SM120 GPU",
)


@requires_sm120
@pytest.mark.parametrize("hw", [16, 32])
def test_nhwc_dwconv3x3_bias_glu_parity_and_fp64_oracle(hw: int):
    torch.manual_seed(0)
    bsz, c_in = 1, 11200
    x_seq = torch.randn(bsz, hw * hw, c_in, device="cuda", dtype=torch.bfloat16)
    dw = nn.Conv2d(
        c_in,
        c_in,
        3,
        padding=1,
        groups=c_in,
        bias=True,
        device="cuda",
        dtype=torch.bfloat16,
    ).eval()

    with torch.no_grad():
        x_nchw = x_seq.view(bsz, hw, hw, c_in).permute(0, 3, 1, 2).contiguous()
        y_nchw = dw(x_nchw)
        a_e, g_e = y_nchw.chunk(2, dim=1)
        ref = (a_e * F.silu(g_e)).permute(0, 2, 3, 1).reshape(bsz, hw * hw, c_in // 2)

        out = sana_sm120_nhwc_dwconv3x3_bias_glu(dw, x_seq, hw, hw)

        # FP64 oracle on slice
        y64 = F.conv2d(
            x_nchw[:, :64].double(),
            dw.weight[:64].double(),
            dw.bias[:64].double(),
            padding=1,
            groups=64,
        )
        y64_g = F.conv2d(
            x_nchw[:, c_in // 2 : c_in // 2 + 64].double(),
            dw.weight[c_in // 2 : c_in // 2 + 64].double(),
            dw.bias[c_in // 2 : c_in // 2 + 64].double(),
            padding=1,
            groups=64,
        )
        ref64 = (y64 * F.silu(y64_g)).permute(0, 2, 3, 1).reshape(bsz, hw * hw, 64)
        rms_eager = (ref[..., :64].double() - ref64).pow(2).mean().sqrt().item()
        rms_fused = (out[..., :64].double() - ref64).pow(2).mean().sqrt().item()

        assert (out - ref).abs().max().item() <= 0.06
        assert rms_fused < rms_eager

        # Mutating conv weights invalidates the packed-weight cache cleanly
        dw.weight.mul_(0.5)
        y_nchw2 = dw(x_nchw)
        a2, g2 = y_nchw2.chunk(2, dim=1)
        ref2 = (a2 * F.silu(g2)).permute(0, 2, 3, 1).reshape(bsz, hw * hw, c_in // 2)
        out2 = sana_sm120_nhwc_dwconv3x3_bias_glu(dw, x_seq, hw, hw)
        assert (out2 - ref2).abs().max().item() <= 0.06


@requires_sm120
@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_linear_attn_d32_parity_fp64_and_cudagraph(seq_len: int):
    torch.manual_seed(1)
    bsz, num_heads, head_dim = 1, 70, 32
    inner = num_heads * head_dim
    qkv = (
        torch.randn(bsz, seq_len, 3 * inner, device="cuda", dtype=torch.bfloat16) * 0.5
    )

    with torch.no_grad():
        q, k, v = qkv.split(inner, dim=-1)
        q = F.relu(q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
        k = F.relu(k.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        kv = torch.matmul(k.transpose(-2, -1), v)
        norm = torch.matmul(q, k.sum(dim=-2, keepdim=True).transpose(-2, -1)).clamp(
            min=1e-6
        )
        ref = (torch.matmul(q, kv) / norm).transpose(1, 2).reshape(bsz, seq_len, inner)

        out = sana_sm120_linear_attn_d32(qkv)
        assert (out - ref).abs().max().item() <= 2e-3

        q64, k64, v64 = qkv.double().split(inner, dim=-1)
        q64 = F.relu(q64.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
        k64 = F.relu(k64.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2))
        v64 = v64.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
        ref64 = (
            (
                torch.matmul(q64, torch.matmul(k64.transpose(-2, -1), v64))
                / torch.matmul(
                    q64, k64.sum(dim=-2, keepdim=True).transpose(-2, -1)
                ).clamp(min=1e-6)
            )
            .transpose(1, 2)
            .reshape(bsz, seq_len, inner)
        )
        rms_eager = (ref.double() - ref64).pow(2).mean().sqrt().item()
        rms_fused = (out.double() - ref64).pow(2).mean().sqrt().item()
        assert rms_fused < rms_eager

    if seq_len == 1024:
        with torch.no_grad():
            _ = sana_sm120_linear_attn_d32(qkv)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = sana_sm120_linear_attn_d32(qkv)
            torch.cuda.synchronize()
            qkv.normal_(0.0, 0.5)
            e_out = sana_sm120_linear_attn_d32(qkv)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(e_out, g_out)


@requires_sm120
@pytest.mark.parametrize("has_gate", [False, True])
def test_ln_modulate_and_add_ln_modulate_parity(has_gate: bool):
    torch.manual_seed(2)
    bsz, seq_len, dim = 2, 128, 2240
    res = torch.randn(bsz, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(bsz, seq_len, dim, device="cuda", dtype=torch.bfloat16)
    gate = (
        torch.randn(bsz, 1, dim, device="cuda", dtype=torch.bfloat16)
        if has_gate
        else None
    )
    scale = torch.randn(bsz, 1, dim, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(bsz, 1, dim, device="cuda", dtype=torch.bfloat16)
    ln = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6).cuda()

    with torch.no_grad():
        ref_ln = ln(res) * (1.0 + scale) + shift
        out_ln = sana_sm120_ln_modulate(res, ln, scale, shift)
        assert (ref_ln - out_ln).abs().max().item() <= 0.15

        ref_res = res + gate * upd if has_gate else res + upd
        ref_nrm = ln(ref_res) * (1.0 + scale) + shift
        out_res, out_nrm = sana_sm120_add_ln_modulate(res, upd, gate, ln, scale, shift)
        assert (ref_res - out_res).abs().max().item() <= 0.10
        assert (ref_nrm - out_nrm).abs().max().item() <= 0.30


@requires_sm120
def test_cutedsl_conv1x1_silu_and_qkv_gemm_parity():
    torch.manual_seed(3)
    x = torch.randn(1, 1024, 2240, device="cuda", dtype=torch.bfloat16)
    conv1 = nn.Conv2d(
        2240, 11200, 1, bias=True, device="cuda", dtype=torch.bfloat16
    ).eval()
    conv1.weight.data.normal_(0.0, 0.02)
    conv3 = nn.Conv2d(
        5600, 2240, 1, bias=False, device="cuda", dtype=torch.bfloat16
    ).eval()
    conv3.weight.data.normal_(0.0, 0.02)
    qkv_lin = nn.Linear(
        2240, 6720, bias=False, device="cuda", dtype=torch.bfloat16
    ).eval()
    qkv_lin.weight.data.normal_(0.0, 0.02)

    with torch.no_grad():
        w1 = conv1.weight.view(11200, 2240)
        ref1 = F.silu(F.linear(x, w1, conv1.bias))
        out1 = sana_sm120_conv1x1_bias_silu(conv1, x)
        assert (out1 - ref1).abs().max().item() <= 0.06

        # FP64 oracle for fused Linear+Bias+SiLU
        xs = x[:, :128].double()
        ref1_64 = F.silu(F.linear(xs, w1.double(), conv1.bias.double()))
        rms_e = (ref1[:, :128].double() - ref1_64).pow(2).mean().sqrt().item()
        rms_f = (out1[:, :128].double() - ref1_64).pow(2).mean().sqrt().item()
        assert rms_f < rms_e

        y = torch.randn(1, 1024, 5600, device="cuda", dtype=torch.bfloat16)
        ref3 = F.linear(y, conv3.weight.view(2240, 5600))
        out3 = sana_sm120_conv1x1_linear(conv3, y)
        assert torch.equal(out3, ref3)

        ref_qkv = F.linear(x, qkv_lin.weight)
        out_qkv = sana_sm120_qkv_gemm(qkv_lin, x)
        assert (out_qkv - ref_qkv).abs().max().item() <= 0.06


@requires_sm120
def test_guards_quality_gate_lora_quant_tp_and_non_sm120():
    mod = nn.Module()
    SANA_SM120.mark(mod)
    assert not SANA_SM120.is_enabled(mod)
    SANA_SM120.mount(mod)
    assert SANA_SM120.is_enabled(mod)
    SANA_SM120.unmount(mod)
    assert not SANA_SM120.is_enabled(mod)

    class _DummyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(2240, elementwise_affine=False, eps=1e-6).cuda()
            self.norm2 = nn.LayerNorm(2240, elementwise_affine=False, eps=1e-6).cuda()
            self.attn1 = nn.Module()
            self.attn1.head_dim = 32
            self.attn1.to_qkv = nn.Linear(
                2240, 6720, bias=False, device="cuda", dtype=torch.bfloat16
            ).eval()
            self.ff = nn.Module()
            self.ff.conv_inverted = nn.Conv2d(
                2240, 11200, 1, bias=True, device="cuda", dtype=torch.bfloat16
            ).eval()
            self.ff.conv_depth = nn.Conv2d(
                11200,
                11200,
                3,
                padding=1,
                groups=11200,
                bias=True,
                device="cuda",
                dtype=torch.bfloat16,
            ).eval()
            self.ff.conv_point = nn.Conv2d(
                5600, 2240, 1, bias=False, device="cuda", dtype=torch.bfloat16
            ).eval()

    norm_out = nn.Module()
    norm_out.norm = nn.LayerNorm(2240, elementwise_affine=False, eps=1e-6).cuda()
    blocks = nn.ModuleList([_DummyBlock()]).eval()
    x = torch.randn(1, 1024, 2240, device="cuda", dtype=torch.bfloat16)

    with torch.enable_grad():
        assert not can_use_sana_sm120_blocks(blocks, norm_out, x)

    with torch.no_grad():
        assert can_use_sana_sm120_blocks(blocks, norm_out, x)

        for bad_attr, bad_val in [
            ("quant_config", object()),
            ("tp_size", 2),
            ("base_layer", nn.Linear(4, 4)),
            ("lora_A", {"default": nn.Linear(4, 4)}),
            ("active_adapters", ["default"]),
            ("merged", True),
        ]:
            b = _DummyBlock().eval()
            setattr(b.attn1.to_qkv, bad_attr, bad_val)
            assert not can_use_sana_sm120_blocks(nn.ModuleList([b]), norm_out, x)

        b_train = _DummyBlock()
        b_train.ff.conv_inverted.train()
        assert not can_use_sana_sm120_blocks(nn.ModuleList([b_train]), norm_out, x)

        class _FakeArch:
            def __init__(self, major: int, minor: int):
                self._cap = (major, minor)

            def is_sm(self, major: int, minor: int = 0) -> bool:
                return self._cap == (major, minor)

        for major, minor in ((9, 0), (10, 0)):
            with patch(
                "sglang.kernels.ops.diffusion.sites.sana_sm120_site.current_arch",
                return_value=_FakeArch(major, minor),
            ):
                assert not is_sana_sm120_supported()
                assert not can_use_sana_sm120_blocks(blocks, norm_out, x)
