# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SenseNova-U1.5 Hopper SM90 FA3 GQA and QuACK WGMMA ops."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.sensenova_sm90_site import (
    _is_sm90_cuda,
    _load_quack_sm90,
    _load_sgl_fa3,
    is_sensenova_sm90_lossless_active,
    sensenova_sm90_lossless_scope,
    try_sensenova_sm90_fa3_attention,
    try_sensenova_sm90_packed_qkv,
    try_sensenova_sm90_quack_swiglu,
)

requires_sm90_fa3 = pytest.mark.skipif(
    not (_is_sm90_cuda() and _load_sgl_fa3() is not None),
    reason="Requires Hopper SM90 CUDA GPU with sgl_fa3 installed",
)

requires_sm90_quack = pytest.mark.skipif(
    not (_is_sm90_cuda() and _load_quack_sm90() is not None),
    reason="Requires Hopper SM90 CUDA GPU with quack-kernels installed",
)


@requires_sm90_fa3
@pytest.mark.parametrize("layout", ["BSND", "BNSD"])
@pytest.mark.parametrize("batch_size,sq,skv", [(1, 1024, 1290), (2, 512, 640)])
def test_sensenova_sm90_fa3_matches_sdpa_and_gates_on_exact(
    layout: str, batch_size: int, sq: int, skv: int
) -> None:
    torch.manual_seed(0)
    q_bsnd = (
        torch.randn(batch_size, sq, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    k_bsnd = (
        torch.randn(batch_size, skv, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    v_bsnd = (
        torch.randn(batch_size, skv, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    )
    scale = 128**-0.5

    ref_bnsd = F.scaled_dot_product_attention(
        q_bsnd.transpose(1, 2),
        k_bsnd.transpose(1, 2),
        v_bsnd.transpose(1, 2),
        scale=scale,
        enable_gqa=True,
    )
    ref = ref_bnsd.transpose(1, 2).contiguous()
    if layout == "BNSD":
        q_in = q_bsnd.transpose(1, 2).contiguous()
        k_in = k_bsnd.transpose(1, 2).contiguous()
        v_in = v_bsnd.transpose(1, 2).contiguous()
    else:
        q_in, k_in, v_in = q_bsnd, k_bsnd, v_bsnd

    with sensenova_sm90_lossless_scope("exact"):
        assert not is_sensenova_sm90_lossless_active()
        assert (
            try_sensenova_sm90_fa3_attention(
                q_in, k_in, v_in, softmax_scale=scale, input_layout=layout
            )
            is None
        )

    with sensenova_sm90_lossless_scope("lossless"):
        assert is_sensenova_sm90_lossless_active()
        out = try_sensenova_sm90_fa3_attention(
            q_in, k_in, v_in, softmax_scale=scale, input_layout=layout
        )
        assert out is not None
        assert out.shape == ref.shape
        assert out.dtype == torch.bfloat16
        diff = (out.float() - ref.float()).abs()
        assert diff.max().item() < 2e-3
        assert diff.mean().item() < 2e-4


@requires_sm90_quack
@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_sensenova_sm90_quack_swiglu_fp32_oracle_zero_vram_and_exact_bitexact(
    seq_len: int,
) -> None:
    torch.manual_seed(1)

    class _DummyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_act="silu")
            self.gate_proj = nn.Linear(
                4096, 12288, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.up_proj = nn.Linear(
                4096, 12288, bias=False, device="cuda", dtype=torch.bfloat16
            )

    mlp = _DummyMLP().eval()
    with torch.no_grad():
        mlp.gate_proj.weight.normal_(0.0, 0.02)
        mlp.up_proj.weight.normal_(0.0, 0.02)

    x = torch.randn(1, seq_len, 4096, device="cuda", dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        exact_before = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        ref_fp32 = F.silu(F.linear(x.float(), mlp.gate_proj.weight.float())) * F.linear(
            x.float(), mlp.up_proj.weight.float()
        )

        with sensenova_sm90_lossless_scope("lossless"):
            out = try_sensenova_sm90_quack_swiglu(mlp, x)
        assert out is not None
        assert out.shape == (1, seq_len, 12288)
        assert out.dtype == torch.bfloat16
        # Zero extra steady-state weight storage: gate & up share packed buffer.
        packed = mlp._sm90_interleaved_gate_up
        assert (
            mlp.gate_proj.weight.untyped_storage().data_ptr()
            == packed.untyped_storage().data_ptr()
        )
        assert (
            mlp.up_proj.weight.untyped_storage().data_ptr()
            == packed.untyped_storage().data_ptr()
        )

        quack_err = (out.float() - ref_fp32).abs()
        eager_err = (exact_before.float() - ref_fp32).abs()
        assert quack_err.max().item() <= max(eager_err.max().item() * 1.5, 0.02)
        assert quack_err.mean().item() <= max(eager_err.mean().item() * 1.5, 2e-3)

        # quality="exact" after lossless packing MUST stay 100% bit-exact!
        with sensenova_sm90_lossless_scope("exact"):
            assert try_sensenova_sm90_quack_swiglu(mlp, x) is None
            exact_after = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
        assert torch.equal(exact_before, exact_after)


@requires_sm90_quack
@pytest.mark.parametrize("seq_len", [1024, 4096])
def test_sensenova_sm90_packed_qkv_zero_vram_and_exact_bitexact(seq_len: int) -> None:
    torch.manual_seed(2)

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj_mot_gen = nn.Linear(
                4096, 4096, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.k_proj_mot_gen = nn.Linear(
                4096, 1024, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.v_proj_mot_gen = nn.Linear(
                4096, 1024, bias=False, device="cuda", dtype=torch.bfloat16
            )

    attn = _DummyAttn().eval()
    with torch.no_grad():
        attn.q_proj_mot_gen.weight.normal_(0.0, 0.02)
        attn.k_proj_mot_gen.weight.normal_(0.0, 0.02)
        attn.v_proj_mot_gen.weight.normal_(0.0, 0.02)

    x = torch.randn(1, seq_len, 4096, device="cuda", dtype=torch.bfloat16) * 0.25
    with torch.no_grad():
        q0 = attn.q_proj_mot_gen(x)
        k0 = attn.k_proj_mot_gen(x)
        v0 = attn.v_proj_mot_gen(x)

        with sensenova_sm90_lossless_scope("lossless"):
            res = try_sensenova_sm90_packed_qkv(attn, x)
        assert res is not None
        q1, k1, v1 = res
        assert q1.view(1, seq_len, 32, 128).shape == (1, seq_len, 32, 128)
        assert k1.view(1, seq_len, 8, 128).shape == (1, seq_len, 8, 128)
        assert v1.view(1, seq_len, 8, 128).shape == (1, seq_len, 8, 128)
        assert (q1.float() - q0.float()).abs().max().item() < 0.02
        assert (k1.float() - k0.float()).abs().max().item() < 0.02
        assert (v1.float() - v0.float()).abs().max().item() < 0.02

        packed = attn._sm90_packed_qkv_mot_gen
        for layer in (attn.q_proj_mot_gen, attn.k_proj_mot_gen, attn.v_proj_mot_gen):
            assert (
                layer.weight.untyped_storage().data_ptr()
                == packed.untyped_storage().data_ptr()
            )

        with sensenova_sm90_lossless_scope("exact"):
            assert try_sensenova_sm90_packed_qkv(attn, x) is None
            assert torch.equal(q0, attn.q_proj_mot_gen(x))
            assert torch.equal(k0, attn.k_proj_mot_gen(x))
            assert torch.equal(v0, attn.v_proj_mot_gen(x))


@requires_sm90_quack
def test_sensenova_sm90_cuda_graph_capture_and_replay() -> None:
    torch.manual_seed(3)

    class _DummyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_act="silu")
            self.q_proj_mot_gen = nn.Linear(
                4096, 4096, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.k_proj_mot_gen = nn.Linear(
                4096, 1024, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.v_proj_mot_gen = nn.Linear(
                4096, 1024, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.gate_proj = nn.Linear(
                4096, 12288, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.up_proj = nn.Linear(
                4096, 12288, bias=False, device="cuda", dtype=torch.bfloat16
            )

    blk = _DummyBlock().eval()
    x = torch.randn(1, 1024, 4096, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.no_grad(), sensenova_sm90_lossless_scope("lossless"):
        eager_q, _, _ = try_sensenova_sm90_packed_qkv(blk, x)
        eager_ff = try_sensenova_sm90_quack_swiglu(blk, x)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gq, _, _ = try_sensenova_sm90_packed_qkv(blk, x)
            gff = try_sensenova_sm90_quack_swiglu(blk, x)
        g.replay()
        torch.cuda.synchronize()

    assert torch.equal(gq, eager_q)
    assert torch.equal(gff, eager_ff)
