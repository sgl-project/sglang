# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SenseNova-U1 SM120 CuTe-DSL SwiGLU and packed QKV GEMM."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    SENSENOVA_SM120_GEMM,
    can_use_sensenova_sm120_qkv,
    can_use_sensenova_sm120_swiglu,
    sensenova_sm120_bf16_linear,
    sensenova_sm120_linear_swiglu,
)
from sglang.kernels.ops.diffusion.sites.sensenova_sm120_gemm_site import (
    _WARMED_KEYS,
    _load_quack_sensenova_sm120,
)
from sglang.kernels.ops.diffusion.sites.sm120_quack_common import is_sm120_cuda
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
)

requires_sm12x = pytest.mark.skipif(
    not is_sm120_cuda() or _load_quack_sensenova_sm120() is None,
    reason="requires NVIDIA Blackwell SM120 GPU with quack backend",
)


@requires_sm12x
@pytest.mark.parametrize("m", [1024, 2048, 4096])
@torch.no_grad()
def test_sensenova_sm120_swiglu_fp64_oracle(m: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn(1, m, 4096, dtype=torch.bfloat16, device=device) * 0.1
    wg = torch.randn(12288, 4096, dtype=torch.bfloat16, device=device) * 0.02
    wu = torch.randn(12288, 4096, dtype=torch.bfloat16, device=device) * 0.02
    wgu = torch.cat([wg, wu], dim=0).contiguous()

    ref64 = F.silu(x.double() @ wg.double().t()) * (x.double() @ wu.double().t())
    eager = F.silu(F.linear(x, wg)) * F.linear(x, wu)
    fused = sensenova_sm120_linear_swiglu(x, wgu)

    assert fused.shape == eager.shape
    assert fused.dtype == torch.bfloat16
    rms_eager = float((eager.double() - ref64).pow(2).mean().sqrt())
    rms_fused = float((fused.double() - ref64).pow(2).mean().sqrt())
    assert rms_fused < rms_eager * 0.65, f"rms_fused={rms_fused} vs eager={rms_eager}"


@requires_sm12x
@pytest.mark.parametrize("m", [1024, 2048, 4096])
@torch.no_grad()
def test_sensenova_sm120_qkv_fp64_oracle(m: int):
    torch.manual_seed(1)
    device = torch.device("cuda")
    x = torch.randn(1, m, 4096, dtype=torch.bfloat16, device=device) * 0.1
    wq = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device) * 0.02
    wk = torch.randn(1024, 4096, dtype=torch.bfloat16, device=device) * 0.02
    wv = torch.randn(1024, 4096, dtype=torch.bfloat16, device=device) * 0.02
    wqkv = torch.cat([wq, wk, wv], dim=0).contiguous()

    ref64 = x.double() @ wqkv.double().t()
    eager = torch.cat([F.linear(x, wq), F.linear(x, wk), F.linear(x, wv)], dim=-1)
    fused = sensenova_sm120_bf16_linear(x, wqkv)

    assert fused.shape == eager.shape
    rms_eager = float((eager.double() - ref64).pow(2).mean().sqrt())
    rms_fused = float((fused.double() - ref64).pow(2).mean().sqrt())
    assert rms_fused <= rms_eager * 1.02, f"rms_fused={rms_fused} vs eager={rms_eager}"


@requires_sm12x
@torch.no_grad()
def test_sensenova_mlp_mount_guards_hooks_and_cuda_graph():
    device = torch.device("cuda")
    cfg = SimpleNamespace(hidden_size=4096, intermediate_size=12288, hidden_act="silu")
    mlp = Qwen3MLP(cfg).eval().to(device=device, dtype=torch.bfloat16)
    for p in mlp.parameters():
        p.normal_(mean=0.0, std=0.02)

    x_small = torch.randn(1, 256, 4096, dtype=torch.bfloat16, device=device)
    x_prod = torch.randn(1, 1024, 4096, dtype=torch.bfloat16, device=device) * 0.1

    # Unmounted (quality="exact"): fast path must never fire.
    assert not SENSENOVA_SM120_GEMM.is_enabled(mlp)
    with patch(
        "sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3.sensenova_sm120_linear_swiglu",
        side_effect=AssertionError("must not fire when unmounted"),
    ):
        exact_out = mlp(x_prod)

    # Small M (prefill) rejected cleanly.
    assert not can_use_sensenova_sm120_swiglu(mlp, x_small)

    assert SENSENOVA_SM120_GEMM.mount(mlp)
    try:
        calls = 0
        orig = sensenova_sm120_linear_swiglu

        def spy(inp, w):
            nonlocal calls
            calls += 1
            return orig(inp, w)

        with patch(
            "sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3.sensenova_sm120_linear_swiglu",
            side_effect=spy,
        ):
            fused_out = mlp(x_prod)
        assert calls == 1
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        # Forward hook guard disables fast path safely.
        h = mlp.gate_proj.register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_sensenova_sm120_swiglu(mlp, x_prod)
        finally:
            h.remove()
        assert can_use_sensenova_sm120_swiglu(mlp, x_prod)

        # CUDA graph capture + bit-exact replay determinism.
        x_buf = x_prod.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_buf = mlp(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        # Cold stream-capture guard rejects un-warmed keys.
        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_sensenova_sm120_swiglu(mlp, x_prod)
        finally:
            _WARMED_KEYS.update(saved)
    finally:
        SENSENOVA_SM120_GEMM.unmount(mlp)
    assert not SENSENOVA_SM120_GEMM.is_enabled(mlp)


@requires_sm12x
@torch.no_grad()
def test_sensenova_qkv_pack_and_repack_invalidation():
    from transformers import Qwen3Config

    device = torch.device("cuda")
    cfg = Qwen3Config(
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=1,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        attention_bias=False,
    )
    cfg.rope_theta = 5000000.0
    cfg.rope_theta_hw = 10000.0
    cfg.max_position_embeddings_hw = 10000
    attn = (
        Qwen3Attention(cfg, layer_idx=0).eval().to(device=device, dtype=torch.bfloat16)
    )
    for p in attn.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(1, 1024, 4096, dtype=torch.bfloat16, device=device)
    assert SENSENOVA_SM120_GEMM.mount(attn)
    try:
        assert can_use_sensenova_sm120_qkv(attn, x)
        packed1 = attn._pack_mot_gen_qkv_weights()
        assert packed1.shape == (6144, 4096)
        assert (
            packed1.untyped_storage().data_ptr()
            == attn.q_proj_mot_gen.weight.untyped_storage().data_ptr()
        )
        # Replacing one weight invalidates the cache and repacks cleanly.
        attn.k_proj_mot_gen.weight = torch.nn.Parameter(
            attn.k_proj_mot_gen.weight.clone()
        )
        packed2 = attn._pack_mot_gen_qkv_weights()
        assert packed2.data_ptr() != packed1.data_ptr()
        assert (
            packed2.untyped_storage().data_ptr()
            == attn.k_proj_mot_gen.weight.untyped_storage().data_ptr()
        )
    finally:
        SENSENOVA_SM120_GEMM.unmount(attn)
