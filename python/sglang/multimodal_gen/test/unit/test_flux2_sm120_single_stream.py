# SPDX-License-Identifier: Apache-2.0
"""Unit tests for FLUX.2 SM120 CuTe-DSL split single-stream SwiGLU fast path."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FLUX2_SM120_SINGLE_STREAM,
    can_use_flux2_sm120_single_stream,
    flux2_sm120_single_stream_in,
    flux2_sm120_single_stream_out,
)
from sglang.kernels.ops.diffusion.sites.flux2_sm120_single_stream_site import (
    _WARMED_KEYS,
    _load_quack_flux2_sm120,
)
from sglang.kernels.ops.diffusion.sites.sm120_quack_common import is_sm120_cuda
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    Flux2ParallelSelfAttention,
)

pytestmark = pytest.mark.usefixtures("single_process_model_parallel")


def _is_sm120_quack() -> bool:
    return is_sm120_cuda() and _load_quack_flux2_sm120() is not None


requires_sm12x = pytest.mark.skipif(
    not _is_sm120_quack(), reason="SM120 CUDA GPU with quack required"
)


@requires_sm12x
@pytest.mark.parametrize(
    ("s", "d", "mlp_dim"),
    [
        (1027, 3072, 9216),  # odd S, 128x128_pp SwiGLU + cuBLAS QKV
        (4608, 3072, 9216),  # FLUX.2-klein 1024x1024 (128x192 SwiGLU + cuBLAS QKV)
        (8208, 3072, 9216),  # M >= 8192 (128x192 SwiGLU + 128x192 CuTe-DSL QKV)
    ],
)
@torch.no_grad()
def test_flux2_sm120_single_stream_fp64_oracle(s: int, d: int, mlp_dim: int):
    torch.manual_seed(17)
    device = torch.device("cuda")
    qkv_dim = 3 * d
    x = torch.randn(1, s, d, dtype=torch.bfloat16, device=device) * 0.1
    attn_out = torch.randn(1, s, d, dtype=torch.bfloat16, device=device) * 0.1
    w_in = (
        torch.randn(qkv_dim + 2 * mlp_dim, d, dtype=torch.bfloat16, device=device)
        * 0.05
    )
    w_out = torch.randn(d, d + mlp_dim, dtype=torch.bfloat16, device=device) * 0.05

    qkv, mlp_post = flux2_sm120_single_stream_in(x, w_in, qkv_dim)
    out_fused = flux2_sm120_single_stream_out(attn_out, mlp_post, w_out, None, d)

    proj_ref = F.linear(x, w_in)
    qkv_ref, mlp_in_ref = torch.split(proj_ref, [qkv_dim, 2 * mlp_dim], dim=-1)
    g_ref, u_ref = mlp_in_ref.chunk(2, dim=-1)
    mlp_ref = F.silu(g_ref) * u_ref
    out_ref = F.linear(torch.cat([attn_out, mlp_ref], dim=-1), w_out)

    probe = torch.cat(
        (torch.arange(0, 64, device=device), torch.arange(s - 64, s, device=device))
    )
    x64 = x[0].index_select(0, probe).double()
    a64 = attn_out[0].index_select(0, probe).double()
    proj64 = x64 @ w_in.double().t()
    qkv64 = proj64[:, :qkv_dim]
    g64, u64 = proj64[:, qkv_dim:].chunk(2, dim=-1)
    mlp64 = (g64 * torch.sigmoid(g64)) * u64
    out64 = torch.cat([a64, mlp64], dim=-1) @ w_out.double().t()

    qkv_rms_f = (
        (qkv[0].index_select(0, probe).double() - qkv64).square().mean().sqrt().item()
    )
    qkv_rms_r = (
        (qkv_ref[0].index_select(0, probe).double() - qkv64)
        .square()
        .mean()
        .sqrt()
        .item()
    )
    out_rms_f = (
        (out_fused[0].index_select(0, probe).double() - out64)
        .square()
        .mean()
        .sqrt()
        .item()
    )
    out_rms_r = (
        (out_ref[0].index_select(0, probe).double() - out64)
        .square()
        .mean()
        .sqrt()
        .item()
    )

    assert qkv_rms_f <= 1.15 * qkv_rms_r
    assert out_rms_f <= 1.15 * out_rms_r


@requires_sm12x
@torch.no_grad()
def test_flux2_parallel_self_attn_mount_lora_hooks_and_cuda_graph():
    device = torch.device("cuda")
    site = Flux2ParallelSelfAttention(
        query_dim=1024,
        num_heads=8,
        dim_head=128,
        bias=False,
        out_bias=False,
        mlp_ratio=2.0,
    ).to(device=device, dtype=torch.bfloat16)
    for p in site.parameters():
        p.normal_(mean=0.0, std=0.02)

    x = torch.randn(1, 1024, 1024, dtype=torch.bfloat16, device=device)

    assert not FLUX2_SM120_SINGLE_STREAM.is_enabled(site)
    with (
        set_forward_context(current_timestep=0, attn_metadata=None),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.flux_2.flux2_sm120_single_stream_in",
            side_effect=AssertionError("must not fire when unmounted"),
        ),
    ):
        exact_out = site(x)

    assert not can_use_flux2_sm120_single_stream(site, x[:, :512])
    assert not can_use_flux2_sm120_single_stream(
        site, x.transpose(1, 2).transpose(1, 2)[:, ::2]
    )

    assert FLUX2_SM120_SINGLE_STREAM.mount(site)
    try:
        calls = 0
        orig_in = flux2_sm120_single_stream_in

        def spy_in(inp, w, qkv_dim):
            nonlocal calls
            calls += 1
            return orig_in(inp, w, qkv_dim)

        with (
            set_forward_context(current_timestep=0, attn_metadata=None),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.flux_2.flux2_sm120_single_stream_in",
                side_effect=spy_in,
            ),
        ):
            fused_out = site(x)
        assert calls == 1
        torch.testing.assert_close(fused_out, exact_out, rtol=2e-2, atol=2e-2)

        h = site.to_out.register_forward_hook(lambda _m, _i, out: out)
        try:
            assert not can_use_flux2_sm120_single_stream(site, x)
        finally:
            h.remove()
        assert can_use_flux2_sm120_single_stream(site, x)

        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with (
            set_forward_context(current_timestep=0, attn_metadata=None),
            torch.cuda.graph(g),
        ):
            y_buf = site(x_buf)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_buf, fused_out)

        orig_proj = site.to_qkv_mlp_proj
        wrapper = wrap_with_lora_layer(orig_proj, lora_rank=4, lora_alpha=4)
        wrapper.set_lora_weights(
            torch.randn(4, 1024, device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn(
                orig_proj.weight.shape[0], 4, device=device, dtype=torch.bfloat16
            )
            * 0.02,
            merge_weights=False,
        )
        site.to_qkv_mlp_proj = wrapper
        try:
            assert not can_use_flux2_sm120_single_stream(site, x)
            wrapper.disable_lora = True
            assert can_use_flux2_sm120_single_stream(site, x)
        finally:
            site.to_qkv_mlp_proj = orig_proj

        saved = set(_WARMED_KEYS)
        _WARMED_KEYS.clear()
        try:
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                assert not can_use_flux2_sm120_single_stream(site, x)
        finally:
            _WARMED_KEYS.update(saved)
    finally:
        FLUX2_SM120_SINGLE_STREAM.unmount(site)
