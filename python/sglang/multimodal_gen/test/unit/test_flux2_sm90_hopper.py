# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    FLUX2_SM90_HOPPER,
    can_use_flux2_gated_resnorm,
    can_use_flux2_sm90_ffn_swiglu,
    flux2_gated_resnorm_raw,
    flux2_sm90_ffn_swiglu,
    flux2_sm90_single_stream_in,
    flux2_sm90_single_stream_out,
    residual_gate_add,
)
from sglang.kernels.ops.diffusion.sites import flux2_sm90_hopper_site as site_mod
from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
    FlashAttentionImpl,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
    Flux2FeedForward,
)

requires_sm90_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm(9, 0),
    reason="Requires NVIDIA Hopper SM90 CUDA GPU",
)


@requires_sm90_cuda
@pytest.mark.parametrize("hidden", [3072, 6144])
@pytest.mark.parametrize("seq_len", [512, 4608])
@torch.no_grad()
def test_flux2_gated_resnorm_sm90_bitexact(hidden: int, seq_len: int) -> None:
    torch.manual_seed(hidden + seq_len)
    device = torch.device("cuda")
    residual = torch.randn(1, seq_len, hidden, device=device, dtype=torch.bfloat16)
    update = torch.randn(1, seq_len, hidden, device=device, dtype=torch.bfloat16)
    gate = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    shift = torch.randn(1, 1, hidden, device=device, dtype=torch.bfloat16)
    eps = 1e-6

    assert can_use_flux2_gated_resnorm(residual, update, gate, scale, shift)
    out, res_out = flux2_gated_resnorm_raw(residual, update, gate, scale, shift, eps)

    norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=eps).to(
        device=device, dtype=torch.bfloat16
    )
    ref_res = residual_gate_add(residual, update, gate)
    ref_out = norm(ref_res) * (1 + scale) + shift
    assert torch.equal(res_out, ref_res)
    assert torch.equal(out, ref_out)


@requires_sm90_cuda
@pytest.mark.parametrize("m", [512, 4096, 8208])
@torch.no_grad()
def test_flux2_sm90_ffn_swiglu_fp64_oracle(m: int) -> None:
    torch.manual_seed(100 + m)
    device = torch.device("cuda")
    k, n = 3072, 9216
    x = torch.randn(1, m, k, device=device, dtype=torch.bfloat16) * 0.1
    w = torch.randn(2 * n, k, device=device, dtype=torch.bfloat16) * 0.1

    out = flux2_sm90_ffn_swiglu(x, w)
    assert out.shape == (1, m, n) and out.dtype == torch.bfloat16

    # Compare both fused SM90 and two-pass BF16 reference against FP64 oracle.
    pre_ref = F.linear(x, w)
    ref_bf16 = F.silu(pre_ref[..., :n]) * pre_ref[..., n:]

    rows = min(128, m)
    x64 = x[0, :rows].double()
    w64 = w.double()
    pre64 = x64 @ w64.T
    ref64 = F.silu(pre64[:, :n]) * pre64[:, n:]

    err_fused = (out[0, :rows].double() - ref64).pow(2).mean().sqrt().item()
    err_ref = (ref_bf16[0, :rows].double() - ref64).pow(2).mean().sqrt().item()
    assert err_fused <= err_ref * 1.05


@requires_sm90_cuda
@pytest.mark.parametrize("m", [1024, 4608])
@torch.no_grad()
def test_flux2_sm90_single_stream_fp64_oracle(m: int) -> None:
    torch.manual_seed(200 + m)
    device = torch.device("cuda")
    d, m_mlp = 3072, 9216
    qkv_dim = 3 * d
    x = torch.randn(1, m, d, device=device, dtype=torch.bfloat16) * 0.1
    w_in = (
        torch.randn(qkv_dim + 2 * m_mlp, d, device=device, dtype=torch.bfloat16) * 0.1
    )
    w_out = torch.randn(d, d + m_mlp, device=device, dtype=torch.bfloat16) * 0.1
    attn_out = torch.randn(1, m, d, device=device, dtype=torch.bfloat16) * 0.1

    qkv, mlp_post = flux2_sm90_single_stream_in(x, w_in, qkv_dim)
    out = flux2_sm90_single_stream_out(attn_out, mlp_post, w_out, None, d)

    proj_ref = F.linear(x, w_in)
    qkv_ref, mlp_ref = torch.split(proj_ref, [qkv_dim, 2 * m_mlp], dim=-1)
    mlp_act_ref = F.silu(mlp_ref[..., :m_mlp]) * mlp_ref[..., m_mlp:]
    out_ref = F.linear(torch.cat([attn_out, mlp_act_ref], dim=-1), w_out)

    rows = min(128, m)
    x64 = x[0, :rows].double()
    qkv64 = x64 @ w_in[:qkv_dim].double().T
    pre64 = x64 @ w_in[qkv_dim:].double().T
    mlp64 = F.silu(pre64[:, :m_mlp]) * pre64[:, m_mlp:]
    out64 = (
        attn_out[0, :rows].double() @ w_out[:, :d].double().T
        + mlp64 @ w_out[:, d:].double().T
    )

    qkv_err_f = (qkv[0, :rows].double() - qkv64).pow(2).mean().sqrt().item()
    qkv_err_r = (qkv_ref[0, :rows].double() - qkv64).pow(2).mean().sqrt().item()
    assert qkv_err_f <= qkv_err_r * 1.15

    out_err_f = (out[0, :rows].double() - out64).pow(2).mean().sqrt().item()
    out_err_r = (out_ref[0, :rows].double() - out64).pow(2).mean().sqrt().item()
    assert out_err_f <= out_err_r * 1.15


@requires_sm90_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_flux2_sm90_mount_unmount_hooks_lora_and_cudagraph() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    dim = 1024
    ff = Flux2FeedForward(dim=dim, mult=3.0, bias=False).to(
        device=device, dtype=torch.bfloat16
    )
    for p in ff.parameters():
        p.normal_(0.0, 0.02)

    x = torch.randn(1, 512, dim, device=device, dtype=torch.bfloat16)
    ref_exact = ff(x)

    assert FLUX2_SM90_HOPPER.mount(ff)
    assert FLUX2_SM90_HOPPER.is_enabled(ff)
    assert can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)

    # Forward hook disables fused bypass.
    hook = ff.linear_in.register_forward_hook(lambda m, inp, out: out)
    try:
        assert not can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)
    finally:
        hook.remove()
    assert can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)

    # Warm eagerly, then capture and replay bit-exact in CUDA graph.
    eager_fused = ff(x)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = ff(x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = ff(x)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_fused)

    # Cold stream capture guard refuses un-warmed schedule keys.
    saved_warmed = set(site_mod._WARMED_KEYS)
    site_mod._WARMED_KEYS.clear()
    try:
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            cold_allowed = can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)
        assert not cold_allowed
    finally:
        site_mod._WARMED_KEYS.update(saved_warmed)

    # Dynamic LoRA disables fused bypass until merged/disabled.
    wrapper = wrap_with_lora_layer(ff.linear_in, lora_rank=4, lora_alpha=4)
    wrapper.set_lora_weights(
        torch.randn(4, dim, device=device, dtype=torch.bfloat16),
        torch.randn(
            ff.linear_in.weight.shape[0], 4, device=device, dtype=torch.bfloat16
        )
        * 0.1,
        merge_weights=False,
    )
    ff.linear_in = wrapper
    assert not can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)
    wrapper.disable_lora = True
    assert can_use_flux2_sm90_ffn_swiglu(ff.linear_in, x)

    # Unmounting restores exact reference bit-for-bit.
    ff.linear_in = wrapper.base_layer
    FLUX2_SM90_HOPPER.unmount(ff)
    assert not FLUX2_SM90_HOPPER.is_enabled(ff)
    assert torch.equal(ff(x), ref_exact)


@requires_sm90_cuda
def test_fa3_supports_graph_capture_on_sm90() -> None:
    impl = FlashAttentionImpl(
        num_heads=24, head_size=128, causal=False, softmax_scale=128**-0.5
    )
    assert impl.supports_graph_capture() is True
    impl_sinks = FlashAttentionImpl(
        num_heads=24,
        head_size=128,
        causal=False,
        softmax_scale=128**-0.5,
        sinks=torch.zeros(24, device="cuda"),
    )
    assert impl_sinks.supports_graph_capture() is False


@requires_sm90_cuda
def test_fa3_can_capture_with_replicated_prefix_sp1() -> None:
    from sglang.multimodal_gen.runtime.layers.attention.layer import (
        _can_capture_dense_attention,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    class _DummyAttn:
        capture_dense_attention = True
        backend = AttentionBackendEnum.FA
        skip_sequence_parallel = False
        attn_impl = FlashAttentionImpl(
            num_heads=24, head_size=128, causal=False, softmax_scale=128**-0.5
        )

    q = torch.empty(1, 64, 24, 128, device="cuda", dtype=torch.bfloat16)
    assert _can_capture_dense_attention(
        _DummyAttn(),
        (q, q, q),
        {"attn_mask": None, "attn_mask_meta": None, "num_replicated_prefix": 512},
    )
    assert not _can_capture_dense_attention(
        _DummyAttn(),
        (q, q, q),
        {"attn_mask": torch.ones(1, 64, device="cuda", dtype=torch.bool)},
    )
