# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LLaDA-Image Hopper SM90 kernels, quality-gated SwiGLU, and BCG padder."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    LLADA_SM90_SWIGLU,
    can_use_llada_gated_resnorm,
    can_use_llada_sm90_swiglu,
    llada_gated_resnorm_chain,
    llada_gated_resnorm_final,
    llada_norm_scale,
    llada_sm90_swiglu,
)
from sglang.kernels.ops.diffusion.sites.llada_sm90_swiglu_site import (
    _select_sm90_schedule_name,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.llada_image import (
    is_llada_image_transformer,
    llada_image_warmup_kwargs_provider,
    pad_llada_image_prompt_kwargs,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.llada_image import (
    LLaDAImageFeedForward,
    LLaDAImageRMSNorm,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA GPU"
)
requires_sm90 = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_arch().is_sm(9, 0)),
    reason="requires Hopper SM90 GPU",
)


@requires_cuda
@pytest.mark.parametrize("dim", [2048, 3840])
@pytest.mark.parametrize(
    "batch_size,seq_len,per_token", [(1, 128, False), (2, 64, False), (1, 96, True)]
)
@pytest.mark.parametrize("apply_tanh", [False, True])
@torch.no_grad()
def test_llada_gated_resnorm_bitexact(
    dim: int, batch_size: int, seq_len: int, per_token: bool, apply_tanh: bool
):
    torch.manual_seed(0)
    x = torch.randn(batch_size, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 2.0
    residual = (
        torch.randn(batch_size, seq_len, dim, device="cuda", dtype=torch.bfloat16) * 2.0
    )
    mod_shape = (batch_size, seq_len, dim) if per_token else (batch_size, 1, dim)
    gate_raw = torch.randn(mod_shape, device="cuda", dtype=torch.bfloat16) * 1.5
    gate_arg = gate_raw if apply_tanh else torch.tanh(gate_raw)
    scale = torch.randn(mod_shape, device="cuda", dtype=torch.bfloat16) * 0.5

    n1 = LLaDAImageRMSNorm(dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    n2 = LLaDAImageRMSNorm(dim, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
    n1.weight.data.uniform_(0.5, 1.5)
    n2.weight.data.uniform_(0.5, 1.5)

    assert can_use_llada_gated_resnorm(
        x, n1.weight, kind="norm_scale", apply_tanh=False
    )

    ref_ns = n1(x) * (1.0 + scale)
    got_ns = llada_norm_scale(x, n1.weight, scale, 1e-5)
    assert torch.equal(ref_ns, got_ns)

    ref_res = residual + torch.tanh(gate_raw) * n1(x)
    ref_out = n2(ref_res) * (1.0 + scale)
    got_res, got_out = llada_gated_resnorm_chain(
        x, residual, n1.weight, gate_arg, n2.weight, scale, 1e-5, apply_tanh
    )
    assert torch.equal(ref_res, got_res)
    assert torch.equal(ref_out, got_out)

    got_fin = llada_gated_resnorm_final(
        x, residual, n1.weight, gate_arg, 1e-5, apply_tanh
    )
    assert torch.equal(ref_res, got_fin)


@requires_cuda
@torch.no_grad()
def test_llada_gated_resnorm_cudagraph_replay():
    torch.manual_seed(1)
    dim = 3840
    x = torch.randn(1, 128, dim, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(1, 128, dim, device="cuda", dtype=torch.bfloat16)
    tgate = torch.tanh(torch.randn(1, 1, dim, device="cuda", dtype=torch.bfloat16))
    scale = torch.randn(1, 1, dim, device="cuda", dtype=torch.bfloat16)
    w1 = torch.ones(dim, device="cuda", dtype=torch.bfloat16)
    w2 = torch.ones(dim, device="cuda", dtype=torch.bfloat16)

    # Warmup before capture
    ref_r, ref_o = llada_gated_resnorm_chain(x, res, w1, tgate, w2, scale, 1e-5, False)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        got_r, got_o = llada_gated_resnorm_chain(
            x, res, w1, tgate, w2, scale, 1e-5, False
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(ref_r, got_r)
    assert torch.equal(ref_o, got_o)


@requires_sm90
@pytest.mark.parametrize(
    "m,expected_sched", [(4096, "c2x1_160"), (4384, "c1x2_160"), (8192, "c2x1_192")]
)
@torch.no_grad()
def test_llada_sm90_swiglu_fp64_oracle(m: int, expected_sched: str):
    torch.manual_seed(2)
    k = 3840
    h = 10240
    n2 = 2 * h
    assert _select_sm90_schedule_name(m, n2) == expected_sched

    x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(n2, k, device="cuda", dtype=torch.bfloat16) * 0.02

    fused = llada_sm90_swiglu(x, w)
    pre = torch.nn.functional.linear(x, w)
    gate, up = pre.chunk(2, dim=-1)
    baseline = torch.nn.functional.silu(gate) * up

    # Sample 256 rows for fast FP64 oracle check
    x64 = x[0, :256].double()
    ref64 = torch.nn.functional.silu(x64 @ w[:h].double().t()) * (
        x64 @ w[h:].double().t()
    )
    fused_rms = torch.sqrt(torch.mean((fused[0, :256].double() - ref64) ** 2)).item()
    base_rms = torch.sqrt(torch.mean((baseline[0, :256].double() - ref64) ** 2)).item()
    assert (
        fused_rms < base_rms
    ), f"expected fused_rms ({fused_rms}) < base_rms ({base_rms})"


@requires_sm90
@pytest.mark.usefixtures("single_process_model_parallel")
def test_llada_sm90_swiglu_guards_and_lora():
    dim = 3840
    ffn = LLaDAImageFeedForward(dim, quant_config=None, prefix="").to(
        device="cuda", dtype=torch.bfloat16
    )
    x_big = torch.randn(1, 1024, dim, device="cuda", dtype=torch.bfloat16)
    x_small = torch.randn(1, 256, dim, device="cuda", dtype=torch.bfloat16)
    x_fp16 = x_big.half()

    with torch.no_grad():
        assert can_use_llada_sm90_swiglu(ffn.w13, x_big)
        assert not can_use_llada_sm90_swiglu(ffn.w13, x_small)
        assert not can_use_llada_sm90_swiglu(ffn.w13, x_fp16)

    # Grad enabled must reject
    with torch.enable_grad():
        assert not can_use_llada_sm90_swiglu(ffn.w13, x_big)

    # Forward hook must reject
    handle = ffn.w13.register_forward_hook(lambda m, i, o: o)
    try:
        with torch.no_grad():
            assert not can_use_llada_sm90_swiglu(ffn.w13, x_big)
    finally:
        handle.remove()

    # Active LoRA must reject, disabled LoRA allows
    w_shape = ffn.w13.weight.shape
    wrapped = wrap_with_lora_layer(ffn.w13, lora_rank=4, lora_alpha=4)
    wrapped.set_lora_weights(
        torch.randn(4, w_shape[1], device="cuda", dtype=torch.bfloat16),
        torch.randn(w_shape[0], 4, device="cuda", dtype=torch.bfloat16) * 0.1,
        merge_weights=False,
    )
    with torch.no_grad():
        assert not can_use_llada_sm90_swiglu(wrapped, x_big)
        wrapped.disable_lora = True
        assert can_use_llada_sm90_swiglu(wrapped, x_big)

    # Mount / unmount quality gate check
    assert LLADA_SM90_SWIGLU.mount(ffn)
    assert LLADA_SM90_SWIGLU.is_enabled(ffn)
    LLADA_SM90_SWIGLU.unmount(ffn)
    assert not LLADA_SM90_SWIGLU.is_enabled(ffn)


def test_llada_bcg_prompt_padder_alignment_and_warmup():
    class _FakeLLaDAImageTransformer(nn.Module):
        pass

    model = _FakeLLaDAImageTransformer()
    cap_274 = torch.randn(274, 2560)
    cap_272 = torch.randn(272, 2560)
    kwargs_274 = {
        "encoder_hidden_states": [cap_274],
        "encoder_hidden_states_mask": [torch.ones(274, dtype=torch.bool)],
        "source_latents": None,
    }
    kwargs_272 = {
        "encoder_hidden_states": [cap_272],
        "encoder_hidden_states_mask": [torch.ones(272, dtype=torch.bool)],
        "source_latents": None,
    }
    assert is_llada_image_transformer(model, kwargs_274)
    assert not is_llada_image_transformer(
        model, {**kwargs_274, "source_latents": [torch.zeros(1)]}
    )

    out_274 = pad_llada_image_prompt_kwargs(kwargs_274, model, (64, 128, 256, 512))
    out_272 = pad_llada_image_prompt_kwargs(kwargs_272, model, (64, 128, 256, 512))
    assert out_274["_llada_bcg_padded_cap"] is True
    assert out_274["encoder_hidden_states"][0].shape == (288, 2560)
    assert out_272["encoder_hidden_states"][0].shape == (288, 2560)
    assert int(out_274["encoder_hidden_states_mask"][0].sum().item()) == 274
    assert int(out_272["encoder_hidden_states_mask"][0].sum().item()) == 272
    assert torch.equal(out_274["encoder_hidden_states"][0][:274], cap_274)

    extra = llada_image_warmup_kwargs_provider(kwargs_274, model)
    assert extra is not None
    assert extra["encoder_hidden_states"][0].shape == (320, 2560)


@requires_cuda
@torch.no_grad()
def test_llada_prepare_t2i_sequences_mask_parity():
    torch.manual_seed(3)
    # Build minimal _LLaDAImageTransformer2DModel-compatible instance for _prepare_t2i_sequences + _embed_sequence
    from sglang.multimodal_gen.runtime.models.dits.llada_image import (
        LLaDAImageRopeEmbedder,
        _LLaDAImageTransformer2DModel,
    )

    dummy = object.__new__(_LLaDAImageTransformer2DModel)
    nn.Module.__init__(dummy)
    dummy.out_channels = 128
    dummy.cap_pad_token = nn.Parameter(
        torch.randn(1, 64, device="cuda", dtype=torch.bfloat16)
    )
    dummy.x_pad_token = nn.Parameter(
        torch.randn(1, 64, device="cuda", dtype=torch.bfloat16)
    )
    dummy.rope_embedder = LLaDAImageRopeEmbedder(256.0, (32, 48, 48), (1024, 64, 64))
    cap_embedder = nn.Sequential(
        RMSNorm(64, eps=1e-5, cast_x_before_out_mul=True),
        nn.Linear(64, 64, bias=True),
    ).to(device="cuda", dtype=torch.bfloat16)

    latent = torch.randn(128, 1, 8, 8, device="cuda", dtype=torch.bfloat16)
    cap_raw = torch.randn(274, 64, device="cuda", dtype=torch.bfloat16)

    img_seq_ref, cap_seq_ref, _ = dummy._prepare_t2i_sequences(
        [latent], [cap_raw], 1, 1
    )
    cap_feat_ref, cap_freq_ref, _, cap_len_ref, _ = dummy._embed_sequence(
        cap_seq_ref, cap_embedder, dummy.cap_pad_token
    )

    cap_padded = torch.nn.functional.pad(cap_raw, (0, 0, 0, 288 - 274), value=0.0)
    cap_mask = torch.zeros(288, dtype=torch.bool, device="cuda")
    cap_mask[:274] = True
    img_seq_pad, cap_seq_pad, _ = dummy._prepare_t2i_sequences(
        [latent], [cap_padded], 1, 1, cap_masks=[cap_mask]
    )
    cap_feat_pad, cap_freq_pad, _, cap_len_pad, _ = dummy._embed_sequence(
        cap_seq_pad, cap_embedder, dummy.cap_pad_token
    )

    assert cap_len_ref == cap_len_pad == [288]
    assert torch.equal(cap_feat_ref, cap_feat_pad)
    assert torch.equal(cap_freq_ref, cap_freq_pad)
    assert torch.equal(img_seq_ref.position_ids[0], img_seq_pad.position_ids[0])
