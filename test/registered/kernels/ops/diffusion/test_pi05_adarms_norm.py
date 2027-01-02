# SPDX-License-Identifier: Apache-2.0
"""Bit-exact Pi0.5 AdaRMSNorm + modulation and gated-residual kernel tests."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import (
    can_use_pi05_adarms_norm,
    can_use_pi05_gated_residual_adarms_norm,
    fused_adarms_norm_modulate,
    fused_gated_residual_adarms_norm,
)
from sglang.kernels.ops.diffusion.common import fast_launch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def _eager_adarms(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = x.dtype
    variance = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
    normed = x * torch.rsqrt(variance + eps)
    if x.ndim == 3 and modulation.ndim == 2:
        modulation = modulation.unsqueeze(1)
    scale, shift, gate = modulation.chunk(3, dim=-1)
    normed = normed * (1.0 + scale.float()) + shift.float()
    return normed.to(dtype), gate.to(dtype)


def _eager_bridged(
    residual: torch.Tensor,
    update: torch.Tensor,
    prev_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res_out = residual + update * prev_gate
    normed, gate = _eager_adarms(res_out, modulation, eps=eps)
    return res_out, normed, gate


def _import_pi05_core():
    try:
        from sglang.multimodal_gen.runtime.models.vlas import pi05_core
    except ModuleNotFoundError as exc:
        pytest.skip(f"multimodal_gen dependency unavailable: {exc}")
    return pi05_core


@pytest.fixture
def fresh_gates(monkeypatch):
    pi05_core = _import_pi05_core()
    for gate in (pi05_core._PI05_ADARMS_GATE, pi05_core._PI05_GATED_ADARMS_GATE):
        monkeypatch.setattr(gate, "disabled", False)
        monkeypatch.setattr(gate, "verified", False)
        monkeypatch.setattr(gate, "verified_sigs", set())
    return pi05_core


@pytest.mark.parametrize(
    "b,s,width,x_dtype,mod_dtype,mod_2d,eps,scale",
    [
        (1, 50, 1024, torch.bfloat16, torch.float32, False, 1e-6, 1.0),
        (1, 50, 1024, torch.bfloat16, torch.float32, True, 1e-6, 1e-4),
        (4, 50, 1024, torch.bfloat16, torch.float32, False, 1e-6, 10.0),
        (8, 50, 1024, torch.bfloat16, torch.float32, False, 1e-5, 100.0),
        (1, 25, 1024, torch.bfloat16, torch.bfloat16, False, 1e-6, 1.0),
        (2, 50, 1024, torch.float32, torch.float32, False, 1e-6, 0.0),
        (1, 50, 2048, torch.bfloat16, torch.float32, False, 1e-6, 3.5),
        (4, 50, 2048, torch.float32, torch.float32, False, 1e-6, 1.0),
        (16, 1, 1024, torch.bfloat16, torch.float32, False, 1e-6, 1.0),
    ],
)
@torch.inference_mode()
def test_fused_adarms_norm_modulate_matches_eager(
    b, s, width, x_dtype, mod_dtype, mod_2d, eps, scale
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn(b, s, width, device=device, dtype=x_dtype) * scale
    mod_shape = (b, 3 * width) if mod_2d else (b, 1, 3 * width)
    mod = torch.randn(mod_shape, device=device, dtype=mod_dtype) * 0.5

    assert can_use_pi05_adarms_norm(x, mod)
    got_norm, got_gate = fused_adarms_norm_modulate(x, mod, eps=eps)
    ref_norm, ref_gate = _eager_adarms(x, mod, eps=eps)
    assert got_norm.is_contiguous() and got_gate.is_contiguous()
    assert torch.equal(got_norm, ref_norm)
    assert torch.equal(got_gate, ref_gate)


@torch.inference_mode()
def test_fused_adarms_2d_input_matches_eager():
    torch.manual_seed(1)
    device = torch.device("cuda")
    x = torch.randn(20, 1024, device=device, dtype=torch.bfloat16)
    mod = torch.randn(20, 3 * 1024, device=device, dtype=torch.float32)

    assert can_use_pi05_adarms_norm(x, mod)
    got_norm, got_gate = fused_adarms_norm_modulate(x, mod)
    ref_norm, ref_gate = _eager_adarms(x, mod)
    assert got_gate.shape == (20, 1024)
    assert torch.equal(got_norm, ref_norm)
    assert torch.equal(got_gate, ref_gate)


@pytest.mark.parametrize(
    "b,s,width,x_dtype,mod_dtype,gate_kind,scale",
    [
        (1, 50, 1024, torch.bfloat16, torch.float32, "bcast", 1.0),
        (4, 50, 1024, torch.bfloat16, torch.float32, "bcast", 10.0),
        (4, 50, 1024, torch.bfloat16, torch.bfloat16, "strided_bcast", 1.0),
        (2, 50, 1024, torch.bfloat16, torch.float32, "per_token", 1e-3),
        (8, 50, 1024, torch.bfloat16, torch.float32, "bcast", 0.0),
        (2, 50, 1024, torch.float32, torch.float32, "strided_bcast", 2.0),
        (1, 50, 2048, torch.bfloat16, torch.float32, "bcast", 1.0),
        (4, 50, 2048, torch.bfloat16, torch.float32, "bcast", 50.0),
        (16, 1, 1024, torch.bfloat16, torch.bfloat16, "strided_bcast", 1.0),
    ],
)
@torch.inference_mode()
def test_fused_gated_residual_adarms_norm_matches_eager(
    b, s, width, x_dtype, mod_dtype, gate_kind, scale
):
    torch.manual_seed(2)
    device = torch.device("cuda")
    res = torch.randn(b, s, width, device=device, dtype=x_dtype) * scale
    upd = torch.randn(b, s, width, device=device, dtype=x_dtype) * scale
    mod = torch.randn(b, 1, 3 * width, device=device, dtype=mod_dtype) * 0.5
    if gate_kind == "bcast":
        prev_gate = torch.randn(b, 1, width, device=device, dtype=x_dtype) * 0.5
    elif gate_kind == "strided_bcast":
        prev_mod = torch.randn(b, 1, 3 * width, device=device, dtype=x_dtype) * 0.5
        _, _, prev_gate = prev_mod.chunk(3, dim=-1)
    else:
        prev_gate = torch.randn(b, s, width, device=device, dtype=x_dtype) * 0.5

    assert can_use_pi05_gated_residual_adarms_norm(res, upd, prev_gate, mod)
    got_res, got_norm, got_gate = fused_gated_residual_adarms_norm(
        res, upd, prev_gate, mod
    )
    ref_res, ref_norm, ref_gate = _eager_bridged(res, upd, prev_gate, mod)
    assert (
        got_res.is_contiguous()
        and got_norm.is_contiguous()
        and got_gate.is_contiguous()
    )
    assert torch.equal(got_res, ref_res)
    assert torch.equal(got_norm, ref_norm)
    assert torch.equal(got_gate, ref_gate)


@torch.inference_mode()
def test_signed_zero_preservation():
    device = torch.device("cuda")
    res = torch.zeros(1, 50, 1024, device=device, dtype=torch.bfloat16).neg_()
    upd = torch.ones_like(res)
    pg = torch.zeros(1, 1, 1024, device=device, dtype=torch.bfloat16).neg_()
    mod = torch.zeros(1, 1, 3 * 1024, device=device, dtype=torch.float32).neg_()

    got_res, got_norm, got_gate = fused_gated_residual_adarms_norm(res, upd, pg, mod)
    ref_res, ref_norm, ref_gate = _eager_bridged(res, upd, pg, mod)
    assert torch.equal(got_res.view(torch.int16), ref_res.view(torch.int16))
    assert torch.equal(got_norm.view(torch.int16), ref_norm.view(torch.int16))
    assert torch.equal(got_gate.view(torch.int16), ref_gate.view(torch.int16))


def test_guards_reject_unsupported_inputs():
    device = torch.device("cuda")
    x = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    mod = torch.randn(1, 1, 3 * 1024, device=device, dtype=torch.float32)
    pg = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16)

    assert not can_use_pi05_adarms_norm(x.cpu(), mod.cpu())
    assert not can_use_pi05_adarms_norm(x.half(), mod)
    assert not can_use_pi05_adarms_norm(x[:, :15, :].contiguous(), mod)
    assert not can_use_pi05_adarms_norm(
        torch.randn(1, 50, 512, device=device, dtype=torch.bfloat16),
        torch.randn(1, 1, 3 * 512, device=device, dtype=torch.float32),
    )
    assert not can_use_pi05_adarms_norm(x.transpose(1, 2), mod)
    assert not can_use_pi05_adarms_norm(x.clone().requires_grad_(True), mod)
    assert not can_use_pi05_gated_residual_adarms_norm(x, x.transpose(1, 2), pg, mod)
    assert not can_use_pi05_gated_residual_adarms_norm(x, x, pg.float(), mod)
    assert not can_use_pi05_gated_residual_adarms_norm(
        x, x, torch.randn(1, 2, 1024, device=device, dtype=torch.bfloat16), mod
    )


def _make_action_expert_config(num_hidden_layers: int = 3):
    from transformers import GemmaConfig

    return GemmaConfig(
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=256,
        num_hidden_layers=num_hidden_layers,
        hidden_activation="gelu_pytorch_tanh",
        dtype="bfloat16",
        use_adarms=True,
        adarms_cond_dim=1024,
        use_bidirectional_attention=True,
    )


# The references rebuild the pre-fusion PiGemma chain from the submodules this
# change leaves alone, so they also check the restructured forward paths.
def _reference_norm(norm, x: torch.Tensor, cond: torch.Tensor):
    modulation = norm.dense(cond.to(dtype=norm.dense.weight.dtype))
    return _eager_adarms(x, modulation, eps=norm.eps)


def _reference_decoder_layer(layer, hidden, cond, position_embeddings):
    normed, gate = _reference_norm(layer.input_layernorm, hidden, cond)
    attn_out, _ = layer.self_attn(normed, position_embeddings=position_embeddings)
    hidden = hidden + attn_out * gate
    normed, gate = _reference_norm(layer.post_attention_layernorm, hidden, cond)
    return hidden + layer.mlp(normed) * gate


def _reference_action_expert(model, inputs_embeds, cond):
    hidden = inputs_embeds.to(torch.bfloat16)
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
    position_embeddings = model.rotary_emb(hidden, positions)
    for layer in model.layers:
        hidden = _reference_decoder_layer(layer, hidden, cond, position_embeddings)
    return _reference_norm(model.norm, hidden, cond)[0]


@torch.inference_mode()
def test_pi05_norm_decoder_and_model_bitexact_fast_paths(fresh_gates):
    pi05_core = fresh_gates
    from sglang.multimodal_gen.runtime.layers.attention.selector import (
        global_force_attn_backend_context_manager,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    torch.manual_seed(3)
    device = torch.device("cuda")

    # 1. Standalone PiGemmaRMSNorm (keep_fp32 dense weights + bf16 activations)
    norm = pi05_core.PiGemmaRMSNorm(1024, eps=1e-6, cond_dim=1024).to(
        device=device, dtype=torch.float32
    )
    norm.dense.weight.normal_(std=0.05)
    norm.dense.bias.normal_(std=0.05)
    x = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    cond = torch.randn(1, 1024, device=device, dtype=torch.float32)

    ref_n, ref_g = _reference_norm(norm, x, cond)
    with patch.object(pi05_core._PI05_ADARMS_GATE, "disabled", True):
        eager_n, eager_g = norm(x, cond=cond)
    got_n, got_g = norm(x, cond=cond)
    assert pi05_core._PI05_ADARMS_GATE.verified
    assert not pi05_core._PI05_ADARMS_GATE.disabled
    for got, eager, ref in ((got_n, eager_n, ref_n), (got_g, eager_g, ref_g)):
        assert torch.equal(eager, ref)
        assert torch.equal(got, ref)

    # 2. Multi-layer PiGemmaModel (intra-layer + cross-layer + final norm bridging)
    config = _make_action_expert_config(num_hidden_layers=3)
    with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
        model = (
            pi05_core.PiGemmaModel(config)
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
    model.embed_tokens = None
    for name, param in model.named_parameters():
        if any(
            k in name for k in ("input_layernorm", "post_attention_layernorm", "norm")
        ):
            param.data = param.data.to(dtype=torch.float32)
        param.normal_(std=0.02)

    inputs_embeds = torch.randn(2, 50, 1024, device=device, dtype=torch.float32)
    cond_b2 = torch.randn(2, 1024, device=device, dtype=torch.float32)

    with set_forward_context(current_timestep=0, attn_metadata=None):
        ref_out = _reference_action_expert(model, inputs_embeds, cond_b2)
        with (
            patch.object(pi05_core._PI05_ADARMS_GATE, "disabled", True),
            patch.object(pi05_core._PI05_GATED_ADARMS_GATE, "disabled", True),
        ):
            eager_out = model(
                inputs_embeds=inputs_embeds,
                use_cache=False,
                adarms_cond=cond_b2,
            ).last_hidden_state
        fused_out = model(
            inputs_embeds=inputs_embeds,
            use_cache=False,
            adarms_cond=cond_b2,
        ).last_hidden_state
    assert pi05_core._PI05_ADARMS_GATE.verified
    assert pi05_core._PI05_GATED_ADARMS_GATE.verified
    assert not pi05_core._PI05_ADARMS_GATE.disabled
    assert not pi05_core._PI05_GATED_ADARMS_GATE.disabled
    assert torch.equal(eager_out, ref_out)
    assert torch.equal(fused_out, ref_out)

    # 3. Single PiGemmaDecoderLayer direct call matches eager bit-for-bit
    layer = model.layers[0]
    h = inputs_embeds.to(torch.bfloat16)
    pos = torch.arange(50, device=device)[None].expand(2, 50)
    pos_emb = model.rotary_emb(h, pos)
    with set_forward_context(current_timestep=0, attn_metadata=None):
        layer_ref = _reference_decoder_layer(layer, h, cond_b2, pos_emb)
        with (
            patch.object(pi05_core._PI05_ADARMS_GATE, "disabled", True),
            patch.object(pi05_core._PI05_GATED_ADARMS_GATE, "disabled", True),
        ):
            layer_eager = layer(h, position_embeddings=pos_emb, adarms_cond=cond_b2)
        layer_fused = layer(h, position_embeddings=pos_emb, adarms_cond=cond_b2)
    assert torch.equal(layer_eager, layer_ref)
    assert torch.equal(layer_fused, layer_ref)

    # 4. Hooks on a decoder layer and on a post-attention norm still fire.
    hook_calls = []
    handles = [
        model.layers[1].register_forward_hook(
            lambda _mod, _inp, _out: hook_calls.append("layer")
        ),
        model.layers[2].post_attention_layernorm.register_forward_pre_hook(
            lambda _mod, _inp: hook_calls.append("post_attention_layernorm")
        ),
    ]
    try:
        with set_forward_context(current_timestep=0, attn_metadata=None):
            hooked_out = model(
                inputs_embeds=inputs_embeds,
                use_cache=False,
                adarms_cond=cond_b2,
            ).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    assert hook_calls == ["layer", "post_attention_layernorm"]
    assert torch.equal(hooked_out, ref_out)


@torch.inference_mode()
def test_replay_launches_cuda_graph_and_torch_compile(monkeypatch):
    monkeypatch.setattr(fast_launch, "_ENABLED", True)
    torch.manual_seed(4)
    device = torch.device("cuda")

    x = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    res = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    upd = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    pg = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16)
    mod = torch.randn(1, 1, 3 * 1024, device=device, dtype=torch.float32)

    from sglang.kernels.ops.diffusion.norm import pi05_adarms_norm_triton as mod_impl

    # Warmup records @replay_launches; second call replays without wrapper checks.
    fused_adarms_norm_modulate(x, mod)
    fused_gated_residual_adarms_norm(res, upd, pg, mod)

    x2 = torch.randn_like(x)
    res2 = torch.randn_like(res)
    upd2 = torch.randn_like(upd)
    with patch.object(
        mod_impl,
        "can_use_pi05_adarms_norm",
        side_effect=AssertionError("standalone not replayed"),
    ):
        gn, gg = fused_adarms_norm_modulate(x2, mod)
    rn, rg = _eager_adarms(x2, mod)
    assert torch.equal(gn, rn) and torch.equal(gg, rg)

    with patch.object(
        mod_impl,
        "can_use_pi05_gated_residual_adarms_norm",
        side_effect=AssertionError("bridged not replayed"),
    ):
        gr2, gn2, gg2 = fused_gated_residual_adarms_norm(res2, upd2, pg, mod)
    rr2, rn2, rg2 = _eager_bridged(res2, upd2, pg, mod)
    assert torch.equal(gr2, rr2) and torch.equal(gn2, rn2) and torch.equal(gg2, rg2)

    # CUDA graph capture and replay on updated inputs.
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        cg_n, cg_g = fused_adarms_norm_modulate(x, mod)
        cg_r, cg_n2, cg_g2 = fused_gated_residual_adarms_norm(res, upd, pg, mod)
    x.copy_(x2)
    res.copy_(res2)
    upd.copy_(upd2)
    graph.replay()
    assert torch.equal(cg_n, rn) and torch.equal(cg_g, rg)
    assert (
        torch.equal(cg_r, rr2) and torch.equal(cg_n2, rn2) and torch.equal(cg_g2, rg2)
    )

    # torch.compile fullgraph tracing via @register_custom_op + fake_impl.
    compiled_st = torch.compile(fused_adarms_norm_modulate, fullgraph=True)
    compiled_br = torch.compile(fused_gated_residual_adarms_norm, fullgraph=True)
    cn, cg = compiled_st(x2, mod)
    cr2, cn2, cg2 = compiled_br(res2, upd2, pg, mod)
    assert torch.equal(cn, rn) and torch.equal(cg, rg)
    assert torch.equal(cr2, rr2) and torch.equal(cn2, rn2) and torch.equal(cg2, rg2)


@torch.inference_mode()
def test_gates_skip_first_sight_verify_during_graph_capture(monkeypatch, fresh_gates):
    pi05_core = fresh_gates
    torch.manual_seed(5)
    device = torch.device("cuda")
    norm = pi05_core.PiGemmaRMSNorm(1024, eps=1e-6, cond_dim=1024).to(
        device=device, dtype=torch.float32
    )
    norm.dense.weight.normal_(std=0.05)
    norm.dense.bias.normal_(std=0.05)
    res = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    upd = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    pg = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16)
    cond = torch.randn(1, 1024, device=device, dtype=torch.float32)

    with (
        patch.object(pi05_core._PI05_ADARMS_GATE, "disabled", True),
        patch.object(pi05_core._PI05_GATED_ADARMS_GATE, "disabled", True),
    ):
        exp_st = norm(res, cond=cond)
        exp_br = norm.forward_with_gated_residual(res, upd, pg, cond=cond)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    act_st = norm(res, cond=cond)
    act_br = norm.forward_with_gated_residual(res, upd, pg, cond=cond)

    assert not pi05_core._PI05_ADARMS_GATE.verified
    assert not pi05_core._PI05_ADARMS_GATE.disabled
    assert not pi05_core._PI05_GATED_ADARMS_GATE.verified
    assert not pi05_core._PI05_GATED_ADARMS_GATE.disabled
    for a, b in zip(act_st, exp_st, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(act_br, exp_br, strict=True):
        assert torch.equal(a, b)


@torch.inference_mode()
def test_gates_stay_enabled_after_oom(fresh_gates):
    """An OOM in a fused kernel reaches the caller without turning the fast path off."""
    pi05_core = fresh_gates
    torch.manual_seed(6)
    device = torch.device("cuda")
    norm = pi05_core.PiGemmaRMSNorm(1024, eps=1e-6, cond_dim=1024).to(
        device=device, dtype=torch.float32
    )
    res = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    upd = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16)
    pg = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16)
    cond = torch.randn(1, 1024, device=device, dtype=torch.float32)

    for gate, op, call in (
        (
            pi05_core._PI05_ADARMS_GATE,
            "fused_adarms_norm_modulate",
            lambda: norm(res, cond=cond),
        ),
        (
            pi05_core._PI05_GATED_ADARMS_GATE,
            "fused_gated_residual_adarms_norm",
            lambda: norm.forward_with_gated_residual(res, upd, pg, cond=cond),
        ),
    ):
        # An OOM before the first-sight check, then one after it.
        for verified in (False, True):
            assert gate.verified is verified
            with (
                patch.object(
                    diffusion_ops,
                    op,
                    side_effect=torch.OutOfMemoryError("simulated OOM"),
                ),
                pytest.raises(torch.OutOfMemoryError),
            ):
                call()
            assert not gate.disabled
            call()
            assert gate.verified


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
