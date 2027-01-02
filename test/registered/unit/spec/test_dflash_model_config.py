"""MiniMax checkpoints use the generic DFlash2 layers with different math."""

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import dflash
from sglang.srt.runtime_context import get_context, get_exec, get_parallel, get_spec
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=18, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def single_rank_native():
    # Exercise the real layers without process groups or device-specific kernels.
    previous_backend = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    try:
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_size=1, tp_rank=0, tp_group=None),
            # CPU runners have no CUDA rope kernel; keep RoPE on the native path.
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True),
            # The QK-norm reshape reads the CUDA graph config only on CUDA.
            patch("sglang.srt.layers.qk_norm._is_cuda", False),
        ):
            yield
    finally:
        set_fused_op_backend(previous_backend)


def _config(**overrides):
    fields = dict(
        hidden_size=8,
        intermediate_size=4,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=16,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=32,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        dflash_config=dict(
            block_size=4,
            selector_rank=2,
            selector_top_k=2,
            target_layer_ids=[0, 2],
            conv_kernel_size=2,
            conv_group_size=2,
        ),
    )
    fields.update(overrides)
    return PretrainedConfig(**fields)


def _load_norm(norm):
    weight = torch.linspace(-0.4, 0.6, norm.weight.numel())
    loader = getattr(norm.weight, "weight_loader", dflash.default_weight_loader)
    loader(norm.weight, weight)


@pytest.mark.parametrize(
    "draft,prefill,expected",
    [
        ("trtllm_mha", "fa4", torch.float32),
        (None, "trtllm_mha", torch.float32),
        ("fa4", "trtllm_mha", torch.bfloat16),
        (None, "fa3", torch.bfloat16),
    ],
)
def test_attention_sink_dtype_and_checkpoint_shard(draft, prefill, expected):
    config = _config(num_attention_heads=4, num_key_value_heads=2)
    config.dflash_config["attention_sink_bias"] = True
    with (
        get_spec().override(speculative_draft_attention_backend=draft),
        get_exec().kernel.override(prefill_attention_backend=prefill),
        get_parallel().override(
            tp_rank=1, tp_size=2, attn_tp_rank=1, attn_tp_size=2, moe_tp_size=2
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        sinks = dflash.DFlashAttention(config, layer_id=0).attention_sink_bias

    source = torch.tensor([-2.5, 1.0, 0.375, -1.25], dtype=torch.bfloat16)
    sinks.weight_loader(sinks, source)
    torch.testing.assert_close(sinks, source[2:].to(expected), rtol=0, atol=0)


def _reference_norm(x, norm, gemma):
    scale = norm.weight.float() + (1.0 if gemma else 0.0)
    normalized = x.float() * torch.rsqrt(
        x.float().square().mean(dim=-1, keepdim=True) + norm.variance_epsilon
    )
    return (normalized * scale).to(x.dtype)


@pytest.mark.parametrize("gemma", [False, True])
def test_context_projection_uses_the_same_norm_convention(gemma):
    model = dflash.DFlash2DraftModel(_config(use_gemma_norm=gemma))
    _load_norm(model.hidden_norm)
    with torch.no_grad():
        model.fc.weight.copy_(torch.arange(128).reshape(8, 16) / 128)
    context = torch.linspace(-2, 3, 48).reshape(3, 16)
    expected = _reference_norm(
        F.linear(context, model.fc.weight), model.hidden_norm, gemma
    )
    torch.testing.assert_close(model.project_target_hidden(context), expected)


@pytest.mark.parametrize(
    "activation,alpha,limit",
    [("silu", 1.0, 7.0), ("swigluoai", 1.702, 7.0), ("swigluoai", 0.75, 2.5)],
)
def test_mlp_matches_activation_formula_including_saturated_inputs(
    activation, alpha, limit
):
    mlp = dflash.DFlashMLP(
        _config(hidden_act=activation, swiglu_alpha=alpha, swiglu_limit=limit)
    )
    with torch.no_grad():
        mlp.gate_up_proj.weight.copy_(torch.eye(8))
        mlp.down_proj.weight.copy_(torch.arange(32).reshape(8, 4) / 32)
    x = torch.tensor(
        [
            [-12.0, -2.0, 2.0, 12.0, -12.0, -1.0, 1.0, 12.0],
            [12.0, 0.2, -0.2, -12.0, 12.0, -12.0, 12.0, -12.0],
        ]
    )
    gate, up = x.chunk(2, dim=-1)
    if activation == "swigluoai":
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
        activated = gate * torch.sigmoid(alpha * gate) * (up + 1)
    else:
        activated = F.silu(gate) * up
    expected = F.linear(activated, mlp.down_proj.weight)
    torch.testing.assert_close(mlp(x), expected)


def _reference_partial_rope(x, positions, head_dim=4):
    # This config rotates the first two coordinates of each four-wide head.
    heads = x.reshape(x.shape[0], -1, head_dim)
    first, second = heads[..., 0], heads[..., 1]
    angle = positions.float()[:, None]
    rotated = torch.stack(
        (
            first * angle.cos() - second * angle.sin(),
            second * angle.cos() + first * angle.sin(),
        ),
        dim=-1,
    )
    return torch.cat((rotated, heads[..., 2:]), dim=-1).reshape_as(x)


def test_partial_rope_preserves_the_unrotated_half_of_each_head():
    attention = dflash.DFlashAttention(_config(use_gemma_norm=True), layer_id=0)
    assert attention.rotary_emb.rotary_dim == 2
    positions = torch.tensor([1, 3])
    q = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8)
    k = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
    actual_q, actual_k = attention.rotary_emb(positions, q.clone(), k.clone())
    torch.testing.assert_close(actual_q, _reference_partial_rope(q, positions))
    torch.testing.assert_close(actual_k, _reference_partial_rope(k, positions))


def test_gemma_attention_applies_correct_qk_math(monkeypatch):
    attention = dflash.DFlashAttention(_config(use_gemma_norm=True), layer_id=0)
    _load_norm(attention.q_norm)
    _load_norm(attention.k_norm)
    with torch.no_grad():
        attention.qkv_proj.weight.copy_(torch.arange(128).reshape(16, 8) / 128)
        attention.o_proj.weight.copy_(torch.eye(8))
    hidden = torch.linspace(-1, 2, 16).reshape(2, 8)
    positions = torch.tensor([1, 3])
    q, k, v = F.linear(hidden, attention.qkv_proj.weight).split([8, 4, 4], dim=-1)
    expected_q = _reference_partial_rope(
        _reference_norm(q.reshape(-1, 4), attention.q_norm, True).reshape_as(q),
        positions,
    )
    expected_k = _reference_partial_rope(
        _reference_norm(k, attention.k_norm, True), positions
    )
    torch.testing.assert_close(
        attention.apply_k_norm(k), _reference_norm(k, attention.k_norm, True)
    )

    # Only replace the serving attention backend; normalization, RoPE and all
    # projections run through the actual DFlashAttention.forward implementation.
    def capture_qkv(actual_q, actual_k, actual_v, forward_batch):
        torch.testing.assert_close(actual_q, expected_q)
        torch.testing.assert_close(actual_k, expected_k)
        torch.testing.assert_close(actual_v, v)
        return actual_q

    monkeypatch.setattr(attention.attn, "forward", capture_qkv)
    torch.testing.assert_close(attention(positions, hidden, None), expected_q)


def _serving_checkpoint(model, prefix=""):
    # Serving exports store separate Q/K/V and gate/up projections.
    checkpoint = []
    for name, weight in model.named_parameters():
        if ".qkv_proj." in name:
            for projection, shard in zip(("q", "k", "v"), weight.split([8, 4, 4])):
                checkpoint.append(
                    (prefix + name.replace("qkv_proj", projection + "_proj"), shard)
                )
        elif ".gate_up_proj." in name:
            for projection, shard in zip(("gate", "up"), weight.chunk(2)):
                checkpoint.append(
                    (prefix + name.replace("gate_up_proj", projection + "_proj"), shard)
                )
        else:
            checkpoint.append((prefix + name, weight))
    return checkpoint


def _fill(model):
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(
                torch.linspace(-0.2, 0.3, parameter.numel()).reshape_as(parameter)
            )


# A narrow draft runs at hidden_size=8 between a target of width 16.
_NARROW = dict(target_hidden_size=16)


@pytest.mark.parametrize("target_hidden_size", ["absent", None, 8])
def test_full_width_draft_is_unchanged(target_hidden_size):
    # Exported full-width drafts write `"target_hidden_size": null`.
    overrides = (
        {}
        if target_hidden_size == "absent"
        else {"target_hidden_size": target_hidden_size}
    )
    model = dflash.DFlashDraftModel(_config(**overrides))
    assert isinstance(model.input_adapter, nn.Identity)
    assert isinstance(model.output_adapter, nn.Identity)
    assert model.input_embeds_hidden_size == 8
    assert tuple(model.fc.weight.shape) == (8, 2 * 8)


def test_narrow_draft_maps_target_width_in_and_out():
    model = dflash.DFlashDraftModel(_config(**_NARROW))
    _fill(model)
    assert model.input_embeds_hidden_size == 16
    context = torch.linspace(-2, 3, 3 * 2 * 16).reshape(3, 2 * 16)
    assert tuple(model.project_target_hidden(context).shape) == (3, 8)

    # Without decoder layers forward needs no attention backend.
    model.layers = nn.ModuleList()
    embeds = torch.linspace(-1, 1, 3 * 16).reshape(3, 16)
    hidden = model(
        input_ids=torch.zeros(3, dtype=torch.long),
        positions=torch.arange(3),
        forward_batch=None,
        input_embeds=embeds,
    ).hidden_states
    expected = F.linear(
        model.norm(F.linear(embeds, model.input_adapter.weight)),
        model.output_adapter.weight,
    )
    torch.testing.assert_close(hidden, expected)


def test_narrow_config_on_a_draft_variant_fails_clearly():
    with pytest.raises(ValueError, match="DFlash2DraftModel does not support"):
        dflash.DFlash2DraftModel(_config(**_NARROW))


def test_narrow_draft_with_its_own_head_fails_clearly():
    config = _config(
        **_NARROW,
        has_own_lm_head=True,
        dflash_config=dict(block_size=4, target_layer_ids=[0, 2]),
    )
    with pytest.raises(ValueError, match="narrower than its target"):
        dflash.DFlashDraftModel(config)


def test_narrow_domino_draft_fails_clearly():
    config = _config(
        **_NARROW,
        dflash_config=dict(
            block_size=4,
            target_layer_ids=[0, 2],
            projector_type="domino",
            shift_label=True,
            pure_draft_prefix_len=1,
            gru_hidden_dim=4,
            emb_dim=4,
        ),
    )
    with pytest.raises(ValueError, match="Domino draft cannot be narrower"):
        dflash.DFlashDraftModel(config)


def _full_load(model, checkpoint):
    # The path startup and full disk reloads take, which validates completeness.
    DefaultModelLoader.load_weights_only(model, iter(checkpoint), torch.device("cpu"))


@pytest.mark.parametrize("prefix", ["", "model."])
def test_narrow_draft_loads_its_adapters(prefix):
    source = dflash.DFlashDraftModel(_config(**_NARROW))
    _fill(source)
    loaded = dflash.DFlashDraftModel(_config(**_NARROW))
    _full_load(loaded, _serving_checkpoint(source, prefix))
    for name in ("input_adapter.weight", "output_adapter.weight", "fc.weight"):
        torch.testing.assert_close(
            loaded.get_parameter(name), source.get_parameter(name)
        )


@pytest.mark.parametrize("missing", ["input_adapter.weight", "output_adapter.weight"])
def test_narrow_checkpoint_without_an_adapter_fails_to_load(missing):
    """An unloaded adapter must not serve on its uninitialized weights."""
    source = dflash.DFlashDraftModel(_config(**_NARROW))
    checkpoint = [(n, w) for n, w in _serving_checkpoint(source) if n != missing]
    with pytest.raises(ValueError, match=missing):
        _full_load(dflash.DFlashDraftModel(_config(**_NARROW)), checkpoint)


def test_disk_reload_without_an_adapter_fails_and_rolls_back():
    """A full reload missing an adapter must fail and restore the serving weights."""
    original = dflash.DFlashDraftModel(_config(**_NARROW))
    _fill(original)
    update = dflash.DFlashDraftModel(_config(**_NARROW))
    model = dflash.DFlashDraftModel(_config(**_NARROW))
    _full_load(model, _serving_checkpoint(original))
    checkpoints = {
        "old": _serving_checkpoint(original),
        "new": [
            (n, w)
            for n, w in _serving_checkpoint(update)
            if n != "output_adapter.weight"
        ],
    }
    updater = SimpleNamespace(
        get_model=lambda: model,
        get_model_runner=lambda: SimpleNamespace(load_config=LoadConfig()),
        weight_scope=contextlib.nullcontext,
        _assert_weight_cache_inactive=Mock(),
        device="cpu",
        gpu_id=0,
        model_config=SimpleNamespace(model_path="old", dtype=torch.float32),
    )
    loader = Mock(spec=DefaultModelLoader)
    loader._get_weights_iterator.side_effect = lambda _: iter(
        checkpoints[updater.model_config.model_path]
    )
    loader.load_weights_and_postprocess.side_effect = lambda model, weights, _: (
        _full_load(model, weights)
    )
    module = weight_updater.__name__
    with (
        patch(f"{module}.get_model_loader", return_value=loader),
        patch(f"{module}.get_available_gpu_memory", return_value=0.0),
        patch.object(DefaultModelLoader.Source, "init_new"),
        patch.object(DefaultModelLoader, "restore_weights_before_loading"),
    ):
        ok, message = weight_updater.WeightUpdater.update_weights_from_disk(
            updater, "new", "auto"
        )
    assert not ok
    assert "output_adapter.weight" in message
    assert "Rolled back" in message
    torch.testing.assert_close(model.fc.weight, original.fc.weight)


@pytest.mark.parametrize("startup", ["full_load", "copied"])
def test_narrow_draft_accepts_a_weight_update_without_its_adapters(startup):
    """Online weight updates may send fc and the adapters in separate buckets."""
    source = dflash.DFlashDraftModel(_config(**_NARROW))
    model = dflash.DFlashDraftModel(_config(**_NARROW))
    if startup == "full_load":
        _full_load(model, _serving_checkpoint(source))
    # "copied": presharded loading copies the weights in without load_weights.
    _fill(source)
    model.load_weights([("fc.weight", source.fc.weight)])
    torch.testing.assert_close(model.fc.weight, source.fc.weight)


def test_mrope_config_flags_and_position_routing():
    mrope_cfg = _config(
        head_dim=128,
        rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]},
    )
    assert dflash._is_dflash_mrope_config(mrope_cfg)
    model = dflash.DFlashDraftModel(mrope_cfg)
    assert model.is_mrope_enabled
    # 1-D text-only batches keep the fused KV and table QK-norm-RoPE fast paths.
    assert model.supports_fused_context_kv

    rope_dim_cfg = _config(
        head_dim=128,
        rope_scaling={
            "rope_type": "default",
            "rope_dim": 64,
            "mrope_section": [12, 10, 10],
        },
    )
    assert not dflash._is_dflash_mrope_config(rope_dim_cfg)
    plain = dflash.DFlashDraftModel(rope_dim_cfg)
    assert not plain.is_mrope_enabled
    assert plain.supports_fused_context_kv

    # DMTP keeps its 1-D BF16 text RoPE fast path (#60312).
    dmtp_cfg = _config(
        head_dim=256,
        partial_rotary_factor=0.25,
        rope_scaling={"rope_type": "default", "mrope_section": [11, 11, 10]},
        dflash_config={
            "block_size": 4,
            "target_layer_ids": [0, 1],
            "mtp_t1_residual": True,
        },
    )
    assert not dflash._is_dflash_mrope_config(dmtp_cfg)

    # Partial rotary MRoPE resolves rotary_dim properly, and explicit None defaults to 1.0.
    partial_cfg = _config(
        head_dim=256,
        rope_scaling={
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    )
    partial_model = dflash.DFlashDraftModel(partial_cfg)
    assert partial_model.is_mrope_enabled
    assert partial_model.layers[0].self_attn.rotary_emb.rotary_dim == 64

    none_factor_cfg = _config(
        head_dim=128,
        partial_rotary_factor=None,
        rope_scaling={
            "rope_type": "default",
            "partial_rotary_factor": None,
            "mrope_section": [24, 20, 20],
        },
    )
    none_factor_model = dflash.DFlashDraftModel(none_factor_cfg)
    assert none_factor_model.layers[0].self_attn.rotary_emb.rotary_dim == 128

    # forward() routes 2-D forward_batch.mrope_positions to draft layers.
    seen_pos = []

    def _fake_layer(pos, h, fb, residual, output_conv, **_):
        seen_pos.append(pos)
        return h, residual, output_conv

    object.__setattr__(model, "layers", [_fake_layer])
    pos_1d = torch.arange(4, dtype=torch.int64)
    pos_2d = torch.arange(12, dtype=torch.int64).view(3, 4)
    fb = SimpleNamespace(mrope_positions=pos_2d)
    model.forward(
        input_ids=torch.zeros(4, dtype=torch.int64),
        positions=pos_1d,
        forward_batch=fb,
        input_embeds=torch.zeros(4, model.config.hidden_size),
    )
    assert len(seen_pos) == 1
    assert torch.equal(seen_pos[0], pos_2d)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
