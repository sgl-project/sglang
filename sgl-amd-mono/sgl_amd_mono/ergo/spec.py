# SPDX-License-Identifier: Apache-2.0
"""Ergo TP/EP on gfx950. SGLang owns attention, cache placement and logits."""

from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from .gfx950 import layout as L

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
        "SPECULATIVE_DECODING",
        "EXPERT_PARALLEL",
        "TOLERANCE",
    ),
    "srt/models/ergo.py": (
        "ErgoForCausalLM",
        "ErgoMoEFeedForward",
        "layers",
        "feed_forward",
        "gate_kernel",
        "attn_tp_rank",
        "attn_tp_size",
        "first_local_expert_id",
        "end_local_expert_id",
        "shard_shared_expert",
        "allreduce_ep",
        "experts",
        "router_bias",
        "attention",
        "wo",
        "wqkv",
        "shared_up_proj",
        "shared_down_proj",
        "rotary_emb",
        "q_norm",
        "k_norm",
    ),
}

HF_CONFIG = dict(
    hidden_size=L.HIDDEN,
    num_hidden_layers=64,
    num_experts=256,
    num_experts_per_tok=8,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=128,
    num_dense_blocks=1,
    moe_intermediate_size=4096,
    shared_intermediate_size=8192,
    rms_norm_eps=1e-12,
    local_attention_window=512,
    global_attention_every_n_layers=4,
    moe_routed_scaling_factor=L.ROUTED_SCALE,
)


def _config(cfg, hf_config):
    reasons = []
    if cfg.tp_size != cfg.ep_size or cfg.shared_experts_tp_size != cfg.tp_size:
        reasons.append(
            "Ergo needs --tp-size, --ep-size and --shared-experts-tp-size equal"
        )
    if cfg.speculative_dspark_block_size not in (6, 8):
        reasons.append("Ergo needs a six- or eight-token DSpark block")
    return reasons


def _dense(tensor, dtype, *shape):
    return (
        tensor.is_contiguous()
        and tensor.dtype == dtype
        and tuple(tensor.shape) == shape
    )


def _dense_scale(tensor, dtype, local, rows, cols):
    return (
        tensor.is_contiguous()
        and tensor.dtype == dtype
        and tuple(tensor.shape) in ((local, rows, cols), (local * rows, cols))
    )


def _model(model, hf_config, copies):
    import torch

    m = model.model
    if len(m.layers) != 64:
        return ["Ergo needs the complete decoder on one pipeline stage"]
    h, inter = L.HIDDEN, L.INTER
    for i, block in enumerate(m.layers[1:], 1):
        f = block.feed_forward
        a = block.attention
        if not f.shard_shared_expert or not f.allreduce_ep:
            return [f"layer {i} has no shared TP/all-reduce EP"]
        tp = f.attn_tp_size
        local = L.local(tp)
        first = local * f.attn_tp_rank
        if (f.first_local_expert_id, f.end_local_expert_id) != (first, first + local):
            return [f"layer {i} requires contiguous experts in attention TP rank order"]
        if not (
            _dense(f.gate_kernel, torch.bfloat16, L.EXPERTS, h)
            and _dense(f.router_bias, torch.float32, L.EXPERTS)
        ):
            return [f"layer {i} needs a row-major BF16 router with FP32 bias"]
        ex = f.experts
        if not (
            hasattr(ex, "w13_weight")
            and hasattr(ex, "w13_weight_scale")
            and hasattr(ex, "w2_weight")
            and hasattr(ex, "w2_weight_scale")
            and _dense(ex.w13_weight, torch.uint8, local, inter, h // 2)
            and _dense_scale(ex.w13_weight_scale, torch.uint8, local, inter, h // 32)
            and _dense(ex.w2_weight, torch.uint8, local, h, inter // 2)
            and _dense_scale(ex.w2_weight_scale, torch.uint8, local, h, inter // 32)
        ):
            return [f"layer {i} needs the loaded MXFP4 gfx950 experts"]
        if not (
            _dense(a.wo.weight, torch.bfloat16, h, L.core(tp))
            and _dense(a.wqkv.weight, torch.bfloat16, L.qkv_rows(tp), h)
            and _dense(f.shared_up_proj.weight, torch.bfloat16, L.si(tp), h)
            and _dense(f.shared_down_proj.weight, torch.bfloat16, h, L.si(tp))
        ):
            return [f"layer {i} needs row-major BF16 shared and attention projections"]
        if a.rotary_emb is not None:
            table = a.rotary_emb.cos_sin_cache
            if not _dense(table, torch.float32, table.shape[0], L.HEAD_DIM):
                return [f"layer {i} needs an FP32 interleaved RoPE table"]
    return []


def _build(model, hf_config, ctx):
    from .gfx950.runner import ErgoRunner

    return ErgoRunner(model, ctx)


SPEC = MonoSpec(
    name="ergo_hip",
    devices={
        "gfx950": DeviceLimits(widths=(7, 9, 14), tp_sizes=(4, 8), resident_blocks=256)
    },
    features=frozenset({Feature.EXPERT_PARALLEL, Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"triton"}),
        server_args={
            "speculative_algorithm": frozenset({"DSPARK"}),
            "moe_runner_backend": frozenset({"aiter"}),
            "moe_a2a_backend": frozenset({"none"}),
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config=HF_CONFIG,
        env={
            "SGLANG_USE_AITER": True,
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=Numerics(
        kind=NumericsKind.TOLERANCE,
        bounds={
            "layer.residual.cosine": 0.9999,
            "layer.out.cosine": 0.999,
            "layer.qkv.cosine": 0.9999,
            "layer.cache.max_abs": 0.0,
        },
    ),
    config_disable_reasons=_config,
    model_disable_reasons=_model,
    build=_build,
    api_version=1,
)
