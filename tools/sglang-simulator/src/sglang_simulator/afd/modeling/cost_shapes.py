"""Composable AFD operator cost-shape builders for F-side and Direct routing."""

from __future__ import annotations

from .model_profiles import AFDModelProfile, DeploymentLayout

DEFAULT_BF16_RECIPE = "BF16"
DEFAULT_FFN_RECIPE = "common_block128_ue8m0"
DEFAULT_FFN_HARDWARE = "GPU"
DEFAULT_GEMM_FP8_RECIPE = "ModelOpt_static_FP8_including_activation_quant"
DEFAULT_TRTLLM_DECODE_RECIPE = "BF16_io_FP8_Q_KV_including_Qcast_KVwrite"
DEFAULT_MOE_ROUTE = "balanced_diagnostic"
_KV_DTYPE_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "float8_e4m3fn": "fp8",
}


def resolve_gemm_recipe(config: dict, profile: AFDModelProfile) -> str:
    if "gemm_recipe" in config:
        return config["gemm_recipe"]
    return (
        DEFAULT_GEMM_FP8_RECIPE
        if profile.weight_dtype == "fp8"
        else DEFAULT_BF16_RECIPE
    )


def resolve_ffn_recipe(config: dict, profile: AFDModelProfile) -> str:
    if "ffn_recipe" in config:
        return config["ffn_recipe"]
    return DEFAULT_FFN_RECIPE if profile.weight_dtype == "fp8" else DEFAULT_BF16_RECIPE


def resolve_kv_cache_dtype(config: dict, profile: AFDModelProfile) -> str:
    if "kv_cache_dtype" not in config:
        return profile.weight_dtype
    raw = config["kv_cache_dtype"]
    if not isinstance(raw, str):
        raise ValueError(f"AFD_KV_CACHE_DTYPE_UNSUPPORTED: {raw!r}")
    normalized = _KV_DTYPE_ALIASES.get(raw.strip().lower())
    if normalized is None:
        raise ValueError(f"AFD_KV_CACHE_DTYPE_UNSUPPORTED: {raw!r}")
    return normalized


def lm_hidden_prepare_shape(batch_size: int, local_rows: int, hidden: int) -> dict:
    return {
        "rows": local_rows,
        "hidden": hidden,
        "global_rows": batch_size,
        "dtype": "BF16",
        "global_bytes": batch_size * hidden * 2,
        "local_bytes": local_rows * hidden * 2,
        "boundary": "zero global hidden buffer then copy this DP shard",
    }


def _tail_shapes(
    p: AFDModelProfile, layout: DeploymentLayout, batch: int, local: int
) -> dict:
    world = layout.attention_ranks
    shard_vocab = p.vocab // world
    return {
        "embedding": {"rows": local, "hidden": p.hidden},
        "stage_join": {"rows": local, "hidden": p.hidden},
        "final_norm": {"rows": local, "hidden": p.hidden},
        "lm_hidden_gather": {
            "world": world,
            "global_bytes": batch * p.hidden * 2,
            "dtype": "BF16",
        },
        "lm_head": {"m": batch, "n": shard_vocab, "k": p.hidden, "dtype": "BF16"},
        "logits_exchange": {
            "world": world,
            "per_rank_input_bytes": batch * shard_vocab * 2,
            "dtype": "BF16",
        },
        "logits_postprocess": {"rows": local, "vocab": p.vocab},
        "sampling": {"rows": local, "vocab": p.vocab, "algorithm": "greedy_argmax"},
        "graph_replay_overhead": {
            "roles": ["A", "F"],
            "scope": "once_per_actor_per_step",
        },
    }


def _router_shapes(rows: int, p: AFDModelProfile) -> dict:
    return {
        "router": {"m": rows, "n": p.experts, "k": p.hidden, "dtype": "BF16"},
        "topk": {"rows": rows, "experts": p.experts, "topk": p.topk},
    }


def _routed_moe_shape(
    config: dict, p: AFDModelProfile, layout: DeploymentLayout
) -> dict:
    ffn = layout.ffn_ranks
    return {
        "rows": layout.global_stage_rows,
        "hidden": p.hidden,
        "intermediate": p.moe_intermediate_size,
        "experts": p.experts,
        "topk": p.topk,
        "ep": ffn,
        "local_experts": p.experts // ffn,
        "recipe": resolve_ffn_recipe(config, p),
        "route": DEFAULT_MOE_ROUTE,
        "boundary": "experts_and_local_combine_only",
    }


def _qwen_attention_shapes(
    config: dict,
    p: AFDModelProfile,
    layout: DeploymentLayout,
    kv: int,
    local: int,
    backend: str,
) -> dict:
    rows = layout.stage_rows
    gemm_recipe = resolve_gemm_recipe(config, p)
    kv_dtype = resolve_kv_cache_dtype(config, p)
    shapes = {
        "input_norm_first": {"rows": rows, "hidden": p.hidden},
        "input_norm_residual": {"rows": rows, "hidden": p.hidden},
        "post_attention_norm": {"rows": rows, "hidden": p.hidden},
        "qkv": {
            "m": rows,
            "n": (p.q_heads + 2 * p.kv_heads) * p.head_dim,
            "k": p.hidden,
            "recipe": gemm_recipe,
        },
        "o": {
            "m": rows,
            "n": p.hidden,
            "k": p.q_heads * p.head_dim,
            "recipe": gemm_recipe,
        },
        "qk_norm_rope": {
            "rows": rows,
            "q_heads": p.q_heads,
            "kv_heads": p.kv_heads,
            "head_dim": p.head_dim,
        },
    }
    decode_base = {
        "rows": rows,
        "effective_kv": kv,
        "q_heads": p.q_heads,
        "kv_heads": p.kv_heads,
        "head_dim": p.head_dim,
    }
    meta_base = {
        "rows": local,
        "stages": layout.stages,
        "scope": "once_per_A_actor_per_step",
    }
    if backend == "trtllm_mha":
        shapes["trtllm_decode"] = {
            **decode_base,
            "page_size": 64,
            "recipe": (
                DEFAULT_TRTLLM_DECODE_RECIPE
                if kv_dtype == "fp8"
                else DEFAULT_BF16_RECIPE
            ),
        }
        shapes["trt_metadata"] = meta_base
    else:
        shapes[f"{backend}_decode"] = {
            **decode_base,
            "page_size": 1,
            "backend": backend,
            "dtype": kv_dtype.upper(),
        }
        shapes["attention_metadata"] = {**meta_base, "backend": backend}
    return shapes


def _direct_moe_comm_shapes(
    config: dict, p: AFDModelProfile, layout: DeploymentLayout
) -> dict:
    rows, bw = layout.stage_rows, config["direct_link_bandwidth_Bps"]
    return {
        "direct_pack": {
            "rows": rows,
            "hidden": p.hidden,
            "topk": p.topk,
            "boundary": "3zero_fill+3copy fixed payload",
        },
        "direct_combine": {
            "rows": rows,
            "hidden": p.hidden,
            "F": layout.ffn_ranks,
            "boundary": "FP32 sum of BF16 partials plus BF16 output copy",
        },
        "direct_group_startup": {
            "alpha_ns": config["direct_group_alpha_ns"],
            "scope": "once per rank grouped exchange; paired endpoints concurrent",
        },
        "direct_A2F_message": {
            "bytes": rows * (p.hidden * 2 + p.topk * 12),
            "bandwidth_Bps": bw,
            "scope": "one A/F peer hidden+ids+weights",
        },
        "direct_F2A_message": {
            "bytes": rows * p.hidden * 2,
            "bandwidth_Bps": bw,
            "scope": "one F/A peer weighted BF16 partial",
        },
    }


def _dense_prefix_shapes(
    config: dict, p: AFDModelProfile, layout: DeploymentLayout, placement: str
) -> dict:
    rows, global_rows, ffn = (
        layout.stage_rows,
        layout.global_stage_rows,
        layout.ffn_ranks,
    )
    shapes: dict = {}
    if placement == "ffn":
        dense_rows, dense_tp, dense_width = global_rows, ffn, p.intermediate_size // ffn
        bw = config["direct_link_bandwidth_Bps"]
        peer_bytes = rows * p.hidden * 2
        coll_bytes = global_rows * p.hidden * 2
        shapes.update(
            dense_A2F={
                "bytes": peer_bytes,
                "bandwidth_Bps": bw,
                "scope": "paired dense prefix A->F transfer",
            },
            dense_F2A={
                "bytes": peer_bytes,
                "bandwidth_Bps": bw,
                "scope": "paired dense prefix F->A return",
            },
            ffn_all_gather={
                "world": ffn,
                "global_bytes": coll_bytes,
                "dtype": "BF16",
                "phase": "dense_prefix_only",
            },
            ffn_reduce={
                "world": ffn,
                "global_bytes": coll_bytes,
                "dtype": "BF16",
                "phase": "dense_prefix_only",
            },
        )
    else:
        dense_rows, dense_tp, dense_width = rows, 1, p.intermediate_size
    gemm_recipe = resolve_gemm_recipe(config, p)
    shapes.update(
        dense_up={
            "m": dense_rows,
            "n": 2 * dense_width,
            "k": p.hidden,
            "tp": dense_tp,
            "placement": placement,
            "recipe": gemm_recipe,
        },
        dense_act={"rows": dense_rows, "width": dense_width, "placement": placement},
        dense_down={
            "m": dense_rows,
            "n": p.hidden,
            "k": dense_width,
            "tp": dense_tp,
            "placement": placement,
            "recipe": gemm_recipe,
        },
    )
    return shapes


def _whole_attention_shapes(
    config: dict,
    p: AFDModelProfile,
    layout: DeploymentLayout,
    kv: int,
    backend: str,
) -> dict:
    rows = layout.stage_rows
    kv_dtype = resolve_kv_cache_dtype(config, p)
    shapes: dict = {}
    if p.has_mhc:
        mhc = {"rows": rows, "hidden": p.hidden, "hc_mult": p.hc_mult, "dtype": "BF16"}
        shapes["mhc_pre"], shapes["mhc_post"] = dict(mhc), dict(mhc)
    if p.has_outer_norms_in_attention:
        shapes["input_norm"] = {"rows": rows, "hidden": p.hidden}
        shapes["post_attention_norm"] = {"rows": rows, "hidden": p.hidden}
    for key in p.unique_attention_keys(backend):
        attn = {
            "rows": rows,
            "effective_kv": kv,
            "hidden": p.hidden,
            "q_heads": p.q_heads,
            "architecture": p.architecture,
            "backend": backend,
            "weight_dtype": p.weight_dtype.upper(),
            "kv_dtype": kv_dtype.upper(),
            "q_lora": p.q_lora_rank,
            "index_heads": p.index_n_heads,
            "index_topk": p.index_topk,
            **p.attention_shape_extras(key),
        }
        shapes[key] = attn
    return shapes


def build_f_side_shapes(
    config: dict,
    profile: AFDModelProfile,
    layout: DeploymentLayout,
    *,
    attention_backend: str,
) -> tuple[dict, dict]:
    """Build (required_shapes, optional_shapes) for F-side AFD execution."""
    batch, kv = config["batch_size"], config["effective_kv"]
    world, ffn = layout.attention_ranks, layout.ffn_ranks
    rows, global_rows, local = (
        layout.stage_rows,
        layout.global_stage_rows,
        batch // world,
    )
    coll_bytes = global_rows * profile.hidden * 2
    peer_bytes = rows * profile.hidden * 2
    shapes = _qwen_attention_shapes(
        config, profile, layout, kv, local, attention_backend
    )
    shapes.update(_router_shapes(global_rows, profile))
    shapes["routed_experts_local_combine"] = _routed_moe_shape(config, profile, layout)
    shapes.update(
        all_gatherv={
            "world": ffn,
            "global_bytes": coll_bytes,
            "dtype": "BF16",
            "primitive": "equal_count_AllGather",
        },
        reduce_scatterv={
            "world": ffn,
            "global_bytes": coll_bytes,
            "dtype": "BF16",
            "primitive": "ordered_grouped_Reduce_SUM",
        },
        p2p_A2F={"bytes_per_peer": peer_bytes, "direction": "A2F"},
        p2p_F2A={"bytes_per_peer": peer_bytes, "direction": "F2A"},
    )
    if ffn < world:
        shapes["pack"] = {
            "rows": global_rows // ffn,
            "hidden": profile.hidden,
            "boundary": "zero_and_copy_lane_inputs",
        }
    shapes.update(_tail_shapes(profile, layout, batch, local))
    return shapes, {
        "lm_hidden_prepare": lm_hidden_prepare_shape(batch, local, profile.hidden)
    }


def build_direct_shapes(
    config: dict,
    profile: AFDModelProfile,
    layout: DeploymentLayout,
    *,
    attention_backend: str,
    dense_placement: str,
) -> tuple[dict, dict]:
    """Build (required_shapes, optional_shapes) for Direct AFD execution."""
    batch, kv = config["batch_size"], config["effective_kv"]
    rows, local = layout.stage_rows, batch // layout.attention_ranks
    optional = {
        "lm_hidden_prepare": lm_hidden_prepare_shape(batch, local, profile.hidden)
    }
    ffn_submit = {
        "scope": "once_per_F_actor_per_step",
        "hardware": config.get("ffn_hardware", DEFAULT_FFN_HARDWARE),
    }

    if not profile.uses_whole_attention_module:
        shapes = _qwen_attention_shapes(
            config, profile, layout, kv, local, attention_backend
        )
        shapes.update(_router_shapes(rows, profile))
        shapes["routed_experts_local_combine"] = _routed_moe_shape(
            config, profile, layout
        )
        shapes.update(_direct_moe_comm_shapes(config, profile, layout))
        shapes.update(_tail_shapes(profile, layout, batch, local))
        shapes["ffn_step_submit"] = ffn_submit
        return shapes, optional

    shapes = _whole_attention_shapes(config, profile, layout, kv, attention_backend)
    if profile.first_dense_layers > 0:
        shapes.update(_dense_prefix_shapes(config, profile, layout, dense_placement))

    moe_layers = profile.layers - profile.first_dense_layers
    if moe_layers > 0:
        hash_moe = max(0, profile.num_hash_layers - profile.first_dense_layers)
        if hash_moe > 0:
            shapes["hash_router"] = {
                "rows": rows,
                "experts": profile.experts,
                "topk": profile.topk,
            }
        if moe_layers > hash_moe:
            shapes.update(_router_shapes(rows, profile))
        shapes.update(_direct_moe_comm_shapes(config, profile, layout))
        shapes["routed_experts_local_combine"] = _routed_moe_shape(
            config, profile, layout
        )
        if profile.num_shared_experts > 0:
            w = profile.moe_intermediate_size * profile.num_shared_experts
            gemm_recipe = resolve_gemm_recipe(config, profile)
            shapes.update(
                shared_up={
                    "m": rows,
                    "n": 2 * w,
                    "k": profile.hidden,
                    "placement": "attention",
                    "recipe": gemm_recipe,
                },
                shared_act={"rows": rows, "width": w, "placement": "attention"},
                shared_down={
                    "m": rows,
                    "n": profile.hidden,
                    "k": w,
                    "placement": "attention",
                    "recipe": gemm_recipe,
                },
                routed_shared_add={
                    "rows": rows,
                    "hidden": profile.hidden,
                    "dtype": "BF16",
                },
            )

    shapes.update(_tail_shapes(profile, layout, batch, local))
    shapes["attention_metadata"] = {
        "rows": local,
        "stages": layout.stages,
        "scope": "once_per_A_actor_per_step",
        "backend": attention_backend,
    }
    shapes["ffn_step_submit"] = ffn_submit
    return shapes, optional
