# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""DSpine export normalization and supported serving geometry."""

from copy import deepcopy


def is_dspine_config(source: dict, *, allow_legacy: bool = False) -> bool:
    architectures = source.get("architectures") or ()
    if source.get("speculators_model_type") == "dspine" or "DSpineDraftModel" in (
        architectures
    ):
        return True
    # Early Tencent exports used the DFlash architecture name. Interpret those
    # as DSpine only when the caller explicitly requested it.
    if not allow_legacy:
        return False
    cfg = source.get("dflash_config")
    if "DFlashDraftModel" not in architectures or not isinstance(cfg, dict):
        return False
    refine = cfg.get("selected_prefix_last_write_refine")
    second_pass = source.get("code_bridge_second_pass")
    return (
        cfg.get("draft_block_causal") is True
        and bool(cfg.get("selected_prefix_code_bridge"))
        and (
            isinstance(refine, dict)
            and refine.get("kind") == "exact_sender"
            or isinstance(second_pass, dict)
            and second_pass.get("mode") == "serial_table"
        )
    )


def resolve_dspine_block_size(block_size, dflash_config: dict) -> int:
    if not isinstance(dflash_config, dict):
        raise ValueError("DSPINE requires dflash_config to be an object")
    sizes = {}
    for field, value in (
        ("block_size", block_size),
        ("dflash_config.block_size", dflash_config.get("block_size")),
    ):
        if value is None:
            continue
        try:
            size = int(value)
        except (TypeError, ValueError, OverflowError):
            size = 0
        if (
            isinstance(value, bool)
            or size < 2
            or (not isinstance(value, str) and value != size)
        ):
            raise ValueError(f"DSPINE requires {field} to be an integer >= 2")
        sizes[field] = size
    if not sizes:
        raise ValueError("DSPINE requires its trained block_size >= 2")
    if len(set(sizes.values())) > 1:
        raise ValueError(f"DSPINE checkpoint block sizes disagree: {sizes}")
    return next(iter(sizes.values()))


def normalize_dspine_config(source: dict) -> dict:
    if source.get("quantization_config"):
        raise ValueError("DSPINE quantized draft exports are not supported")
    if source.get("has_own_lm_head") or source.get("has_lm_head"):
        raise ValueError("DSPINE requires the target output head")
    config = deepcopy(source)
    if source.get("speculators_model_type") == "dspine":
        backbone = source.get("transformer_layer_config")
        if not isinstance(backbone, dict):
            raise ValueError("DSPINE requires transformer_layer_config")
        config = deepcopy(backbone)
        for key in (
            "block_size",
            "dtype",
            "torch_dtype",
            "vocab_size",
            "code_bridge_second_pass",
        ):
            if source.get(key) is not None:
                config[key] = deepcopy(source[key])
        aux = source.get("aux_hidden_state_layer_ids")
        if (
            not isinstance(aux, (list, tuple))
            or not aux
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 1 for i in aux)
        ):
            raise ValueError(
                "DSPINE requires aux_hidden_state_layer_ids with positive integers"
            )
        mask_token_id = source.get("mask_token_id")
        if (
            not isinstance(mask_token_id, int)
            or isinstance(mask_token_id, bool)
            or mask_token_id < 0
        ):
            raise ValueError("DSPINE requires a non-negative integer mask_token_id")
        cfg = {
            "mask_token_id": mask_token_id,
            "target_layer_ids": [i - 1 for i in aux],
            "sample_from_anchor": source.get("sample_from_anchor", False),
        }
        cfg.update(deepcopy(source.get("dflash_config") or {}))
        for key, default in (
            ("selected_prefix_terminal", False),
            ("selected_prefix_feature_writes", True),
            ("selected_prefix_feature_write_mode", "independent"),
            ("draft_block_causal", True),
        ):
            cfg[key] = source.get(key, cfg.get(key, default))
        for key in (
            "selected_prefix_code_bridge",
            "selected_prefix_last_write_refine",
            "selected_prefix_feature_layers",
            "selected_prefix_feature_reliability",
            "selected_prefix_feature_next_token_rows",
            "dspine_top_k",
            "transition_top_k",
        ):
            if key in source:
                cfg[key] = deepcopy(source[key])
        cfg.setdefault(
            "selected_prefix_feature_layers",
            list(range(1, config["num_hidden_layers"] + 1)),
        )
        bridge = source.get("dspine_config") or {}
        if "selected_prefix_code_bridge" not in cfg:
            code_size = (
                source.get("code_size")
                or source.get("transfer_dim")
                or bridge.get("transfer_rank")
            )
            rank = (
                source.get("rank")
                or source.get("message_dim")
                or bridge.get("message_size")
            )
            if code_size is not None and rank is not None:
                cfg["selected_prefix_code_bridge"] = {
                    "code_size": code_size,
                    "rank": rank,
                    "eps": source.get(
                        "bridge_eps",
                        source.get("transfer_space_eps", bridge.get("eps", 1e-6)),
                    ),
                }
        if "selected_prefix_last_write_refine" not in cfg:
            topk = (
                source.get("head_topk")
                or source.get("transition_top_k")
                or source.get("dspine_top_k")
                or bridge.get("top_k")
            )
            if topk is not None:
                cfg["selected_prefix_last_write_refine"] = {
                    "kind": "exact_sender",
                    "head_topk": topk,
                }
        config["dflash_config"] = cfg

    cfg = config.get("dflash_config")
    if not isinstance(cfg, dict):
        raise ValueError("DSPINE requires dflash_config to be an object")
    if (
        config.get("is_causal") is False
        or cfg.get("causal") is False
        or cfg.get("draft_block_causal") is not True
    ):
        raise ValueError("DSPINE requires causal draft attention")
    if cfg.get("sample_from_anchor", False):
        raise ValueError("DSPINE requires an anchor row")
    config.update(
        architectures=["DSpineDraftModel"], is_causal=True, tie_word_embeddings=False
    )
    config.setdefault("model_type", "qwen3")
    if config["model_type"] != "qwen3":
        raise ValueError("DSPINE currently supports Qwen3 draft backbones only")
    config["block_size"] = cfg["block_size"] = resolve_dspine_block_size(
        config.get("block_size"), cfg
    )
    if "vocab_size" not in config:
        if source.get("draft_vocab_size") is None:
            raise ValueError("DSPINE requires an explicit vocabulary size")
        config["vocab_size"] = source["draft_vocab_size"]
    if source.get("draft_vocab_size") not in (None, config["vocab_size"]):
        raise ValueError("DSPINE does not support a reduced draft vocabulary")
    target_hidden = source.get("target_hidden_size")
    if target_hidden is not None and target_hidden != config["hidden_size"]:
        raise ValueError("DSPINE requires matching target and draft hidden widths")
    return config


def validate_dspine_runtime(cfg, draft_config) -> None:
    if not cfg.device.startswith(("cuda", "xpu")):
        raise ValueError("DSPINE currently requires NVIDIA CUDA or Intel XPU")
    if cfg.tp_size < 1:
        raise ValueError("DSPINE requires TP >= 1")
    if cfg.dp_size != 1 or cfg.pp_size != 1 or cfg.attn_dp_size != 1:
        raise ValueError("DSPINE requires DP=PP=1 and does not support DP attention")
    if cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
        raise ValueError("DSPINE does not support attention context parallelism")
    if getattr(cfg, "enable_lora", False):
        raise ValueError("DSPINE does not support LoRA-adapted target heads")
    if getattr(cfg, "disaggregation_mode", "null") != "null":
        raise ValueError("DSPINE currently requires colocated serving")
    if cfg.speculative_num_draft_tokens != int(draft_config.block_size):
        raise ValueError(
            "DSPINE speculative_num_draft_tokens must equal the trained block_size"
        )
