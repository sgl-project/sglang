# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The DeepSpec Authors
# See LICENSE in this directory for the original license.

"""Configuration contract shared by the UBTree exporter and runtime."""

from __future__ import annotations

import math
from typing import Any, Mapping

import msgspec
from transformers import PretrainedConfig

from sglang.srt.environ import envs

MAX_TREE_TRITON_NUMEL = 1 << 20
MAX_KDA_VERIFY_WIDTH = MAX_TREE_TRITON_NUMEL // 64


class UBTreeConfig(msgspec.Struct, frozen=True):
    block_size: int
    candidate_k: int
    tree_budget: int
    supertree_width: int
    rank: int
    depth_bonus: float
    factorizer_hidden_width: int
    target_embedding_dim: int
    depth_count: int

    @property
    def verify_node_count(self) -> int:
        return self.tree_budget + 1


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if value is None:
        return {}
    if isinstance(value, PretrainedConfig):
        return value.to_dict()
    return vars(value)


def _parse_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"UBTree {name} must be an integer, got {value!r}")
    return value


def _parse_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"UBTree {name} must be a real number, got {value!r}")
    return float(value)


def parse_ubtree_config(config: Any) -> UBTreeConfig:
    """Parse and validate the serving subset of a DeepSpec UBTree config."""

    root = _mapping(config)
    metadata = _mapping(root.get("ubtree_config"))
    dflash = _mapping(root.get("dflash_config"))

    raw_block_size = root.get("block_size")
    if raw_block_size is None or (
        not isinstance(raw_block_size, bool) and raw_block_size == 0
    ):
        raw_block_size = dflash.get("block_size", 0)
    block_size = _parse_int(raw_block_size, "block_size")
    parsed = UBTreeConfig(
        block_size=block_size,
        candidate_k=_parse_int(metadata.get("candidate_k", 0), "candidate_k"),
        tree_budget=_parse_int(metadata.get("tree_budget", 0), "tree_budget"),
        supertree_width=_parse_int(
            metadata.get("tree_supertree_width", 0), "tree_supertree_width"
        ),
        rank=_parse_int(metadata.get("rank", 0), "rank"),
        depth_bonus=_parse_real(
            metadata.get("tree_depth_bonus", 0.0), "tree_depth_bonus"
        ),
        factorizer_hidden_width=_parse_int(
            metadata.get("factorizer_hidden_width", 0), "factorizer_hidden_width"
        ),
        target_embedding_dim=_parse_int(
            metadata.get("target_embedding_dim", root.get("hidden_size", 0)),
            "target_embedding_dim",
        ),
        depth_count=_parse_int(
            metadata.get("depth_condition_count", 0), "depth_condition_count"
        ),
    )
    positive = {
        "block_size": parsed.block_size,
        "candidate_k": parsed.candidate_k,
        "tree_budget": parsed.tree_budget,
        "tree_supertree_width": parsed.supertree_width,
        "rank": parsed.rank,
        "factorizer_hidden_width": parsed.factorizer_hidden_width,
        "target_embedding_dim": parsed.target_embedding_dim,
    }
    invalid = {name: value for name, value in positive.items() if value <= 0}
    if invalid:
        raise ValueError(f"Invalid UBTree configuration values: {invalid}")
    if parsed.block_size < 2:
        raise ValueError("UBTree block_size must be at least 2")
    if parsed.depth_count != parsed.block_size - 1:
        raise ValueError(
            "UBTree depth_condition_count must equal block_size - 1, got "
            f"{parsed.depth_count} and {parsed.block_size}"
        )
    if parsed.supertree_width > parsed.candidate_k:
        raise ValueError("UBTree tree_supertree_width cannot exceed candidate_k")
    vocab_size = root.get("vocab_size")
    if vocab_size is not None:
        vocab_size_int = _parse_int(vocab_size, "vocab_size")
        if vocab_size_int <= 0 or parsed.candidate_k > vocab_size_int:
            raise ValueError(
                f"UBTree candidate_k ({parsed.candidate_k}) cannot exceed "
                f"vocab_size ({vocab_size_int})"
            )
    if parsed.tree_budget > parsed.depth_count * parsed.supertree_width:
        raise ValueError("UBTree tree_budget exceeds the generated supertree")
    if parsed.depth_count * parsed.supertree_width > MAX_TREE_TRITON_NUMEL:
        raise ValueError(
            "UBTree depth_condition_count * tree_supertree_width "
            f"({parsed.depth_count * parsed.supertree_width}) exceeds Triton "
            f"tensor limit ({MAX_TREE_TRITON_NUMEL})"
        )
    if parsed.verify_node_count > MAX_TREE_TRITON_NUMEL:
        raise ValueError(
            f"UBTree tree_budget + 1 ({parsed.verify_node_count}) exceeds "
            f"Triton tensor limit ({MAX_TREE_TRITON_NUMEL})"
        )
    if not math.isfinite(parsed.depth_bonus) or parsed.depth_bonus > 0:
        raise ValueError("UBTree tree_depth_bonus must be finite and non-positive")
    if (
        metadata.get("objective") != "kl"
        or metadata.get("adds_unary_logits") is not True
    ):
        raise ValueError("UBTree serving requires the trained S1/S3 KL selector")
    if metadata.get("token_factorizer", "target_embedding_mlp") != (
        "target_embedding_mlp"
    ):
        raise ValueError(
            "UBTree serving requires token_factorizer target_embedding_mlp"
        )
    if metadata.get("hidden_projection_type", "shared") != "shared":
        raise ValueError(
            "The initial SGLang UBTree path supports shared projection only"
        )
    contract = root.get("dflash_contract", dflash.get("contract"))
    if contract not in (None, "flashflow_anchor_inclusive_v1"):
        raise ValueError(
            "UBTree serving runs the flashflow_anchor_inclusive_v1 draft block, "
            f"got dflash_contract {contract!r}. Re-export the draft with it."
        )
    return parsed


def resolve_verify_width(config: UBTreeConfig, requested: int | None) -> int:
    """Select one fixed KDA verification shape for the process lifetime."""
    width = (
        config.verify_node_count
        if requested is None
        else _parse_int(requested, "verify width")
    )
    if not config.block_size <= width <= config.verify_node_count:
        raise ValueError(
            "UBTREE --speculative-num-draft-tokens must be at least the draft "
            f"block size ({config.block_size}) so every draft KV write lands in "
            "the request's reserved slots, and fit the checkpoint tree budget "
            f"({config.verify_node_count} nodes), got {width}"
        )
    if width > MAX_KDA_VERIFY_WIDTH:
        raise ValueError(
            f"UBTREE verify width ({width}) exceeds factorized KDA Triton "
            f"tile limit ({MAX_KDA_VERIFY_WIDTH})"
        )
    return width


def validate_runtime_config(cfg, target_backends: tuple[str, ...]) -> None:
    """Validate the fixed-width, single-request Ling serving contract."""
    if not cfg.device.startswith("cuda"):
        raise ValueError("UBTREE currently requires a CUDA device")
    if cfg.pp_size != 1 or cfg.dp_size != 1:
        raise ValueError("UBTREE currently requires --pp-size 1 and --dp-size 1")
    if cfg.max_running_requests != 1:
        raise ValueError("UBTREE currently requires --max-running-requests 1")
    if cfg.disaggregation_mode != "null" or cfg.enable_pd_role_switch:
        raise ValueError("UBTREE does not support PD disaggregation or role switching")
    # nv_cutedsl dispatches Ling KDA tree verify to Triton. Helion only supports
    # per-node state snapshots, not UBTree's compact factor caches.
    if cfg.linear_attn_verify_backend not in (None, "triton", "nv_cutedsl"):
        raise ValueError(
            "UBTREE factorized KDA verification requires "
            "--linear-attn-verify-backend triton (nv_cutedsl also falls back to Triton)"
        )
    if cfg.enable_strict_thinking:
        raise ValueError(
            "UBTREE does not support --enable-strict-thinking because it requires "
            "grammar decoding"
        )
    if cfg.speculative_draft_window_size is not None:
        raise ValueError("UBTREE does not support --speculative-draft-window-size")
    if cfg.speculative_draft_sink_size is not None:
        raise ValueError("UBTREE does not support --speculative-draft-sink-size")
    if cfg.speculative_use_rejection_sampling or cfg.speculative_use_block_verification:
        raise ValueError(
            "UBTREE samples target tokens directly; --speculative-use-rejection-sampling "
            "and --speculative-use-block-verification are unsupported"
        )
    if cfg.speculative_adaptive:
        raise ValueError(
            "UBTREE requires a fixed verify width; adaptive steps are unsupported"
        )
    if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
        raise ValueError("UBTREE does not support SGLANG_SIMULATE_ACC_LEN")
    if not target_backends or set(target_backends) != {"fa3"}:
        raise ValueError("UBTREE target attention requires FA3")
    if cfg.speculative_draft_attention_backend != "fa3":
        raise ValueError("UBTREE draft attention requires FA3")
    if cfg.page_size != 1:
        raise ValueError("UBTREE with FA3 requires --page-size 1")
    decode = str(cfg.cuda_graph_config.decode.backend).lower()
    # Phase backends are authoritative. A deprecated disable flag may coexist
    # with an explicitly selected full backend after argument resolution.
    if "disabled" not in decode:
        if "full" not in decode:
            raise ValueError("UBTREE requires full decode CUDA Graphs")
        if "disabled" not in str(cfg.cuda_graph_config.prefill.backend).lower():
            raise ValueError("UBTREE requires --cuda-graph-backend-prefill disabled")
        if not cfg.disable_cuda_graph_padding:
            raise ValueError("UBTREE requires --disable-cuda-graph-padding")
        if tuple(cfg.cuda_graph_config.decode.bs or ()) != (1,):
            raise ValueError("UBTREE requires --cuda-graph-bs-decode 1")
