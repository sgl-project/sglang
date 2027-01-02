# SPDX-License-Identifier: Apache-2.0
"""Configuration and launch-time validation for BiSpec speculative decoding."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.model_path_hook import load_format_forced_by_path
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.mem_cache.kv.decl import declares_lifetime_beside_full
from sglang.srt.runtime_context import attn_dp_enabled_of, moe_ep_size_of

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

BISPEC_AUDIT_BUCKETS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64)
BISPEC_SUPPORTED_ATTENTION_BACKENDS: frozenset[str] = frozenset(
    {"fa3", "triton", "flashinfer"}
)
BISPEC_MAX_CUDA_TREE_VERIFY_TOKENS = 1024
BISPEC_UNSUPPORTED_DUAL_PLANE_LOAD_FORMATS: frozenset[str] = frozenset(
    {
        "presharded",
        "sharded_state",
        "remote_instance",
        "remote",
        "runai_streamer",
        "layered",
        "expert_pack",
        "bitsandbytes",
        "gguf",
    }
)


def _infer_bispec_eagle_algorithm(cfg: Any) -> str:
    draft_path = cfg.speculative_draft_model_path
    if not draft_path:
        return "EAGLE"
    from sglang.srt.hf_transformers import get_config

    draft_cfg = get_config(
        draft_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.speculative_draft_model_revision,
    )
    archs = draft_cfg.__dict__.get("architectures") or ()
    if (
        any("EAGLE3" in arch.upper() for arch in archs)
        or draft_cfg.__dict__.get("eagle_config") is not None
    ):
        return "EAGLE3"
    return "EAGLE"


def resolve_bispec_launch_defaults(server_args: ServerArgs) -> None:
    """Resolve --speculative-algorithm BISPEC and --enable-bispec before backend hooks."""
    cfg = resolving_view(server_args)
    raw_algo = (cfg.speculative_algorithm or "").upper()
    updates: dict[str, Any] = {}

    if raw_algo == "BISPEC":
        updates["speculative_algorithm"] = _infer_bispec_eagle_algorithm(cfg)
        updates["enable_bispec"] = True

    enable_bispec = updates.get(
        "enable_bispec", bool(resolution_result(server_args, "enable_bispec", False))
    )
    if not enable_bispec:
        return

    eff_algo = updates.get("speculative_algorithm", raw_algo)
    if eff_algo not in ("EAGLE", "EAGLE3", "NEXTN"):
        raise ValueError(
            "--enable-bispec requires --speculative-algorithm BISPEC, EAGLE, EAGLE3, "
            f"or NEXTN, got {cfg.speculative_algorithm!r}."
        )

    if (
        cfg.speculative_bispec_enable_dual_plane_experts
        and cfg.moe_runner_backend == "auto"
    ):
        updates["moe_runner_backend"] = "triton"

    if not cfg.disable_overlap_schedule:
        updates["disable_overlap_schedule"] = True

    steps = cfg.speculative_num_steps
    topk = cfg.speculative_eagle_topk
    num_draft = cfg.speculative_num_draft_tokens
    geom_tuple = (steps, topk, num_draft)
    if all(x is None for x in geom_tuple):
        if eff_algo in ("EAGLE", "EAGLE3") and cfg.speculative_draft_model_path:
            updates["speculative_num_steps"] = 6
            updates["speculative_eagle_topk"] = 4
            updates["speculative_num_draft_tokens"] = 32
    elif any(x is None for x in geom_tuple):
        if steps is not None and topk is None:
            if num_draft is None or int(num_draft) == int(steps) + 1:
                updates["speculative_eagle_topk"] = 1
                if num_draft is None:
                    updates["speculative_num_draft_tokens"] = int(steps) + 1
            else:
                raise ValueError(
                    "BiSpec requires --speculative-eagle-topk to be specified "
                    "explicitly when --speculative-num-draft-tokens != "
                    "--speculative-num-steps + 1."
                )
        elif steps is not None and int(topk) == 1 and num_draft is None:
            updates["speculative_num_draft_tokens"] = int(steps) + 1
        else:
            raise ValueError(
                "BiSpec requires --speculative-num-steps, --speculative-eagle-topk, "
                "and --speculative-num-draft-tokens to be specified together (or all "
                "omitted for automatic selection)."
            )

    if updates:
        declare_resolution(server_args, "resolve_bispec_launch_defaults", **updates)


def bispec_max_verify_width_from_values(
    *,
    base_draft_tokens: int,
    max_chain_tokens: int,
    enable_hedge: bool,
) -> int:
    """Upper bound on per-request verify tokens in a coalesced BiSpec audit pass."""
    needed = max(base_draft_tokens, max_chain_tokens + 4 + int(enable_hedge))
    for bucket in BISPEC_AUDIT_BUCKETS:
        if bucket >= needed:
            return max(base_draft_tokens, bucket)
    return max(base_draft_tokens, ((needed + 7) // 8) * 8)


def configure_bispec(server_args: ServerArgs) -> None:
    """Validate and finalize BiSpec speculative decoding parameters."""
    if not bool(resolution_result(server_args, "enable_bispec", False)):
        return
    cfg = resolving_view(server_args)

    if cfg.speculative_adaptive:
        raise ValueError("BiSpec cannot be combined with --speculative-adaptive.")
    if cfg.enable_multi_layer_eagle:
        raise ValueError("BiSpec cannot be combined with --enable-multi-layer-eagle.")
    if cfg.pp_size != 1:
        raise ValueError(f"BiSpec requires pp_size == 1, got {cfg.pp_size}.")
    if cfg.speculative_use_rejection_sampling:
        raise ValueError(
            "BiSpec manages lossless chain and tree verification directly and is "
            "incompatible with --speculative-use-rejection-sampling."
        )
    if cfg.enable_unified_memory:
        raise ValueError("BiSpec cannot be combined with --enable-unified-memory.")
    if cfg.enable_torch_compile:
        raise ValueError("BiSpec does not currently support --enable-torch-compile.")
    if getattr(cfg, "enable_return_routed_experts", False):
        raise ValueError(
            "BiSpec tree KV compaction does not currently support "
            "--enable-return-routed-experts."
        )
    if getattr(cfg, "enable_return_indexer_topk", False):
        raise ValueError(
            "BiSpec tree KV compaction does not currently support "
            "--enable-return-indexer-topk."
        )

    raw_steps = cfg.speculative_num_steps
    raw_topk = cfg.speculative_eagle_topk
    raw_draft = cfg.speculative_num_draft_tokens
    steps = -1 if raw_steps is None else int(raw_steps)
    topk = 1 if raw_topk is None else int(raw_topk)
    num_draft = -1 if raw_draft is None else int(raw_draft)
    if steps < 1 or topk < 1 or num_draft < 2:
        raise ValueError(
            "BiSpec requires speculative_num_steps >= 1, "
            "speculative_eagle_topk >= 1, and speculative_num_draft_tokens >= 2, "
            f"got steps={raw_steps}, topk={raw_topk}, num_draft_tokens={raw_draft}."
        )
    if num_draft < steps + 1:
        raise ValueError(
            "BiSpec requires --speculative-num-draft-tokens >= "
            f"--speculative-num-steps + 1 ({steps + 1}), got {num_draft}."
        )
    if topk > 1:
        max_pool_tokens = 1 + topk + max(0, steps - 1) * topk * topk
        if num_draft > max_pool_tokens:
            raise ValueError(
                f"BiSpec --speculative-num-draft-tokens ({num_draft}) exceeds the "
                f"draft tree candidate pool capacity ({max_pool_tokens}) for "
                f"steps={steps}, topk={topk}."
            )
    max_verify_width = bispec_max_verify_width_from_values(
        base_draft_tokens=num_draft,
        max_chain_tokens=int(cfg.speculative_bispec_max_chain_tokens),
        enable_hedge=bool(cfg.speculative_bispec_enable_hedge),
    )
    if max_verify_width > BISPEC_MAX_CUDA_TREE_VERIFY_TOKENS:
        raise ValueError(
            f"BiSpec maximum coalesced audit width ({max_verify_width}) exceeds the "
            f"CUDA tree verification limit ({BISPEC_MAX_CUDA_TREE_VERIFY_TOKENS})."
        )
    if (
        cfg.speculative_accept_threshold_single != 1.0
        or cfg.speculative_accept_threshold_acc != 1.0
    ):
        raise ValueError(
            "BiSpec lossless verification requires "
            "--speculative-accept-threshold-single 1.0 and "
            "--speculative-accept-threshold-acc 1.0."
        )

    if cfg.speculative_bispec_max_filter_steps < 0:
        raise ValueError(
            "--speculative-bispec-max-filter-steps must be >= 0, "
            f"got {cfg.speculative_bispec_max_filter_steps}."
        )
    if cfg.speculative_bispec_max_chain_tokens < 1:
        raise ValueError(
            "--speculative-bispec-max-chain-tokens must be >= 1, "
            f"got {cfg.speculative_bispec_max_chain_tokens}."
        )
    margin = cfg.speculative_bispec_margin_threshold
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(
            "--speculative-bispec-margin-threshold must be finite and >= 0, "
            f"got {margin}."
        )
    quorum = cfg.speculative_bispec_quorum_ratio
    if not math.isfinite(quorum) or not (0.0 < quorum <= 1.0):
        raise ValueError(
            f"--speculative-bispec-quorum-ratio must be in (0, 1], got {quorum}."
        )
    budget_ratio = cfg.speculative_bispec_expert_budget_ratio
    if not math.isfinite(budget_ratio) or not (0.0 < budget_ratio <= 1.0):
        raise ValueError(
            "--speculative-bispec-expert-budget-ratio must be in (0, 1], "
            f"got {budget_ratio}."
        )
    if cfg.speculative_bispec_coo_mode not in (1, 2):
        raise ValueError(
            "--speculative-bispec-coo-mode must be 1 or 2, "
            f"got {cfg.speculative_bispec_coo_mode}."
        )

    view = resolved_view(server_args)
    kv_canary_mode = str(getattr(view, "kv_canary", "none") or "none").strip().lower()
    if kv_canary_mode != "none" and cfg.speculative_bispec_max_filter_steps > 0:
        raise ValueError(
            "BiSpec multi-pass narrow filtering executes multiple target forwards "
            "per scheduler step and cannot be combined with --kv-canary "
            f"{kv_canary_mode!r}. Use --kv-canary none or "
            "--speculative-bispec-max-filter-steps 0."
        )
    if attn_dp_enabled_of(view):
        raise ValueError(
            "BiSpec does not support attention data parallelism (--enable-dp-attention)."
        )
    tp_size = int(getattr(view, "tp_size", 1) or 1)
    ep_size = max(
        int(getattr(view, "ep_size", 1) or 1),
        int(moe_ep_size_of(view) or 1),
    )
    if ep_size != 1:
        raise ValueError(
            f"BiSpec experimental runtime currently requires ep_size == 1, got {ep_size}."
        )
    if tp_size != 1:
        raise ValueError(
            f"BiSpec experimental runtime currently requires tp_size == 1, got {tp_size}."
        )
    if getattr(view, "attn_cp_size", 1) not in (None, 1) or getattr(
        view, "dcp_size", 1
    ) not in (None, 1):
        raise ValueError("BiSpec does not support context-parallel attention (CP/DCP).")

    for attn_name in attention_backends_of(view):
        if attn_name is not None and attn_name != "auto":
            if attn_name not in BISPEC_SUPPORTED_ATTENTION_BACKENDS:
                raise ValueError(
                    f"BiSpec supports attention backends "
                    f"{sorted(BISPEC_SUPPORTED_ATTENTION_BACKENDS)}, got {attn_name!r}."
                )

    if cfg.speculative_bispec_enable_dual_plane_experts:
        if not str(view.device).startswith("cuda"):
            raise ValueError(
                "--speculative-bispec-enable-dual-plane-experts requires a CUDA device, "
                f"got {view.device!r}."
            )
        if view.moe_runner_backend not in ("auto", "triton"):
            raise ValueError(
                "--speculative-bispec-enable-dual-plane-experts requires "
                f"--moe-runner-backend triton, got {view.moe_runner_backend!r}."
            )
        moe_a2a = getattr(view, "moe_a2a_backend", None)
        if moe_a2a not in (None, "none", "auto"):
            raise ValueError(
                "BiSpec dual-plane MoE packing requires standard token dispatch "
                f"(--moe-a2a-backend none), got {moe_a2a!r}."
            )
        if getattr(view, "enable_lora", False):
            raise ValueError(
                "BiSpec dual-plane MoE packing cannot be combined with --enable-lora."
            )
        if getattr(view, "enable_eplb", False):
            raise ValueError(
                "BiSpec dual-plane MoE packing cannot be combined with --enable-eplb."
            )
        forced_fmt = load_format_forced_by_path(
            getattr(server_args, "model_path", None)
        )
        load_fmt = str(
            forced_fmt or getattr(view, "load_format", "auto") or "auto"
        ).lower()
        if load_fmt in BISPEC_UNSUPPORTED_DUAL_PLANE_LOAD_FORMATS:
            raise ValueError(
                "BiSpec dual-plane MoE packing does not support "
                f"--load-format {load_fmt!r}."
            )
        if getattr(view, "remote_instance_weight_loader_seed_instance_ip", None):
            raise ValueError(
                "BiSpec dual-plane MoE packing does not support remote-instance "
                "weight loading."
            )
        if getattr(
            view,
            "remote_instance_weight_loader_start_seed_via_transfer_engine",
            False,
        ):
            raise ValueError(
                "BiSpec dual-plane MoE packing does not support "
                "--remote-instance-weight-loader-start-seed-via-transfer-engine."
            )
        weight_cache_mode = str(
            getattr(view, "weight_cache_mode", "off") or "off"
        ).lower()
        if weight_cache_mode != "off":
            raise ValueError(
                "BiSpec dual-plane MoE packing does not support "
                f"--weight-cache-mode {weight_cache_mode!r}."
            )
        if getattr(view, "enable_memory_saver", False):
            raise ValueError(
                "BiSpec dual-plane MoE packing cannot be combined with "
                "--enable-memory-saver."
            )
        if (
            float(getattr(view, "cpu_offload_gb", 0) or 0) > 0
            or int(getattr(view, "offload_group_size", -1) or -1) > 0
        ):
            raise ValueError(
                "BiSpec dual-plane MoE packing does not support CPU or group weight "
                "offloading (--cpu-offload-gb > 0 or --offload-group-size > 0)."
            )

    if getattr(server_args, "model_path", None):
        target_mc = model_config_of(server_args)
        if mambaish_config(target_mc) is not None:
            raise ValueError(
                "BiSpec supports standard Transformer MoE target models only and "
                "cannot be enabled on hybrid linear-attention / Mamba / GDN models."
            )
        if declares_lifetime_beside_full(target_mc):
            raise ValueError(
                "BiSpec does not support sliding-window or multi-pool KV target models."
            )

    updates: dict[str, Any] = {
        "disable_overlap_schedule": True,
        "enable_mixed_chunk": False,
    }
    if (
        view.moe_runner_backend == "auto"
        and cfg.speculative_bispec_enable_dual_plane_experts
    ):
        updates["moe_runner_backend"] = "triton"
    declare_resolution(server_args, "configure_bispec", **updates)
