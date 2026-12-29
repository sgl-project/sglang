"""Config-time override declarations and feature validation for NexN3."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    resolving_view,
)
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform

logger = logging.getLogger(__name__)


def _validate_features(cfg: Any, *, n_dense_layers: int, hf_text_config: Any) -> None:
    if cfg.device != "cuda" or get_platform().is_hip:
        raise ValueError(f"NexN3 supports CUDA GPUs only, got device={cfg.device!r}")
    if cfg.enable_hisparse:
        raise ValueError("NexN3 does not support --enable-hisparse")
    if cfg.moe_a2a_backend == "megamoe":
        raise ValueError("NexN3 does not support --moe-a2a-backend megamoe")
    if n_dense_layers > 0:
        if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
            raise ValueError(
                "NexN3 dense FFN layers (n_dense_layers > 0) do not support "
                "two-batch or single-batch overlap"
            )
        if cfg.enable_prefill_cp or cfg.attn_cp_size > 1 or cfg.dcp_size > 1:
            raise ValueError(
                "NexN3 dense FFN layers (n_dense_layers > 0) do not support "
                "context parallelism"
            )
    if (
        cfg.speculative_algorithm is not None
        and cfg.speculative_draft_model_path is None
    ):
        algo = str(cfg.speculative_algorithm).upper()
        if algo in ("EAGLE", "NEXTN") or (
            algo == "DSPARK" and not _bundles_dspark_draft(hf_text_config)
        ):
            raise ValueError(
                "This NexN3 checkpoint bundles no NextN or DSpark draft layers. "
                "Provide an explicit --speculative-draft-model-path or disable "
                "speculative decoding."
            )


def _bundles_dspark_draft(hf_text_config: Any) -> bool:
    # The DSpark hook serves a bundled head from the target checkpoint itself.
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    return checkpoint_bundles_dspark_draft(hf_text_config)


def _resolve_dense_ffn_tp_size(cfg: Any, *, n_dense_layers: int) -> int | None:
    # Dense FFN layers run replicated per rank when attention DP or a MoE
    # all-to-all backend keeps each rank on its own rows.
    if (
        cfg.moe_dense_tp_size is not None
        or cfg.enable_prefill_cp
        or cfg.attn_cp_size != 1
        or n_dense_layers <= 0
    ):
        return None
    if not (
        cfg.attn_dp_size > 1 or cfg.moe_a2a_backend != "none" or cfg.enable_waterfill
    ):
        return None
    attn_tp_size = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    if attn_tp_size != 1:
        return None
    logger.info(
        "Setting moe_dense_tp_size=1 for NexN3ForCausalLM (n_dense_layers=%d) "
        "under attention DP / MoE A2A with attention TP 1.",
        n_dense_layers,
    )
    return 1


@_register_for("NexN3ForCausalLM")
def _nex_n3_overrides(server_args: Any, hf_config: Any) -> dict:
    """Validate NexN3 feature support and derive dense FFN TP width."""
    cfg = resolving_view(server_args)
    hf_text_config = model_config_of(server_args).hf_text_config
    n_dense_layers = hf_text_config.n_dense_layers
    _validate_features(
        cfg, n_dense_layers=n_dense_layers, hf_text_config=hf_text_config
    )
    overrides: dict[str, Any] = {}
    dense_tp_size = _resolve_dense_ffn_tp_size(cfg, n_dense_layers=n_dense_layers)
    if dense_tp_size is not None:
        overrides["moe_dense_tp_size"] = dense_tp_size
    return overrides
