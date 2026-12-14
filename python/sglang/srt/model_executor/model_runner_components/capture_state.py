"""State the first forward otherwise creates lazily, built before graph capture
under CUDA graph persistence; no capture then records (or is broken by) its creation."""

from __future__ import annotations

import logging
import sys

import torch
from torch import nn

from sglang.srt.utils import log_info_on_rank0
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

logger = logging.getLogger(__name__)


def prepare_capture_state(
    *,
    model: nn.Module,
    dtype: torch.dtype,
    is_draft_worker: bool,
    is_ep_scale_joiner: bool,
) -> None:
    """Build the MoE dispatchers' buffers / expert maps, the logits all-gather state and
    the model's weight-derived caches; without persistence the first warmup forward
    builds the same objects."""
    from sglang.srt.layers.logits_processor import prebuild_lm_head_vp_gathers

    # Their workspaces are finalized next, with or without persistence.
    prebuild_lm_head_vp_gathers(model, dtype=dtype)
    if not get_foundry_adapter().enabled:
        return
    # Lazy imports keep the runner package free of a layers import cycle.
    from sglang.srt.layers.logits_processor import prebuild_logits_gatherers
    from sglang.srt.layers.moe.token_dispatcher.base import prebuild_dispatchers

    # A joiner's EP buffers are collectives with ranks it meets only at the rendezvous;
    # they keep their lazy (or post-rendezvous) creation.
    num_dispatchers = 0 if is_ep_scale_joiner else prebuild_dispatchers(model)
    # A draft warms up after the target's graphs are captured,
    # past where persisted graphs need driver-placed symmetric memory; it stays lazy.
    num_gatherers = (
        0 if is_draft_worker else prebuild_logits_gatherers(model, dtype=dtype)
    )
    _probe_flashinfer_norm_cluster_size()
    num_weight_caches = _prebuild_weight_caches(model)
    sp_workspace_bytes = _prebuild_sp_workspace(model)
    num_verify_attention = _prebuild_verify_attention(model)
    if (
        num_dispatchers
        or num_gatherers
        or num_weight_caches
        or sp_workspace_bytes
        or num_verify_attention
    ):
        log_info_on_rank0(
            logger,
            f"Prebuilt capture state: {num_dispatchers} MoE dispatchers, "
            f"{num_gatherers} logits gatherers, {num_weight_caches} weight caches, "
            f"{sp_workspace_bytes} B SP symmetric-memory workspace, "
            f"{num_verify_attention} verify attention layers.",
        )


def _prebuild_weight_caches(model: nn.Module) -> int:
    # Only a Muse Spark model has imported its module; otherwise nothing to build.
    muse_spark = sys.modules.get("sglang.srt.models.muse_spark")
    if muse_spark is None:
        return 0
    return sum(
        module.prebuild_split_router()
        for module in model.modules()
        if isinstance(module, muse_spark.MuseSpark1xMoE)
    )


def _prebuild_sp_workspace(model: nn.Module) -> int:
    # Only a Muse Spark model has imported its module; otherwise nothing to build.
    muse_spark = sys.modules.get("sglang.srt.models.muse_spark")
    if muse_spark is None:
        return 0
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        get_prefill_num_tokens_to_capture,
    )
    from sglang.srt.runtime_context import get_exec

    prefill = get_exec().graph.cuda_graph_config.prefill
    if prefill.backend == Backend.DISABLED or not prefill.bs:
        return 0
    max_tokens = max(get_prefill_num_tokens_to_capture(prefill.bs))
    return sum(
        muse_spark.prebuild_sp_workspace(
            layers=module.layers,
            hopper_kernels=module.hopper_kernels,
            max_tokens=max_tokens,
        )
        for module in model.modules()
        if isinstance(module, muse_spark.MuseSpark1xModel)
    )


def _prebuild_verify_attention(model: nn.Module) -> int:
    # Only a Muse Spark model has imported its module; otherwise nothing to build.
    muse_spark = sys.modules.get("sglang.srt.models.muse_spark")
    if muse_spark is None:
        return 0
    return sum(
        muse_spark.prebuild_verify_attention(module.layers)
        for module in model.modules()
        if isinstance(module, muse_spark.MuseSpark1xModel)
    )


def _probe_flashinfer_norm_cluster_size() -> None:
    # FlashInfer >= 0.7.4 loads a module at the first norm call, breaking SAVE capture;
    # no eager forward precedes it. Drop once FlashInfer probes outside capture.
    try:
        from flashinfer.norm.utils import get_sm_version, max_cluster_n
    except ImportError:
        return
    max_cluster_n(get_sm_version())
