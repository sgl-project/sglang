"""State the first forward otherwise creates lazily, built ahead of it under CUDA graph
persistence: before capture, which then neither records nor breaks on it, or after the last."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Optional, Sequence

import torch
from torch import nn

from sglang.srt.utils import log_info_on_rank0
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

if TYPE_CHECKING:
    from sglang.srt.configs.draft_parallel import DraftParallelLayout
    from sglang.srt.model_executor.model_runner import ModelRunner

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
    model_state = _model_state(model, "prebuild_capture_state")
    if num_dispatchers or num_gatherers or any(model_state.values()):
        log_info_on_rank0(
            logger,
            f"Prebuilt capture state: {num_dispatchers} MoE dispatchers, "
            f"{num_gatherers} logits gatherers{_described(model_state)}.",
        )


def _model_state(model: nn.Module, hook: str) -> dict[str, int]:
    # One protocol for new support: a module whose first forward creates state lazily
    # builds it in this optional method, under the rule its forward uses, and returns
    # {what: how many} for the log. Modules the configuration did not build are absent.
    state: dict[str, int] = {}
    for module in model.modules():
        prebuild = getattr(module, hook, None)
        if prebuild is not None:
            for what, count in prebuild().items():
                state[what] = state.get(what, 0) + count
    return state


def _described(state: dict[str, int]) -> str:
    return "".join(f", {count} {what}" for what, count in state.items())


def prepare_first_request_state(
    *,
    model: nn.Module,
    dtype: torch.dtype,
    draft_runners: Sequence[ModelRunner],
    draft_parallel_layout: Optional[DraftParallelLayout],
) -> None:
    """Build what the first request otherwise creates lazily under CUDA graph persistence,
    where LOAD runs no forward: the drafts' logits all-gather state, the lm_head GEMM and
    the kernels of the model's eager prefill parts."""
    if not get_foundry_adapter().enabled:
        return
    from sglang.srt.layers.logits_processor import (
        prebuild_logits_gatherers,
        prewarm_lm_head,
    )

    num_pending = sum(_num_pending_gatherers(runner.model) for runner in draft_runners)
    # Every graph is captured or restored here, so none records the drafts' symmetric memory.
    with _draft_tp_scope(draft_parallel_layout):
        num_built = sum(
            prebuild_logits_gatherers(runner.model, dtype=runner.dtype)
            for runner in draft_runners
        )
    num_resolved = num_pending - sum(
        _num_pending_gatherers(runner.model) for runner in draft_runners
    )
    num_gemms = prewarm_lm_head(model, dtype=dtype) + sum(
        prewarm_lm_head(runner.model, dtype=runner.dtype) for runner in draft_runners
    )
    model_state = _model_state(model, "prebuild_first_request_state")
    # A gatherer resolved without being built fell back to NCCL (e.g. no multicast).
    log_info_on_rank0(
        logger,
        f"Prebuilt first-request state: {num_resolved} draft logits gatherers resolved "
        f"({num_built} built), {num_gemms} lm_head GEMMs{_described(model_state)}.",
    )


def _num_pending_gatherers(model: nn.Module) -> int:
    from sglang.srt.layers.logits_processor import LogitsProcessor

    return sum(
        module.logits_gatherer_pending
        for module in model.modules()
        if isinstance(module, LogitsProcessor)
    )


def _draft_tp_scope(layout: Optional[DraftParallelLayout]):
    from sglang.srt.speculative.spec_utils import draft_tp_context

    return contextlib.nullcontext() if layout is None else draft_tp_context(layout)


def _probe_flashinfer_norm_cluster_size() -> None:
    # FlashInfer >= 0.7.4 loads a module at the first norm call, breaking SAVE capture;
    # no eager forward precedes it. Drop once FlashInfer probes outside capture.
    try:
        from flashinfer.norm.utils import get_sm_version, max_cluster_n
    except ImportError:
        return
    max_cluster_n(get_sm_version())
