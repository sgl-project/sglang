"""ROCm per-request sliding-window KV ring wiring for GQA DSpark drafts."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_rows_per_req_from_config,
)
from sglang.srt.speculative.dflash_utils import (
    get_dflash_attention_sliding_window_size,
    get_dflash_layer_types,
    parse_dflash_draft_config,
)

logger = logging.getLogger(__name__)


def resolve_rocm_dspark_draft_kv_ring(
    server_args: Any, load_draft_hf_config: Callable[[Any], Any]
) -> None:
    # The switch turns the ring on or fails the launch with the reason.
    # Runs after the draft backend is final; the draft config loads only if allowed.
    if (
        not current_platform.is_rocm()
        or not envs.SGLANG_ENABLE_DSPARK_DRAFT_KV_RING.get()
    ):
        return
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution
    from sglang.srt.speculative.draft_worker_common import (
        select_draft_worker_attention_backend,
    )

    cfg = resolving_view(server_args)
    effective_draft_backend = select_draft_worker_attention_backend(
        draft_backend=cfg.speculative_draft_attention_backend,
        fallback_backend=cfg.prefill_attention_backend or cfg.attention_backend,
        algo_label=None,
        is_xpu=current_platform.is_xpu(),
        is_hip=current_platform.is_rocm(),
    )
    reason = rocm_dspark_gqa_ring_unsupported_reason(
        lambda: load_draft_hf_config(cfg),
        draft_backend=effective_draft_backend,
        disaggregation_mode=cfg.disaggregation_mode,
        draft_window_size=cfg.speculative_draft_window_size,
        enable_unified_memory=cfg.enable_unified_memory,
    )
    if reason is not None:
        raise ValueError(f"SGLANG_ENABLE_DSPARK_DRAFT_KV_RING=1, but {reason}.")
    logger.info("DSpark draft KV ring: on.")
    declare_resolution(
        server_args,
        "resolve_rocm_dspark_draft_kv_ring",
        speculative_dflash_draft_kv_ring=True,
    )


def rocm_dspark_gqa_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: Optional[str],
    disaggregation_mode: str,
    draft_window_size: Optional[int],
    enable_unified_memory: bool = False,
) -> Optional[str]:
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    if draft_backend != "triton":
        return "the DSpark draft KV ring runs only on ROCm's Triton draft backend"
    if enable_unified_memory:
        return "--enable-unified-memory places the draft KV in the target's pool"

    # Only the static verify path writes draft KV through the ring;
    # the ragged (compact, cap-accept) injector writes by pool ids.
    if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
        return "the DSpark draft KV ring needs SGLANG_RAGGED_VERIFY_MODE=static"
    if disaggregation_mode != "null":
        return "ROCm GQA DSpark draft KV ring does not support PD disaggregation"
    if draft_window_size is not None:
        return "--speculative-draft-window-size keeps the compact draft table"
    draft_hf_config = load_draft_hf_config()
    architectures = getattr(draft_hf_config, "architectures", None) or []
    if architectures and architectures[0] == "DSparkMiniMaxDraftModel":
        from sglang.srt.configs.minimax_vl import configure_minimax_m3_dspark

        draft_hf_config = configure_minimax_m3_dspark(draft_hf_config)
    if parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return "ROCm GQA DSpark ring does not serve MLA drafts"
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return f"not every draft layer is sliding_attention ({layer_types})"
    window_size = get_dflash_attention_sliding_window_size(draft_hf_config)
    if window_size is None or int(window_size) <= 0:
        return "the draft has no positive sliding_window"
    return None


def build_dspark_draft_kv_ring(
    *,
    draft_hf_config,
    draft_pool,
    req_to_token_rows: int,
    device,
    log_rank_zero: bool,
) -> DFlashDraftKVRing:
    # The resolver admits only GQA drafts, which run unsharded (dcp_size 1).
    ring = DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req_from_config(draft_hf_config),
        dcp_size=1,
        req_to_token_rows=req_to_token_rows,
        device=device,
        window_left=get_dflash_attention_sliding_window_size(draft_hf_config),
        dcp_rank=0,
        pool=draft_pool,
    )
    if log_rank_zero:
        logger.info(
            "DSPARK draft KV ring: %d rows per request (%d positions), "
            "%d req_to_token rows, draft pool %d rows.",
            ring.rows_per_req,
            ring.span,
            req_to_token_rows,
            draft_pool.size,
        )
    return ring


def bind_dspark_draft_kv_ring(
    *,
    ring: Optional[DFlashDraftKVRing],
    kv_injector,
    proposer,
) -> None:
    kv_injector.draft_kv_ring = ring
    proposer.draft_kv_ring = ring


def build_worker_draft_kv_ring(worker) -> Optional[DFlashDraftKVRing]:
    if not get_spec().speculative_dflash_draft_kv_ring:
        return None
    ring = build_dspark_draft_kv_ring(
        draft_hf_config=worker.draft_model_runner.model_config.hf_config,
        draft_pool=worker.draft_model_runner.token_to_kv_pool,
        req_to_token_rows=worker.model_runner.req_to_token_pool.req_to_token.shape[0],
        device=worker.device,
        log_rank_zero=worker._target_tp_rank == 0,
    )
    bind_dspark_draft_kv_ring(
        ring=ring, kv_injector=worker._kv_injector, proposer=worker._proposer
    )
    return ring


def bind_worker_draft_kv_ring_to_backend(worker) -> None:
    if worker.draft_kv_ring is not None:
        worker.draft_model_runner.attn_backend.set_draft_kv_ring(worker.draft_kv_ring)


def record_worker_draft_kv_ring_floors(worker, batch) -> None:
    if worker.draft_kv_ring is not None:
        worker.draft_kv_ring.record_floors(
            batch.reqs,
            batch.prefix_lens,
            worker.model_runner.req_to_token_pool.req_generation,
        )


def worker_hicache_draft_plan(worker) -> Optional[HiCacheDraftPlan]:
    # The ring's draft KV lives outside the HiCache pools; None keeps the base plan.
    if worker.draft_kv_ring is not None:
        return HiCacheDraftPlan()
    return None
