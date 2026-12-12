"""Local DSV4 DSpark lifecycle; target/draft weights and KV never move.

The draft only runs in D. P uses the native target-hidden KV injector, and the
native PREBUILT path seeds the first verify from the carried bonus token. This
adapter deliberately supports static verify with a replicated attention-TP1
head, not the compact/folded epilogue or another speculative algorithm.
"""

import logging

logger = logging.getLogger(__name__)


def config_reject_reason(cfg):
    if cfg.speculative_algorithm is None:
        return None
    if cfg.speculative_algorithm != "DSPARK":
        return "does not support speculative decoding other than DSPARK"
    from sglang.srt.environ import envs
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    checks = (
        (not cfg.enable_dp_lm_head, "DSPARK requires --enable-dp-lm-head"),
        (
            cfg.speculative_draft_model_path not in (None, cfg.model_path),
            "DSPARK requires the draft bundled in the target checkpoint",
        ),
        (
            cfg.speculative_moe_a2a_backend not in (None, cfg.moe_a2a_backend),
            "DSPARK requires the target's fixed DeepEP backend for the draft",
        ),
        (
            read_ragged_verify_mode() is not RaggedVerifyMode.STATIC,
            "DSPARK requires SGLANG_RAGGED_VERIFY_MODE=static",
        ),
        (
            envs.SGLANG_SIMULATE_ACC_LEN.get() > 0,
            "DSPARK requires real, not simulated, acceptance",
        ),
    )
    return next((reason for rejected, reason in checks if rejected), None)


def worker_for(scheduler):
    algorithm = getattr(scheduler, "spec_algorithm", None)
    if algorithm is None or not algorithm.is_dspark():
        return None
    worker = scheduler.draft_worker
    if worker is None:
        raise RuntimeError("Local DSpark requires its retained draft worker")
    return worker


def _validate_worker(worker):
    from sglang.srt.speculative.ragged_verify import RaggedVerifyMode

    if not worker._hosts_draft or not worker._draft_is_moe:
        raise RuntimeError("Local DSpark requires the bundled DSV4 MoE draft")
    if worker._verify_planner.mode_value != RaggedVerifyMode.STATIC.value:
        raise RuntimeError("Local DSpark requires static verify")
    if any(
        value is not None
        for value in (
            worker._verify_epilogue,
            worker._deferred_draft_kv,
            worker._sampling_accept_graph,
        )
    ):
        raise RuntimeError("Local DSpark does not support folded verify state")
    if worker.draft_parallel_layout.local_dp:
        raise RuntimeError("Local DSpark requires the target-layout MoE draft")
    head = worker.draft_model.lm_head
    if head is not worker.model_runner.model.lm_head or head.tp_size != 1:
        raise RuntimeError("Local DSpark requires a shared replicated LM head")
    if (
        worker.draft_model_runner.req_to_token_pool
        is not worker.model_runner.req_to_token_pool
    ):
        raise RuntimeError("Local DSpark must retain the shared request/KV row table")


def sync_role_state(scheduler, new_role):
    worker = worker_for(scheduler)
    if worker is None:
        return
    from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
    from sglang.srt.layers.dp_attention import get_dp_tp_group
    from sglang.srt.speculative.draft_parallel import resolve_draft_parallel_layout
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync

    _validate_worker(worker)
    # Keep the sync object itself: the planner, proposer and verify executor all
    # retain it. Only its existing group and site policy change at the idle flip.
    if not hasattr(worker, "_pd_dspark_sync_states"):
        worker._pd_dspark_sync_states = {}
    state = worker._pd_dspark_sync_states.get(new_role)
    if state is None:
        state = SpecTpSync(get_dp_tp_group())
        worker._pd_dspark_sync_states[new_role] = state
    worker._tp_sync._tp_group = state._tp_group
    worker._tp_sync._sites = state._sites
    worker._is_pd_prefill = new_role == "prefill"
    worker._decode_graph_allowed = new_role == "decode"
    worker._proposer._dp_moe_sync = new_role == "decode"
    worker._proposer._base_logits_layout = resolve_draft_parallel_layout(
        DraftParallelSpec(
            tp_execution=(
                DraftTPExecution.SINGLE_GROUP
                if new_role == "decode"
                else DraftTPExecution.TARGET_LAYOUT
            )
        )
    )
    # attention TP stays one; CP->DP does not change the draft's projection or
    # KV geometry. Its sampler and proposal graph are prepared once in D.
    logger.info(
        "Local DSpark role state: role=%s draft_moe_sync=%s",
        new_role,
        worker._proposer._dp_moe_sync,
    )


def decode_graphs_ready(scheduler):
    if not scheduler.tp_worker.get_decode_cuda_graph_bs():
        return False
    worker = worker_for(scheduler)
    return worker is None or bool(
        getattr(worker, "_pd_dspark_decode_graph_ready", False)
        and worker.draft_model_runner.decode_cuda_graph_captured
    )


def ensure_decode_graphs(scheduler, capture_bs):
    """Startup-only target verify + draft proposal capture; never recapture."""
    scheduler.tp_worker.ensure_decode_cuda_graphs(capture_bs)
    worker = worker_for(scheduler)
    if worker is None or getattr(worker, "_pd_dspark_decode_graph_ready", False):
        return
    if scheduler.disaggregation_mode.value != "decode":
        raise RuntimeError("Local DSpark graphs must be prepared in decode role")
    _validate_worker(worker)
    # Native DSpark falls back to eager below 1 GB *locally*. Check the global
    # minimum first: otherwise just some EP peers might enter graph capture.
    if _draft_capture_headroom(scheduler) < 1.0:
        raise RuntimeError("Insufficient all-rank DSpark draft graph headroom")
    worker._decode_graph_allowed = True
    worker.init_cuda_graphs()
    if not worker.draft_model_runner.decode_cuda_graph_captured:
        raise RuntimeError("Local DSpark draft CUDA graph capture did not complete")
    worker._pd_dspark_decode_graph_ready = True
    logger.info(
        "Local DSpark startup-ready: retained target verify and draft proposal graphs"
    )


def _draft_capture_headroom(scheduler):
    from sglang.srt.disaggregation.role_switch.local.role_switch_dsv4 import (
        minimum_graph_headroom,
    )
    from sglang.srt.runtime_context import get_device
    from sglang.srt.utils import get_available_gpu_memory

    return minimum_graph_headroom(
        get_available_gpu_memory(scheduler.device, get_device().gpu_id)
    )


def validate_carry(scheduler, reqs):
    """Refuse malformed carry before any queue ownership changes."""
    if worker_for(scheduler) is None:
        return
    for req in reqs:
        if (
            not req.kv.holds_kv
            or req.kv.req_pool_idx is None
            or len(req.output_ids) != 1
        ):
            raise RuntimeError(
                "Local DSpark carry must own prefill KV and one bonus token"
            )


def preflight_ready(scheduler):
    try:
        worker = worker_for(scheduler)
        if worker is None:
            return True
        _validate_worker(worker)
        if scheduler.disaggregation_mode.value == "prefill":
            validate_carry(
                scheduler,
                [
                    req
                    for req in scheduler.disagg_carry_queue
                    if getattr(req, "_pd_decode_owner", None) is None
                ],
            )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Local DSpark preflight refused: %s", exc)
        return False
    return True


def decode_extra_tokens(scheduler):
    worker = worker_for(scheduler)
    # One current verify plus the one-result overlap pipeline. Reserve both
    # windows even for non-overlap: the fixed budget must not depend on timing.
    return 0 if worker is None else 2 * worker.verify_num_draft_tokens
