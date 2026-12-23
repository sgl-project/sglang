"""Runtime prefill<->decode role switching for PD disaggregation.

The token KV pool is role-independent and never reallocated; only the
role-specific disaggregation structures are torn down and rebuilt on a flip.
Kept out of scheduler.py to avoid growing it further.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import torch

from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVReceiver
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import PdRoleSwitchReqInput, PdRoleSwitchReqOutput
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    ListKind,
    assert_empty,
)
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_parallel,
)
from sglang.srt.utils import get_available_gpu_memory
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


class PdRoleSwitchRestart(Exception):
    """Break out of the current role's event loop after a successful switch."""


def run_event_loop_supervisor(
    scheduler: Scheduler, dispatch_once: Callable[[Scheduler], None]
) -> None:
    """Re-dispatch the scheduler event loop after each runtime role switch."""
    while True:
        try:
            return dispatch_once(scheduler)
        except PdRoleSwitchRestart:
            logger.info(
                "Re-dispatching event loop after PD role switch -> %s",
                scheduler.disaggregation_mode.value,
            )


def handle_pd_role_switch(
    scheduler: Scheduler, recv_req: PdRoleSwitchReqInput
) -> PdRoleSwitchReqOutput:
    """Flip the scheduler's disaggregation role at runtime. The instance must be
    idle; rebuild failure is fatal to the instance (no in-place rollback)."""
    old_role = scheduler.disaggregation_mode.value
    new_role = (recv_req.new_role or "").lower()
    parallel = get_parallel()
    a2a_backend = get_exec().moe.moe_a2a_backend
    ep_group = None
    if a2a_backend == "deepep" and parallel.moe_ep_size > 1:
        ep_group = parallel.tp_group
    elif a2a_backend == "megamoe":
        ep_group = parallel.moe_ep_group

    def _fail(msg: str, safe_to_restore: bool = False) -> PdRoleSwitchReqOutput:
        logger.warning(
            "PD role switch rejected (%s -> %s): %s", old_role, new_role, msg
        )
        return PdRoleSwitchReqOutput(
            success=False,
            message=msg,
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=safe_to_restore,
        )

    rejection, capture_bs = _check_before_role_switch(
        scheduler, recv_req, new_role, ep_group
    )
    if rejection is not None:
        return _fail(*rejection)
    if new_role == old_role:
        return PdRoleSwitchReqOutput(
            success=True,
            message="already in target role",
            old_role=old_role,
            new_role=new_role,
        )
    if recv_req.prepare_only:
        # The tokenizer checks every DP worker before allowing any teardown.
        return PdRoleSwitchReqOutput(
            success=True,
            message="ready",
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=True,
        )

    scheduler._pd_role_switch_in_progress = True
    try:
        if ep_group is not None:
            # Scheduler-idle is a CPU condition. Complete all expert communication
            # work on every CUDA stream before releasing transfer resources.
            torch.cuda.synchronize()
            ep_group.barrier()

        teardown_disaggregation(scheduler)
        scheduler.gc_controller.on_cache_reset()
        # Decode admission and checkpointing must agree on the live tree.
        if not scheduler.disable_radix_cache and not _supports_decode_radix(scheduler):
            scheduler.tree_cache.disable = new_role == "decode"
        sharing = scheduler.tree_cache.supports_prefix_sharing()
        decode_radix = new_role == "decode" and sharing
        scheduler.enable_decode_hicache = (
            decode_radix and scheduler.enable_hierarchical_cache
        )
        get_context().override(
            "role_switch.flip",
            disaggregation_mode=new_role,
            disaggregation_decode_enable_radix_cache=decode_radix,
            disable_radix_cache=not sharing,
        )
        scheduler.init_disaggregation()

        if capture_bs is not None:
            worker = scheduler.tp_worker
            try:
                worker.ensure_decode_cuda_graphs(capture_bs)
            finally:
                scheduler.emit_graph_memory_usage()
            if ep_group is not None and not worker.get_decode_cuda_graph_bs():
                raise RuntimeError("Decode CUDA graph capture produced no graphs")
        if ep_group is not None:
            ep_group.barrier()

        # Break out of the old-role event loop so the supervisor re-dispatches.
        scheduler._event_loop_should_restart = True
        logger.info("PD role switch succeeded: %s -> %s", old_role, new_role)
        return PdRoleSwitchReqOutput(
            success=True, message="ok", old_role=old_role, new_role=new_role
        )
    except Exception as e:
        if ep_group is not None:
            # A peer may be blocked inside rebuild or graph capture. Let the
            # scheduler's fatal handler stop the instance rather than voting here.
            raise
        scheduler._pd_role_switch_unhealthy = True
        logger.exception("PD role switch failed")
        return _fail(f"role switch failed; instance unhealthy, restart required: {e}")
    finally:
        scheduler._pd_role_switch_in_progress = False


def _supports_decode_radix(scheduler: Scheduler) -> bool:
    if scheduler.is_hybrid_swa:
        from sglang.srt.mem_cache.tree_cache_builder import validate_decode_radix_cache

        try:
            validate_decode_radix_cache(
                model_config=scheduler.model_config,
                token_to_kv_pool=scheduler.tp_worker.model_runner.token_to_kv_pool,
                is_hybrid_swa=scheduler.is_hybrid_swa,
                enable_hierarchical_cache=scheduler.enable_hierarchical_cache,
            )
        except ValueError:
            return False
    return not scheduler.enable_hisparse


def _check_before_role_switch(
    scheduler: Scheduler,
    req: PdRoleSwitchReqInput,
    new_role: str,
    ep_group: GroupCoordinator | None,
) -> tuple[tuple[str, bool] | None, tuple[int, ...] | None]:
    """Check this rank, then combine the results across the expert ranks."""
    if ep_group is None:
        return _check_rank_can_switch(scheduler, req, new_role)

    # EP rank: check only this rank, then gather results from all ranks.
    try:
        rejection, capture_bs = _check_rank_can_switch(scheduler, req, new_role)
    except Exception as e:
        # Even a rank that fails its check must join the gather.
        logger.exception("PD role switch check failed")
        rejection, capture_bs = (f"role switch check failed: {e}", True), None
    rank_state = (scheduler.disaggregation_mode.value, capture_bs)
    rejection = _merge_ep_rank_results(ep_group, rejection, rank_state)
    return rejection, capture_bs if rejection is None else None


def _merge_ep_rank_results(
    ep_group: GroupCoordinator,
    rejection: tuple[str, bool] | None,
    rank_state: tuple[str, tuple[int, ...] | None],
) -> tuple[str, bool] | None:
    """Reject if any rank failed or if current roles or capture sizes differ."""
    records = ep_group.all_gather_object((rejection, rank_state))
    same_role = all(role == rank_state[0] for _, (role, _) in records)
    failures = [
        (rank, error) for rank, (error, _) in enumerate(records) if error is not None
    ]
    if failures:
        return (
            "; ".join(f"EP rank {rank}: {error[0]}" for rank, error in failures),
            same_role and all(error[1] for _, error in failures),
        )
    if any(peer_state != rank_state for _, peer_state in records):
        return "inconsistent role-switch or CUDA graph state across EP ranks", same_role
    return None


def _check_rank_can_switch(
    scheduler: Scheduler,
    req: PdRoleSwitchReqInput,
    new_role: str,
) -> tuple[tuple[str, bool] | None, tuple[int, ...] | None]:
    """Check whether this rank can switch and return any capture buckets it needs."""
    rejection = _reject_reason(scheduler, new_role)
    if rejection is not None or new_role == scheduler.disaggregation_mode.value:
        return rejection, None
    if not scheduler.is_fully_idle():
        return ("instance is not idle; drain all requests before switching", True), None
    # is_fully_idle skips requests parked by a retract pause.
    if scheduler.request_lists().get(ListKind.PD_HELD):
        return (
            "a retract pause holds requests; resume generation and drain them before switching",
            True,
        ), None
    if new_role != "decode":
        return None, None

    if get_exec().moe.moe_a2a_backend == "deepep":
        # The runtime admission cap can be lifted after the switch.
        eager_rows = scheduler.max_running_requests
        if scheduler.require_mlp_sync:
            eager_rows = ceil_align(eager_rows, get_parallel().attn_tp_size)
        capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        if eager_rows > capacity:
            return (
                "DeepEP eager decode dispatch exceeds per-rank capacity: "
                f"required={eager_rows}, capacity={capacity}. Lower "
                "--max-running-requests or raise "
                "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.",
                True,
            ), None

    worker = scheduler.tp_worker
    if not worker.needs_decode_cuda_graph_capture():
        return None, None
    capture_bs = tuple(req.decode_cuda_graph_bs or ())
    if any(bs <= 0 for bs in capture_bs):
        return ("decode_cuda_graph_bs must contain positive batch sizes", True), None
    required = req.decode_cuda_graph_memory_gb
    if required is None:
        return (
            "decode_cuda_graph_memory_gb is required before capturing decode graphs",
            True,
        ), None
    if not math.isfinite(required) or required < 0:
        return (
            "decode_cuda_graph_memory_gb must be finite and non-negative",
            True,
        ), None
    capture_bs = tuple(worker.compute_decode_cuda_graph_capture_bs(capture_bs))
    if not capture_bs:
        return (
            "no aligned decode CUDA graph batch size fits the dispatch capacity",
            True,
        ), None
    available = get_available_gpu_memory(scheduler.device, get_device().gpu_id)
    if available < required:
        return (
            "insufficient decode CUDA graph headroom: "
            f"required={required:.3f} GB, available={available:.3f} GB",
            True,
        ), None
    return None, capture_bs


def _reject_reason(scheduler: Scheduler, new_role: str) -> Optional[Tuple[str, bool]]:
    """Why the switch must be rejected before draining, or None to proceed.

    Table-driven: the first failing precondition's message is returned.
    """
    sa = scheduler.server_args
    km = _current_kv_manager(scheduler)
    # (failed?, safe to restore routing?, lazy message)
    checks = (
        (
            not sa.enable_pd_role_switch,
            True,
            lambda: "--enable-pd-role-switch is not set on this instance",
        ),
        (
            scheduler._pd_role_switch_unhealthy,
            False,
            lambda: (
                "instance is unhealthy after a failed role switch; restart required"
            ),
        ),
        (
            scheduler._pd_role_switch_in_progress,
            False,
            lambda: "another role switch is already in progress",
        ),
        (
            new_role not in ("prefill", "decode"),
            True,
            lambda: f"invalid new_role={new_role!r}",
        ),
        (
            scheduler.disaggregation_mode == DisaggregationMode.NULL,
            True,
            lambda: "instance is not running in PD disaggregation mode",
        ),
        (
            km is not None and not km.supports_role_switch,
            True,
            lambda: (
                f"transfer backend {get_disagg().disaggregation_transfer_backend!r} "
                "does not support runtime role switch"
            ),
        ),
        (
            getattr(km, "enable_staging", False),
            True,
            lambda: (
                "staging buffer (SGLANG_DISAGG_STAGING_BUFFER) is not "
                "supported with runtime role switch"
            ),
        ),
    )
    return next(
        ((msg(), safe_to_restore) for failed, safe_to_restore, msg in checks if failed),
        None,
    )


def _current_kv_manager(scheduler: Scheduler):
    """The KV manager of the current role's disaggregation queue, or None."""
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        q = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
    elif scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        q = getattr(scheduler, "disagg_decode_prealloc_queue", None)
    else:
        q = None
    return getattr(q, "kv_manager", None) if q is not None else None


def teardown_disaggregation(scheduler: Scheduler) -> None:
    """Release the current role's disaggregation structures (queues, metadata
    buffers, KV transfer manager) so the other role can be rebuilt."""
    assert_empty(scheduler.request_lists(), PD_KINDS)
    mode = scheduler.disaggregation_mode
    if mode == DisaggregationMode.PREFILL:
        q = getattr(scheduler, "disagg_prefill_bootstrap_queue", None)
        if q is not None:
            km = getattr(q, "kv_manager", None)
            if km is not None:
                km.teardown()
                if isinstance(km, CommonKVManager):
                    # decode engines must drop its endpoints: a failure fails the switch
                    km.deregister_from_bootstrap()
            scheduler.disagg_prefill_bootstrap_queue = None
    elif mode == DisaggregationMode.DECODE:
        q = getattr(scheduler, "disagg_decode_prealloc_queue", None)
        if q is not None:
            km = getattr(q, "kv_manager", None)
            if km is not None:
                km.teardown()
            scheduler.disagg_decode_prealloc_queue = None
        scheduler.disagg_decode_transfer_queue = None
        # clear socket ctx in CommonKVReceiver
        CommonKVReceiver.close_all_sockets()
    scheduler.disagg_metadata_buffers = None
    scheduler.req_to_metadata_buffer_idx_allocator = None
    _release_prefix_cache_for_role_switch(scheduler)


def _release_prefix_cache_for_role_switch(scheduler: Scheduler) -> None:
    """Release the prefix (radix/hicache) cache so a flip works with radix ON.

    With radix disabled the flip needs nothing here: the disabled cache
    keeps no persistent prefixes and, since the instance is idle before the
    switch, the allocator is already empty. This is the historical
    ``--disable-radix-cache`` path, left untouched by the guard below.

    With radix (or hicache) enabled, finished prefixes stay in the tree and keep
    their KV-pool slots *locked* even while idle. Carried across a role switch
    that means (a) the new role would match against stale prefixes whose KV no
    longer means what it did (corruption) and (b) those locked slots would leak
    on every flip. Reset mirrors ``Scheduler.flush_cache``'s cache-release block
    (the instance is already fully idle, checked before teardown) and, for
    hicache, best-effort clears the storage backend so it is released completely.
    """
    if scheduler.disable_radix_cache:
        return
    tree_cache = scheduler.tree_cache
    if tree_cache is not None:
        clear_storage = getattr(tree_cache, "clear_storage_backend", None)
        if callable(clear_storage):
            try:
                clear_storage()
            except Exception:
                logger.exception("hicache storage release on role switch failed")
        tree_cache.reset()
    scheduler.req_to_token_pool.clear()
    scheduler.token_to_kv_pool_allocator.clear()
