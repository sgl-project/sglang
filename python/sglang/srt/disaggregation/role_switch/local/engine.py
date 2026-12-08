"""Local switch transaction; core owns legacy PD switching and event supervision."""

import logging
import math
import time

from sglang.srt.disaggregation import role_switch as core
from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchOutput
from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    ROLE_SWITCH_WIRE_VERSION,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_dsv4 import (
    globally_idle,
    minimum_graph_headroom,
    release_drained_carry,
    sync_role_state,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
    restore_prefill,
    suspend_prefill,
    sync_paused_decode_reserve,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_profiles import (
    apply_role_profile,
    reject_graph_change,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
    decode_graphs_ready,
    ensure_decode_graphs,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.runtime_context import get_context, get_device
from sglang.srt.utils import get_available_gpu_memory

logger = logging.getLogger(__name__)


def handle_pd_role_switch(scheduler, req):
    started = time.perf_counter()
    old_role, new_role = (
        scheduler.disaggregation_mode.value,
        (req.new_role or "").lower(),
    )

    def fail(message, safe_to_restore=False):
        logger.warning(
            "Local switch rejected (%s -> %s): %s", old_role, new_role, message
        )
        return LocalRoleSwitchOutput(
            message=message,
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=safe_to_restore,
        )

    if (
        getattr(req, "wire_version", ROLE_SWITCH_WIRE_VERSION)
        != ROLE_SWITCH_WIRE_VERSION
    ):
        return fail("role-switch wire version mismatch", True)
    rejection = core._reject_reason(scheduler, new_role)
    if rejection is not None:
        return fail(*rejection)
    if getattr(req, "expected_old_role", None) not in (None, old_role):
        return fail("role changed since controller decision", True)
    rejection = reject_graph_change(scheduler, req)
    if rejection is not None:
        return fail(rejection, True)
    if isinstance(scheduler.token_to_kv_pool_allocator, PageInterleavePoolAllocator):
        return fail("Local role switching does not support page-interleave KV", True)
    if new_role == old_role:
        return LocalRoleSwitchOutput(
            success=True,
            message="already in target role",
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=True,
        )
    if not globally_idle(scheduler, new_role):
        return fail("instance has not reached a safe leased forward boundary", True)
    if scheduler.request_lists().get(ListKind.PD_HELD):
        return fail(
            "a retract pause holds requests; resume generation and drain them before switching",
            True,
        )
    preflight_done = time.perf_counter()
    capture = new_role == "decode" and not decode_graphs_ready(scheduler)
    required = req.decode_cuda_graph_memory_gb
    if capture:
        if required is None:
            return fail(
                "decode_cuda_graph_memory_gb is required before capturing decode graphs",
                True,
            )
        if (
            type(required) not in (int, float)
            or not math.isfinite(required)
            or required < 0
        ):
            return fail(
                "decode_cuda_graph_memory_gb must be finite and non-negative", True
            )
        try:
            available = minimum_graph_headroom(
                get_available_gpu_memory(scheduler.device, get_device().gpu_id)
            )
        except Exception as exc:
            return fail(f"failed to check decode CUDA graph headroom: {exc}", True)
        if available < required:
            return fail(
                f"insufficient decode CUDA graph headroom: required={required:.3f} GB, "
                f"available={available:.3f} GB",
                True,
            )
    if req.prepare_only:
        return LocalRoleSwitchOutput(
            success=True,
            message="ready",
            old_role=old_role,
            new_role=new_role,
            safe_to_restore=True,
        )

    scheduler._pd_role_switch_in_progress = True
    busy_us = scheduler._get_total_prefill_busy_us()
    try:
        try:
            from sglang.srt.disaggregation.role_switch.local.role_switch_dp_distribute import (
                _distribute_and_reinject,
            )
            from sglang.srt.disaggregation.role_switch.local.topology import (
                relayout_kv_shard_for_role_switch,
            )

            suspend_prefill(scheduler, new_role)
            from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
                park,
                remember_capacity_refusal,
                restore,
            )

            remember_capacity_refusal(scheduler, new_role)
            park(scheduler, new_role)
            release_drained_carry(scheduler, new_role)
            core.teardown_disaggregation(scheduler)
            scheduler.gc_freezer.on_cache_reset()
            get_context().override("role_switch.flip", disaggregation_mode=new_role)
            relayout_kv_shard_for_role_switch(
                scheduler.token_to_kv_pool_allocator, new_role, scheduler
            )
            sync_role_state(scheduler, new_role)
            apply_role_profile(scheduler, new_role)
            sync_paused_decode_reserve(scheduler, new_role)
            scheduler.init_disaggregation()
            restore(scheduler, new_role)
            if new_role == "decode":
                _distribute_and_reinject(scheduler)
            # Upstream collaborators read the published disagg bag directly.
            restore_prefill(scheduler, new_role)
        except Exception as exc:
            scheduler._pd_role_switch_unhealthy = True
            logger.critical("Local switch rebuild failed; instance unhealthy: %s", exc)
            return fail(
                f"role switch failed; instance unhealthy, restart required: {exc}"
            )
        if capture:
            try:
                ensure_decode_graphs(scheduler, req.decode_cuda_graph_bs)
            except Exception as exc:
                logger.exception("Decode CUDA graph capture on role switch failed")
                from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
                    worker_for,
                )

                if worker_for(scheduler) is not None:
                    scheduler._pd_role_switch_unhealthy = True
                    return fail(
                        f"Speculative graph preparation failed; restart required: {exc}"
                    )
        scheduler._event_loop_should_restart = True
        scheduler._pd_role_epoch = getattr(scheduler, "_pd_role_epoch", 0) + 1
        logger.info(
            "Local switch timing: %s -> %s preflight_ms=%.3f rebuild_ms=%.3f total_ms=%.3f",
            old_role,
            new_role,
            (preflight_done - started) * 1000,
            (time.perf_counter() - preflight_done) * 1000,
            (time.perf_counter() - started) * 1000,
        )
        logger.info("PD role switch succeeded: %s -> %s", old_role, new_role)
        return LocalRoleSwitchOutput(
            success=True, message="ok", old_role=old_role, new_role=new_role
        )
    finally:
        scheduler._pd_role_switch_in_progress = False
        scheduler._carry_prefill_busy_us(busy_us)


def preserve_carry(original, scheduler):
    from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
        local_role_switch_enabled,
    )

    if not local_role_switch_enabled():
        return original(scheduler)
    carry = getattr(scheduler, "disagg_carry_queue", ())
    if not carry and not getattr(scheduler, "paused_decode_queue", ()):
        return original(scheduler)
    if isinstance(scheduler.token_to_kv_pool_allocator, PageInterleavePoolAllocator):
        raise RuntimeError("Preserving carry requires non-page-interleave KV storage")
    logger.info("Role switch: preserving KV for %d carried requests", len(carry))
