"""Opt-in DSV4 time-sharing: unstarted P work survives a decode drain.

Only a role-switch preflight may ignore these queues. Cache flushes, weight
updates and ordinary idle checks must still see them. Flips remain explicit
control-plane operations; this module never switches a busy GPU automatically.
"""

import logging

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    dsv4_role_switch_enabled,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind, move
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


def pending_kinds(scheduler):
    if not dsv4_role_switch_enabled():
        return frozenset()
    kinds = {LocalListKind.PENDING_PREFILL}
    if scheduler.disaggregation_mode == DisaggregationMode.PREFILL:
        kinds.update(
            {
                ListKind.WAITING,
                ListKind.PD_BOOTSTRAP,
                ListKind.PD_ROOM_WAITERS,
            }
        )
    return frozenset(kinds)


def prefill_capacity_blocked(scheduler):
    """True when P cannot start queued work for lack of KV or request rows.

    An exhausted request-row pool is capacity pressure just like an exhausted
    KV budget: the queued work needs a row that only a D drain can free.
    """
    if getattr(scheduler, "prefill_admission_no_token", False):
        return True
    pool = getattr(scheduler, "req_to_token_pool", None)
    if pool is None or pool.available_size() > 0:
        return False
    return bool(
        len(scheduler.waiting_queue)
        or getattr(scheduler, "chunked_req", None) is not None
        or len(getattr(scheduler, "pending_prefill_queue", ()))
    )


def can_suspend(scheduler):
    """Read-only preflight: drain partial KV rather than discard and recompute it."""
    lists = scheduler.request_lists()
    return (
        not lists.get(ListKind.CHUNKED)
        and sum(len(lists.get(kind, ())) for kind in pending_kinds(scheduler))
        <= pending_limit(scheduler)
        and all(
            not req.output_ids
            and req.inflight_steps == 0
            and not req.kv.holds_kv
            and not req.kv.holds_mamba
            for kind in pending_kinds(scheduler)
            for req in lists.get(kind, ())
        )
    )


def suspend_prefill(scheduler, new_role):
    if not dsv4_role_switch_enabled() or new_role != "decode":
        return
    if not can_suspend(scheduler):
        raise RuntimeError(
            "Drain all started prefill requests before switching; KV cannot be retracted"
        )
    lists = scheduler.request_lists()
    # Only unstarted work may move; preserve the scheduler's waiting order.
    reqs = [
        req
        for kind in (
            ListKind.WAITING,
            ListKind.PD_BOOTSTRAP,
            ListKind.PD_ROOM_WAITERS,
        )
        for req in lists.get(kind, ())
    ]
    for req in reqs:
        scheduler.release_prefill_sender(req, abort_sender=True)
        req.last_node = None
        req.lock = None
        req.prefix_len = 0
        req.disagg_kv_sender = None
        if req.time_stats.wait_queue_entry_time <= 0:
            req.time_stats.set_wait_queue_entry_time()
        move([req], scheduler.pending_prefill_queue)
    if reqs:
        scheduler._pending_chunked_abort_req = None
        logger.info(
            "DSV4 role switch: suspended %d unfinished prefill requests", len(reqs)
        )


def restore_prefill(scheduler, new_role):
    if not dsv4_role_switch_enabled() or new_role != "prefill":
        return
    reqs = list(scheduler.pending_prefill_queue)
    for req in reqs:
        # Rebuild the sender/metadata against the new P manager, not the torn
        # down one. Preserve the original wait timestamp and HTTP identity.
        req.dp_rank = 0
        scheduler.disagg_prefill_bootstrap_queue.add(
            req, scheduler.model_config.num_key_value_heads
        )
    if reqs:
        logger.info("DSV4 role switch: restored %d pending prefill requests", len(reqs))


def enqueue_during_decode(scheduler, req, is_retracted):
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
    from sglang.srt.managers.utils import is_health_check_generate_req

    if (
        not dsv4_role_switch_enabled()
        or is_retracted
        or scheduler.disaggregation_mode != DisaggregationMode.DECODE
        or req.bootstrap_host == FAKE_BOOTSTRAP_HOST
        or is_health_check_generate_req(req)
    ):
        return False
    if req.kv.holds_kv:
        raise RuntimeError("A new pending prefill request must not own decode KV")
    from sglang.srt.disaggregation.utils import is_unadmitted_reject

    if is_unadmitted_reject(req):
        reason = req.to_finish or req.finished_reason
        abort_pending(scheduler, req, finished_reason=reason.to_json())
        return True
    limit = pending_limit(scheduler)
    if len(scheduler.pending_prefill_queue) >= limit:
        abort_pending(scheduler, req, message="Pending prefill queue is full.")
        return True
    move([req], scheduler.pending_prefill_queue)
    req.time_stats.set_wait_queue_entry_time()
    req.arrival_processed_tokens = scheduler.processed_tokens_counter
    logger.info(
        "DSV4 role switch: queued new prefill request %s during decode", req.rid
    )
    return True


def pending_limit(scheduler):
    limit = getattr(scheduler, "_pd_pending_max_requests", 1024)
    public_limit = scheduler.max_queued_requests
    return min(limit, public_limit) if public_limit is not None else limit


def pending_timeout(scheduler):
    return getattr(scheduler, "_pd_pending_timeout_s", 300.0)


def abort_pending(scheduler, req, *, finished_reason=None, message=None):
    # Pending P requests are replicated on all four workers. Only global rank
    # zero sends an abort; the others retire their replica without a duplicate.
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang.srt.managers.scheduler_components.exit_ledger import record_send

    if get_parallel().tp_rank == 0:
        if message is None:
            scheduler.request_retirer.abort(req, finished_reason=finished_reason)
        else:
            scheduler._abort_unavailable(req, message=message)
    else:
        req.finish_outside_step(FINISH_ABORT())
        record_send(req, "role_switch_pending_abort_on_rank0")
        scheduler.request_retirer.release(req, checkpoint=False)


def abort_queue(scheduler, recv_req):
    for req in [r for r in scheduler.pending_prefill_queue if recv_req.matches(r.rid)]:
        abort_pending(scheduler, req, finished_reason=recv_req.finished_reason)


def decode_reserve(reqs, page_size, dp_size=None, *, extra_tokens=0):
    """Largest owner's page-rounded growth; non-owner carry stays allocated."""
    if dp_size is None:
        from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
            fixed_dsv4_capabilities,
        )

        dp_size = fixed_dsv4_capabilities().decode.attn_dp_size
    growth = [0] * dp_size
    for i, req in enumerate(reqs):
        length = len(req.origin_input_ids)
        # P has sampled output token 0. Final output itself is not written to KV.
        target = length + max(req.sampling_params.max_new_tokens - 1, 0) + extra_tokens
        growth[i % dp_size] += (
            (target + page_size - 1) // page_size
            - (length + page_size - 1) // page_size
        ) * page_size
    return max(growth, default=0)


def reserve_carry_decode(scheduler, adder):
    if (
        not dsv4_role_switch_enabled()
        or scheduler.disaggregation_mode != DisaggregationMode.PREFILL
    ):
        return
    from sglang.srt.disaggregation.role_switch.local.role_switch_agent import (
        RoleSwitchAgent,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        decode_extra_tokens,
    )

    carry = [
        req
        for req in scheduler.disagg_carry_queue
        if getattr(req, "_pd_decode_owner", None) is None
    ]
    reserve = decode_reserve(
        carry,
        scheduler.page_size,
        RoleSwitchAgent(scheduler).capabilities().decode.attn_dp_size,
        extra_tokens=decode_extra_tokens(scheduler),
    )
    paused = _paused_reserve(scheduler, decode_extra_tokens(scheduler))
    reserve += paused
    # The normal adder already prices new requests and SWA. It knows nothing
    # about parked carry: subtract its worst-owner growth from BOTH budgets,
    # so a continuing input chunk cannot consume the decode headroom either.
    adder.memory_budget.total_offset += reserve
    adder.memory_budget.current_offset += reserve
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if getattr(allocator, "has_window_pool", False):
        adder.memory_budget.swa_offset += reserve
    adder.kv_awaiting_transfer |= bool(scheduler.disagg_carry_queue) or bool(
        getattr(scheduler, "paused_decode_queue", ())
    )


def paused_decode_reserve(scheduler, *, extra_tokens=0):
    """The parked owner's remaining growth, without charging its allocated KV twice."""
    page = scheduler.page_size
    growth = 0
    for req in getattr(scheduler, "paused_decode_queue", ()):
        if req.finished():
            continue
        target = (
            len(req.origin_input_ids)
            + max(req.sampling_params.max_new_tokens - 1, 0)
            + extra_tokens
        )
        current = req.kv.kv_committed_len
        growth += (
            max(0, (target + page - 1) // page - (current + page - 1) // page) * page
        )
    return growth


def _paused_reserve(scheduler, extra_tokens):
    """One parked-decode reserve shared by every CP peer.

    Parked decode requests stay on the DP rank owning their KV, so each rank's
    growth differs; CP fixes one batch across peers and must price it alike.
    """
    reserve = getattr(scheduler, "_pd_paused_decode_reserve", None)
    if reserve is None:
        reserve = paused_decode_reserve(scheduler, extra_tokens=extra_tokens)
    return reserve


def sync_paused_decode_reserve(scheduler, new_role):
    """Freeze the per-rank parked-decode reserve at its CP maximum on D->P."""
    if not dsv4_role_switch_enabled() or new_role != "prefill":
        scheduler._pd_paused_decode_reserve = None
        return
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        decode_extra_tokens,
    )
    from sglang.srt.runtime_context import get_parallel

    local = paused_decode_reserve(
        scheduler, extra_tokens=decode_extra_tokens(scheduler)
    )
    parallel = get_parallel()
    group = getattr(parallel, "attn_cp_group", None)
    reserve = local
    if parallel.attn_cp_size > 1 and group is not None:
        import torch
        import torch.distributed as dist

        tensor = torch.tensor([local], dtype=torch.int64)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group.cpu_group)
        reserve = int(tensor.item())
    scheduler._pd_paused_decode_reserve = reserve
    if reserve != local:
        logger.info(
            "DSV4 role switch: parked-decode reserve %d -> %d tokens across CP peers",
            local,
            reserve,
        )


def snapshot(scheduler):
    return {
        "pending_prefill": len(scheduler.pending_prefill_queue),
        "carry": len(scheduler.disagg_carry_queue),
        "waiting": len(scheduler.waiting_queue),
        "chunked": len(scheduler.chunked_reqs),
        "paused_decode": len(getattr(scheduler, "paused_decode_queue", ())),
    }
