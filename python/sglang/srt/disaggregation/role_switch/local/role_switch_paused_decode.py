"""Park local decode at a completed-forward boundary, never retract its KV.

The launch fence uses the control lease, not PauseState: overlap must keep
processing the preceding result while launches are fenced. Parked requests
remain visible to ordinary cache/weight-update idle checks.
"""

import copy
import logging

from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.managers.scheduler_components.request_list import ListKind, move

logger = logging.getLogger(__name__)


def launch_fenced(scheduler):
    from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
        prefill_quiesced,
    )

    return scheduler.disaggregation_mode.value == "decode" and prefill_quiesced(
        scheduler
    )


def ready(scheduler):
    """Read-only; only the lease-fenced, fully processed pipeline may park."""
    if not launch_fenced(scheduler) or scheduler.pause_state.paused:
        return False
    if len(scheduler.inflight_steps) or scheduler.last_batch is not None:
        return False
    lists = scheduler.request_lists()
    reqs = list(lists.get(ListKind.DECODING, ())) + list(
        lists.get(ListKind.WAITING, ())
    )
    return all(
        req.inflight_steps == 0
        and req.kv.holds_kv
        and getattr(req, "_pd_decode_owner", None) is not None
        for req in reqs
    )


def _own_tensors(value):
    """Own batch/sidecar tensors that may otherwise alias reusable graph outputs."""
    import torch

    result = copy.copy(value)
    for name, item in vars(value).items():
        if isinstance(item, torch.Tensor):
            setattr(result, name, item.detach().clone())
    return result


def park(scheduler, new_role):
    if scheduler.disaggregation_mode.value != "decode" or new_role != "prefill":
        return
    if getattr(scheduler, "_pd_paused_decode_batch", None) is not None:
        return
    no_active_owner = not scheduler.running_reqs and not scheduler.waiting_queue
    if no_active_owner and scheduler.running_batch.is_empty():
        return
    if not ready(scheduler):
        raise RuntimeError(
            "Decode parking requires a leased completed-forward boundary"
        )
    if no_active_owner and any(
        not req.finished() for req in scheduler.running_batch.reqs
    ):
        raise RuntimeError("Cannot clean a live decode batch without an active owner")
    # The result processor has completed CPU accounting. Join GPU writes before
    # cloning reusable graph state or repointing attention/backend resources.
    scheduler.forward_stream.synchronize()
    # Relay bypass can defer a payload that still aliases graph output. Commit
    # it to the retained pool-indexed relay BEFORE P reuses those outputs.
    scheduler.future_map.flush_deferred_relay()
    scheduler.schedule_stream.synchronize()
    batch = scheduler.running_batch
    finished_count = sum(req.finished() for req in batch.reqs)
    batch.filter_batch()
    if batch.is_empty() and not scheduler.waiting_queue:
        # Native result retirement removes list ownership before the selector
        # filters its batch. Under a lease that selector cannot launch/filter a
        # next step, so finish the cleanup here instead of waiting for expiry.
        scheduler.schedule_stream.synchronize()
        logger.info(
            "Local decode boundary: cleared finished-only batch requests=%d lease=%s",
            finished_count,
            getattr(scheduler, "_pd_quiesce_lease", ""),
        )
        return
    saved = _own_tensors(batch)
    saved.reqs = batch.reqs[:]
    if batch.spec_info is not None:
        saved.spec_info = _own_tensors(batch.spec_info)
    scheduler.schedule_stream.synchronize()
    waiting = list(scheduler.waiting_queue)
    scheduler._pd_paused_decode_batch = saved
    scheduler._pd_paused_decode_waiting = waiting
    move(saved.reqs + waiting, scheduler.paused_decode_queue)
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
    scheduler.last_batch = None


def restore(scheduler, new_role):
    if new_role != "decode":
        return
    saved = getattr(scheduler, "_pd_paused_decode_batch", None)
    if saved is None:
        return
    if not scheduler.running_batch.is_empty():
        raise RuntimeError("Cannot overwrite a live batch while resuming decode")
    # User aborts may retire a parked request; retain the surviving batch order.
    saved.filter_batch()
    move(saved.reqs, scheduler.running_reqs)
    waiting = [req for req in scheduler._pd_paused_decode_waiting if not req.finished()]
    move(waiting, scheduler.waiting_queue)
    scheduler.running_batch = saved
    scheduler.last_batch = None
    scheduler._pd_paused_decode_batch = None
    scheduler._pd_paused_decode_waiting = []


def switch_ready(scheduler):
    from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
        can_suspend,
        pending_kinds,
    )

    excluded = pending_kinds(scheduler) | {
        LocalListKind.CARRY,
        LocalListKind.PAUSED_DECODE,
    }
    return scheduler.is_fully_idle(exclude_busy_kinds=excluded) and can_suspend(
        scheduler
    )


def progress(scheduler):
    """Called after intake: drain via the native loop, then park under the lease.

    Native is_fully_idle remains the authoritative resource/receiver/PD safety
    gate AFTER parking. Lease expiry or abort restores D before any next launch.
    """
    if scheduler.disaggregation_mode.value != "decode":
        return
    if launch_fenced(scheduler):
        if ready(scheduler):
            park(scheduler, "prefill")
    else:
        restore(scheduler, "decode")


def abort_queue(scheduler, recv_req):
    for req in list(scheduler.paused_decode_queue):
        if recv_req.matches(req.rid):
            scheduler.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason
            )


def capacity_fingerprint(scheduler):
    allocator = scheduler.token_to_kv_pool_allocator
    return (
        scheduler.req_to_token_pool.available_size(),
        allocator.available_size(),
        (
            allocator.swa_available_size()
            if hasattr(allocator, "swa_available_size")
            else 0
        ),
    )


def remember_capacity_refusal(scheduler, new_role):
    """An inadmissible P must let D make progress, not spin through empty flips."""
    if scheduler.disaggregation_mode.value != "prefill" or new_role != "decode":
        return
    from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
        prefill_capacity_blocked,
    )

    if prefill_capacity_blocked(scheduler):
        scheduler._pd_prefill_retry_capacity = capacity_fingerprint(scheduler)
        scheduler._pd_prefill_retry_rids = {
            req.rid for req in scheduler.pending_prefill_queue
        }
    else:
        scheduler._pd_prefill_retry_capacity = None


def prefill_retry_ready(scheduler):
    previous = getattr(scheduler, "_pd_prefill_retry_capacity", None)
    if scheduler.disaggregation_mode.value != "decode" or previous is None:
        return True
    # Owner completion can free space on one rank first. The controller uses
    # ANY rank increase: the collective D->P boundary then frees its replicas
    # everywhere. Requiring every rank's replica to free first would deadlock.
    if any(now > old for now, old in zip(capacity_fingerprint(scheduler), previous)):
        return True
    return any(
        req.rid not in scheduler._pd_prefill_retry_rids
        for req in scheduler.pending_prefill_queue
    )
