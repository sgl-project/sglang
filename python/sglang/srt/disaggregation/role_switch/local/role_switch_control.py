"""Local snapshot publication and expiring admission leases; no collectives.

Snapshots have their own per-rank IPC route. The existing rank-zero control
reply route is deliberately unchanged. Only actual role-switch preflight is
authoritative about global safety.
"""

import logging
import math
import time

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    ROLE_SWITCH_WIRE_VERSION,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    local_role_switch_enabled,
)

logger = logging.getLogger(__name__)


def initialize_local_control(scheduler, port_args):
    import zmq

    from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
        fixed_dsv4_capabilities,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
        RoleSwitchControllerConfig,
    )
    from sglang.srt.runtime_context import get_context, get_disagg
    from sglang.srt.utils.network import config_socket, zmq_connect

    args = get_context().server_args
    scheduler._pd_role_capabilities = fixed_dsv4_capabilities(
        tp_size=args.tp_size,
        pp_size=args.pp_size,
        ep_size=args.ep_size,
    )
    config = (
        get_disagg().pd_role_switch_controller_config or RoleSwitchControllerConfig(0)
    )
    scheduler._pd_pending_max_requests = config.pending_prefill_max_requests
    scheduler._pd_pending_timeout_s = config.pending_prefill_timeout_s
    scheduler._pd_decode_owner_cursor = 0
    scheduler._pd_snapshot_endpoint = port_args.tokenizer_ipc_name

    scheduler._pd_snapshot_context = zmq.Context(1)
    scheduler._pd_snapshot_socket = scheduler._pd_snapshot_context.socket(zmq.PUSH)
    config_socket(scheduler._pd_snapshot_socket, zmq.PUSH)
    scheduler._pd_snapshot_socket.setsockopt(zmq.SNDHWM, 8)
    zmq_connect(scheduler._pd_snapshot_socket, port_args.tokenizer_ipc_name)
    scheduler._pd_outgoing_aborts = []
    scheduler._pd_role_epoch = 0
    scheduler._pd_snapshot_seq = 0
    scheduler._pd_prefill_quiesced = False
    scheduler._pd_quiesce_lease = ""
    scheduler._pd_quiesce_expires_at = 0.0
    scheduler._pd_aborted_leases = {}
    scheduler._pd_resources_closed = False


def prefill_quiesced(scheduler, now=None):
    """Event-loop watchdog: a dead tokenizer cannot leave admission paused."""
    now = time.monotonic() if now is None else now
    if (
        getattr(scheduler, "_pd_prefill_quiesced", False)
        and now >= scheduler._pd_quiesce_expires_at
    ):
        scheduler._pd_prefill_quiesced = False
        scheduler._pd_quiesce_lease = ""
    return bool(getattr(scheduler, "_pd_prefill_quiesced", False))


def scheduler_status(scheduler):
    """Pure local readback, never all_reduce/all_gather or admission mutation."""
    from sglang.srt.disaggregation.role_switch.local.role_switch_agent import (
        RoleSwitchAgent,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
        prefill_retry_ready,
        switch_ready,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_pending import (
        decode_reserve,
        prefill_capacity_blocked,
        snapshot,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        decode_extra_tokens,
    )
    from sglang.srt.managers.scheduler_components.request_list import ListKind
    from sglang.srt.runtime_context import get_parallel

    role = scheduler.disaggregation_mode.value
    carry = [
        req
        for req in scheduler.disagg_carry_queue
        if getattr(req, "_pd_decode_owner", None) is None
    ]
    seen = getattr(scheduler, "_pd_ready_since", {})
    now = time.monotonic()
    return {
        "wire_version": ROLE_SWITCH_WIRE_VERSION,
        "rank": get_parallel().tp_rank,
        "role": role,
        "epoch": getattr(scheduler, "_pd_role_epoch", 0),
        "sequence": getattr(scheduler, "_pd_snapshot_seq", 0),
        "published_at": now,
        "queues": {
            **snapshot(scheduler),
            "bootstrap": len(scheduler.request_lists().get(ListKind.PD_BOOTSTRAP, ())),
            "room_waiters": len(
                scheduler.request_lists().get(ListKind.PD_ROOM_WAITERS, ())
            ),
        },
        "ready_carry_count": len(carry) if role == "prefill" else 0,
        "ready_carry_tokens": (
            sum(req.kv.kv_committed_len or len(req.origin_input_ids) for req in carry)
            if role == "prefill"
            else 0
        ),
        "pending_prefill_count": len(scheduler.pending_prefill_queue),
        "prefill_retry_ready": prefill_retry_ready(scheduler),
        "oldest_ready_age_s": now - min(seen.values()) if seen else 0.0,
        "prefill_capacity_blocked": prefill_capacity_blocked(scheduler),
        "decode_reserve_tokens": decode_reserve(
            carry,
            scheduler.page_size,
            RoleSwitchAgent(scheduler).capabilities().decode.attn_dp_size,
            extra_tokens=decode_extra_tokens(scheduler),
        ),
        "unhealthy": bool(getattr(scheduler, "_pd_role_switch_unhealthy", False)),
        "quiesce_lease": getattr(scheduler, "_pd_quiesce_lease", ""),
        "control_id": getattr(scheduler, "_pd_last_control_id", ""),
        "safe_to_switch": switch_ready(scheduler)
        and not scheduler.request_lists().get(ListKind.PD_HELD),
    }


def queue_local_aborts(scheduler, aborts):
    scheduler._pd_outgoing_aborts.extend(aborts)


def snapshot_transition(scheduler):
    """Cheap queue/role edges bypass the periodic telemetry throttle.

    While admission is frozen also observe eligibility changes inside a queue
    (KV/inflight state may change without its length changing).
    """
    from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
        switch_ready,
    )

    quiesced = bool(getattr(scheduler, "_pd_prefill_quiesced", False))
    return (
        scheduler.disaggregation_mode.value,
        getattr(scheduler, "_pd_role_epoch", 0),
        tuple(
            (str(kind), len(queue)) for kind, queue in scheduler.request_lists().items()
        ),
        bool(getattr(scheduler, "prefill_admission_no_token", False)),
        bool(getattr(scheduler, "_pd_role_switch_unhealthy", False)),
        getattr(scheduler, "_pd_quiesce_lease", ""),
        getattr(scheduler, "_pd_last_control_id", ""),
        (switch_ready(scheduler) if quiesced else None),
    )


def publish_local_snapshot(scheduler, *, force=False):
    """Telemetry must not unwind the scheduler; switching fails closed instead."""
    if not local_role_switch_enabled():
        return
    if getattr(scheduler, "_pd_resources_closed", False):
        return
    try:
        _publish_local_snapshot(scheduler, force=force)
    except Exception:
        if not getattr(scheduler, "_pd_snapshot_failed", False):
            logger.exception("Local snapshot publication failed; switching disabled")
        scheduler._pd_snapshot_failed = True
        scheduler._pd_role_switch_unhealthy = True
        # A queue/field error may leave IPC usable. Publish a minimal diagnostic
        # frame without re-reading the broken queues; never claim safe/idle.
        try:
            import zmq

            from sglang.srt.disaggregation.role_switch.local.io import (
                LocalRoleSnapshotOutput,
            )
            from sglang.srt.managers.io_struct import sock_send
            from sglang.srt.runtime_context import get_parallel

            scheduler._pd_snapshot_seq = getattr(scheduler, "_pd_snapshot_seq", 0) + 1
            sock_send(
                scheduler._pd_snapshot_socket,
                LocalRoleSnapshotOutput(
                    state={
                        "wire_version": ROLE_SWITCH_WIRE_VERSION,
                        "rank": get_parallel().tp_rank,
                        "role": scheduler.disaggregation_mode.value,
                        "epoch": getattr(scheduler, "_pd_role_epoch", 0),
                        "sequence": scheduler._pd_snapshot_seq,
                        "published_at": time.monotonic(),
                        "safe_to_switch": False,
                        "unhealthy": True,
                        "ready_carry_count": 0,
                        "oldest_ready_age_s": 0,
                        "prefill_capacity_blocked": True,
                        "quiesce_lease": getattr(scheduler, "_pd_quiesce_lease", ""),
                        "control_id": getattr(scheduler, "_pd_last_control_id", ""),
                    }
                ),
                flags=zmq.NOBLOCK,
            )
        except Exception:
            pass  # Broken IPC is detected by bounded controller observation.


def _publish_local_snapshot(scheduler, *, force=False):
    import zmq

    from sglang.srt.disaggregation.role_switch.local.io import (
        LocalRoleAbortOutput,
        LocalRoleSnapshotOutput,
    )
    from sglang.srt.managers.io_struct import sock_send

    now = time.monotonic()
    prefill_quiesced(scheduler, now)
    socket = scheduler._pd_snapshot_socket
    if scheduler._pd_outgoing_aborts:
        try:
            sock_send(
                socket,
                LocalRoleAbortOutput(aborts=list(scheduler._pd_outgoing_aborts)),
                flags=zmq.NOBLOCK,
            )
            scheduler._pd_outgoing_aborts.clear()
        except zmq.Again:
            return  # Abort delivery is retried, unlike replaceable snapshots.
    transition = snapshot_transition(scheduler)
    changed = transition != getattr(scheduler, "_pd_sent_transition", None)
    if (
        not force
        and not changed
        and now < getattr(scheduler, "_pd_next_snapshot_at", 0)
    ):
        return
    scheduler._pd_next_snapshot_at = now + 0.05
    carry = scheduler.disagg_carry_queue
    seen = getattr(scheduler, "_pd_ready_since", {})
    scheduler._pd_ready_since = (
        {req.rid: seen.get(req.rid, now) for req in carry}
        if scheduler.disaggregation_mode.value == "prefill"
        else {}
    )
    scheduler._pd_snapshot_seq += 1
    from sglang.srt.disaggregation.role_switch.local.role_switch_agent import (
        RoleSwitchAgent,
    )

    state = RoleSwitchAgent(scheduler).snapshot()
    scheduler._pd_last_snapshot = state
    try:
        sock_send(socket, LocalRoleSnapshotOutput(state=state), flags=zmq.NOBLOCK)
        scheduler._pd_sent_transition = transition
    except zmq.Again:
        pass  # A slow consumer gets a newer snapshot, never a scheduler barrier.


def handle_local_control(scheduler, req):
    from sglang.srt.disaggregation.role_switch.local.io import LocalRoleControlOutput

    success, message, safe_to_restore = True, "ok", False
    if req.wire_version != ROLE_SWITCH_WIRE_VERSION:
        success, message = False, "role-switch wire version mismatch"
    elif not local_role_switch_enabled():
        success, message = False, "local role switching is disabled"
    else:
        now = time.monotonic()
        prefill_quiesced(scheduler, now)
        aborted = getattr(scheduler, "_pd_aborted_leases", {})
        scheduler._pd_aborted_leases = aborted = {
            key: expiry for key, expiry in aborted.items() if expiry > now
        }
        lease = getattr(scheduler, "_pd_quiesce_lease", "")
        if req.operation == "prepare":
            if getattr(scheduler, "_pd_role_switch_unhealthy", False):
                success, message = False, "scheduler reports unhealthy local state"
            elif (
                not req.lease_id
                or not math.isfinite(req.expires_at)
                or req.expires_at <= now
            ):
                success, message = False, "quiescence lease already expired"
                safe_to_restore = True
            elif req.lease_id in aborted:
                success, message = False, "quiescence lease already aborted"
                safe_to_restore = True
            elif lease and lease != req.lease_id:
                success, message = False, "another quiescence lease is active"
                safe_to_restore = True
            else:
                scheduler._pd_prefill_quiesced = True
                scheduler._pd_quiesce_lease = req.lease_id
                scheduler._pd_quiesce_expires_at = req.expires_at
        elif req.operation == "abort":
            # Remember a release even if its prepare has not arrived yet.
            if req.lease_id and math.isfinite(req.expires_at) and req.expires_at > now:
                aborted[req.lease_id] = req.expires_at
            if lease == req.lease_id:
                scheduler._pd_prefill_quiesced = False
                scheduler._pd_quiesce_lease = ""
        else:
            success, message = False, "unknown quiescence operation"
        scheduler._pd_last_control_id = req.control_id
        publish_local_snapshot(scheduler, force=True)
    return LocalRoleControlOutput(
        control_id=req.control_id,
        success=success,
        message=message,
        safe_to_restore=safe_to_restore,
    )
