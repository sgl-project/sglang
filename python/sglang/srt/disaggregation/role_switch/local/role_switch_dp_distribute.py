"""Explicit local-mode IPC routing and round-robin carry ownership.

No import-time or first-flip class/function monkey patches. Ordinary serving
never installs these routes.
"""

import logging

from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    local_role_switch_enabled,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_detok_ipc = None


def enabled():
    return local_role_switch_enabled()


def initialize_local_distribution(port_args, *, skip_tokenizer_init):
    global _detok_ipc
    if enabled():
        _detok_ipc = (
            port_args.tokenizer_ipc_name
            if skip_tokenizer_init
            else port_args.detokenizer_ipc_name
        )


def broadcast_local_decode(recv_reqs):
    from sglang.srt.utils import broadcast_pyobj

    group = get_parallel().tp_group
    external = broadcast_pyobj(
        recv_reqs, group.rank, group.cpu_group, src=group.ranks[0]
    )
    return external


def _maybe_connect_detok(scheduler):
    channels = scheduler.ipc_channels
    if getattr(channels.send_to_detokenizer, "socket", None) is not None:
        return
    if _detok_ipc is None:
        raise RuntimeError("Local distribution must be initialized before switching")
    import zmq

    from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
    from sglang.srt.utils.network import get_zmq_socket

    context = zmq.Context(2)
    wrapper = SenderWrapper(get_zmq_socket(context, zmq.PUSH, _detok_ipc, False))
    # Retain the context for the lifetime of its output socket.
    scheduler._local_detok_context = context
    scheduler.output_streamer.send_to_detokenizer = wrapper
    object.__setattr__(channels, "send_to_detokenizer", wrapper)


def _distribute_and_reinject(scheduler):
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        validate_carry,
    )
    from sglang.srt.managers.req_types import FINISH_ABORT

    fresh = [
        req
        for req in scheduler.disagg_carry_queue
        if getattr(req, "_pd_decode_owner", None) is None
    ]
    validate_carry(scheduler, fresh)
    _maybe_connect_detok(scheduler)
    parallel = get_parallel()
    width = max(1, parallel.attn_dp_size)
    # Preserve the round-robin phase across flips.
    cursor = getattr(scheduler, "_pd_decode_owner_cursor", 0)
    for index, req in enumerate(fresh):
        req._pd_decode_owner = (cursor + index) % width
    if fresh:
        scheduler._pd_decode_owner_cursor = (cursor + len(fresh)) % width
    reqs = [req for req in fresh if req._pd_decode_owner == parallel.attn_dp_rank]
    for req in reqs:
        req.last_node = None
    if reqs:
        move(reqs, scheduler.waiting_queue)
    # P->D keeps only the local owner's KV; release other carry replicas without output.
    non_owners = [
        req
        for req in scheduler.disagg_carry_queue
        if getattr(req, "_pd_decode_owner", None) is not None
        and req._pd_decode_owner != parallel.attn_dp_rank
    ]
    for req in non_owners:
        req.finish_outside_step(FINISH_ABORT())
        scheduler.request_retirer.release(req, checkpoint=False)
    if non_owners:
        logger.info(
            "DSV4 role switch: released %d non-owner carry replicas on rank %d",
            len(non_owners),
            parallel.attn_dp_rank,
        )
