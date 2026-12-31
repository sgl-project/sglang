"""Method-level scheduler extensions; ordinary paths remain the core's methods."""

import logging
import time
from contextvars import ContextVar
from functools import partial

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.disaggregation.role_switch.extension import RoleSwitchExtension
from sglang.srt.disaggregation.role_switch.local import role_switch_control as control
from sglang.srt.disaggregation.role_switch.local import role_switch_pending as pending
from sglang.srt.disaggregation.role_switch.local.engine import handle_pd_role_switch
from sglang.srt.disaggregation.role_switch.local.io import (
    LocalRoleControlReq,
    LocalRoleSwitchReq,
)
from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import TypeBasedDispatcher

_prefill_scope = ContextVar("local_role_prefill", default=None)
_receivers = {}  # id -> (receiver, scheduler); receiver is frozen/slotted.


def forget_receiver(scheduler):
    for key, (_, owner) in list(_receivers.items()):
        if owner is scheduler:
            del _receivers[key]


def ipc(original, scheduler, port_args):
    control.initialize_local_control(scheduler, port_args)
    from sglang.srt.disaggregation.role_switch.local.role_switch_dp_distribute import (
        initialize_local_distribution,
    )

    initialize_local_distribution(
        port_args, skip_tokenizer_init=scheduler.server_args.skip_tokenizer_init
    )
    return original(scheduler, port_args)


def running_status(original, scheduler):
    result = original(scheduler)
    scheduler.disagg_carry_queue = IndexedReqList(LocalListKind.CARRY)
    scheduler.pending_prefill_queue = IndexedReqList(
        LocalListKind.PENDING_PREFILL, abort=partial(pending.abort_queue, scheduler)
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
        abort_queue,
    )

    scheduler.paused_decode_queue = IndexedReqList(
        LocalListKind.PAUSED_DECODE, abort=partial(abort_queue, scheduler)
    )
    return result


def dispatcher(original, scheduler):
    result = original(scheduler)
    scheduler._request_dispatcher += TypeBasedDispatcher(
        [
            (LocalRoleSwitchReq, partial(handle_pd_role_switch, scheduler)),
            (LocalRoleControlReq, partial(control.handle_local_control, scheduler)),
        ]
    )
    return result


def inputs(original, scheduler, recv_reqs):
    result = original(scheduler, recv_reqs)
    from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
        progress,
    )

    progress(scheduler)
    control.publish_local_snapshot(scheduler)
    return result


def receiver_init(original, scheduler):
    result = original(scheduler)
    receiver = scheduler.request_receiver
    _receivers[id(receiver)] = (receiver, scheduler)
    return result


def pull(original, receiver):
    if receiver.recv_from_tokenizer is None:
        from sglang.srt.managers.scheduler_components.request_frame import (
            EMPTY_HEADER,
        )

        return [], EMPTY_HEADER
    return original(receiver)


def broadcast(original, receiver, recv_reqs, local_reqs=None, header=None):
    if not get_parallel().attn_dp_enabled:
        return original(receiver, recv_reqs, local_reqs, header)
    if local_reqs:
        owner = _receivers.get(id(receiver))
        if owner is None or owner[0] is not receiver:
            # Never drop owner aborts or fall back to core DP collectives: other
            # ranks are using the local broadcast protocol.
            raise RuntimeError("Local receiver ownership lost; cannot forward aborts")
        control.queue_local_aborts(owner[1], local_reqs)
    from sglang.srt.disaggregation.role_switch.local.role_switch_dp_distribute import (
        broadcast_local_decode,
    )

    result = broadcast_local_decode(recv_reqs)
    if header is not None:
        receiver.last_header = header
    return result


def max_tokens(original, scheduler, req):
    return req.bootstrap_host == FAKE_BOOTSTRAP_HOST and original(scheduler, req)


def lacks_peer(original, scheduler, req):
    if req.bootstrap_host != FAKE_BOOTSTRAP_HOST:
        return False
    return original(scheduler, req)


def prepare_adder(scheduler, adder):
    adder._pd_continuation_pass = bool(scheduler.chunked_reqs)
    pending.reserve_carry_decode(scheduler, adder)


def timeouts(original, scheduler):
    aborts = original(scheduler)
    if get_parallel().tp_rank != 0:
        return aborts
    timeout = pending.pending_timeout(scheduler)
    public = envs.SGLANG_REQ_WAITING_TIMEOUT.get()
    if public > 0:
        timeout = min(timeout, public)
    if timeout > 0:
        deadline = time.perf_counter() - timeout
        for req in scheduler.pending_prefill_queue:
            if 0 < req.time_stats.wait_queue_entry_time < deadline:
                aborts.append(
                    AbortReq(
                        rid=req.rid,
                        finished_reason={
                            "type": "abort",
                            "message": "Request waiting timeout exceeded.",
                            "status_code": 503,
                        },
                    )
                )
    return aborts


def prefill(original, scheduler, prefill_delayer_single_pass, running_batch):
    if control.prefill_quiesced(scheduler) and not scheduler.chunked_reqs:
        return None, running_batch
    token = _prefill_scope.set(scheduler)
    try:
        return original(scheduler, prefill_delayer_single_pass, running_batch)
    finally:
        _prefill_scope.reset(token)


def decode_batch(original, scheduler, running_batch):
    plan = fenced_plan(scheduler, running_batch)
    if plan is not None:
        return plan
    # Intake already restores an expired/aborted lease before selecting D.
    return original(scheduler, running_batch)


def fenced_plan(scheduler, running_batch):
    """A selection-skipping plan while a decode fence is up, else None."""
    from sglang.srt.disaggregation.role_switch.local.role_switch_paused_decode import (
        launch_fenced,
    )

    if not launch_fenced(scheduler):
        return None
    from sglang.srt.managers.schedule_batch import NextBatchPlan

    # Keep the native overlap result processing below the selector running.
    # Do not call update_running_batch: it allocates the next verify step.
    return NextBatchPlan(batch_to_run=None, running_batch=running_batch)


def admit(original, adder, req, *args, **kwargs):
    scheduler = _prefill_scope.get()
    if scheduler is None:
        return original(adder, req, *args, **kwargs)
    from sglang.srt.disaggregation.role_switch.local.role_switch_admission import (
        admit_whole_prefill,
    )

    return admit_whole_prefill(original, scheduler, adder, req, *args, **kwargs)


def retract(original, retirer, req, *args, **kwargs):
    # Records every real retract, including prefill paths absent from decode
    # throughput counters. Flag-off serving never installs this hook.
    logging.getLogger(__name__).warning(
        "Local role request retraction: rid=%s output_tokens=%d holds_kv=%s",
        getattr(req, "rid", "unknown"),
        len(getattr(req, "output_ids", ())),
        getattr(getattr(req, "kv", None), "holds_kv", None),
    )
    return original(retirer, req, *args, **kwargs)


def lists(original, scheduler):
    result = original(scheduler)
    for kind, attr in (
        (LocalListKind.CARRY, "disagg_carry_queue"),
        (LocalListKind.PENDING_PREFILL, "pending_prefill_queue"),
        (LocalListKind.PAUSED_DECODE, "paused_decode_queue"),
    ):
        queue = getattr(scheduler, attr, None)
        if queue is not None:
            result[kind] = queue
    return result


class LocalRoleSwitchExtension(RoleSwitchExtension):
    """DeepSeek V4 PCP4/DP4 implementation of the scheduler seams.

    The functions above stay the pure, directly testable implementation; this
    class is the object the core calls, so no core method is monkey-patched.
    """

    def init_ipc_channels(self, scheduler, port_args):
        ipc(lambda _scheduler, _port_args: None, scheduler, port_args)

    def init_running_status(self, scheduler):
        running_status(lambda _scheduler: None, scheduler)

    def extend_request_dispatcher(self, scheduler, native_dispatcher):
        return dispatcher(lambda _scheduler: native_dispatcher, scheduler)

    def init_request_receiver(self, scheduler):
        receiver_init(lambda _scheduler: None, scheduler)

    def init_disaggregation(self, scheduler, native):
        from sglang.srt.disaggregation.role_switch.local import role_switch_resources

        return role_switch_resources.initialize_role(
            lambda _scheduler: native(), scheduler
        )

    def release_host_resources(self, scheduler, native):
        from sglang.srt.disaggregation.role_switch.local import role_switch_resources

        return role_switch_resources.release_resources(
            lambda _scheduler: native(), scheduler
        )

    def teardown_disaggregation(self, scheduler, native):
        if not getattr(scheduler, "_pd_role_resources", None):
            return native()
        from sglang.srt.disaggregation.role_switch.local import role_switch_resources

        role_switch_resources.detach_role(lambda _scheduler: None, scheduler)

    def after_scheduler_init(self, scheduler):
        from sglang.srt.disaggregation.role_switch.local.role_switch_resources import (
            prepare_startup,
        )

        prepare_startup(scheduler)

    def after_process_inputs(self, scheduler):
        inputs(lambda _scheduler, _recv_reqs: None, scheduler, [])

    def uses_prefill_handoff_budget(self, scheduler, req, native):
        return max_tokens(lambda *_args: native, scheduler, req)

    def lacks_decode_peer(self, scheduler, req, native):
        return lacks_peer(lambda *_args: native(), scheduler, req)

    def enqueue_during_decode(self, scheduler, req, is_retracted):
        return pending.enqueue_during_decode(scheduler, req, is_retracted)

    def poll_timeout_aborts(self, scheduler, aborts):
        return timeouts(lambda _scheduler: aborts, scheduler)

    def prefill_quiesced(self, scheduler):
        return control.prefill_quiesced(scheduler) and not scheduler.chunked_reqs

    def on_prefill_adder(self, scheduler, adder):
        adder._role_switch_ext = self
        adder._role_switch_scheduler = scheduler
        prepare_adder(scheduler, adder)

    def admit_one_req(self, adder, req, native, *args, **kwargs):
        scheduler = getattr(adder, "_role_switch_scheduler", None)
        if scheduler is None:
            return native(*args, **kwargs)
        from sglang.srt.disaggregation.role_switch.local.role_switch_admission import (
            admit_whole_prefill,
        )

        return admit_whole_prefill(
            lambda _adder, _req, *rest, **kw: native(_req, *rest, **kw),
            scheduler,
            adder,
            req,
            *args,
            **kwargs,
        )

    def on_retract(self, retirer, req):
        retract(lambda *_args, **_kwargs: None, retirer, req)

    def extend_request_lists(self, scheduler, request_lists):
        lists(lambda _scheduler: request_lists, scheduler)

    def fenced_decode_plan(self, scheduler, running_batch):
        return fenced_plan(scheduler, running_batch)

    def handle_role_switch(self, scheduler, req):
        return handle_pd_role_switch(scheduler, req)

    def preserve_carry(self, scheduler):
        from sglang.srt.disaggregation.role_switch.local.engine import preserve_carry

        sentinel = object()
        return preserve_carry(lambda _scheduler: sentinel, scheduler) is None

    def kv_shard_group(self, use_mla_backend):
        from sglang.srt.disaggregation.role_switch.local.topology import shard_group

        return shard_group(lambda _use_mla: None, use_mla_backend)

    def requires_rank_local_token_rows(self):
        return True

    def pull_raw_reqs(self, receiver, native):
        return pull(lambda _receiver: native(), receiver)

    def broadcast_reqs(self, receiver, recv_reqs, local_reqs, header, native):
        return broadcast(
            lambda _receiver, *rest, **kw: native(*rest, **kw),
            receiver,
            recv_reqs,
            local_reqs,
            header,
        )

    # --- prefill ----------------------------------------------------------
    def _prefill(self):
        from sglang.srt.disaggregation.role_switch.local import prefill_hooks

        return prefill_hooks

    def create_prefill_sender(self, queue, req, num_kv_heads):
        hooks = self._prefill()
        if not hooks.real(req):
            return False
        hooks.sender(lambda *_args, **_kwargs: None, queue, req, num_kv_heads)
        return True

    def abort_bootstrap(self, queue, recv_req):
        self._prefill().abort(lambda *_args, **_kwargs: None, queue, recv_req)

    def bootstrap_abort_candidates(self, queue, candidates):
        return self._prefill().abort_candidates(lambda _queue: candidates, queue)

    def move_bootstrapped(self, queue, dst, polls, native):
        return self._prefill().bootstrap(
            lambda _queue, _dst, _polls: native(), queue, dst, polls
        )

    def waiting_bootstrap_candidates(self, scheduler, candidates):
        return self._prefill().resolve_waiting(lambda _scheduler: candidates, scheduler)

    def prefill_checkpoint_needs_result_metadata(self, scheduler, req, native):
        return self._prefill().needs_result_metadata(
            lambda *_args: native, scheduler, req
        )

    def checkpoint_disagg_prefill(self, scheduler, req, native):
        return self._prefill().complete(
            lambda _scheduler, _req: native(), scheduler, req
        )

    def can_send_prefill_chunk(self, scheduler, req, native):
        return self._prefill().eligible(lambda *_args: native, scheduler, req)

    def skip_prefill_send(self, scheduler, req):
        return self._prefill().real(req)

    def after_optimistic_release(self, scheduler, req):
        self._prefill().retry(lambda _scheduler, _req: None, scheduler, req)

    def answered_by_prefill(self, req, native):
        return self._prefill().answered(lambda _req, **_kwargs: native(), req)

    # --- tokenizer --------------------------------------------------------
    def _tokenizer(self):
        from sglang.srt.disaggregation.role_switch.local import tokenizer_hooks

        return tokenizer_hooks

    def init_tokenizer_communicators(self, manager):
        self._tokenizer().communicators(lambda _manager: None, manager)

    def update_control_fan_out(self, manager, worker_count, keep_scale_fan_out, native):
        self._tokenizer().fan_out(
            native,
            manager,
            worker_count,
            keep_scale_fan_out=keep_scale_fan_out,
        )

    async def tokenizer_pd_role_switch(self, manager, obj, request, native):
        return await self._tokenizer().switch(native, manager, obj, request)

    async def tokenizer_internal_state(self, manager, states):
        async def supplied(_manager):
            return states

        return await self._tokenizer().internal(supplied, manager)

    def create_tokenized_object(self, manager, obj, native):
        return self._tokenizer().tokenized(
            lambda *_args, **_kwargs: native(), manager, obj
        )

    async def tokenizer_dispatch(self, manager, native, *args, **kwargs):
        return await self._tokenizer().dispatch(native, manager, *args, **kwargs)

    def after_tokenizer_handle_loop(self, manager):
        self._tokenizer().loop(lambda _manager: None, manager)

    def tokenizer_is_healthy(self, manager, native):
        return self._tokenizer().healthy(lambda _manager: native, manager)

    # --- scheduler components ---------------------------------------------
    def _components(self):
        from sglang.srt.disaggregation.role_switch.local import component_hooks

        return component_hooks

    def internal_state_disaggregation(self, controller, state):
        self._components().state(lambda _controller, _state: None, controller, state)

    def idle_pool_owners(self, checker, native):
        return self._components().idle_owners(lambda _checker: native, checker)

    def weight_update(self, manager, req, native, output_type):
        return self._components().update(output_type)(
            lambda _manager, _req: native(), manager, req
        )

    # --- memory planning --------------------------------------------------
    def _memory(self):
        from sglang.srt.disaggregation.role_switch.local import role_switch_memory

        return role_switch_memory

    def memory_pool_configurator(self, kvc, native):
        return self._memory().create_configurator(native, kvc)

    def resolve_max_num_reqs(self, kvc, token_capacity, native):
        return self._memory().resolve_requests(native, kvc, token_capacity)

    # --- speculative draft ------------------------------------------------
    def capture_draft_graphs(self, draft, native):
        from sglang.srt.disaggregation.role_switch.local import role_switch_eagle

        return role_switch_eagle.capture_draft_graphs(lambda _draft: native(), draft)

    # --- transfer transport ----------------------------------------------
    def _resources(self):
        from sglang.srt.disaggregation.role_switch.local import role_switch_resources

        return role_switch_resources

    def mooncake_transport_init(self, transport, engine, native):
        return self._resources().transport_init(
            lambda _transport, *, engine: native(engine), transport, engine=engine
        )

    def mooncake_transport_register(self, transport, registrations, native):
        return self._resources().transport_register(
            lambda _transport, regs: native(regs), transport, registrations
        )

    def mooncake_transport_deregister(self, transport, keys, native):
        return self._resources().transport_deregister(
            lambda _transport, ks: native(ks), transport, keys
        )
