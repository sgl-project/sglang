"""Named seams the core calls for local role switching.

The core imports only this module and calls ``active()`` at each seam. The
default extension is a shared no-op, so a process that does not enable local
role switching pays one module lookup and one method call per seam and patches
nothing. A layout supplies an extension whose methods implement the seam; the
core never imports a layout.

This replaces the runtime ``HookRegistry`` patch set: a seam is a normal call in
the core method it belongs to, not a wrapper installed after import.
"""

from __future__ import annotations

from typing import Any, Callable, Optional


class RoleSwitchExtension:
    """No-op seam implementation. A layout overrides only the seams it needs."""

    # --- scheduler construction -------------------------------------------
    def init_ipc_channels(self, scheduler: Any, port_args: Any) -> None:
        """Before the scheduler creates its IPC channels."""

    def init_running_status(self, scheduler: Any) -> None:
        """After the core request lists exist and before any work is admitted."""

    def extend_request_dispatcher(self, scheduler: Any, native_dispatcher: Any) -> Any:
        """Return the request dispatcher, optionally extended with new types."""
        return native_dispatcher

    def init_request_receiver(self, scheduler: Any) -> None:
        """After ``scheduler.request_receiver`` is built."""

    def init_disaggregation(self, scheduler: Any, native: Callable[[], Any]) -> Any:
        """Around ``Scheduler.init_disaggregation``; ``native`` runs the core body."""
        return native()

    def release_host_resources(
        self, scheduler: Any, native: Callable[[], None]
    ) -> None:
        """Around ``Scheduler.release_host_resources``."""
        return native()

    def teardown_disaggregation(
        self, scheduler: Any, native: Callable[[], None]
    ) -> None:
        """Around ``role_switch.teardown_disaggregation`` for a runtime flip."""
        return native()

    def after_scheduler_init(self, scheduler: Any) -> None:
        """After the scheduler is constructed and before its event loop runs."""

    # --- per step ---------------------------------------------------------
    def after_process_inputs(self, scheduler: Any) -> None:
        """After the scheduler processed a batch of input requests."""

    def uses_prefill_handoff_budget(
        self, scheduler: Any, req: Any, native: bool
    ) -> bool:
        """Whether ``req`` only needs the single PD handoff token."""
        return native

    def lacks_decode_peer(
        self, scheduler: Any, req: Any, native: Callable[[], bool]
    ) -> bool:
        """Whether ``req`` has no external decode peer for its handoff."""
        return native()

    def enqueue_during_decode(
        self, scheduler: Any, req: Any, is_retracted: bool
    ) -> bool:
        """Return True when the extension queued ``req`` itself."""
        return False

    def poll_timeout_aborts(self, scheduler: Any, aborts: list) -> list:
        """Extend the core timeout aborts for extension-owned queues."""
        return aborts

    def prefill_quiesced(self, scheduler: Any) -> bool:
        """Return True to skip this prefill pass while a controller drains it."""
        return False

    def on_prefill_adder(self, scheduler: Any, adder: Any) -> None:
        """Attach extension state to a freshly built ``PrefillAdder``."""

    def admit_one_req(
        self,
        adder: Any,
        req: Any,
        native: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Around ``PrefillAdder.add_one_req``; ``native`` runs the core body."""
        return native(*args, **kwargs)

    def on_retract(self, retirer: Any, req: Any) -> None:
        """Before a request is retracted."""

    def extend_request_lists(self, scheduler: Any, request_lists: dict) -> None:
        """Add extension-owned request lists to ``scheduler.request_lists()``."""

    def fenced_decode_plan(self, scheduler: Any, running_batch: Any) -> Optional[Any]:
        """Return a decode plan that skips core selection, or None to continue."""
        return None

    # --- role switch ------------------------------------------------------
    def handle_role_switch(self, scheduler: Any, req: Any) -> Any:
        """Handle a role-switch request. The layout owns the implementation."""
        from sglang.srt.disaggregation.role_switch import handle_pd_role_switch

        return handle_pd_role_switch(scheduler, req)

    def preserve_carry(self, scheduler: Any) -> bool:
        """Return True to skip the prefix-cache release before a flip."""
        return False

    # --- parallel / memory topology --------------------------------------
    def kv_shard_group(self, use_mla_backend: bool) -> Optional[Any]:
        """Override the group KV pages are striped across, or None for core."""
        return None

    def requires_rank_local_token_rows(self) -> bool:
        """Whether embedding and CP return rows must stay rank-local."""
        return False

    # --- tokenizer --------------------------------------------------------
    def init_tokenizer_communicators(self, manager: Any) -> None:
        """After the tokenizer manager built its control communicators."""

    def update_control_fan_out(
        self,
        manager: Any,
        worker_count: int,
        keep_scale_fan_out: bool,
        native: Callable[[], None],
    ) -> None:
        """Around ``TokenizerControlMixin.update_control_communicator_fan_out``."""
        return native()

    async def tokenizer_pd_role_switch(
        self, manager: Any, obj: Any, request: Any, native: Callable[..., Any]
    ) -> Any:
        """Around ``TokenizerControlMixin.pd_role_switch``; ``native`` is unbound."""
        return await native(manager, obj, request)

    async def tokenizer_internal_state(self, manager: Any, states: Any) -> Any:
        """Augment the internal-state snapshot before it is returned."""
        return states

    def create_tokenized_object(
        self, manager: Any, obj: Any, native: Callable[[], Any]
    ) -> Any:
        """Around ``TokenizerManager._create_tokenized_object``."""
        return native()

    async def tokenizer_dispatch(
        self, manager: Any, native: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        """Around ``_send_one_request`` / ``_send_batch_request``; ``native`` is unbound."""
        return await native(manager, *args, **kwargs)

    def after_tokenizer_handle_loop(self, manager: Any) -> None:
        """After the tokenizer manager's handle loop exists."""

    def tokenizer_is_healthy(self, manager: Any, native: bool) -> bool:
        """Whether the tokenizer manager reports itself healthy."""
        return native

    # --- scheduler components ---------------------------------------------
    def internal_state_disaggregation(self, controller: Any, state: dict) -> None:
        """Add extension-owned keys to the internal-state snapshot."""

    def idle_pool_owners(self, checker: Any, native: tuple) -> tuple:
        """Extend the owners the invariant checker treats as idle."""
        return native

    def weight_update(
        self, manager: Any, req: Any, native: Callable[[], Any], output_type: str
    ) -> Any:
        """Around a weight-update entry point; may reject before any mutation."""
        return native()

    # --- memory planning --------------------------------------------------
    def memory_pool_configurator(self, kvc: Any, native: Callable[[Any], Any]) -> Any:
        """Around the module-level memory pool configurator factory."""
        return native(kvc)

    def resolve_max_num_reqs(
        self, kvc: Any, token_capacity: int, native: Callable[[Any, int], Any]
    ) -> Any:
        """Around ``KVCacheConfigurator.resolve_max_num_reqs``; ``kvc`` is self."""
        return native(kvc, token_capacity)

    # --- speculative draft ------------------------------------------------
    def capture_draft_graphs(self, draft: Any, native: Callable[[], None]) -> None:
        """Around EAGLE ``EagleDraftWorker._capture_cuda_graphs``."""
        return native()

    # --- transfer transport ----------------------------------------------
    def mooncake_transport_init(
        self, transport: Any, engine: Any, native: Callable[[Any], None]
    ) -> None:
        """Around ``MooncakeTransport.__init__``'s engine choice."""
        return native(engine)

    def mooncake_transport_register(
        self, transport: Any, registrations: Any, native: Callable[[Any], None]
    ) -> None:
        """Around ``MooncakeTransport.register_all``."""
        return native(registrations)

    def mooncake_transport_deregister(
        self, transport: Any, keys: Any, native: Callable[[Any], None]
    ) -> None:
        """Around ``MooncakeTransport.deregister``."""
        return native(keys)

    # --- prefill ----------------------------------------------------------
    def create_prefill_sender(self, queue: Any, req: Any, num_kv_heads: int) -> bool:
        """Return True when the extension owns sender creation for ``req``."""
        return False

    def abort_bootstrap(self, queue: Any, recv_req: Any) -> None:
        """Abort extension-owned bootstrap requests before the core abort runs."""

    def bootstrap_abort_candidates(self, queue: Any, candidates: list) -> list:
        """Filter candidates the core may abort through their external sender."""
        return candidates

    def move_bootstrapped(
        self, queue: Any, dst: Any, polls: Optional[list], native: Callable[[], list]
    ) -> list:
        """Around ``PrefillBootstrapQueue.move_bootstrapped``."""
        return native()

    def waiting_bootstrap_candidates(self, scheduler: Any, candidates: list) -> list:
        """Filter the waiting prefill requests the core may resolve."""
        return candidates

    def prefill_checkpoint_needs_result_metadata(
        self, scheduler: Any, req: Any, native: bool
    ) -> bool:
        return native

    def checkpoint_disagg_prefill(
        self, scheduler: Any, req: Any, native: Callable[[], bool]
    ) -> bool:
        """Around ``SchedulerDisaggregationPrefillMixin.checkpoint_disagg_prefill``.

        Return True only when this extension consumed the completed request,
        taking ownership of its result; False keeps the core's default order
        and moves the request to the transfer queue.
        """
        return native()

    def can_send_prefill_chunk(self, scheduler: Any, req: Any, native: bool) -> bool:
        return native

    def skip_prefill_send(self, scheduler: Any, req: Any) -> bool:
        """Return True to skip an extension-owned request's KV send."""
        return False

    def after_optimistic_release(self, scheduler: Any, req: Any) -> None:
        """After the core released and requeued an optimistic prefill."""

    def answered_by_prefill(self, req: Any, native: Callable[[], bool]) -> bool:
        return native()

    # --- request receiver -------------------------------------------------
    def pull_raw_reqs(self, receiver: Any, native: Callable[[], Any]) -> Any:
        """Around ``SchedulerRequestReceiver._pull_raw_reqs``."""
        return native()

    def broadcast_reqs(
        self,
        receiver: Any,
        recv_reqs: list,
        local_reqs: Optional[list],
        header: Any,
        native: Callable[..., Any],
    ) -> Any:
        """Around ``SchedulerRequestReceiver._broadcast_reqs_across_ranks``."""
        return native(recv_reqs, local_reqs, header)


class _NoOpExtension(RoleSwitchExtension):
    pass


_NOOP = _NoOpExtension()
_UNSET = object()
_configured: Any = _UNSET


def reset_for_testing() -> None:
    """Forget the cached extension so a test can model a fresh process."""
    global _configured
    _configured = _UNSET


def active() -> RoleSwitchExtension:
    """The extension for this process: the layout's, or the shared no-op.

    Enablement is a published server argument, so once the runtime context
    exists the answer cannot change. Cache it: ``active()`` runs on every
    scheduler iteration and on the per-layer DSV4 MoE path. Before publication
    (argument resolution, workers still starting) the answer is re-resolved,
    because the layout may not be registered yet.
    """
    from sglang.srt.runtime_context import get_context

    global _configured
    configured = _configured
    if configured is not _UNSET:
        return configured

    from sglang.srt.disaggregation.role_switch.layout import default_layout

    provider = default_layout()
    if provider is not None and provider.enabled():
        configured = provider.extension()
    else:
        configured = _NOOP
    if get_context().is_config_namespace_published("disagg"):
        _configured = configured
    return configured
