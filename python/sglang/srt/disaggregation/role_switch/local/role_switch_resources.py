"""Keep both idle role collaborators alive, sharing workers, weights and KV.

The scheduler owns the registry because PD queues reference its live state.
Only the active role's queues are published. No queue or metadata slot may be
live when a role is detached; preserved carry has already released PD metadata.
"""

import logging
from collections import Counter
from contextvars import ContextVar
from threading import Lock

from sglang.srt.disaggregation import role_switch as core
from sglang.srt.managers.scheduler_components.request_list import PD_KINDS, assert_empty
from sglang.srt.runtime_context import get_disagg

logger = logging.getLogger(__name__)
_building_role = ContextVar("local_role_resource_owner", default=None)


class SharedRegistrationEngine:
    """Role transports lease shared regions on the process-owned engine."""

    def __init__(self, engine):
        self.engine = engine
        self.regions = {}
        self.devices = {}
        self.lock = Lock()
        self.registration_failed = False

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def batch_register(self, ptrs, lengths):
        ptrs, lengths = list(ptrs), list(lengths)
        if len(ptrs) != len(lengths) or len(set(ptrs)) != len(ptrs):
            raise RuntimeError(
                "Shared KV registration requires distinct ptr/length pairs"
            )
        with self.lock:
            if self.registration_failed:
                raise RuntimeError(
                    "Native registration state is uncertain; process exit required"
                )
            new = []
            for ptr, length in zip(ptrs, lengths):
                old = self.regions.get(ptr)
                if old is not None and old[0] != length:
                    raise RuntimeError("Shared KV registration changed size")
                if old is None:
                    new.append((ptr, length))
            if new:
                try:
                    self.engine.batch_register([p for p, _ in new], [n for _, n in new])
                except Exception:
                    # Native batches need not be atomic. Do not permit reuse of
                    # this engine even if the logical ledger was restored.
                    self.registration_failed = True
                    raise
            for ptr, length in zip(ptrs, lengths):
                self.regions[ptr] = (length, self.regions.get(ptr, (length, 0))[1] + 1)

    def batch_deregister(self, ptrs):
        counts = Counter(ptrs)
        with self.lock:
            for ptr, count in counts.items():
                if ptr not in self.regions or count > self.regions[ptr][1]:
                    raise RuntimeError("Shared KV registration lease underflow")
            unused = [
                ptr for ptr, count in counts.items() if self.regions[ptr][1] == count
            ]
            if unused:
                result = self.engine.batch_deregister(unused)
                if result not in (None, 0):
                    raise RuntimeError(f"Shared KV deregistration failed: {result}")
            for ptr, count in counts.items():
                length, refs = self.regions[ptr]
                if refs == count:
                    del self.regions[ptr]
                    self.devices.pop(ptr, None)
                else:
                    self.regions[ptr] = (length, refs - count)


def transport_init(original, transport, *, engine):
    scheduler = _building_role.get()
    if scheduler is not None:
        if getattr(scheduler, "_pd_resource_cleanup_failed", False):
            raise RuntimeError(
                "Incomplete local resource cleanup; process exit required"
            )
        shared = getattr(scheduler, "_pd_registration_engine", None)
        if shared is None:
            scheduler._pd_registration_engine = shared = SharedRegistrationEngine(
                engine
            )
        if shared.engine is not engine:
            raise RuntimeError("Local roles must share one transfer engine")
        if shared.registration_failed:
            raise RuntimeError(
                "Native registration state is uncertain; process exit required"
            )
        engine = shared
    result = original(transport, engine=engine)
    if scheduler is not None and (
        transport._engine is not engine or type(transport._registrations) is not dict
    ):
        raise RuntimeError("Mooncake transport private state contract changed")
    return result


def transport_register(original, transport, registrations):
    """Do not let a failed registration acquire another role's lease on close."""
    if not isinstance(transport._engine, SharedRegistrationEngine):
        return original(transport, registrations)
    previous = dict(transport._registrations)
    # Local roles only add immutable buffers during construction. Replacing a
    # key would deregister before registering, so cannot be restored on failure.
    registrations = list(registrations)
    devices = dict(transport._engine.devices)
    for region in registrations:
        if region.length == 0:
            continue
        if region.ptr in devices and devices[region.ptr] != region.device:
            raise RuntimeError("Shared KV registration changed device")
        devices[region.ptr] = region.device
        if previous.get(region.key, (region.ptr, region.length)) != (
            region.ptr,
            region.length,
        ):
            raise RuntimeError("Retained role registration cannot replace a buffer")
    try:
        result = original(transport, registrations)
    except Exception:
        transport._registrations = previous
        raise
    transport._engine.devices = devices
    return result


def transport_deregister(original, transport, keys):
    if not isinstance(transport._engine, SharedRegistrationEngine):
        return original(transport, keys)
    previous = dict(transport._registrations)
    try:
        return original(transport, keys)
    except Exception:
        transport._registrations = previous
        raise


ROLE_ATTRIBUTES = (
    "mm_receiver",
    "transfer_backend",
    "disagg_prefill_bootstrap_queue",
    "disagg_prefill_transfer_queue",
    "disagg_decode_prealloc_queue",
    "disagg_decode_transfer_queue",
    "disagg_metadata_buffers",
    "req_to_metadata_buffer_idx_allocator",
    "enable_staging",
)


def initialize_role(original, scheduler):
    roles = getattr(scheduler, "_pd_role_resources", None)
    if roles is None:
        scheduler._pd_role_resources = roles = {}
    role = scheduler.disaggregation_mode.value
    if role in roles:
        for name, value in roles[role].items():
            setattr(scheduler, name, value)
        logger.info("Local role resources reused: %s", role)
        return
    token = _building_role.set(scheduler)
    try:
        try:
            result = original(scheduler)
        finally:
            # Keep ownership even when initialization fails after publishing a
            # queue. Startup cleanup must see partially constructed roles too.
            roles[role] = {
                name: getattr(scheduler, name)
                for name in ROLE_ATTRIBUTES
                if hasattr(scheduler, name)
            }
    finally:
        _building_role.reset(token)
    logger.info("Local role resources created: %s", role)
    return result


def detach_role(original, scheduler):
    if not getattr(scheduler, "_pd_role_resources", None):
        return original(scheduler)
    assert_empty(scheduler.request_lists(), PD_KINDS)
    allocator = scheduler.req_to_metadata_buffer_idx_allocator
    if allocator.available_size() != allocator.size:
        raise RuntimeError("Role switch cannot detach live PD metadata slots")
    # Do not teardown managers, close their sockets or release their buffers.
    # Their role-local queues are empty; the other role is selected on init.
    core._release_prefix_cache_for_role_switch(scheduler)


def cleanup_resources(scheduler):
    """Release scheduler-owned resources, never process-global receiver sockets."""
    managers = {}
    scheduler._pd_resources_closed = True
    roles = getattr(scheduler, "_pd_role_resources", {})
    for role in roles.values():
        for name in (
            "disagg_prefill_bootstrap_queue",
            "disagg_decode_prealloc_queue",
        ):
            manager = getattr(role.get(name), "kv_manager", None)
            if manager is not None:
                managers[id(manager)] = manager
    for manager in managers.values():
        try:
            manager.teardown()
        except Exception:
            scheduler._pd_resource_cleanup_failed = True
            logger.exception("Retained role manager shutdown failed")
    roles.clear()
    shared = getattr(scheduler, "_pd_registration_engine", None)
    if shared is not None:
        if (
            not shared.regions
            and not shared.registration_failed
            and not getattr(scheduler, "_pd_resource_cleanup_failed", False)
        ):
            scheduler._pd_registration_engine = None
        else:
            scheduler._pd_resource_cleanup_failed = True
    # CommonKVReceiver's cache belongs to the process, not these managers.
    # Local carry bypasses remote receiver connections. Do not close sockets
    # that another scheduler, HiCache or an encoder may still be using.
    from sglang.srt.disaggregation.role_switch.local.scheduler_hooks import (
        forget_receiver,
    )

    forget_receiver(scheduler)
    socket = getattr(scheduler, "_pd_snapshot_socket", None)
    context = getattr(scheduler, "_pd_snapshot_context", None)
    scheduler._pd_snapshot_socket = scheduler._pd_snapshot_context = None
    for resource, release in (
        (socket, lambda value: value.close(linger=0)),
        (context, lambda value: value.term()),
    ):
        if resource is not None:
            try:
                release(resource)
            except Exception:
                scheduler._pd_resource_cleanup_failed = True
                logger.exception("Local snapshot resource shutdown failed")


def release_resources(original, scheduler):
    """Shutdown, not a flip, releases both managers and their registrations."""
    try:
        cleanup_resources(scheduler)
    finally:
        result = original(scheduler)
    return result


def prepare_startup(scheduler):
    """Build D and its graph once before the scheduler begins accepting work."""
    from sglang.srt.disaggregation.role_switch.local.engine import handle_pd_role_switch
    from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchReq

    config = get_disagg().pd_role_switch_controller_config
    headroom = config.decode_cuda_graph_memory_gb if config is not None else 0
    try:
        for role in ("decode", "prefill"):
            result = handle_pd_role_switch(
                scheduler,
                LocalRoleSwitchReq(
                    new_role=role,
                    decode_cuda_graph_memory_gb=headroom,
                ),
            )
            if not result.success:
                raise RuntimeError(
                    f"Local role startup preparation failed: {result.message}"
                )
        from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
            decode_graphs_ready,
        )

        if not decode_graphs_ready(scheduler):
            raise RuntimeError("Local role startup did not capture decode CUDA graphs")
    except BaseException:
        cleanup_resources(scheduler)
        raise
    scheduler._event_loop_should_restart = False
    scheduler._pd_role_epoch = 0
    from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
        publish_local_snapshot,
    )

    publish_local_snapshot(scheduler, force=True)
    logger.info(
        "Local roles ready at startup; decode graphs retained: %s",
        scheduler.tp_worker.get_decode_cuda_graph_bs(),
    )
