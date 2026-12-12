"""Tokenizer fencing and local IPC dispatcher extensions."""

from functools import partial

from sglang.srt.disaggregation.role_switch.local.io import (
    LocalRoleAbortOutput,
    LocalRoleControlOutput,
    LocalRoleSnapshotOutput,
    LocalRoleSwitchOutput,
    LocalRoleSwitchReq,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_controller import (
    fence_local_dispatch,
    local_control,
    serialize_local_switch,
)
from sglang.srt.utils.common import TypeBasedDispatcher


def aborts(manager, reply):
    for abort in reply.aborts:
        manager._dispatch_to_scheduler(abort)


def communicators(original, manager):
    result = original(manager)
    fan_out(None, manager, 1)
    manager._result_dispatcher += TypeBasedDispatcher(
        [
            (LocalRoleSwitchOutput, manager.pd_role_switch_communicator.handle_recv),
            (
                LocalRoleSnapshotOutput,
                lambda reply: local_control(manager).handle_snapshot(reply),
            ),
            (
                LocalRoleControlOutput,
                lambda reply: local_control(manager).handle_control_reply(reply),
            ),
            (LocalRoleAbortOutput, partial(aborts, manager)),
        ]
    )
    return result


def fan_out(original, manager, worker_count, **kwargs):
    from sglang.srt.managers.tokenizer_control_mixin import _COMMUNICATOR_SPECS

    for spec in _COMMUNICATOR_SPECS:
        getattr(manager, spec[0] + "_communicator").set_fan_out(1)


async def switch(original, manager, obj, request=None):
    if not isinstance(obj, LocalRoleSwitchReq):
        obj = LocalRoleSwitchReq(
            new_role=obj.new_role,
            decode_cuda_graph_bs=obj.decode_cuda_graph_bs,
            decode_cuda_graph_memory_gb=obj.decode_cuda_graph_memory_gb,
            prepare_only=obj.prepare_only,
        )
    return await serialize_local_switch(original)(manager, obj, request)


async def dispatch(original, manager, *args, **kwargs):
    return await fence_local_dispatch(original)(manager, *args, **kwargs)


def tokenized(original, manager, obj, *args, **kwargs):
    room = obj.bootstrap_room
    if room is None:
        obj.bootstrap_room = manager.fake_bootstrap_room_counter
        manager.fake_bootstrap_room_counter += 1
    try:
        return original(manager, obj, *args, **kwargs)
    finally:
        obj.bootstrap_room = room


def loop(original, manager):
    result = original(manager)
    controller = local_control(manager)
    if controller.config is not None and not getattr(
        manager, "_local_controller_task", None
    ):
        task = manager.event_loop.create_task(controller.run())
        manager._local_controller_task = task
        manager.asyncio_tasks.add(task)
    return result


def healthy(original, manager):
    controller = getattr(manager, "role_switch_controller", None)
    return original(manager) and not (controller is not None and controller.unhealthy)


async def internal(original, manager):
    from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
        advertisement,
    )

    states = await original(manager)
    controller = getattr(manager, "role_switch_controller", None)
    for state in states:
        state["role_switch"] = advertisement()
        if controller is not None:
            state["role_switch_controller"] = controller.status()
    return states
