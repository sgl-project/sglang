"""Carry-aware diagnostics and all-rank pre-mutation weight-update guards."""

from sglang.srt.disaggregation.role_switch.local.request_list import LocalListKind


def state(original, controller, result):
    original(controller, result)
    from sglang.srt.disaggregation.role_switch.local.role_switch_agent import (
        RoleSwitchAgent,
    )
    from sglang.srt.disaggregation.role_switch.local.role_switch_pending import snapshot

    result["role_switch_queues"] = snapshot(controller.scheduler)
    result["role_switch"] = RoleSwitchAgent(controller.scheduler).describe()


def idle_owners(original, checker):
    lists = checker.get_request_lists()
    return (
        tuple(original(checker))
        + tuple(lists.get(LocalListKind.CARRY, ()))
        + tuple(lists.get(LocalListKind.PAUSED_DECODE, ()))
    )


def update(output_type):
    def guarded(original, manager, req):
        from sglang.srt.distributed.communication_op import (
            control_request_all_gather_object,
        )

        idle = manager.is_fully_idle(
            ignore_waiting=manager.scheduler is not None
            and manager.scheduler.pause_state.paused
        )
        if not all(control_request_all_gather_object(idle)):
            from sglang.srt.managers import io_struct

            cls = getattr(io_struct, output_type)
            kwargs = dict(
                success=False,
                message="Local requests still hold KV; drain before updating weights.",
            )
            if output_type == "UpdateWeightFromDiskReqOutput":
                kwargs["num_paused_requests"] = 0
            return cls(**kwargs)
        return original(manager, req)

    return guarded
