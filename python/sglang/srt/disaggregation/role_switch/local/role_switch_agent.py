"""Thin scheduler facade; no new process, socket, RPC or preflight contract."""

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    fixed_dsv4_capabilities,
)


class RoleSwitchAgent:
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def capabilities(self):
        return (
            getattr(self.scheduler, "_pd_role_capabilities", None)
            or fixed_dsv4_capabilities()
        )

    def snapshot(self):
        from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
            scheduler_status,
        )

        return scheduler_status(self.scheduler)

    def control(self, req):
        from sglang.srt.disaggregation.role_switch.local.role_switch_control import (
            handle_local_control,
        )

        return handle_local_control(self.scheduler, req)

    def execute(self, req):
        from sglang.srt.disaggregation.role_switch.local.engine import (
            handle_pd_role_switch,
        )

        return handle_pd_role_switch(self.scheduler, req)

    def describe(self):
        import msgspec

        result = msgspec.to_builtins(self.capabilities())
        result["role"] = self.scheduler.disaggregation_mode.value
        result["epoch"] = getattr(self.scheduler, "_pd_role_epoch", 0)
        result["snapshot_endpoint"] = getattr(
            self.scheduler, "_pd_snapshot_endpoint", None
        )
        result["control_request"] = "LocalRoleControlReq"
        return result
