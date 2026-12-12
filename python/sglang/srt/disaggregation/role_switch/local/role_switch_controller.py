"""Local facade for the engine-internal role coordinator."""

import functools

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    fixed_dsv4_capabilities,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    RoleSwitchControllerConfig as RoleSwitchControllerConfig,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    RoleSwitchCoordinator,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    choose_target as choose_target,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_coordinator import (
    parse_controller_config as parse_controller_config,
)


class RoleSwitchController(RoleSwitchCoordinator):
    """Local v1 adapter; the coordinator itself does not select a model/layout."""

    def __init__(
        self, manager, config=None, *, initial_role="prefill", capabilities=None
    ):
        super().__init__(
            manager,
            config,
            initial_role=initial_role,
            capabilities=capabilities or fixed_dsv4_capabilities(),
        )


def local_control(manager):
    controller = getattr(manager, "role_switch_controller", None)
    if controller is None:
        from sglang.srt.runtime_context import get_context, get_disagg

        args = get_context().server_args
        controller = RoleSwitchController(
            manager,
            get_disagg().pd_role_switch_controller_config,
            initial_role=get_disagg().disaggregation_mode,
            capabilities=fixed_dsv4_capabilities(
                tp_size=args.tp_size, pp_size=args.pp_size, ep_size=args.ep_size
            ),
        )
        manager.role_switch_controller = controller
    return controller


def fence_local_dispatch(func):
    @functools.wraps(func)
    async def wrapped(self, *args, **kwargs):
        from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
            local_role_switch_enabled,
        )

        if not local_role_switch_enabled():
            return await func(self, *args, **kwargs)
        controller = local_control(self)
        async with controller.dispatch_lock:
            if controller.unhealthy:
                raise RuntimeError(
                    controller.last_error or "local role switch unhealthy"
                )
            return await func(self, *args, **kwargs)

    return wrapped


def serialize_local_switch(func):
    @functools.wraps(func)
    async def wrapped(self, obj, request=None):
        from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
            local_role_switch_enabled,
        )

        if not local_role_switch_enabled():
            return await func(self, obj, request)
        self.auto_create_handle_loop()
        return await local_control(self).switch(func, obj, request)

    return wrapped
