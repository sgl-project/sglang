"""Opt-in control hooks for a trusted, local Engine with one scheduler rank."""

from __future__ import annotations

METHOD = "live_update_model_forward"


def register() -> None:
    """Installing the tool alone must leave ordinary engine launches unchanged."""
    from sglang.srt.environ import envs

    if "live_update" not in envs.SGLANG_REQUIRED_PLUGINS.get():
        return

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    scheduler = "sglang.srt.managers.scheduler.Scheduler"
    HookRegistry.register(scheduler + ".__init__", _initialize, HookType.AROUND)
    HookRegistry.register(scheduler + ".handle_rpc_request", _control, HookType.AROUND)


def _initialize(original, scheduler, *args, **kwargs):
    from sglang.srt.live_update.lifecycle import ProcessRole
    from sglang.srt.runtime_context import get_parallel

    from . import monitor
    from .forward import ForwardUpdater

    parallel = get_parallel()
    if (parallel.tp_size, parallel.pp_size, parallel.num_dp_ranks) != (1, 1, 1):
        raise ValueError("Model Forward trials require one local rank")
    monitor.arm("")
    monitor.bind_process(ProcessRole.RANK)
    try:
        original(scheduler, *args, **kwargs)
        scheduler.live_update = ForwardUpdater(scheduler)
    except BaseException:
        monitor.disarm()
        raise


def _control(original, scheduler, recv_req):
    if recv_req.method != METHOD:
        return original(scheduler, recv_req)

    import msgspec

    from sglang.srt.managers.io_struct import RpcReqOutput

    from .forward import ForwardEdit

    # A single synchronous scheduler turn keeps intake closed through recapture.
    try:
        request = msgspec.json.decode(recv_req.parameters["edit"], type=ForwardEdit)
        reply = scheduler.live_update.execute(request)
        return RpcReqOutput(success=True, message=msgspec.json.encode(reply).decode())
    except Exception as exc:  # noqa: BLE001 - RPC errors go to the driver. SystemExit must escape.
        return RpcReqOutput(success=False, message=str(exc))
