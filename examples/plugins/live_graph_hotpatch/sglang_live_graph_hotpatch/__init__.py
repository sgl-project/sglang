"""Opt-in live CUDA graph Triton kernel hotpatching plugin."""

from __future__ import annotations

import os

from . import live_hotpatch

ENABLE_ENV = "SGLANG_LIVE_GRAPH_HOTPATCH"
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"

RPC_METHODS = frozenset(live_hotpatch.RPC_METHODS)

_registered = False


def is_enabled() -> bool:
    return os.environ.get(ENABLE_ENV) == "1"


def register() -> None:
    """SGLang ``sglang.srt.plugins`` entry point, called before serving."""
    global _registered
    if not is_enabled() or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    live_hotpatch.install_hooks()
    HookRegistry.register(HOOK_TARGET, _rpc_hook, HookType.AROUND)
    _registered = True


def _rpc_hook(original, scheduler, recv_req):
    if recv_req.method not in RPC_METHODS:
        return original(scheduler, recv_req)
    return live_hotpatch._rpc_hook(original, scheduler, recv_req)
