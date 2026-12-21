"""Opt-in zero-recapture live CUDA graph Triton kernel hotpatching plugin.

Disabled by default with zero runtime overhead. Set
``SGLANG_LIVE_GRAPH_HOTPATCH=1`` (or ``RSI_LIVE_HOTPATCH=1``) in the engine
environment to register the scheduler control-RPC hook and retain CUDA graph
handles for in-place ``cuGraphExecKernelNodeSetParams`` hotpatching.
"""

from __future__ import annotations

import logging
import os

from . import live_hotpatch

ENABLE_ENV = "SGLANG_LIVE_GRAPH_HOTPATCH"
LEGACY_ENABLE_ENV = "RSI_LIVE_HOTPATCH"
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"

RPC_METHODS = frozenset(
    (
        "plugin_hotpatch_discover",
        "plugin_hotpatch_inspect",
        "plugin_hotpatch_apply",
        "plugin_hotpatch_bench",
        "plugin_hotpatch_rollback",
    )
)

logger = logging.getLogger(__name__)
_registered = False


def is_enabled() -> bool:
    return (
        os.environ.get(ENABLE_ENV) == "1"
        or os.environ.get(LEGACY_ENABLE_ENV) == "1"
    )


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
