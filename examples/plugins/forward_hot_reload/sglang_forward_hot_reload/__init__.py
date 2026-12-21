"""Plugin-first hot forward reload for SGLang (no modifications to Core).

Only control RPCs for trusted, local kernel-evaluation jobs are intercepted.
Normal scheduler RPCs are forwarded without modification. The engine process,
model weights, and KV allocators remain alive while decode graphs are recaptured.

Install alongside the original ``forward_hot_reload.py`` and
``process_state_guard.py`` from the ``forward-hot-reload-plugin`` branch.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

ENABLE_ENV = "SGLANG_FORWARD_HOT_RELOAD"
BUSY_REFUSAL = "the engine is serving requests"
BUSY_WAIT_S = 10.0
# Namespace our control RPCs to avoid collisions with built-in weight-update RPCs.
RPC_METHOD_TO_HANDLER = {
    "plugin_forward_hot_reload": "hot_reload_forward",
    "plugin_restore_forward": "restore_forward",
    "plugin_set_recapture_shapes": "set_recapture_shapes",
}
RPCS = tuple(RPC_METHOD_TO_HANDLER)
HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"

logger = logging.getLogger(__name__)
_registered = False


def register() -> None:
    """SGLang ``sglang.srt.plugins`` entry point, called before serving.

    Use SGLang's first-class HookRegistry rather than monkey-patching a
    Scheduler attribute. The hook is only on *control RPC dispatch*, never on
    the hot request/forward/scheduling path.
    """
    global _registered
    if os.environ.get(ENABLE_ENV) != "1" or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(HOOK_TARGET, _rpc_hook, HookType.AROUND)
    _registered = True


def _rpc_hook(original, scheduler, recv_req):
    """Handle namespaced plugin methods, delegate all other RPCs to Core.

    Mirror the upstream ``Scheduler.handle_rpc_request`` contract:
    error aggregation uses the same control collective and the result is a
    ``RpcReqOutput``. Do not catch BaseException: fail-stop on an unrecoverable
    graph/rollback failure is intentional.
    """
    handler_name = RPC_METHOD_TO_HANDLER.get(recv_req.method)
    if handler_name is None:
        return original(scheduler, recv_req)

    # Import lazily: registration is early and must not import Scheduler or
    # ModelRunner while SGLang is still loading its worker modules.
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import RpcReqOutput

    from . import forward_hot_reload

    error = None
    try:
        getattr(forward_hot_reload, handler_name)(
            scheduler, **(recv_req.parameters or {})
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.error("Hot reload plugin RPC %s failed: %s", recv_req.method, error)

    # Every participating scheduler must enter this collective, even if one
    # failed. This mirrors Core's own handle_rpc_request implementation.
    errors = scheduler_module.control_request_all_gather_object(error)
    errors = [e for e in dict.fromkeys(errors) if e is not None]
    return RpcReqOutput(success=not errors, message="; ".join(errors))


def _call(engine, method: str, **kwargs) -> dict:
    """Call the plugin control RPC and collect the result written by rank 0.

    The rank-local result file is necessary because Engine.collective_rpc()
    returns only success/failure, not the inner handler's result payload.
    TP ranks must see the same status directory (tested on a single node).

    A refusal while serving, from a preflight that changes nothing, is retried
    for up to BUSY_WAIT_S: a request that has just returned counts as running.
    """
    deadline = time.monotonic() + BUSY_WAIT_S
    delay = 0.05
    while True:
        with tempfile.TemporaryDirectory(prefix="sglang-forward-hot-reload-") as status:
            try:
                engine.collective_rpc(method, status_dir=status, **kwargs)
            except RuntimeError as exc:
                if BUSY_REFUSAL not in str(exc) or time.monotonic() + delay > deadline:
                    raise
            else:
                return json.loads((Path(status) / "rank-0.json").read_text())
        time.sleep(delay)
        delay = min(2 * delay, 1.0)


def hot_reload_forward(
    engine,
    path: str,
    sha256: str | None = None,
    *,
    prefill_graphs: bool = False,
    eager_fallback: bool = False,
    build_timeout_s: float | None = None,
    candidate_buckets: list[int] | None = None,
) -> dict:
    """Activate a trusted candidate on an idle engine.

    Experimental prefill_graphs=True requires make_layer_forward(original)
    to update the nested body captured by FULL/BREAKABLE prefill backends, and
    an engine that captures them; it cannot be combined with ``eager_fallback``.

    ``build_timeout_s`` bounds loading the module and calling ``make_forward``
    on each rank (default 60 s, or ``SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S``).
    ``eager_fallback`` serves the original forward for an eager call the
    candidate raises on. ``candidate_buckets`` restricts target decode recapture
    to a strict sorted subset covering ``max_bs`` while keeping draft and
    auxiliary graphs immutable. The result's ``calls`` holds each rank's capture
    and eager calls of the candidate, and with prefill_graphs=True of its layer
    forward too.

    Forward implementation, TP validation, graph recapture, process-state guard,
    and rollback live in the plugin's ``forward_hot_reload.py`` module.
    """
    path = os.path.realpath(path)
    if sha256 is None:
        sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    kwargs = dict(
        path=path,
        sha256=sha256,
        prefill_graphs=prefill_graphs,
        eager_fallback=eager_fallback,
        build_timeout_s=build_timeout_s,
    )
    if candidate_buckets is not None:
        kwargs["candidate_buckets"] = _sizes_parameter(candidate_buckets)
    return _call(engine, "plugin_forward_hot_reload", **kwargs)


def restore_forward(engine) -> dict:
    """Restore original forward and recapture its graphs.

    Calls the candidate module's ``teardown()`` first when it defines one. The
    result's ``calls`` holds each rank's calls of the candidate while it served.
    """
    return _call(engine, "plugin_restore_forward")


def set_recapture_shapes(
    engine,
    decode_bs: list[int] | None = None,
    prefill_tokens: list[int] | None = None,
) -> dict:
    """Capture decode graphs only at ``decode_bs``, and prefill graphs only at
    ``prefill_tokens``, from now on.

    Each must be some of the sizes the engine launched with; the original
    forward is recaptured at them at once, and every later swap and restore
    uses them, which makes each faster. A batch replays the next larger
    captured size (or runs eager above the largest), and a prefill runs eager
    when that size is more than twice its token count, so the sizes should
    cover the batches being measured. ``None`` goes back to the launch
    configuration.
    The result's ``decode_bs`` and ``prefill_tokens`` are what the runners
    captured.
    """
    return _call(
        engine,
        "plugin_set_recapture_shapes",
        decode_bs=_sizes_parameter(decode_bs),
        prefill_tokens=_sizes_parameter(prefill_tokens),
    )


def _sizes_parameter(sizes) -> str | None:
    # RpcReqInput.parameters holds only scalars: the MessagePack IPC that
    # multimodal models use rejects a list there.
    return None if sizes is None else json.dumps([int(size) for size in sizes])
