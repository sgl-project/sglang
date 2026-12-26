"""Plugin-first hot forward reload for SGLang (no modifications to Core).

Only control RPCs for trusted, local kernel-evaluation jobs are intercepted.
Normal scheduler RPCs are forwarded without modification. The engine process,
model weights, and KV allocators remain alive while decode graphs are recaptured.

All three helpers take an Engine or a local HotReloadClient.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import TIMEOUT_MAX

ENABLE_ENV = "SGLANG_FORWARD_HOT_RELOAD"
SOCKET_ENV = "SGLANG_FORWARD_HOT_RELOAD_SOCKET"
DEFAULT_TIMEOUT_S = 600.0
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
    """Hook control RPC dispatch and optional HTTP server initialization."""
    global _registered
    if os.environ.get(ENABLE_ENV) != "1" or _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(HOOK_TARGET, _rpc_hook, HookType.AROUND)
    if os.environ.get(SOCKET_ENV):
        from .server_bridge import _on_global_state

        HookRegistry.register(
            "sglang.srt.entrypoints.http_server.set_global_state",
            _on_global_state,
            HookType.AFTER,
            required=False,
        )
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


class HotReloadClient:
    """Local launch_server client with Engine.collective_rpc error semantics."""

    def __init__(self, socket_path, *, timeout_s=DEFAULT_TIMEOUT_S):
        if not 0 < timeout_s <= TIMEOUT_MAX:
            raise ValueError(f"timeout_s must be positive and at most {TIMEOUT_MAX} s")
        self._path = os.fspath(socket_path)
        self._timeout_s = timeout_s

    @classmethod
    def from_socket(cls, socket_path, *, timeout_s=DEFAULT_TIMEOUT_S):
        return cls(socket_path, timeout_s=timeout_s)

    def collective_rpc(self, method: str, **kwargs):
        request = json.dumps({"method": method, "parameters": kwargs})
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(self._timeout_s)
            sock.connect(self._path)
            sock.sendall(request.encode() + b"\n")
            with sock.makefile("rb") as stream:
                response = json.loads(stream.readline())
        if not response["success"]:
            message = response["message"]
            raise RuntimeError(f"collective_rpc {method!r} failed: {message}")


def _resume_after_error(resume):
    try:
        resume()
    except Exception as exc:
        logger.warning("Could not confirm generation resumed: %s", exc)


@contextmanager
def pause_retract(engine_or_url, *, admin_api_key=None):
    """Retract running requests for a swap and resume even if the swap fails."""
    if isinstance(engine_or_url, str):
        import httpx

        from sglang.srt.utils.auth import admin_auth_headers

        def post(endpoint, **body):
            httpx.post(
                f"{engine_or_url.rstrip('/')}/{endpoint}",
                json=body,
                headers=admin_auth_headers(admin_api_key),
                timeout=60,
            ).raise_for_status()

        pause = partial(post, "pause_generation", mode="retract")
        resume = partial(post, "continue_generation")
        # A lost reply can leave generation paused. A status rejection cannot
        # authorize us to release a pause held by another controller.
        ambiguous = (httpx.RequestError, OSError)
    else:
        from sglang.srt.managers.io_struct import (
            ContinueGenerationReqInput,
            PauseGenerationReqInput,
        )

        manager = engine_or_url.tokenizer_manager
        run = engine_or_url.loop.run_until_complete

        def pause():
            run(manager.pause_generation(PauseGenerationReqInput(mode="retract")))

        def resume():
            run(manager.continue_generation(ContinueGenerationReqInput()))

        # TokenizerManager sets is_pause before dispatch to the scheduler.
        ambiguous = (Exception,)

    try:
        pause()
    except ambiguous:
        _resume_after_error(resume)
        raise
    try:
        yield
    except BaseException:
        _resume_after_error(resume)
        raise
    else:
        resume()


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
) -> dict:
    """Activate a trusted candidate on an idle engine.

    Experimental prefill_graphs=True requires make_layer_forward(original)
    to update the nested body captured by FULL/BREAKABLE prefill backends, and
    an engine that captures them; it cannot be combined with ``eager_fallback``.

    ``build_timeout_s`` bounds loading the module and calling ``make_forward``
    on each rank (default 60 s, or ``SGLANG_FORWARD_HOT_RELOAD_BUILD_TIMEOUT_S``).
    ``eager_fallback`` serves the original forward for an eager call the
    candidate raises on. The result's ``calls`` holds each rank's capture and
    eager calls of the candidate, and with prefill_graphs=True of its layer
    forward too.

    Forward implementation, TP validation, graph recapture, process-state guard,
    and rollback live in the plugin's ``forward_hot_reload.py`` module.
    """
    path = os.path.realpath(path)
    if sha256 is None:
        sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _call(
        engine,
        "plugin_forward_hot_reload",
        path=path,
        sha256=sha256,
        prefill_graphs=prefill_graphs,
        eager_fallback=eager_fallback,
        build_timeout_s=build_timeout_s,
    )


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
