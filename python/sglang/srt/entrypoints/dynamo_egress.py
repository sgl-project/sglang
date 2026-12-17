"""Push egress with early close for an SGLang engine served by a Dynamo worker.

Dynamo's pull bridge ends a response only when the worker's Python generator has returned. After the chunk that
carries finish_reason, that still takes the handler's teardown (stream reader task, cancellation monitor cancel and
gather) and one more cross-thread pull, about 0.6 ms at batch 1 before the client sees the end of the response.

With DYN_SGLANG_PUSH_EGRESS=1, the endpoint wrapper of `dynamo.sglang.drain.WorkerDrain.wrap` gains a
`response_sender` parameter, so Dynamo's Rust binding drives it on its push path (`PythonPushEngine`, as the TRT-LLM
worker does). With DYN_SGLANG_PUSH_EARLY_CLOSE=1 as well, a single-choice response is closed right after the chunk
that carries finish_reason (it also carries the last tokens and the usage); the generator is still drained for its
cleanup and sends nothing more. Transport only: the same objects in the same order. Nothing reads output length.
Unset keys, or a process without Dynamo, leave everything unchanged.
"""

import logging
import os
import sys
from collections.abc import Mapping
from contextlib import aclosing
from functools import wraps

logger = logging.getLogger(__name__)


async def _drive_push_egress(stream, response_sender, early_close=False):
    closed = False
    async with aclosing(stream) as s:
        async for response in s:
            if closed:
                continue
            response_sender.send(response)
            if (
                early_close
                and isinstance(response, Mapping)
                and response.get("finish_reason")
                and not response.get("index")
            ):
                response_sender.close()
                closed = True
    if not closed:
        response_sender.close()
    if False:  # makes this an async generator, which the Rust driver requires
        yield


def _single_choice(request) -> bool:
    if not isinstance(request, Mapping):
        return False
    opts = request.get("sampling_options")
    n = (opts.get("n") if isinstance(opts, Mapping) else None) or request.get("n") or 1
    return n == 1


def _push_egress_capable(func, early):
    # Rust selects push egress when "response_sender" is in inspect.signature(handler);
    # __wrapped__ is dropped so the signature probe sees this function, not the handler.
    logged = []

    @wraps(func)
    def dispatch(request, context=None, response_sender=None):
        stream = func(request) if context is None else func(request, context=context)
        if response_sender is None:  # in-process and health-check calls stay on the pull path
            return stream
        if not logged:
            logged.append(True)
            logger.info(
                "push egress active for %s (early close %s)",
                getattr(func, "__qualname__", func),
                early,
            )
        return _drive_push_egress(stream, response_sender, early and _single_choice(request))

    del dispatch.__wrapped__
    return dispatch


def maybe_install_dynamo_push_egress() -> None:
    if os.environ.get("DYN_SGLANG_PUSH_EGRESS") != "1":
        return
    drain = sys.modules.get("dynamo.sglang.drain")
    worker_drain = getattr(drain, "WorkerDrain", None)
    # Skip outside Dynamo, and when Dynamo's own drain already reads the key.
    if worker_drain is None or hasattr(drain, "_push_egress_capable"):
        return
    wrap = worker_drain.wrap
    if getattr(wrap, "_sglang_push_egress", False):
        return
    early = os.environ.get("DYN_SGLANG_PUSH_EARLY_CLOSE") == "1"

    @wraps(wrap)
    def push_wrap(self, handler):
        return _push_egress_capable(wrap(self, handler), early)

    push_wrap._sglang_push_egress = True
    worker_drain.wrap = push_wrap
    logger.info("Dynamo push egress installed on WorkerDrain.wrap (early close %s)", early)
