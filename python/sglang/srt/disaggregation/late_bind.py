"""PD prefill late binding: let the router choose the decode engine when the
prefill completes instead of when it is dispatched.

A router that routes the decode leg once the prefill engine's generate call
returns (Dynamo's SGLang prefill handler, for example) binds the decode engine
at prefill dispatch, before the prefill has run. With ``SGLANG_ENABLE_PD_LATE_BIND=1``
on a PD prefill server that prefills before bootstrap
(``--optimistic-prefill-attempts >= 1``):

* ``Engine.async_generate(stream=True)`` returns only once the scheduler has
  streamed a first ("bind") chunk for the request, so the decode engine is
  chosen against the decode load at that moment. A caller that streams from
  ``TokenizerManager.generate_request`` directly (Dynamo's native ``/generate``
  handler, for example) gets the same hold from ``maybe_hold_until_bind``;
* the scheduler streams the bind chunk once the request cannot progress without
  a decode peer: its prefill is done and its KV is parked, or it waits in the
  bootstrap queue and may not prefill before bootstrap. So no request waits for
  a bootstrap that only its own bind chunk would start;
* parked KV whose decode peer arrives while a forward runs is sent from a side
  stream, so the send does not queue behind that forward.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg


def late_binds() -> bool:
    """Whether this server late-binds, from the resolved server args.

    The engine and the scheduler both read this, so a request the engine holds
    always gets its bind chunk.
    """
    if not envs.SGLANG_ENABLE_PD_LATE_BIND.get():
        return False
    disagg = get_disagg()
    # Without optimistic prefill a request runs only after its bootstrap, which
    # would wait for the bind chunk: late binding stays off.
    return (
        disagg.disaggregation_mode == "prefill"
        and disagg.optimistic_prefill_attempts > 0
    )


def engine_waits_for_bind(obj: Any) -> bool:
    """Whether the stream of ``obj`` is held until its bind chunk."""
    if not late_binds():
        return False
    room, host = obj.bootstrap_room, obj.bootstrap_host
    # A batch, or a request without a real decode peer, has no decode leg to bind.
    if room is None or isinstance(room, list):
        return False
    return not (host is None or isinstance(host, list) or host == FAKE_BOOTSTRAP_HOST)


async def hold_until_first_output(generator: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Pull the first item, then return a stream that yields it first."""
    try:
        first = await generator.__anext__()
    except StopAsyncIteration:
        return generator

    async def _replay():
        yield first
        async for item in generator:
            yield item

    return _replay()


async def maybe_hold_until_bind(
    obj: Any, generator: AsyncIterator[Any]
) -> AsyncIterator[Any]:
    """Return the stream of ``obj`` once its bind chunk arrived, if it late-binds.

    For callers that route the decode leg when this returns. ``generator`` is
    the stream of ``TokenizerManager.generate_request(obj, ...)``.
    """
    if engine_waits_for_bind(obj):
        return await hold_until_first_output(generator)
    return generator
