"""PD prefill late binding: let the router choose the decode engine when the
prefill completes instead of when it is dispatched.

A router that routes the decode leg once the prefill engine's generate call
returns (Dynamo's SGLang prefill handler, for example) binds the decode engine
at prefill dispatch, before the prefill has run. With ``SGLANG_PD_LATE_BIND=1``
on a PD prefill server that prefills before bootstrap
(``--optimistic-prefill-attempts >= 1``):

* ``Engine.async_generate(stream=True)`` returns only once the scheduler has
  streamed a first ("bind") chunk for the request, so the decode engine is
  chosen against the decode load at that moment;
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


def _late_binds(*, disaggregation_mode: str, optimistic_prefill_attempts: int) -> bool:
    # Without optimistic prefill a request runs only after its bootstrap, which
    # would wait for the bind chunk: late binding stays off.
    return disaggregation_mode == "prefill" and optimistic_prefill_attempts > 0


def scheduler_late_binds() -> bool:
    if not envs.SGLANG_PD_LATE_BIND.get():
        return False
    disagg = get_disagg()
    return _late_binds(
        disaggregation_mode=disagg.disaggregation_mode,
        optimistic_prefill_attempts=disagg.optimistic_prefill_attempts,
    )


def engine_waits_for_bind(*, server_args: Any, obj: Any) -> bool:
    """Whether ``async_generate`` holds the stream of ``obj`` until its bind chunk."""
    if not envs.SGLANG_PD_LATE_BIND.get() or not _late_binds(
        disaggregation_mode=server_args.disaggregation_mode,
        optimistic_prefill_attempts=server_args.optimistic_prefill_attempts,
    ):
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
