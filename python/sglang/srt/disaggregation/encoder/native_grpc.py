"""Connect the native api.v1 listener to this replica's running encoder."""

import asyncio
import logging
from contextlib import asynccontextmanager
from contextvars import copy_context
from functools import partial

from sglang.srt.disaggregation.encoder import create_part_req_id

logger = logging.getLogger(__name__)


def load_encoder_grpc_listener():
    from sglang.srt.rust_extensions.loader import load_rust_extension

    return load_rust_extension("sglang.srt.rust_extensions._server").EncoderGrpcListener


@asynccontextmanager
async def serve_encoder_grpc(address, encode, listener_cls):
    loop = asyncio.get_running_loop()
    tasks = set()
    closing = False

    async def dispatch(part, completion):
        rid = part.rid
        try:
            result = await encode(
                {
                    "req_id": create_part_req_id(rid, part.part_idx),
                    "modality": part.modality,
                    "num_parts": part.num_parts,
                    "part_idx": part.part_idx,
                },
                take_sources=part.take_sources,
            )
            completion.finish(result.status_code, result.error or "")
        except asyncio.CancelledError:
            completion.finish(503, "encoder is stopping")
            raise
        except Exception:
            logger.exception("Native encode failed for %s", rid)
            completion.finish(500, "encoder request failed")

    def schedule(part, completion):
        if closing:
            completion.finish(503, "encoder is stopping")
            return
        # A disconnected caller does not cancel an active TP collective.
        task = loop.create_task(dispatch(part, completion))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    submit = partial(loop.call_soon_threadsafe, schedule, context=copy_context())
    listener = listener_cls(address, submit)
    try:
        yield listener.port
    finally:
        closing = True
        try:
            # Tonic drains its replies while the Python loop finishes the work.
            await asyncio.to_thread(listener.close)
        finally:
            # Disconnected callers leave their collectives running. Drain those
            # too before the encoder runtime stops.
            await asyncio.gather(*tasks, return_exceptions=True)
