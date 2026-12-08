"""Connect the native api.v1 listener to this replica's running encoder."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from contextvars import copy_context
from functools import partial

logger = logging.getLogger(__name__)


@asynccontextmanager
async def serve_encoder_grpc(address, encode):
    from sglang.srt.disaggregation.encoder import create_part_req_id
    from sglang.srt.rust_extensions.loader import load_rust_extension

    loop = asyncio.get_running_loop()
    tasks = set()
    closing = False

    async def dispatch(rid, modality, sources, count, index, completion):
        try:
            # Same in-process handler as /encode, including DP dispatch, transfer
            # and its error classification. No additional HTTP call or GPU worker.
            response = await encode(
                {
                    "req_id": create_part_req_id(rid, index),
                    "modality": modality,
                    "mm_items": sources,
                    "num_parts": count,
                    "part_idx": index,
                }
            )
            message = ""
            if response.status_code != 200:
                message = json.loads(response.body)["message"]
            completion.finish(response.status_code, message)
        except asyncio.CancelledError:
            completion.finish(503, "encoder is stopping")
            raise
        except Exception:
            logger.exception("Native encode failed for %s", rid)
            completion.finish(500, "encoder request failed")

    def schedule(rid, modality, sources, count, index, completion):
        if closing:
            completion.finish(503, "encoder is stopping")
            return
        # A disconnected caller does not cancel an active TP collective.
        task = loop.create_task(
            dispatch(rid, modality, sources, count, index, completion)
        )
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    extension = load_rust_extension("sglang.srt.rust_extensions._server")
    submit = partial(loop.call_soon_threadsafe, schedule, context=copy_context())
    listener = extension.EncoderGrpcListener(address, submit)
    try:
        yield listener.port
    finally:
        closing = True
        listener.close()
        # Drain submitted work before stopping the encoder. The backend owns
        # its collective and transfer timeouts, just as it does for HTTP.
        await asyncio.gather(*tasks, return_exceptions=True)
