"""Receives per-step progress and latent previews from the schedulers and
updates VIDEO_STORE."""

import json
import os
from contextlib import suppress

import zmq
import zmq.asyncio

from sglang.multimodal_gen.runtime.entrypoints.openai.stores import VIDEO_STORE
from sglang.multimodal_gen.runtime.managers.progress_reporter import PREVIEW_MESSAGE
from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
    split_output_request_id,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class VideoProgressTracker:
    def __init__(self) -> None:
        # job id -> completed fraction of each output
        self._jobs: dict[str, list[float]] = {}

    def register(self, job_id: str, num_outputs: int) -> None:
        self._jobs[job_id] = [0.0] * num_outputs

    def unregister(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    def _locate(self, request_id: str) -> tuple[str, range | list[int]] | None:
        """The video job of a request and the outputs it computes."""
        if not isinstance(request_id, str):
            return None
        if request_id in self._jobs:
            return request_id, range(len(self._jobs[request_id]))
        # a job with n outputs may run as n requests, see expand_request_outputs
        output = split_output_request_id(request_id)
        if output is None or output[0] not in self._jobs:
            return None
        job_id, index = output
        if index >= len(self._jobs[job_id]):
            return None
        return job_id, [index]

    def locate_output(
        self, request_id: str, output_index: int
    ) -> tuple[str, int] | None:
        """(job_id, output index) of output ``output_index`` of a request."""
        located = self._locate(request_id)
        if (
            located is None
            or type(output_index) is not int
            or not 0 <= output_index < len(located[1])
        ):
            return None
        return located[0], located[1][output_index]

    def update(
        self, request_id: str, completed: float, total: int
    ) -> tuple[str, int] | None:
        """Record progress of a request; return (job_id, percent), or None if it is not a video job."""
        located = self._locate(request_id)
        if located is None:
            return None
        job_id, indices = located
        fractions = self._jobs[job_id]
        if total > 0:
            for i in indices:
                fractions[i] = max(fractions[i], min(completed, total) / total)
        return job_id, int(100 * sum(fractions) / len(fractions))


VIDEO_PROGRESS = VideoProgressTracker()


async def apply_progress(job_id: str, progress: int) -> None:
    """Mark a queued/running job in_progress; progress only increases and is capped at 99."""
    await VIDEO_STORE.record_scheduler_progress(job_id, progress)


async def apply_preview(header: dict, payload: bytes) -> None:
    """Keep the latest preview of a running job's output."""
    if not isinstance(header, dict):
        raise ValueError("Invalid preview header")
    request_id = header.get("request_id")
    output_index = header.get("output_index")
    step = header.get("step")
    total = header.get("total")
    mime = header.get("mime")
    if (
        not isinstance(request_id, str)
        or type(output_index) is not int
        or output_index < 0
        or type(step) is not int
        or step < 0
        or type(total) is not int
        or total <= 0
        or not isinstance(mime, str)
    ):
        raise ValueError("Invalid preview header")
    located = VIDEO_PROGRESS.locate_output(request_id, output_index)
    if located is None:
        return
    await VIDEO_STORE.record_scheduler_preview(
        located[0],
        located[1],
        step=step,
        total=total,
        mime=mime,
        payload=payload,
    )


async def run_progress_listener(endpoint: str) -> None:
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PULL)
    try:
        socket.bind(endpoint)
    except zmq.ZMQError as e:
        logger.warning(
            "Failed to bind progress endpoint %s, progress updates disabled: %s",
            endpoint,
            e,
        )
        context.destroy(linger=0)
        return
    try:
        while True:
            try:
                frames = await socket.recv_multipart()
                if frames[0] == PREVIEW_MESSAGE and len(frames) == 3:
                    await apply_preview(json.loads(frames[1]), frames[2])
                    continue
                request_id, completed, total = json.loads(frames[0])
                if (
                    not isinstance(request_id, str)
                    or type(completed) not in (int, float)
                    or type(total) is not int
                    or not 0 <= completed <= total
                ):
                    raise ValueError("invalid progress message")
                result = VIDEO_PROGRESS.update(
                    request_id=request_id, completed=completed, total=total
                )
                if result is not None:
                    await apply_progress(job_id=result[0], progress=result[1])
            except (TypeError, ValueError, OverflowError, KeyError) as e:
                logger.warning("Failed to apply progress update: %s", e)
    finally:
        context.destroy(linger=0)
        with suppress(FileNotFoundError):
            os.unlink(endpoint.removeprefix("ipc://"))
