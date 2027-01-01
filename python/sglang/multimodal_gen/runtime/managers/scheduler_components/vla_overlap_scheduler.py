# SPDX-License-Identifier: Apache-2.0
"""Two-stage overlap across consecutive batches of a VLA pipeline."""

from __future__ import annotations

import time
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.utils.device_errors import (
    is_unrecoverable_device_error,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.overlap import VLAGreenContext, batch_overlap

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler

logger = init_logger(__name__)


def _raise_if_fatal_device_error(exc: Exception) -> None:
    if is_unrecoverable_device_error(exc):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import _FatalDeviceError

        raise _FatalDeviceError("Unrecoverable VLA CUDA error") from exc


@contextmanager
def overlap_streams(device, first_stage_sms):
    with torch.cuda.device(device):
        first = VLAGreenContext(first_stage_sms)
        second = torch.cuda.Stream(priority=-1)
        try:
            yield first, second
        finally:
            second.synchronize()
            first.stream.synchronize()


class VLAOverlapScheduler:
    """Keep the scheduler's batching and reply paths. Models choose the handoff."""

    @classmethod
    def create(cls, scheduler, local_rank, gpus_per_replica, **kwargs):
        from sglang.multimodal_gen.runtime.platforms import current_platform

        args = scheduler.server_args
        if (
            not current_platform.is_cuda()
            or gpus_per_replica != 1
            or args.stage_role
            or args.disagg_role != RoleType.MONOLITHIC
        ):
            raise ValueError("VLA overlap requires one CUDA GPU per monolithic replica")
        return cls(scheduler, local_rank, **kwargs)

    def __init__(
        self,
        scheduler: Scheduler,
        local_rank: int,
        *,
        can_overlap: Callable[[Req], bool],
        finish: Callable[[Req, OutputBatch], None],
        first_stage_sms: dict[tuple[str, int], int] | None = None,
    ):
        self.scheduler = scheduler
        self.can_overlap = can_overlap
        self.finish = finish
        self._inflight: deque[Future] = deque()
        with ExitStack() as resources:
            self.first, self.second_stream = resources.enter_context(
                overlap_streams(local_rank, first_stage_sms)
            )
            self._executor = resources.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="sgl-vla-finalize")
            )
            # The ready pipe may close after construction but before the loop starts.
            self.close = weakref.finalize(self, resources.pop_all().close)

    def run_loop(self) -> None:
        try:
            self.scheduler._monolithic_event_loop()
        except Exception as exc:
            _raise_if_fatal_device_error(exc)
            self.close()
            raise
        # Fatal device errors derive from SystemExit and must reach the worker's
        # os._exit without synchronizing streams on the broken device.
        self.close()

    def next_batch(self):
        # A single finalizer completes batches in order. Surface any device
        # failure on the scheduler thread before admitting another batch.
        while self._inflight and self._inflight[0].done():
            self._inflight.popleft().result()
        if len(self._inflight) >= 2:
            return None
        return self.scheduler.get_next_batch_to_run()

    def wait_for_completion(self) -> bool:
        """Poll pending replies briefly so the scheduler keeps accepting requests."""
        if not self._inflight:
            return False
        wait([self._inflight[0]], timeout=0.001)
        return True

    def drain(self) -> None:
        while self._inflight:
            self._inflight.popleft().result()

    def try_dispatch(self, items) -> bool:
        if all(
            isinstance(req, Req)
            and not req.is_warmup
            and not (req.extra or {}).get("server_internal_prewarm")
            and not req.realtime_session_id
            and req.session is None
            and req.num_outputs_per_prompt == 1
            and not req.cancellable
            and req.perf_dump_path is None
            and self.can_overlap(req)
            for _, req in items
        ):
            self._dispatch(items)
            return True
        # Drain before controls and warmup return to the ordinary worker stream.
        self.drain()
        current_stream = torch.cuda.current_stream()
        current_stream.wait_stream(self.first.stream)
        current_stream.wait_stream(self.second_stream)
        return False

    def _dispatch(self, items) -> None:
        start = time.monotonic()
        self.first.stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(self.first.stream),
            batch_overlap(self.second_stream, self.first) as overlap,
        ):
            outputs = self._dispatch_outputs(items)

        # Also cover work before a failed handoff, or after the last group.
        self.second_stream.wait_stream(self.first.stream)
        done = self.second_stream.record_event()
        self._inflight.append(
            self._executor.submit(self._finalize, items, outputs, done, start, overlap)
        )

    def _dispatch_outputs(self, items) -> list[OutputBatch]:
        try:
            result = self.scheduler._dispatch_items(items)
            outputs = result if isinstance(result, list) else [result]
            if len(outputs) != len(items) or not all(
                isinstance(o, OutputBatch) for o in outputs
            ):
                raise RuntimeError("VLA dispatch did not return one result per request")
            return outputs
        except Exception as exc:
            _raise_if_fatal_device_error(exc)
            logger.exception("VLA dispatch failed")
            return [OutputBatch(error=str(exc)) for _ in items]

    def _finalize(self, items, outputs, done, start, overlap) -> None:
        # The future owns the batch and any inputs retained by the model.
        try:
            done.synchronize()
        except Exception as exc:
            _raise_if_fatal_device_error(exc)
            logger.exception("VLA stream failed")
            outputs = [OutputBatch(error=str(exc)) for _ in items]
        for item, output in zip(items, outputs, strict=True):
            try:
                if output.error is None:
                    self.finish(item[1], output)
                    if output.metrics is not None:
                        output.metrics.total_duration_ms = (
                            time.monotonic() - start
                        ) * 1000
            except Exception as exc:
                _raise_if_fatal_device_error(exc)
                logger.exception("VLA output materialization failed")
                output = OutputBatch(error=str(exc))
            try:
                self.scheduler._return_item_result(item, output)
            except Exception:
                logger.exception("Failed to return VLA output")
