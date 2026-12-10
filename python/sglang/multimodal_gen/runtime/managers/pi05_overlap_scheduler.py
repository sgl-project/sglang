# SPDX-License-Identifier: Apache-2.0
"""Cross-batch Context/Action overlap for the Pi0.5 serving pipeline."""

from __future__ import annotations

import time
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen.runtime.managers.pi05_segment_scheduler import (
    release_pi05_segment_state,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.utils.device_errors import (
    is_unrecoverable_device_error,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler

logger = init_logger(__name__)


def _raise_if_fatal_device_error(exc: Exception) -> None:
    if is_unrecoverable_device_error(exc):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import _FatalDeviceError

        raise _FatalDeviceError("Unrecoverable Pi0.5 CUDA error") from exc


@contextmanager
def pi05_overlap_streams(device: torch.device | int):
    """Two full-device green contexts, with priority given to returning actions."""
    from cuda.bindings import driver as cu

    from sglang.srt.utils.cuda_vmm_utils import check_drv

    def call(func, *args):
        return check_drv(func(*args), func.__name__)

    with torch.cuda.device(device), ExitStack() as stack:
        dev = call(cu.cuDeviceGet, torch.cuda.current_device())
        resources = call(
            cu.cuDeviceGetDevResource, dev, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        )
        desc = call(cu.cuDevResourceGenerateDesc, [resources], 1)
        status, _, high = cu.cuCtxGetStreamPriorityRange()
        check_drv(status, "cuCtxGetStreamPriorityRange")
        streams = []
        for priority in (0, high):
            ctx = call(
                cu.cuGreenCtxCreate,
                desc,
                dev,
                cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
            )
            stack.callback(call, cu.cuGreenCtxDestroy, ctx)
            handle = call(
                cu.cuGreenCtxStreamCreate,
                ctx,
                cu.CUstream_flags.CU_STREAM_NON_BLOCKING,
                priority,
            )
            stack.callback(call, cu.cuStreamDestroy, handle)
            stream = torch.cuda.ExternalStream(int(handle), device=device)
            stack.callback(stream.synchronize)
            stream.wait_stream(torch.cuda.current_stream(device))
            streams.append(stream)
        yield tuple(streams)


class Pi05OverlapScheduler:
    def __init__(self, scheduler: Scheduler, local_rank: int):
        self.scheduler = scheduler
        with ExitStack() as resources:
            self.context_stream, self.action_stream = resources.enter_context(
                pi05_overlap_streams(local_rank)
            )
            if scheduler._finalize_executor is None:
                scheduler._finalize_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="sgl-diffusion-finalize"
                )
            if scheduler._async_output_save:
                # The async-save path owns its executor; its pending copies must
                # still finish before the overlap streams can be destroyed.
                resources.callback(wait, scheduler._inflight_finalizes)
            else:
                resources.callback(scheduler._finalize_executor.shutdown, wait=True)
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

    def try_dispatch(self, items) -> bool:
        if all(
            isinstance(req, Req)
            and "vla" in (req.extra or {})
            and not req.is_warmup
            and not req.extra.get("server_internal_prewarm")
            and not req.realtime_session_id
            and req.session is None
            and req.num_outputs_per_prompt == 1
            and not req.cancellable
            and req.perf_dump_path is None
            for _, req in items
        ):
            self._dispatch(items)
            return True
        # Drain before controls and warmup return to the ordinary worker stream.
        inflight = self.scheduler._inflight_finalizes
        while inflight:
            inflight.popleft().result()
        current_stream = torch.cuda.current_stream()
        current_stream.wait_stream(self.context_stream)
        current_stream.wait_stream(self.action_stream)
        return False

    def _dispatch(self, items) -> None:
        scheduler = self.scheduler
        scheduler._wait_for_finalize_slot()
        start = time.monotonic()
        self.context_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.context_stream):
            for _, req in items:
                req.extra["vla"]["action_stream"] = self.action_stream
            if scheduler.server_args.pipeline_config.enable_segmented_actions:
                completed = scheduler._run_pi05_segment(items, defer_state_cleanup=True)
                items, outputs = zip(*completed)
            else:
                outputs = self._dispatch_outputs(items)

        # Requests hold their Prefix K/V until all Action reads and D2H copies finish.
        done = self.action_stream.record_event()
        scheduler._inflight_finalizes.append(
            scheduler._finalize_executor.submit(
                self._return_actions, items, outputs, done, start
            )
        )

    def _dispatch_outputs(self, items) -> list[OutputBatch]:
        try:
            result = self.scheduler._dispatch_items(items)
            outputs = result if isinstance(result, list) else [result]
            if len(outputs) != len(items) or not all(
                isinstance(o, OutputBatch) for o in outputs
            ):
                raise RuntimeError(
                    "Pi0.5 dispatch did not return one result per request"
                )
            return outputs
        except Exception as exc:
            _raise_if_fatal_device_error(exc)
            logger.exception("Pi0.5 dispatch failed")
            return [OutputBatch(error=str(exc)) for _ in items]

    def _return_actions(self, items, outputs, done, start) -> None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_overlap import (
            finish_vla_action_output,
        )

        try:
            done.synchronize()
        except Exception as exc:
            _raise_if_fatal_device_error(exc)
            logger.exception("Pi0.5 Action stream failed")
            outputs = [OutputBatch(error=str(exc)) for _ in items]
        for item, output in zip(items, outputs, strict=True):
            try:
                if output.error is None:
                    finish_vla_action_output(item[1], output)
                    if output.metrics is not None:
                        output.metrics.total_duration_ms = (
                            time.monotonic() - start
                        ) * 1000
            except Exception as exc:
                _raise_if_fatal_device_error(exc)
                logger.exception("Pi0.5 Action output materialization failed")
                output = OutputBatch(error=str(exc))
            if self.scheduler.server_args.pipeline_config.enable_segmented_actions:
                release_pi05_segment_state(item[1])
            try:
                self.scheduler._return_item_result(item, output)
            except Exception:
                logger.exception("Failed to return Pi0.5 actions")
