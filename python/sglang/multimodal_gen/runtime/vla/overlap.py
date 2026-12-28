# SPDX-License-Identifier: Apache-2.0
"""CUDA Green Context ownership and model-defined handoff between two VLA stages."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cached_property

import msgspec
import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class VLAGreenContext:
    """Own the first stage's Green Context and its graph capture resources."""

    def __init__(self, sm_counts: dict[tuple[str, int], int] | None = None):
        from cuda.bindings import driver as cu
        from torch.cuda.green_contexts import GreenContext

        from sglang.srt.utils.cuda_vmm_utils import check_drv

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        total = props.multi_processor_count
        # A partition can expose fewer SMs than the full GPU used for tuning.
        num_sms = (sm_counts or {}).get((props.name, total), total)
        if num_sms == total:
            self.owner = GreenContext(workqueue_scope="device_ctx", device_id=device)
        else:
            self.owner = GreenContext(num_sms=num_sms, device_id=device)
        self.stream = self.owner.Stream()
        handle = check_drv(
            cu.cuStreamGetGreenCtx(cu.CUstream(self.stream.cuda_stream)),
            "cuStreamGetGreenCtx",
        )
        resource = check_drv(
            cu.cuGreenCtxGetDevResource(
                handle, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
            ),
            "cuGreenCtxGetDevResource",
        )
        logger.info(
            "VLA CUDA Green Context on cuda:%d: %d/%d SMs, stream=%#x",
            device,
            resource.sm.smCount,
            total,
            self.stream.cuda_stream,
        )

    @cached_property
    def capture_stream(self):
        # A graph kernel keeps the execution context used at capture.
        return self.owner.Stream()

    @cached_property
    def graph_pool(self):
        return torch.cuda.graph_pool_handle()


class _BatchOverlap(msgspec.Struct):
    second_stream: torch.cuda.Stream
    first: VLAGreenContext
    _retained: list = msgspec.field(default_factory=list)

    def retain(self, *objects) -> None:
        """Keep cross-stream inputs alive until the completion event fires."""
        self._retained.extend(objects)


_current: ContextVar[_BatchOverlap | None] = ContextVar("vla_overlap", default=None)
current_overlap = _current.get


def _first_stage_capture_context():
    # Serial warmup must not occupy a Green Context graph slot.
    overlap = current_overlap()
    return overlap.first if overlap is not None else None


def configure_overlap_graphs(
    device: torch.device, *runners, prefix_runner=None
) -> None:
    """Bind graph safeguards only to the runners used by this pipeline."""
    if prefix_runner is not None:
        prefix_runner.capture_context = _first_stage_capture_context
        prefix_runner.clone_output = True
    for runner in (prefix_runner, *runners):
        if runner is not None:
            runner._cache.sync_device_on_release = device


@contextmanager
def batch_overlap(second_stream, first):
    """Scope the handoff to one dispatch, without modifying the request."""
    overlap = _BatchOverlap(second_stream, first)
    token = _current.set(overlap)
    try:
        yield overlap
    finally:
        _current.reset(token)


@contextmanager
def second_stage(*inputs):
    """Keep producer inputs alive and order their consumer on the second stream."""
    overlap = current_overlap()
    if overlap is None:
        yield None
        return
    overlap.retain(*inputs)
    stream = overlap.second_stream
    stream.wait_stream(torch.cuda.current_stream(stream.device))
    with torch.cuda.stream(stream):
        yield overlap


def finalize_actions(
    actions: torch.Tensor, *, graph_output: bool = False
) -> torch.Tensor:
    """Own the result before the next replay can overwrite a graph's output."""
    if current_overlap() is None:
        return actions.clone() if graph_output else actions
    host = torch.empty_like(actions, dtype=torch.float32, device="cpu", pin_memory=True)
    host.copy_(actions, non_blocking=True)
    return host


@contextmanager
def stage_timer(states, name: str):
    """Record one pair of events per group without blocking the dispatch thread."""
    if current_overlap() is None:
        yield
        return
    states = [s for s in states if (s.get("options") or {}).get("return_timing", True)]
    if not states:
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    for state in states:
        state.setdefault("timing_events", {})[name] = (start, end)


def resolve_stage_timings(state: dict, timings: dict) -> None:
    """Read stage times only after the consumer has completed."""
    for name, (start, end) in state.pop("timing_events", {}).items():
        timings[name] = start.elapsed_time(end)
