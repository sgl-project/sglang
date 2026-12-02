"""FullXPUGraphBackend — Intel XPU full-graph capture (torch.xpu.XPUGraph).

Mirrors FullCudaGraphBackend with XPU-specific differences:
  - Captures via torch.xpu.graph(xpu_graph=...) into torch.xpu.XPUGraph.
  - Shares the global graph memory pool with the prefill backend so that
    decode + prefill graphs occupy max(decode, prefill) rather than their sum.
  - No set_graph_pool_id: SymmetricMemoryContext is never triggered on XPU
    (oneCCL has no ncclMemAlloc equivalent; enable_symm_mem defaults False).
"""

from __future__ import annotations

import dataclasses
import logging
import weakref
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    patch_sgl_kernel_scratchpad_buffers,
    register_graph_scratchpad_owner,
    unregister_graph_scratchpad_owner,
)
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_global_graph_memory_pool,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
    set_global_graph_memory_pool,
)
from sglang.srt.runtime_context import get_parallel

_ACTIVE_XPU_POOL_OWNERS: Dict[Any, weakref.WeakSet[FullXPUGraphBackend]] = {}

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


def _is_namedtuple(obj: Any) -> bool:
    return isinstance(obj, tuple) and hasattr(obj, "_fields")


def _is_dataclass_instance(obj: Any) -> bool:
    return dataclasses.is_dataclass(obj) and not isinstance(obj, type)


def _is_supported_sequence(obj: Any) -> bool:
    return type(obj) in (list, tuple) or _is_namedtuple(obj)


def _is_supported_container(obj: Any) -> bool:
    return (
        _is_supported_sequence(obj) or type(obj) is dict or _is_dataclass_instance(obj)
    )


def _rebuild_container(template: Any, items: list[Any]) -> Any:
    if _is_namedtuple(template):
        return type(template)(*items)
    if type(template) is dict:
        return dict(zip(template.keys(), items))
    if _is_dataclass_instance(template):
        fields = dataclasses.fields(template)
        return type(template)(**{f.name: v for f, v in zip(fields, items)})
    return tuple(items) if isinstance(template, tuple) else items


def _iter_container_items(obj: Any) -> list[Any]:
    if type(obj) is dict:
        return list(obj.values())
    if _is_dataclass_instance(obj):
        return [getattr(obj, f.name) for f in dataclasses.fields(obj)]
    return list(obj)


def _allocate_output_buffer_inner(
    output: Any, *, allow_none: bool
) -> tuple[bool, bool, Any]:
    """Return ``(ok, has_tensor, buffer)`` for leaf/container ``output``."""
    if output is None:
        return allow_none, False, None
    if torch.is_tensor(output):
        if output.ndim == 0:
            return False, False, None
        return True, True, torch.empty_like(output)
    if _is_supported_container(output):
        items = _iter_container_items(output)
        if not items:
            return False, False, None
        child_allow_none = _is_dataclass_instance(output) or type(output) is dict
        results = [
            _allocate_output_buffer_inner(item, allow_none=child_allow_none)
            for item in items
        ]
        if not all(ok for ok, _, _ in results):
            return False, False, None
        has_tensor = any(ht for _, ht, _ in results)
        buffers = [buf for _, _, buf in results]
        return True, has_tensor, _rebuild_container(output, buffers)
    return False, False, None


def _allocate_output_buffer(output: Any) -> Optional[Any]:
    """Same-structure buffer for a tensor or nested tuple/list/dict/dataclass
    of row-major tensors; ``None`` when unsupported."""
    ok, has_tensor, buf = _allocate_output_buffer_inner(output, allow_none=False)
    return buf if (ok and has_tensor) else None


def _output_fits_buffer(output: Any, output_buffer: Any) -> bool:
    if output is None or output_buffer is None:
        return output is None and output_buffer is None
    if torch.is_tensor(output):
        return (
            torch.is_tensor(output_buffer)
            and output.ndim == output_buffer.ndim
            and output.shape[1:] == output_buffer.shape[1:]
            and output.shape[0] <= output_buffer.shape[0]
            and output.dtype == output_buffer.dtype
            and output.device == output_buffer.device
        )
    if _is_supported_container(output):
        if type(output_buffer) is not type(output):
            return False
        if type(output) is dict and list(output.keys()) != list(output_buffer.keys()):
            return False
        out_items = _iter_container_items(output)
        buf_items = _iter_container_items(output_buffer)
        return len(out_items) == len(buf_items) and all(
            _output_fits_buffer(item, buffer)
            for item, buffer in zip(out_items, buf_items)
        )
    return False


def _copy_output_to_buffer(output: Any, output_buffer: Any) -> Optional[Any]:
    """Copy ``output`` leaf-wise into the leading rows of ``output_buffer`` and
    return the same structure of buffer views; None when it does not fit."""
    if not _output_fits_buffer(output, output_buffer):
        return None
    return _copy_output_to_buffer_unchecked(output, output_buffer)


def _copy_output_to_buffer_unchecked(output: Any, output_buffer: Any) -> Any:
    if output is None:
        return None
    if torch.is_tensor(output):
        shared_output = output_buffer[: output.shape[0]]
        shared_output.copy_(output)
        return shared_output
    if _is_supported_container(output):
        shared = [
            _copy_output_to_buffer_unchecked(item, buffer)
            for item, buffer in zip(
                _iter_container_items(output), _iter_container_items(output_buffer)
            )
        ]
        return _rebuild_container(output, shared)
    raise TypeError(f"Unsupported graph output type: {type(output).__name__}")


logger = logging.getLogger(__name__)


class FullXPUGraphBackend(BaseGraphBackend):
    """One torch.xpu.XPUGraph per shape for Intel XPU devices."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        reuse_output_buffer: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.xpu.XPUGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._pool = None
        self._cuda_graph_runner = cuda_graph_runner
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = get_parallel().tp_group
        self._capture_stream: Optional[torch.xpu.Stream] = None
        self._reuse_output_buffer = reuse_output_buffer
        self._output_buffer: Optional[Any] = None

    def capture_profile_context(self, options):
        profile_context = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.XPU],
            record_shapes=True,
        )
        torch.xpu.memory._record_memory_history()
        return profile_context

    def finish_capture_profile(self, options, prof_context):
        torch.xpu.memory._dump_snapshot("xpu_graph_runner_memory_usage.pickle")
        torch.xpu.memory._record_memory_history(enabled=None)
        log_message = (
            "Sorted by XPU Time:\n"
            + prof_context.key_averages(group_by_input_shape=True).table(
                sort_by="self_xpu_time_total"
            )
            + "\n\nSorted by CPU Time:\n"
            + prof_context.key_averages(group_by_input_shape=True).table(
                sort_by="self_cpu_time_total"
            )
            + "\n\nMemory Usage is saved to xpu_graph_runner_memory_usage.pickle\n"
        )
        logger.info(log_message)

    @contextmanager
    def capture_session(self, stream: torch.xpu.Stream):
        patch_sgl_kernel_scratchpad_buffers()
        register_graph_scratchpad_owner(self)
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(self._device_module)
        if self._pool is not None:
            _ACTIVE_XPU_POOL_OWNERS.setdefault(self._pool, weakref.WeakSet()).add(self)
        self._capture_stream = stream
        try:
            yield
        finally:
            self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        runner = self._cuda_graph_runner
        profiler = (
            getattr(runner, "_profiler", None)
            if getattr(runner, "enable_profile_cuda_graph", False)
            else None
        )

        warmup_output = None
        for warmup_step in range(2):
            self._device_module.synchronize()
            self._tp_group.barrier()
            output = forward_fn()
            if self._reuse_output_buffer and warmup_step == 1:
                warmup_output = output
            del output
            if profiler is not None:
                profiler.step()
            if post_warmup_hook is not None:
                post_warmup_hook()

        if self._reuse_output_buffer and self._output_buffer is None:
            # Prefill captures the largest shape first and replays one shape at
            # a time, so all graphs can share this eager-tail input buffer.
            self._output_buffer = _allocate_output_buffer(warmup_output)
            self._reuse_output_buffer = self._output_buffer is not None
        del warmup_output

        graph = torch.xpu.XPUGraph()

        with (
            graph_pool_capture_scope(),
            self._device_module.graph(
                xpu_graph=graph, pool=self._pool, stream=self._capture_stream
            ),
        ):
            out = forward_fn()
            if self._reuse_output_buffer:
                output_buffer = self._output_buffer
                assert output_buffer is not None
                shared_output = _copy_output_to_buffer(out, output_buffer)
                self._reuse_output_buffer = shared_output is not None
                if shared_output is not None:
                    out = shared_output

        if profiler is not None:
            profiler.step()

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out
        # XPU graphs retain device tensor addresses, not Python tensor lifetimes.
        self._capture_inputs[shape_key] = capture_inputs

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        with graph_pool_replay_scope():
            self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        pool = self._pool
        for graph in self._graphs.values():
            if hasattr(graph, "reset"):
                graph.reset()
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()
        self._output_buffer = None
        self._pool = None
        if pool is not None:
            owners = _ACTIVE_XPU_POOL_OWNERS.get(pool)
            if owners is not None:
                owners.discard(self)
                if len(owners) == 0:
                    _ACTIVE_XPU_POOL_OWNERS.pop(pool, None)
                    if get_global_graph_memory_pool() == pool:
                        set_global_graph_memory_pool(None)
        unregister_graph_scratchpad_owner(self)
