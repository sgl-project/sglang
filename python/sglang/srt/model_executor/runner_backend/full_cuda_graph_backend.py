# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FullCudaGraphBackend — captures the entire model forward as one
torch.cuda.CUDAGraph per shape.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    defer_symmetric_memory_graph_registration,
    set_graph_pool_id,
    set_use_dedicated_symmetric_memory_graph_pool,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
)
from sglang.srt.model_executor.runner_backend_utils.replay_hooks import (
    has_replay_hooks,
    replay_until_settled,
    save_recurrent_state,
)
from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
    SKIPPABLE,
)
from sglang.srt.model_executor.runner_backend_utils.symmetric_memory import (
    should_prime_symmetric_memory_graph,
    should_use_dedicated_symmetric_memory_graph_pool,
)
from sglang.srt.model_executor.runner_utils.pool import (
    GraphPoolPrecarve,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
    release_global_graph_memory_pool,
    sync_graph_pool_reader_events,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

try:
    from cuda.bindings import runtime as cuda_rt
except ImportError:
    cuda_rt = None

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


logger = logging.getLogger(__name__)

_TORCH_CUDA_GRAPH = torch.cuda.CUDAGraph
_TORCH_CUDA_STREAM = torch.cuda.Stream


def _upload_cuda_graph(
    graph: torch.cuda.CUDAGraph, stream: Optional[torch.cuda.Stream]
) -> bool:
    """Pre-upload an instantiated CUDA graph onto the device so the first
    serving-time replay does not incur a lazy upload stall."""
    if (
        cuda_rt is None
        or not isinstance(stream, _TORCH_CUDA_STREAM)
        or not isinstance(graph, _TORCH_CUDA_GRAPH)
    ):
        return False
    try:
        graph_exec = int(graph.raw_cuda_graph_exec())
        if not graph_exec:
            return False
        checkCudaErrors(cuda_rt.cudaGraphUpload(graph_exec, stream.cuda_stream))
    except RuntimeError as exc:
        logger.warning("Skipping CUDA graph pre-upload: %s", exc)
        return False
    return True


def _allocate_output_buffer(output: Any) -> Optional[Any]:
    """Same-structure buffer for a tensor or a (nested) list/tuple of
    row-major tensors; None when any leaf is something else."""
    if torch.is_tensor(output):
        return None if output.ndim == 0 else torch.empty_like(output)
    if isinstance(output, (list, tuple)) and output:
        buffers = [_allocate_output_buffer(item) for item in output]
        if any(buffer is None for buffer in buffers):
            return None
        return tuple(buffers) if isinstance(output, tuple) else buffers
    return None


def _output_fits_buffer(output: torch.Tensor, output_buffer: Any) -> bool:
    return (
        torch.is_tensor(output_buffer)
        and output.ndim == output_buffer.ndim
        and output.shape[1:] == output_buffer.shape[1:]
        and output.shape[0] <= output_buffer.shape[0]
        and output.dtype == output_buffer.dtype
        and output.device == output_buffer.device
    )


def _copy_output_to_buffer(output: Any, output_buffer: Any) -> Optional[Any]:
    """Copy ``output`` leaf-wise into the leading rows of ``output_buffer`` and
    return the same structure of buffer views; None when it does not fit."""
    if torch.is_tensor(output):
        if not _output_fits_buffer(output, output_buffer):
            return None
        shared_output = output_buffer[: output.shape[0]]
        shared_output.copy_(output)
        return shared_output
    if isinstance(output, (list, tuple)):
        if not isinstance(output_buffer, (list, tuple)) or len(output) != len(
            output_buffer
        ):
            return None
        shared = [
            _copy_output_to_buffer(item, buffer)
            for item, buffer in zip(output, output_buffer)
        ]
        if any(item is None for item in shared):
            return None
        return tuple(shared) if isinstance(output, tuple) else shared
    return None


class FullCudaGraphBackend(BaseGraphBackend):
    """One torch.cuda.CUDAGraph per shape; attention metadata is
    captured inside the graph. Memory-saver-aware.
    """

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        reuse_output_buffer: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.cuda.CUDAGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._pool = None
        self._cuda_graph_runner = cuda_graph_runner
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = get_parallel().tp_group
        self._use_symmetric_memory_graph_pool = (
            should_use_dedicated_symmetric_memory_graph_pool(cuda_graph_runner)
        )
        self._prime_symmetric_memory_graph = should_prime_symmetric_memory_graph(
            cuda_graph_runner
        )
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._precarve = GraphPoolPrecarve()
        self._has_warmed_up = False
        self._reuse_output_buffer = reuse_output_buffer
        self._output_buffer: Optional[Any] = None
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )

    @contextmanager
    def capture_session(self, stream: torch.cuda.Stream):
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(
                self._device_module, holder=self
            )
        set_use_dedicated_symmetric_memory_graph_pool(
            self._use_symmetric_memory_graph_pool
        )
        set_graph_pool_id(self._pool)
        self._capture_stream = stream
        try:
            yield
        finally:
            set_graph_pool_id(None)
            set_use_dedicated_symmetric_memory_graph_pool(False)
            self._capture_stream = None
            # A failed first warmup leaves no graph keeping the pool alive.
            if not self._graphs:
                self.cleanup()

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        foundry = get_foundry_adapter()
        if foundry.enabled:
            # CUDA graph persistence: SAVE captures and archives this shape;
            # LOAD restores it. None: Foundry fell back, capture natively.
            persisted = foundry.capture_one(
                shape_key=shape_key,
                forward_fn=forward_fn,
                pool=self._pool,
                stream=self._capture_stream,
            )
            if persisted is not None:
                self._graphs[shape_key], self._outputs[shape_key] = persisted
                # Restored kernels read the same dummy-batch tensors as captured ones.
                self._capture_inputs[shape_key] = capture_inputs
                return
        # When per-bs capture traces are enabled (--enable-profile-cuda-graph +
        # SGLANG_GRAPH_BATCH_CAPTURE), the runner created a scheduled
        # torch profiler (wait=2, active=1) and exposed it as _profiler. We step()
        # past the two warmup runs so only the capture run is recorded, and each
        # captured shape produces its own trace via the profiler's on_trace_ready.
        # With --enable-profile-cuda-graph alone the runner leaves _profiler None
        # (its unscheduled profiler records the whole capture in one pass), so no
        # stepping happens here.
        profiler = self._active_per_shape_profiler()

        # Warm up so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        num_warmups = self._num_warmups_before_capture()
        warmup_output = None
        for warmup_step in range(num_warmups):
            self._device_module.synchronize()
            self._tp_group.barrier()
            with self._precarve.measure():
                output = forward_fn()
            if self._reuse_output_buffer and warmup_step == num_warmups - 1:
                warmup_output = output
            del output
            if profiler is not None:
                profiler.step()
            if post_warmup_hook is not None:
                post_warmup_hook()
        self._has_warmed_up = True

        if self._reuse_output_buffer and self._output_buffer is None:
            # Prefill captures the largest shape first and replays one shape at
            # a time, so all graphs can share this eager-tail input buffer.
            self._output_buffer = _allocate_output_buffer(warmup_output)
            self._reuse_output_buffer = self._output_buffer is not None
        del warmup_output

        graph_ctx: Callable[..., AbstractContextManager]
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
                # replays read capture-time state from the pool, so a pause must back it up
                enable_cpu_backup=True,
            )
        else:
            graph_ctx = self._device_module.graph

        prime_graph = None
        with defer_symmetric_memory_graph_registration(
            self._tp_group,
            enabled=self._prime_symmetric_memory_graph,
        ) as should_prime:
            if should_prime:
                # Keep lazy/JIT work from the final warmup out of this extra capture.
                self._device_module.synchronize()
                self._tp_group.barrier()
                prime_graph = torch.cuda.CUDAGraph()
                with (
                    graph_pool_capture_scope(),
                    graph_ctx(
                        cuda_graph=prime_graph,
                        pool=self._pool,
                        stream=self._capture_stream,
                    ),
                ):
                    forward_fn()

        if should_prime:
            if post_warmup_hook is not None:
                post_warmup_hook()
            self._device_module.synchronize()
            self._tp_group.barrier()

        # A kept raw graph lets a replay switch captured regions off (SKIPPABLE).
        keep_graph = SKIPPABLE.keep_graph and SKIPPABLE.supported
        graph = (
            torch.cuda.CUDAGraph(keep_graph=True)
            if keep_graph
            else torch.cuda.CUDAGraph()
        )
        with (
            graph_pool_capture_scope(),
            graph_ctx(cuda_graph=graph, pool=self._pool, stream=self._capture_stream),
            SKIPPABLE.capturing() if keep_graph else nullcontext(),
        ):
            self._precarve.mint()
            out = forward_fn()
            if self._reuse_output_buffer:
                output_buffer = self._output_buffer
                assert output_buffer is not None
                shared_output = _copy_output_to_buffer(out, output_buffer)
                self._reuse_output_buffer = shared_output is not None
                if shared_output is not None:
                    out = shared_output

        if keep_graph:
            graph.instantiate()
        del prime_graph
        _upload_cuda_graph(graph, self._capture_stream)

        if profiler is not None:
            profiler.step()

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out
        # Captured kernels can read tensors owned only by the dummy batch.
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
        graph = self._graphs[shape_key]
        SKIPPABLE.apply(graph)
        with graph_pool_replay_scope():
            if not has_replay_hooks():
                graph.replay()
            else:  # a step may need replaying (paged experts' disk tier)
                restore = save_recurrent_state(
                    self._cuda_graph_runner.model_runner.req_to_token_pool,
                    static_forward_batch.req_pool_indices,
                )
                graph.replay()
                replay_until_settled(graph.replay, restore)
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        sync_graph_pool_reader_events()
        for graph in self._graphs.values():
            SKIPPABLE.forget(graph)
            graph.reset()
        self._has_warmed_up = False
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()
        self._output_buffer = None
        release_global_graph_memory_pool(self._pool, holder=self)
        self._pool = None
