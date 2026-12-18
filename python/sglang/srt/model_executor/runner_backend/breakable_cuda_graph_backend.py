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
"""BreakableCudaGraphBackend — segment-captured graphs with eager break
markers (eager_on_graph decorators on attention / mamba layers).
No torch.compile.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
    BaseBreakableGraphBackend,
)
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
    DedupedCudaGraphMixin,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    BreakArenaSizer,
    SharedBreakArena,
    collect_excluded_storage_ptrs,
    eager_on_graph,
    enable_breakable_cuda_graph,
    measure_break_arena,
)
from sglang.srt.model_executor.runner_backend_utils.hicache_graph_events import (
    HiCacheGraphEvents,
    wait_for_layer_loads,
)
from sglang.srt.model_executor.runner_utils.pool import (
    GraphPoolPrecarve,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
    sync_graph_pool_reader_events,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


def _can_use_break_arena(device_module: Any) -> bool:
    return (
        device_module is torch.cuda
        and (is_cuda() or is_hip())
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "memory_snapshot")
    )


class BreakableCudaGraphBackend(DedupedCudaGraphMixin, BaseBreakableGraphBackend):
    """Segmented capture: graphs break at attention / mamba boundaries;
    attention metadata is recomputed at replay outside captured segments.
    """

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        debug_eager: bool = False,
        enable_hicache_event_capture: bool = False,
    ) -> None:
        self._cuda_graph_runner = cuda_graph_runner
        self._model_runner = cuda_graph_runner.model_runner
        self._graphs: Dict[Any, BreakableCUDAGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._pool = None
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = get_parallel().tp_group
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._debug_eager = debug_eager
        self._enable_hicache_event_capture = enable_hicache_event_capture
        self._hicache_graph_events = None
        # Dedup shares executables, so it must keep the ordinary load barrier.
        if (
            enable_hicache_event_capture
            and is_cuda()
            and not envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get()
        ):
            self._hicache_graph_events = HiCacheGraphEvents(
                self._model_runner.token_to_kv_pool
            )
        self._shared_output_buffer: Optional[Any] = None
        self._precarve = GraphPoolPrecarve()
        self._use_break_arena = _can_use_break_arena(self._device_module)
        self._break_arena: Optional[SharedBreakArena] = None
        self._arena_exclude_ptrs: frozenset[int] = frozenset()
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )
        self._segment_capture: Optional[Callable[..., Any]] = None
        self._arena_memory_saver_region: Optional[Callable[..., Any]] = None
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            if is_xpu() or is_npu():
                # The memory saver's pauseable capture wraps torch.cuda.graph only.
                raise NotImplementedError(
                    "Breakable CUDA graph is not compatible with memory saver "
                    "mode on XPU or NPU"
                )
            self._segment_capture = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
                # replays read capture-time state from the pool, so a pause must back it up
                enable_cpu_backup=True,
            )
            self._arena_memory_saver_region = partial(
                self._memory_saver_adapter.region,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
                # Arena contents are ephemeral per-break scratch and need no CPU backup.
                enable_cpu_backup=False,
            )

    @contextmanager
    def capture_session(self, stream: torch.cuda.Stream):
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(self._device_module)
        set_graph_pool_id(self._pool)
        if (
            self._use_break_arena
            and not self._debug_eager
            and self._pool is not None
            and self._pool != (0, 0)
        ):
            if self._break_arena is None:
                device = torch.device("cuda", torch.cuda.current_device())
                self._break_arena = SharedBreakArena(device=device)
            self._arena_exclude_ptrs = collect_excluded_storage_ptrs(
                getattr(self._model_runner, "model", None)
            )
        self._capture_stream = stream
        self._shared_output_buffer = None
        self.begin_cuda_graph_capture()
        try:
            with self.replay_session():
                yield
        finally:
            try:
                self.end_cuda_graph_capture()
            finally:
                self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        warmup_out = None
        use_arena = self._break_arena is not None and not self._debug_eager
        sizer: Optional[BreakArenaSizer] = None
        for warmup_idx in range(2):
            self._device_module.synchronize()
            self._tp_group.barrier()
            if warmup_idx == 1 and use_arena:
                exclude_ptrs = self._arena_exclude_ptrs | collect_excluded_storage_ptrs(
                    self._shared_output_buffer, capture_inputs
                )
                sizer = BreakArenaSizer(exclude_ptrs=exclude_ptrs)
                with self._precarve.measure(), measure_break_arena(sizer):
                    warmup_out = forward_fn()
            else:
                with self._precarve.measure():
                    warmup_out = forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        if use_arena and sizer is not None:
            assert self._break_arena is not None
            self._break_arena.ensure_capacity(
                sizer.required_bytes(self._break_arena.mode),
                memory_saver_region=self._arena_memory_saver_region,
            )

        graph = BreakableCUDAGraph(
            self.deduped_cuda_graph, hicache_graph_events=self._hicache_graph_events
        )
        size = shape_key.size
        if self._shared_output_buffer is None:
            capacity_rows = self._cuda_graph_runner.cuda_graph_output_capacity_rows(
                warmup_out
            )
            if capacity_rows is None:
                capacity_rows = size
            self._shared_output_buffer = self._alloc_full_buffer(
                warmup_out, capacity_rows
            )
        buffer = self._shared_output_buffer
        with (
            self._hicache_graph_events.capture_scope()
            if self._hicache_graph_events is not None
            else nullcontext(),
            graph_pool_capture_scope(),
            BreakableCUDAGraphCapture(
                cuda_graph=graph,
                pool=self._pool,
                stream=self._capture_stream,
                segment_capture=self._segment_capture,
                break_arena=self._break_arena if use_arena else None,
            ),
        ):
            self._precarve.mint()
            if self._debug_eager:
                # The whole forward runs as one eager break that writes the
                # output buffer.
                # The warmup ran the same forward, so its output gives the
                # captured rows.
                out_rows = self._output_rows(warmup_out, size)

                @eager_on_graph
                def forward_into_buffer(output_buffer: Any) -> None:
                    self._copy_output_to_buffer(forward_fn(), output_buffer, out_rows)

                forward_into_buffer(buffer)
            else:
                out = forward_fn()
                out_rows = self._output_rows(out, size)
                self._copy_output_to_buffer(out, buffer, out_rows)

        stored = self._slice_output(buffer, out_rows)
        self._graphs[shape_key] = graph
        self._outputs[shape_key] = stored
        # CUDA graphs retain tensor addresses, not Python tensor lifetimes.
        self._capture_inputs[shape_key] = capture_inputs

    def _output_rows(self, output: Any, cap: int) -> Any:
        """Rows per output leaf, clamped to ``cap``; leaves can differ under SP."""
        runner_rows = self._cuda_graph_runner.cuda_graph_output_rows(output)
        if runner_rows is not None:
            return runner_rows
        if torch.is_tensor(output):
            return min(cap, output.shape[0])
        if isinstance(output, PPProxyTensors):
            return {key: min(cap, t.shape[0]) for key, t in output.tensors.items()}
        if isinstance(output, (list, tuple)):
            return type(output)(self._output_rows(o, cap) for o in output)
        return cap

    def _alloc_full_buffer(self, output: Any, size: int) -> Any:
        """A same-structure buffer as ``output`` but with ``size`` leading rows."""
        if output is None:
            return None
        if torch.is_tensor(output):
            return output.new_empty((size, *output.shape[1:]))
        if isinstance(output, PPProxyTensors):
            return PPProxyTensors(
                {
                    key: t.new_empty((size, *t.shape[1:]))
                    for key, t in output.tensors.items()
                }
            )
        if isinstance(output, tuple):
            return tuple(self._alloc_full_buffer(o, size) for o in output)
        if isinstance(output, list):
            return [self._alloc_full_buffer(o, size) for o in output]
        raise TypeError(f"Unsupported BCG output type: {type(output)}")

    def _slice_output(self, output: Any, num_tokens: Any) -> Any:
        if output is None:
            return None
        if torch.is_tensor(output):
            return output[:num_tokens]
        if isinstance(output, PPProxyTensors):
            if isinstance(num_tokens, int):
                num_tokens = dict.fromkeys(output.tensors, num_tokens)
            return PPProxyTensors(
                {key: t[: num_tokens[key]] for key, t in output.tensors.items()}
            )
        if isinstance(output, (list, tuple)):
            if isinstance(num_tokens, int):
                num_tokens = [num_tokens] * len(output)
            return type(output)(
                self._slice_output(item, rows) for item, rows in zip(output, num_tokens)
            )
        raise TypeError(f"Unsupported BCG output type: {type(output)}")

    def _copy_output_to_buffer(
        self, output: Any, output_buffer: Any, num_tokens: Any
    ) -> None:
        if output is None or output_buffer is None:
            if output is None and output_buffer is None:
                return
            raise ValueError(
                "BCG output structure changed between capture sizes: "
                f"{type(output)} vs {type(output_buffer)}"
            )
        if torch.is_tensor(output) and torch.is_tensor(output_buffer):
            output_buffer[:num_tokens].copy_(output[:num_tokens])
            return
        if isinstance(output, PPProxyTensors) and isinstance(
            output_buffer, PPProxyTensors
        ):
            if output.tensors.keys() != output_buffer.tensors.keys():
                raise ValueError(
                    "BCG output proxy structure changed between capture sizes: "
                    f"{output.tensors.keys()} != {output_buffer.tensors.keys()}"
                )
            if isinstance(num_tokens, int):
                num_tokens = dict.fromkeys(output.tensors, num_tokens)
            for key, tensor in output.tensors.items():
                self._copy_output_to_buffer(
                    tensor, output_buffer.tensors[key], num_tokens[key]
                )
            return
        if (isinstance(output, list) and isinstance(output_buffer, list)) or (
            isinstance(output, tuple) and isinstance(output_buffer, tuple)
        ):
            if len(output) != len(output_buffer):
                raise ValueError(
                    "BCG output sequence structure changed between capture sizes: "
                    f"{len(output)} != {len(output_buffer)}"
                )
            if isinstance(num_tokens, int):
                num_tokens = [num_tokens] * len(output)
            for item, buffer, rows in zip(output, output_buffer, num_tokens):
                self._copy_output_to_buffer(item, buffer, rows)
            return
        raise TypeError(
            "Unsupported BCG output buffer pair: "
            f"{type(output)} vs {type(output_buffer)}"
        )

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        with enable_breakable_cuda_graph():
            yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        if self._enable_hicache_event_capture and self._hicache_graph_events is None:
            wait_for_layer_loads(self._model_runner.token_to_kv_pool)
        with graph_pool_replay_scope():
            self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        sync_graph_pool_reader_events()
        self.close()
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()
        if self._break_arena is not None:
            self._break_arena.clear()
            self._break_arena = None
        self._arena_exclude_ptrs = frozenset()
        self._pool = None
        self._shared_output_buffer = None
