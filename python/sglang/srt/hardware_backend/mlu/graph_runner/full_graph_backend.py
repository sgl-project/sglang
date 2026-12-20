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
"""FullMLUGraphBackend — MLU full-graph capture (torch.mlu.MLUGraph).

Mirrors FullCudaGraphBackend using MLU-specific APIs:
  - Captures via torch.mlu.graph(...) into torch.mlu.MLUGraph.
  - Profiles MLU activity and records allocator history via torch.mlu.memory.

Full decode and breakable prefill share a graph memory pool. The phases execute
serially, allowing their temporary storage to be reused across captures.

MLU APIs are accessed inside methods so the module loads on non-MLU hosts.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
)
from sglang.srt.observability.profile_utils import graph_capture_profile_dir
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


class FullMLUGraphBackend(BaseGraphBackend):
    """One torch.mlu.MLUGraph per shape, with memory-saver support.

    Attention metadata updates are captured before attention in the decode graph.
    """

    def __init__(
        self,
        cuda_graph_runner: DecodeCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.mlu.MLUGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._pool = None
        self._cuda_graph_runner = cuda_graph_runner
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = get_parallel().tp_group
        self._capture_stream: Optional[torch.mlu.Stream] = None
        self._memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )

    def _profile_worker_name(self, options):
        # Independent DP replicas have the same TP ranks and share the output
        # directory. Keep their capture traces and memory snapshots separate.
        dp_rank = get_parallel().dp_rank
        # A standalone TP worker has no DP controller (rank is None).
        name = f"{options.runner_name}-DP-{0 if dp_rank is None else dp_rank}"
        if get_parallel().pp_size > 1:
            name += f"-PP-{get_parallel().pp_rank}"
        return name

    def capture_profile_context(self, options):
        if options.per_shape:
            rank = get_parallel().tp_rank
            runner_name = self._profile_worker_name(options)
            trace_dir = Path(graph_capture_profile_dir())
            trace_dir.mkdir(parents=True, exist_ok=True)

            def on_trace_ready(prof):
                tag = options.get_trace_tag()
                if tag is None:
                    logger.warning(
                        "%s: capture trace flushed with no shape tag; skipping export",
                        runner_name,
                    )
                    return
                trace_file = trace_dir / f"{runner_name}_{tag}_rank{rank}.json.gz"
                prof.export_chrome_trace(str(trace_file))
                logger.info("Saved trace for %s to %s", tag, trace_file)

            profile_context = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.MLU,
                ],
                schedule=torch.profiler.schedule(wait=2, warmup=0, active=1, repeat=0),
                record_shapes=True,
                with_stack=True,
                with_flops=True,
                profile_memory=True,
                on_trace_ready=on_trace_ready,
            )
        else:
            profile_context = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.MLU,
                ],
                record_shapes=True,
            )

        torch.mlu.memory._record_memory_history()
        return profile_context

    def finish_capture_profile(self, options, prof_context):
        from sglang.srt.observability.profile_utils import (
            export_cuda_graph_capture_trace,
        )

        runner_name = self._profile_worker_name(options)
        output_dir = Path(graph_capture_profile_dir())
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot = (
            output_dir / f"memory-{runner_name}-TP-{get_parallel().tp_rank}.pickle"
        )
        torch.mlu.memory._dump_snapshot(str(snapshot))
        torch.mlu.memory._record_memory_history(enabled=None)
        log_message = (
            "Sorted by MLU Time:\n"
            + prof_context.key_averages(group_by_input_shape=True).table(
                sort_by="mlu_time_total", row_limit=10
            )
            + "\n\nSorted by CPU Time:\n"
            + prof_context.key_averages(group_by_input_shape=True).table(
                sort_by="cpu_time_total", row_limit=10
            )
            + f"\n\nMemory Usage is saved to {snapshot}\n"
        )
        logger.info(log_message)

        export_cuda_graph_capture_trace(prof_context, runner_name=runner_name)

    @property
    def cache_loc_dtype(self) -> torch.dtype:
        return torch.int32

    @contextmanager
    def capture_session(self, stream: torch.mlu.Stream):
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(self._device_module)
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
        # Only per-shape profiling supplies a profiler to step after each forward.
        profiler = self._cuda_graph_runner._profiler

        # Two warmups so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        for _ in range(2):
            self._device_module.synchronize()
            self._tp_group.barrier()
            forward_fn()
            if profiler is not None:
                profiler.step()
            if post_warmup_hook is not None:
                post_warmup_hook()

        graph = torch.mlu.MLUGraph()

        if self._memory_saver_adapter.enabled:
            graph_ctx = self._memory_saver_adapter.cuda_graph(
                cuda_graph=graph,
                pool=self._pool,
                stream=self._capture_stream,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
                # Replay reads capture-time state, so preserve graph pool contents.
                enable_cpu_backup=True,
            )
        else:
            graph_ctx = self._device_module.graph(
                mlu_graph=graph, pool=self._pool, stream=self._capture_stream
            )
        with graph_ctx:
            out = forward_fn()

        if profiler is not None:
            profiler.step()

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out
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
        self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        for graph in self._graphs.values():
            graph.reset()
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()
        self._pool = None

    def detach_runner(self) -> None:
        self._cuda_graph_runner = None
