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
"""Breakable graph backend for XPU prefill."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Iterator

import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    unregister_graph_scratchpad_owner,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )

logger = logging.getLogger(__name__)


@contextmanager
def _measure_xpu_graph_pool_precarve() -> Iterator[None]:
    if envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE.get():
        raise NotImplementedError(
            "SGLANG_ENABLE_GRAPH_POOL_PRECARVE=1 is only supported on CUDA devices."
        )
    yield


class BreakableXPUGraphBackend(BreakableCudaGraphBackend):
    """Backend for XPU prefill breakable graphs."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        debug_eager: bool = False,
        enable_hicache_event_capture: bool = False,
    ) -> None:
        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
            init_xpu_graph_runtime,
        )

        super().__init__(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=debug_eager,
            enable_hicache_event_capture=enable_hicache_event_capture,
        )
        self._precarve = SimpleNamespace(
            minted=True,
            nbytes=0,
            measure=_measure_xpu_graph_pool_precarve,
            mint=lambda: None,
        )
        init_xpu_graph_runtime(self)

    def build_deduped_cuda_graph(self):
        # CUDA graph executable deduplication relies on cudaGraphExecUpdate.
        return None

    def capture_profile_context(self, options):
        profile_context = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.XPU],
            record_shapes=True,
        )
        torch.xpu.memory._record_memory_history()
        return profile_context

    def finish_capture_profile(self, options, prof_context):
        torch.xpu.memory._dump_snapshot("xpu_breakable_graph_memory_usage.pickle")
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
            + "\n\nMemory Usage is saved to xpu_breakable_graph_memory_usage.pickle\n"
        )
        logger.info(log_message)

    @contextmanager
    def capture_session(self, stream: torch.xpu.Stream):
        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import (
            init_xpu_graph_runtime,
        )

        init_xpu_graph_runtime(self)
        with super().capture_session(stream):
            yield

    def cleanup(self) -> None:
        try:
            if self._graphs and hasattr(self._device_module, "synchronize"):
                self._device_module.synchronize()
            for breakable_graph in self._graphs.values():
                for seg in getattr(breakable_graph, "_segments", ()):
                    if hasattr(seg, "reset"):
                        seg.reset()
                if hasattr(breakable_graph, "_segments"):
                    breakable_graph._segments.clear()
                if hasattr(breakable_graph, "_break_fns"):
                    breakable_graph._break_fns.clear()
            super().cleanup()
        finally:
            unregister_graph_scratchpad_owner(self)
