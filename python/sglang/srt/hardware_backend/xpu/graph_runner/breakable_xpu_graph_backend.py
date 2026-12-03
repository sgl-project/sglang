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
"""Breakable XPU graph backend: segmented ``torch.xpu.XPUGraph`` capture with
eager break points, keeping XPU scratchpad and pool lifecycle isolated from
``BreakableCudaGraphBackend``.
"""

from __future__ import annotations

import dataclasses
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    unregister_graph_scratchpad_owner,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )

logger = logging.getLogger(__name__)

_LOGITS_TENSOR_FIELDS = (
    "next_token_logits",
    "hidden_states",
    "last_hidden_states",
    "full_logits",
)


class BreakableXPUGraphBackend(BreakableCudaGraphBackend):
    """Segmented ``torch.xpu.XPUGraph`` backend for Intel XPU devices."""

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
        self._logits_field_row_scales: dict[str, int] = {}
        init_xpu_graph_runtime(self)

    def build_deduped_cuda_graph(self):
        # CUDA graph executable deduplication relies on cudaGraphExecUpdate.
        return None

    def prepare_capture_forward(self, model, enable_compile, **kwargs):
        # Breakable graphs split segments at @eager_on_graph callbacks and cannot
        # wrap the outer forward in torch.compile.
        return super().prepare_capture_forward(model, False, **kwargs)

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
        self._logits_field_row_scales.clear()
        with super().capture_session(stream):
            yield

    def _output_rows(self, output: Any, cap: int) -> int:
        if isinstance(output, LogitsProcessorOutput):
            # Decode/speculative runners key shape_key.size by batch size (or
            # ragged token count); return ``cap`` directly so per-field row
            # scales recorded in ``_alloc_full_buffer`` scale ``cap`` uniformly
            # across TARGET_VERIFY (logits = bs * K) and DRAFT_EXTEND (logits = bs).
            return cap
        return super()._output_rows(output, cap)

    def _logits_field_rows(self, field: str, size: int) -> int:
        scale = self._logits_field_row_scales.get(field, 1)
        return size * scale

    def _alloc_full_buffer(self, output: Any, size: int) -> Any:
        if isinstance(output, LogitsProcessorOutput):
            runner_buffers = getattr(self._cuda_graph_runner, "buffers", None)
            shared_logits = getattr(runner_buffers, "next_token_logits_buffer", None)
            self._logits_field_row_scales = {}
            fields: dict[str, Any] = {}
            for field in _LOGITS_TENSOR_FIELDS:
                tensor = getattr(output, field)
                if not torch.is_tensor(tensor):
                    fields[field] = None
                    continue
                scale = (
                    tensor.shape[0] // size
                    if size > 0
                    and tensor.shape[0] >= size
                    and tensor.shape[0] % size == 0
                    else 1
                )
                self._logits_field_row_scales[field] = scale
                rows = max(size * scale, tensor.shape[0])
                if (
                    field == "next_token_logits"
                    and torch.is_tensor(shared_logits)
                    and shared_logits.shape[0] >= rows
                    and shared_logits.shape[1:] == tensor.shape[1:]
                    and shared_logits.dtype == tensor.dtype
                    and shared_logits.device == tensor.device
                ):
                    fields[field] = shared_logits[:rows]
                else:
                    fields[field] = tensor.new_empty((rows, *tensor.shape[1:]))
            return dataclasses.replace(output, **fields)
        return super()._alloc_full_buffer(output, size)

    def _slice_output(self, output: Any, num_tokens: int) -> Any:
        if isinstance(output, LogitsProcessorOutput):
            fields: dict[str, Any] = {}
            for field in _LOGITS_TENSOR_FIELDS:
                tensor = getattr(output, field)
                if not torch.is_tensor(tensor):
                    fields[field] = None
                    continue
                rows = min(self._logits_field_rows(field, num_tokens), tensor.shape[0])
                fields[field] = tensor[:rows]
            return dataclasses.replace(output, **fields)
        return super()._slice_output(output, num_tokens)

    def _copy_output_to_buffer(
        self, output: Any, output_buffer: Any, num_tokens: int
    ) -> None:
        if isinstance(output, LogitsProcessorOutput) and isinstance(
            output_buffer, LogitsProcessorOutput
        ):
            for field in _LOGITS_TENSOR_FIELDS:
                src = getattr(output, field)
                dst = getattr(output_buffer, field)
                if src is None and dst is None:
                    continue
                if src is None or dst is None:
                    raise ValueError(
                        f"BCG LogitsProcessorOutput.{field} changed between capture sizes"
                    )
                rows = min(
                    self._logits_field_rows(field, num_tokens),
                    src.shape[0],
                    dst.shape[0],
                )
                dst_slice = dst[:rows]
                src_slice = src[:rows]
                if dst_slice.data_ptr() != src_slice.data_ptr():
                    dst_slice.copy_(src_slice)
            return
        super()._copy_output_to_buffer(output, output_buffer, num_tokens)

    def cleanup(self) -> None:
        try:
            for breakable_graph in self._graphs.values():
                for seg in getattr(breakable_graph, "_segments", ()):
                    if hasattr(seg, "reset"):
                        seg.reset()
                if hasattr(breakable_graph, "_segments"):
                    breakable_graph._segments.clear()
                if hasattr(breakable_graph, "_break_fns"):
                    breakable_graph._break_fns.clear()
            self._logits_field_row_scales.clear()
            super().cleanup()
        finally:
            unregister_graph_scratchpad_owner(self)
