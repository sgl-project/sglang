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
"""Backend interface for device graph capture/replay."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


class BaseGraphBackend(ABC):
    """Device lifecycle and optional hooks with portable defaults.

    Each implementation owns its per-backend state and binds handles from the
    cuda_graph_runner passed to its __init__.

    Methods:
      - capture_session(stream) — context wrapping the runner's outer
        capture loop; backends bind stream / pool and open per-backend
        capture flags here.
      - capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
        — record the replayable artifact for shape_key; one call per
        shape inside capture_session.
      - can_run(forward_batch, shape_key) — can this backend replay
        for the given batch at the given shape.
      - replay_session() — context wrapping replay-time model code;
        backends open the "we are replaying" flag here when they have
        one.
      - replay(shape_key, static_forward_batch, **kwargs) — invoke
        the captured artifact.
      - cleanup() — release pool and drop captured artifacts.

    Notes:
      - The outer capture loop is runner-specific; it lives on the
        runner, not here.
      - capture_inputs optionally carries capture-time input owners that a
        backend must retain when its graph records their tensor addresses.
    """

    _has_warmed_up: bool = False
    _capturing_compiled_forward: bool = False

    @property
    def supports_shared_read_events(self) -> bool:
        """Whether the runner publishes shared-buffer read completion events."""
        return True

    @property
    def cache_loc_dtype(self) -> torch.dtype:
        return torch.int64

    def prepare_replay(self, forward_batch: ForwardBatch) -> bool:
        """Whether device-specific replay input preparation is complete."""
        return False

    @contextmanager
    def prepare_capture_forward(self, model, enable_compile, **kwargs):
        """Yield the capture forward callable; restore temporary state on exit."""
        from sglang.srt.compilation import torch_compile_decoration

        prev = self._capturing_compiled_forward
        self._capturing_compiled_forward = bool(enable_compile)
        try:
            with torch_compile_decoration.patch_model(
                model, enable_compile, **kwargs
            ) as forward:
                yield forward
        finally:
            self._capturing_compiled_forward = prev

    def _active_per_shape_profiler(self):
        runner = getattr(self, "_cuda_graph_runner", None)
        if runner is None or not getattr(runner, "enable_profile_cuda_graph", False):
            return None
        return getattr(runner, "_profiler", None)

    def _num_warmups_before_capture(self) -> int:
        # The first captured shape warms one-time device state and measures
        # steady-state pool size on its second pass; compiled forwards compile
        # on pass 1 and run the compiled wrapper once before stream capture;
        # per-shape profiling uses a wait=2 schedule before its active window.
        if (
            not self._has_warmed_up
            or self._capturing_compiled_forward
            or self._active_per_shape_profiler() is not None
        ):
            return 2
        return 1

    def capture_profile_context(self, options):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            create_cuda_capture_profile,
        )

        return create_cuda_capture_profile(options)

    def finish_capture_profile(self, options, profile_context) -> None:
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            finish_cuda_capture_profile,
        )

        finish_cuda_capture_profile(options, profile_context)

    @abstractmethod
    def capture_session(self, stream: torch.Stream) -> Iterator[None]: ...

    @abstractmethod
    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn,
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None: ...

    @abstractmethod
    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool: ...

    @abstractmethod
    def replay_session(self) -> Iterator[None]: ...

    @abstractmethod
    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any: ...

    @abstractmethod
    def cleanup(self) -> None: ...
