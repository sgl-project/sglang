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
"""runner_backend utilities — phase → BaseGraphBackend resolution.

Centralizes per-phase backend resolution so platform overrides (NPU,
out-of-tree) and future backend additions can plug in without
modifying the runner files. Phase / backend identifiers used here
live in :mod:`.cuda_graph_config`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
    BaseBreakableGraphBackend,
)
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_memory

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )

logger = logging.getLogger(__name__)


def _resolve_breakable_backend_cls(
    phase: Literal["decode", "prefill"],
) -> type[BaseBreakableGraphBackend]:
    backend_cls = None
    if current_platform.is_out_of_tree():
        backend_cls = current_platform.get_breakable_graph_backend_cls(phase)

    if backend_cls is None:
        return BreakableCudaGraphBackend
    if not isinstance(backend_cls, type) or not issubclass(
        backend_cls, BaseBreakableGraphBackend
    ):
        raise TypeError(
            f"{type(current_platform).__name__}.get_breakable_graph_backend_cls"
            f"({phase!r}) must return a BaseBreakableGraphBackend subclass or None, "
            f"got {backend_cls!r}"
        )
    return backend_cls


def _needs_hicache_event_capture(model_runner: ModelRunner) -> bool:
    """Captured KDA state reads need graph-managed HiCache dependencies."""
    # KDA captures linear extend inside BCG, so the pool accessor's Python
    # layer wait runs only during capture. Replay needs explicit event waits.
    # Other linear backends break to eager extend and rerun the pool waits.
    # Captured metadata in unrelated backends (e.g. DeepSeek V4) does not mean
    # they capture KDA state reads and need this mechanism.
    backend = model_runner.attn_backend
    memory = get_memory()
    loads_layer_wise = (
        memory.enable_hierarchical_cache or memory.enable_unified_cache_external_linker
    )
    if not (
        loads_layer_wise
        and backend.use_captured_forward_metadata_for_breakable_cuda_graph
    ):
        return False

    from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

    return isinstance(getattr(backend, "linear_attn_backend", None), KDAAttnBackend)


def resolve_decode_backend(
    cuda_graph_runner: BaseCudaGraphRunner,
) -> BaseGraphBackend:
    """Pick a backend instance from cuda_graph_config['decode']['backend'].

    NPU device returns NPUCudaGraphBackend regardless of mode (only
    the Full-style backend is wired for NPU today).
    MLU likewise returns FullMLUGraphBackend regardless of mode.
    """
    model_runner = cuda_graph_runner.model_runner
    cfg = get_exec().graph.cuda_graph_config
    backend_name = cfg.decode.backend if cfg is not None else Backend.FULL

    enable_memory_saver = get_exec().features.enable_memory_saver

    if model_runner.device == "npu":
        import os

        from sglang.srt.hardware_backend.npu.npu_expert_cache import (
            get_npu_expert_cache_controller,
        )

        exp_graph_mode = os.environ.get(
            "SGLANG_NPU_EXPERT_ACLGRAPH_MODE", "breakable"
        ).strip().lower()
        use_breakable_npu = backend_name == Backend.BREAKABLE or (
            get_npu_expert_cache_controller().active and exp_graph_mode == "breakable"
        )
        if use_breakable_npu:
            from sglang.srt.hardware_backend.npu.graph_runner.breakable_npu_graph_backend import (
                BreakableNPUGraphBackend,
            )

            return BreakableNPUGraphBackend(
                cuda_graph_runner,
                enable_memory_saver=enable_memory_saver,
                debug_eager=get_exec().graph.debug_cuda_graph,
            )

        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        return NPUCudaGraphBackend(
            cuda_graph_runner, enable_memory_saver=enable_memory_saver
        )
    elif model_runner.device == "xpu":
        if backend_name not in (Backend.FULL, Backend.DISABLED):
            raise ValueError(
                f"XPU decode graph only supports 'full', got '{backend_name}'"
            )
        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend import (
            FullXPUGraphBackend,
        )

        return FullXPUGraphBackend(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
        )

    elif model_runner.device == "mlu":
        from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
            FullMLUGraphBackend,
        )

        return FullMLUGraphBackend(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
        )

    if backend_name == Backend.BREAKABLE:
        breakable_backend_cls = _resolve_breakable_backend_cls(Phase.DECODE)
        return breakable_backend_cls(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=get_exec().graph.debug_cuda_graph,
        )

    # Callers decide whether to construct a graph runner. Explicit construction
    # with a disabled config (e.g. the draft-runner test harness) historically
    # uses the full backend; retiring TCPCG must preserve that behavior.
    if backend_name not in (Backend.FULL, Backend.DISABLED):
        raise ValueError(f"Unsupported decode graph backend: {backend_name}")

    full_backend_cls = None
    if current_platform.is_out_of_tree():
        full_backend_cls = current_platform.get_full_graph_backend_cls()

    if full_backend_cls is None:
        full_backend_cls = FullCudaGraphBackend

    return full_backend_cls(
        cuda_graph_runner,
        enable_memory_saver=enable_memory_saver,
    )


def resolve_prefill_backend(
    cuda_graph_runner: BaseCudaGraphRunner,
) -> BaseGraphBackend:
    """Pick a backend instance from cuda_graph_config['prefill']['backend']."""
    model_runner = cuda_graph_runner.model_runner
    cfg = get_exec().graph.cuda_graph_config
    backend_name = cfg.prefill.backend if cfg is not None else Backend.BREAKABLE

    enable_memory_saver = get_exec().features.enable_memory_saver

    if model_runner.device == "npu":
        if backend_name != Backend.BREAKABLE:
            raise ValueError(
                f"NPU prefill graph only supports 'breakable', got '{backend_name}'"
            )
        from sglang.srt.hardware_backend.npu.graph_runner.breakable_npu_graph_backend import (
            BreakableNPUGraphBackend,
        )

        return BreakableNPUGraphBackend(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=get_exec().graph.debug_cuda_graph,
        )

    if model_runner.device == "xpu":
        if backend_name == Backend.BREAKABLE:
            from sglang.srt.hardware_backend.xpu.graph_runner.breakable_xpu_graph_backend import (
                BreakableXPUGraphBackend,
            )

            return BreakableXPUGraphBackend(
                cuda_graph_runner,
                enable_memory_saver=enable_memory_saver,
                debug_eager=get_exec().graph.debug_cuda_graph,
            )
        if backend_name == Backend.FULL:
            from sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend import (
                FullXPUGraphBackend,
            )

            return FullXPUGraphBackend(
                cuda_graph_runner,
                enable_memory_saver=enable_memory_saver,
                reuse_output_buffer=True,
            )
        raise ValueError(
            f"XPU prefill graph only supports 'breakable' and 'full', got '{backend_name}'"
        )

    if backend_name == Backend.BREAKABLE:
        breakable_backend_cls = _resolve_breakable_backend_cls(Phase.PREFILL)
        return breakable_backend_cls(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=get_exec().graph.debug_cuda_graph,
            enable_hicache_event_capture=_needs_hicache_event_capture(
                cuda_graph_runner.model_runner
            ),
        )
    if backend_name == Backend.FULL:
        return FullCudaGraphBackend(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            reuse_output_buffer=True,
        )
    raise ValueError(f"Unsupported prefill graph backend: {backend_name}")
