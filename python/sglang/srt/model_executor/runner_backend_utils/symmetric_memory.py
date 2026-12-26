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
"""Symmetric-memory routing policy for CUDA graph backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )


def should_use_dedicated_symmetric_memory_graph_pool(
    cuda_graph_runner: BaseCudaGraphRunner,
) -> bool:
    return (
        is_cuda()
        and is_symmetric_memory_enabled()
        and get_parallel().tp_group.world_size > 1
    )


def should_prime_symmetric_memory_graph(
    cuda_graph_runner: BaseCudaGraphRunner,
) -> bool:
    # Ordinary graphs keep one capture because kernels may retain graph-scoped state.
    return (
        should_use_dedicated_symmetric_memory_graph_pool(cuda_graph_runner)
        and cuda_graph_runner.model_runner.spec_algorithm.is_speculative()
    )
