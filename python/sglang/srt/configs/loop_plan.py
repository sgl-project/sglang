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
"""Static traversal and state numbering for a repeated decoder region."""

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import msgspec


class LayerStep(msgspec.Struct, frozen=True):
    """One planned execution of a physical layer, numbered in forward order."""

    step_id: int
    layer_id: int
    pass_idx: int


class LoopPlan(msgspec.Struct, frozen=True):
    """Execution order and the unshared state layout for a repeated decoder core."""

    prelude: tuple[LayerStep, ...]
    passes: tuple[tuple[LayerStep, ...], ...]
    coda: tuple[LayerStep, ...]
    slot_to_layer: tuple[int, ...]

    @property
    def num_passes(self) -> int:
        return len(self.passes)

    @property
    def num_steps(self) -> int:
        return len(self.slot_to_layer)

    def state_slot(self, layer_id: int, pass_idx: int) -> int:
        """Keep first-pass and coda slots at their checkpoint indices."""
        core = self.passes[0]
        depth = len(self.prelude) + len(core) + len(self.coda)
        if not 0 <= layer_id < depth:
            raise ValueError(f"Invalid physical layer {layer_id}")
        if pass_idx == 0:
            return layer_id
        offset = layer_id - core[0].layer_id
        if not (0 < pass_idx < self.num_passes and 0 <= offset < len(core)):
            raise ValueError(f"Invalid layer {layer_id} on pass {pass_idx}")
        return depth + (pass_idx - 1) * len(core) + offset


@lru_cache(maxsize=32, typed=True)
def build_loop_plan(
    depth: int, core_start: int, core_end: int, num_passes: int
) -> LoopPlan:
    """Repeat [core_start, core_end) and reserve physical slots before extra passes."""
    if not 0 <= core_start < core_end <= depth or num_passes < 1:
        raise ValueError(
            f"Invalid loop [{core_start}, {core_end}) x {num_passes} at depth {depth}"
        )
    core = tuple(range(core_start, core_end))
    prelude = tuple(LayerStep(i, i, 0) for i in range(core_start))
    passes = tuple(
        tuple(
            LayerStep(layer_id + pass_idx * len(core), layer_id, pass_idx)
            for layer_id in core
        )
        for pass_idx in range(num_passes)
    )
    extra_layers = core * (num_passes - 1)
    coda = tuple(LayerStep(i + len(extra_layers), i, 0) for i in range(core_end, depth))
    return LoopPlan(prelude, passes, coda, tuple(range(depth)) + extra_layers)


def build_iquest_loop_plan(config) -> LoopPlan:
    depth = config.num_hidden_layers
    return build_loop_plan(depth, 0, depth, getattr(config, "loop_num", 2))


def build_nanbeige_loop_plan(config) -> LoopPlan:
    depth = config.num_hidden_layers
    return build_loop_plan(depth, 0, depth, config.num_loops)


def get_full_stack_loop_builder(
    architectures: Sequence[str] | None,
) -> Callable[[Any], LoopPlan] | None:
    if not architectures:
        return None
    if "IQuestLoopCoderForCausalLM" in architectures:
        return build_iquest_loop_plan
    if (
        "NanbeigeForCausalLM" in architectures
        or "NanbeigeForSequenceClassification" in architectures
    ):
        return build_nanbeige_loop_plan
    return None
