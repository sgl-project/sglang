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

from functools import lru_cache

import msgspec


class LayerVisit(msgspec.Struct, frozen=True):
    visit_id: int
    layer_id: int
    pass_idx: int


class LayerVisitPlan(msgspec.Struct, frozen=True):
    prelude: tuple[LayerVisit, ...]
    passes: tuple[tuple[LayerVisit, ...], ...]
    coda: tuple[LayerVisit, ...]
    state_layers: tuple[int, ...]

    @property
    def num_visits(self) -> int:
        return len(self.state_layers)

    def state_id(self, layer_id: int, pass_idx: int) -> int:
        """Keep first-pass and coda slots at their checkpoint indices."""
        if not 0 <= layer_id < len(self.prelude) + len(self.passes[0]) + len(self.coda):
            raise ValueError(f"Invalid physical layer {layer_id}")
        if pass_idx == 0:
            return layer_id
        core = self.passes[0]
        offset = layer_id - core[0].layer_id
        if not (0 < pass_idx < len(self.passes) and 0 <= offset < len(core)):
            raise ValueError(f"Invalid layer {layer_id} on pass {pass_idx}")
        return self.passes[pass_idx][offset].visit_id + len(self.coda)


@lru_cache(maxsize=32, typed=True)
def layer_visit_plan(depth: int, start: int, stop: int, passes: int) -> LayerVisitPlan:
    """Repeat [start, stop) in execution order, appending extra state after all physical layers."""
    if not 0 <= start < stop <= depth or passes < 1:
        raise ValueError(f"Invalid loop [{start}, {stop}) x {passes} at depth {depth}")
    core = tuple(range(start, stop))
    prelude = tuple(LayerVisit(i, i, 0) for i in range(start))
    cycles = tuple(
        tuple(LayerVisit(i + k * len(core), i, k) for i in core) for k in range(passes)
    )
    extra = core * (passes - 1)
    coda = tuple(LayerVisit(i + len(extra), i, 0) for i in range(stop, depth))
    return LayerVisitPlan(prelude, cycles, coda, tuple(range(depth)) + extra)


def iquest_plan(config) -> LayerVisitPlan:
    depth = config.num_hidden_layers
    return layer_visit_plan(depth, 0, depth, getattr(config, "loop_num", 2))


def nanbeige_plan(config) -> LayerVisitPlan:
    depth = config.num_hidden_layers
    return layer_visit_plan(depth, 0, depth, config.num_loops)


def full_stack_planner(architectures):
    if "IQuestLoopCoderForCausalLM" in architectures:
        return iquest_plan
    if (
        "NanbeigeForCausalLM" in architectures
        or "NanbeigeForSequenceClassification" in architectures
    ):
        return nanbeige_plan
    return None
