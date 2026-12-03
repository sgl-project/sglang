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
"""Run a model's decoder-layer stack in the order its build planned.

A model that runs its layers through :func:`run_layer_stack` gets one
execution path for eager, CUDA-graph capture and runners that call the
model's ``forward`` directly. The runner owns the per-layer
expert-distribution recorder scope, so every layer invocation, repeated ones
included, is attributed to its own layer, and applies the plan that
``make_layers`` attached to the stack (``layers.loop_plan``, see
``training_free_loop``). Without a plan it is the plain in-order loop.
"""

from __future__ import annotations

from typing import Callable

import torch

# ``call_layer(i, hidden_states)`` runs layer ``i`` with the model's own
# per-call arguments and returns its hidden-state output.
CallLayer = Callable[[int, torch.Tensor], torch.Tensor]


def loop_plan_of(layers: torch.nn.Module):
    """The training-free loop plan ``make_layers`` attached, or None."""

    return getattr(layers, "loop_plan", None)


def run_layer_stack(
    layers: torch.nn.Module,
    start_layer: int,
    end_layer: int,
    hidden_states: torch.Tensor,
    forward_batch,
    call_layer: CallLayer,
    *,
    capturing: bool = False,
) -> torch.Tensor:
    """Run layers ``[start_layer, end_layer)`` from ``hidden_states``.

    ``capturing`` is True when the model captures aux hidden states this
    forward; the loop does not support it.
    """

    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )

    recorder = get_global_expert_distribution_recorder()

    def run_layers(layer_ids: range, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer_id in layer_ids:
            with recorder.with_current_layer(layer_id):
                hidden_states = call_layer(layer_id, hidden_states)
        return hidden_states

    layer_ids = range(start_layer, end_layer)
    plan = loop_plan_of(layers)
    if plan is None:
        # No loop plan: run the layers once, in order.
        return run_layers(layer_ids, hidden_states)
    # The plan runs the layers outside its windows once and loops each window.
    return plan.run(
        layer_ids, hidden_states, forward_batch, run_layers, capturing=capturing
    )
