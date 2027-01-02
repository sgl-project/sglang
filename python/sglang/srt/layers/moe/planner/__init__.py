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
"""Declarative MoE execution, weight-layout, and capacity planner."""

from sglang.srt.layers.moe.planner.budget import (
    MoeCapacityBudget,
    compute_moe_capacity_budget,
)
from sglang.srt.layers.moe.planner.facts import (
    MoeForwardPhase,
    MoeLaunch,
    MoeModelFacts,
    MoePlatformFacts,
    ScaleSidecarKind,
    WeightLayoutClass,
)
from sglang.srt.layers.moe.planner.layout import (
    DESTRUCTIVE_WEIGHT_LAYOUTS,
    MOE_CAPABILITY_TABLE,
    MoeCapabilitySpec,
    can_share_weights_zero_copy,
    get_capability_spec,
    resolve_runner_weight_layout,
    validate_regime_layout_compatibility,
)
from sglang.srt.layers.moe.planner.selection import (
    MoeExecutionPlan,
    MoeFinalizeMode,
    MoeRegimeEntry,
    MoeRegimePlan,
    select_moe_execution_plan,
)

__all__ = [
    "DESTRUCTIVE_WEIGHT_LAYOUTS",
    "MOE_CAPABILITY_TABLE",
    "MoeCapabilitySpec",
    "MoeCapacityBudget",
    "MoeExecutionPlan",
    "MoeFinalizeMode",
    "MoeForwardPhase",
    "MoeLaunch",
    "MoeModelFacts",
    "MoePlatformFacts",
    "MoeRegimeEntry",
    "MoeRegimePlan",
    "ScaleSidecarKind",
    "WeightLayoutClass",
    "can_share_weights_zero_copy",
    "compute_moe_capacity_budget",
    "get_capability_spec",
    "resolve_runner_weight_layout",
    "select_moe_execution_plan",
    "validate_regime_layout_compatibility",
]
