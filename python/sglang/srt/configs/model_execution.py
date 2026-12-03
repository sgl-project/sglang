"""How each model in a process executes, resolved once per model.

A target and its draft live in one process and may need different choices
(different linear-attention kernels, for one). Each model's choices are
resolved once, before any of its workers is built, into an immutable
``ModelExecutionConfig``. The per-role table is installed in the ``model``
namespace; a runner's ``model_context()`` selects its model's entry, so code
that builds or runs a model reads the choice from a ``get_model()`` leaf
without knowing which model it belongs to.
"""

from __future__ import annotations

import enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Optional

import msgspec

from sglang.srt.layers.attention.linear.selection import (
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    linear_attn_model_facts,
    log_linear_attn_backends,
    select_linear_attn_backends,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnBackends

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


class ModelRole(enum.Enum):
    """Which model of the process: the served model or its speculative draft.

    Every draft runner of a process (one per step for multi-layer EAGLE)
    builds the same draft model, so they share one entry.
    """

    TARGET = "target"
    DRAFT = "draft"


class ModelExecutionConfig(msgspec.Struct, frozen=True, kw_only=True):
    """One model's resolved execution choices."""

    # None when the model runs no linear-attention kernels chosen by the flags.
    linear_attn_backends: Optional[LinearAttnBackends] = None
    # What the choice was resolved from; a runner checks its own model agrees.
    linear_attn_facts: Optional[LinearAttnModelFacts] = None


def resolve_model_execution_configs(
    model_configs: Mapping[ModelRole, ModelConfig],
) -> Mapping[ModelRole, ModelExecutionConfig]:
    """Resolve every model's choices from published config and model facts.

    Runs once per scheduler process, after the device is set and before any
    worker is built.
    """
    launch = LinearAttnLaunch.from_published()
    platform = LinearAttnPlatformFacts.probe()
    state_config = _recurrent_state_config(model_configs)
    return MappingProxyType(
        {
            role: _resolve_one(
                model_config,
                state_config=state_config.get(role, model_config),
                launch=launch,
                platform=platform,
            )
            for role, model_config in model_configs.items()
        }
    )


def _recurrent_state_config(
    model_configs: Mapping[ModelRole, ModelConfig],
) -> Mapping[ModelRole, ModelConfig]:
    """The config whose recurrent state each role's runner binds.

    A draft binds the target's recurrent state: a static draft shares the
    target's allocator and a unified plan carries the target's state, so the
    state's dtype is the target's even when the draft's checkpoint declares
    another one (a full-attention MTP draft's GDN metadata describes state it
    never uses). A target without recurrent state leaves a draft its own.
    """
    from sglang.srt.configs.hybrid_arch import mambaish_config

    target = model_configs.get(ModelRole.TARGET)
    if target is None or mambaish_config(target) is None:
        return {}
    return {role: target for role in model_configs}


def _resolve_one(
    model_config: ModelConfig,
    *,
    state_config: ModelConfig,
    launch: LinearAttnLaunch,
    platform: LinearAttnPlatformFacts,
) -> ModelExecutionConfig:
    from sglang.srt.configs.hybrid_arch import linear_state_dtype

    facts = linear_attn_model_facts(
        model_config, state_dtype_of=lambda: linear_state_dtype(state_config)
    )
    if facts is None:
        return ModelExecutionConfig()
    backends = select_linear_attn_backends(
        launch=launch, model=facts, platform=platform
    )
    log_linear_attn_backends(backends)
    return ModelExecutionConfig(linear_attn_backends=backends, linear_attn_facts=facts)


def roles_with_models(spec_algorithm: SpeculativeAlgorithm) -> tuple[ModelRole, ...]:
    """The roles a scheduler builds model runners for."""
    if spec_algorithm.has_draft_model():
        return (ModelRole.TARGET, ModelRole.DRAFT)
    return (ModelRole.TARGET,)


def model_execution_config(role: ModelRole) -> Optional[ModelExecutionConfig]:
    """The installed entry for ``role``, None if none was resolved."""
    from sglang.srt.runtime_context import get_model

    return get_model().execution_configs.get(role)
