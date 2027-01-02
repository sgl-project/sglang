"""How each model in a process executes, resolved once per model.

A target and its draft share a process and may need different choices. Each
model's choices are resolved before its workers are built into an immutable
``ModelExecutionConfig``; a runner's ``model_context()`` selects its entry, so
code reads a ``get_model()`` leaf without knowing which model it serves.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import functools
import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Optional

import msgspec

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.attention.linear.selection import (
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    linear_attn_model_facts,
    log_linear_attn_backends,
    select_linear_attn_backends,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnBackends
from sglang.srt.layers.moe.planner.facts import (
    MoeLaunch,
    MoeModelFacts,
    MoePlatformFacts,
)
from sglang.srt.layers.moe.planner.selection import (
    MoeExecutionPlan,
    select_moe_execution_plan,
)
from sglang.srt.layers.moe.utils import (
    MoeBackends,
    draft_build_moe_backends,
    draft_moe_backends,
    moe_backends_from_flags,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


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
    # The MoE choices the model's layers are built with.
    moe_backends: Optional[MoeBackends] = None
    # Declarative MoE execution, layout, and capacity plan resolved in shadow
    # mode (None for dense models or when MoE model facts are unavailable).
    moe_plan: Optional[MoeExecutionPlan] = None
    # The model's shared-expert layout, decided under those MoE choices.
    shared_experts: Optional[SharedExpertsConfig] = None
    # This model's resolved quantization method, bound as
    # ``get_model().quantization`` in its scope (None when unquantized).
    quantization: Optional[str] = None


def resolve_model_execution_configs(
    model_configs: Mapping[ModelRole, ModelConfig],
) -> Mapping[ModelRole, ModelExecutionConfig]:
    """Resolve every model's choices from published config and model facts.

    Runs once per scheduler process, after the device is set and before any
    worker is built.
    """
    from sglang.srt.hardware_backend.mlx.runtime import use_mlx

    if use_mlx():
        # MLX quantizes natively; record the launch's method for each role.
        return MappingProxyType(
            {
                role: ModelExecutionConfig(
                    moe_backends=build_moe_backends(role),
                    shared_experts=SharedExpertsConfig(),
                    quantization=_launch_quantization(role),
                )
                for role in model_configs
            }
        )
    launch = LinearAttnLaunch.from_published()
    platform = LinearAttnPlatformFacts.probe()
    state_config = _recurrent_state_config(model_configs)
    return MappingProxyType(
        {
            role: _with_moe_and_layout(
                role,
                model_config,
                _resolve_one(
                    model_config,
                    state_config=state_config.get(role, model_config),
                    launch=launch,
                    platform=platform,
                ),
            )
            for role, model_config in model_configs.items()
        }
    )


def _launch_quantization(role: ModelRole) -> Optional[str]:
    from sglang.srt.runtime_context import get_model, get_spec

    if role is ModelRole.DRAFT:
        return get_spec().speculative_draft_model_quantization
    return get_model().quantization


def _recurrent_state_config(
    model_configs: Mapping[ModelRole, ModelConfig],
) -> Mapping[ModelRole, ModelConfig]:
    """The config whose recurrent state each role's runner binds.

    A draft binds the target's recurrent state, so its state dtype is the
    target's even when the draft's checkpoint declares another. A target
    without recurrent state leaves a draft its own.
    """
    from sglang.srt.configs.hybrid_arch import mambaish_config

    target = model_configs.get(ModelRole.TARGET)
    if target is None or mambaish_config(target) is None:
        return {}
    return {role: target for role in model_configs}


def _with_moe_and_layout(
    role: ModelRole, model_config: ModelConfig, entry: ModelExecutionConfig
) -> ModelExecutionConfig:
    moe_backends = build_moe_backends(role)
    moe_plan = _resolve_shadow_moe_plan(role, model_config, moe_backends)
    return msgspec.structs.replace(
        entry,
        moe_backends=moe_backends,
        moe_plan=moe_plan,
        shared_experts=resolve_role_shared_experts(role, model_config, moe_backends),
        quantization=model_config.quantization,
    )


def _resolve_shadow_moe_plan(
    role: ModelRole, model_config: ModelConfig, moe_backends: MoeBackends
) -> Optional[MoeExecutionPlan]:
    """Resolve a declarative MoE execution plan in read-only shadow mode.

    Returns None for dense models or test stand-ins without MoE geometry, and
    never alters ``moe_backends`` or ``shared_experts``.
    """
    try:
        model_facts = MoeModelFacts.from_model_config(
            model_config, is_draft=(role is ModelRole.DRAFT)
        )
        if model_facts is None:
            return None
        launch = MoeLaunch.from_published(moe_backends=moe_backends)
        platform = MoePlatformFacts.probe()
        return select_moe_execution_plan(
            launch=launch,
            model_facts=model_facts,
            platform_facts=platform,
            resolved_backends=moe_backends,
        )
    except Exception:
        logger.debug(
            "Skipping shadow MoE execution plan for role=%s",
            role.value,
            exc_info=True,
        )
        return None


def resolve_role_shared_experts(
    role: ModelRole, model_config: ModelConfig, moe_backends: MoeBackends
) -> SharedExpertsConfig:
    """The role's shared-expert layout, asked of its model class under the MoE
    choices its layers are built with, with the quant config its loader builds
    it with."""
    from sglang.srt.model_executor.model_runner_components.load_model_utils import (
        build_model_selection_load_config,
        legacy_gpu_dtype,
    )
    from sglang.srt.model_loader.loader import resolve_model_shared_experts
    from sglang.srt.runtime_context import get_device, get_model, get_spec

    load_format = (
        get_spec().speculative_draft_load_format if role is ModelRole.DRAFT else None
    )
    # The runner builds the model in the dtype this device supports; its quant
    # config is validated against that dtype, so resolve with the same one.
    runner_dtype = legacy_gpu_dtype(get_device().device)
    if runner_dtype is not None:
        model_config = copy.copy(model_config)
        model_config.dtype = runner_dtype
    with get_model().override(moe_backends=moe_backends):
        return resolve_model_shared_experts(
            model_config, build_model_selection_load_config(load_format)
        )


def build_moe_backends(role: ModelRole) -> MoeBackends:
    """The MoE choices a role's layers are built with: the process's for the
    served model; for a draft, its own runner and/or all-to-all backend as its
    algorithm declares (``draft_builds_with_own_moe_backends``).
    """
    target = moe_backends_from_flags()
    if role is ModelRole.TARGET:
        return target
    own_runner, own_a2a = draft_builds_with_own_moe_backends()
    return draft_build_moe_backends(
        draft_moe_backends(target, own_runner=own_runner, own_a2a=own_a2a)
    )


def draft_builds_with_own_moe_backends() -> tuple[bool, bool]:
    """(own runner, own all-to-all) for the configured algorithm's draft, as
    the algorithm declares it (a registered algorithm may override it)."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    return algorithm.draft_builds_with_own_moe_backends()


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


def draft_moe_backend_names() -> tuple[str, str]:
    """(runner, all-to-all) names the draft is built and run with: its
    resolved entry; without one (tools and tests that resolve no table), the
    speculative flags, else the target's."""
    from sglang.srt.runtime_context import get_exec, get_spec

    entry = model_execution_config(ModelRole.DRAFT)
    if entry is not None and entry.moe_backends is not None:
        backends = entry.moe_backends
        return backends.runner_backend.value, backends.a2a_backend.value
    return (
        get_spec().speculative_moe_runner_backend or get_exec().moe.moe_runner_backend,
        get_spec().speculative_moe_a2a_backend or get_exec().moe.moe_a2a_backend,
    )


def target_model_quantization() -> Optional[str]:
    """The target's resolved quantization method, even in a draft scope.
    Without an installed entry, use the launch's resolved ``--quantization``."""
    from sglang.srt.runtime_context import published_quantization

    entry = model_execution_config(ModelRole.TARGET)
    if entry is not None:
        return entry.quantization
    return published_quantization()


def model_execution_config(role: ModelRole) -> Optional[ModelExecutionConfig]:
    """The installed entry for ``role``, None if none was resolved (including
    before anything was published)."""
    from sglang.srt.runtime_context import get_context, get_model

    if not get_context().is_config_namespace_published("model"):
        return None
    return get_model().execution_configs.get(role)


def entry_leaf_values(entry: Optional[ModelExecutionConfig]) -> dict:
    """The ``get_model()`` leaves that select ``entry`` (None: no entry)."""
    values = {
        "linear_attn_backends": (
            entry.linear_attn_backends if entry is not None else None
        )
    }
    if entry is not None:
        values["quantization"] = entry.quantization
    if entry is not None and entry.shared_experts is not None:
        values["shared_experts"] = entry.shared_experts
    if entry is not None and entry.moe_backends is not None:
        values["moe_backends"] = entry.moe_backends
    return values


@contextlib.contextmanager
def model_role_scope(role: ModelRole):
    """Select ``role``'s installed entry for work on that model outside its
    runner, restoring the previous values on exit (including on exceptions).
    Selects nothing when no entry was resolved."""
    from sglang.srt.runtime_context import get_model

    entry = model_execution_config(role)
    if entry is None:
        yield
        return
    with get_model().override(**entry_leaf_values(entry)):
        yield


def draft_model_scope():
    """``model_role_scope`` for the process's speculative draft."""
    return model_role_scope(ModelRole.DRAFT)


def in_draft_model_scope(fn):
    """Run ``fn`` in ``draft_model_scope()``: for draft-only work outside the
    draft runner's forward (a worker helper, or a hook the target calls)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with draft_model_scope():
            return fn(*args, **kwargs)

    return wrapper
