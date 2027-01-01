"""Registry for linear attention hybrid models (softmax + linear attention).

External models can register themselves without modifying SGLang core files:

    from sglang.srt.configs.linear_attn_model_registry import (
        register_linear_attn_model, LinearAttnModelSpec,
    )

    register_linear_attn_model(LinearAttnModelSpec(
        config_class=MyLinearAttnConfig,
        backend_class_name="sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend",
        arch_names=["MyLinearAttnForCausalLM"],
        uses_mamba_radix_cache=True,
        support_mamba_cache=True,
    ))

Prefix caching of the linear attention state (``--mamba-radix-cache-strategy``):

- ``no_buffer``: needs nothing from the backend, but not overlap scheduling,
  since the cache copies a slot the next batch may already be advancing. An
  explicit ``no_buffer`` requires ``--disable-overlap-schedule``; ``auto`` turns
  overlap off when it picks ``no_buffer``.
- ``extra_buffer`` and ``extra_buffer_lazy`` (``support_mamba_cache_extra_buffer=True``):
  keep overlap scheduling and use the same hooks. For each row of
  ``forward_batch.mamba_track_mask``, the backend must write the state at the
  tracked position into the row's track slot, in the same forward.
  ``MambaAttnBackendBase`` provides the hooks:

  - Extend: ``track_conv_states_extend`` copies the conv state (set
    ``conv_states_shape`` with the conv window length last). The recurrent
    state after ``forward_batch.mamba_track_aligned_lens()`` new tokens goes to
    the slot ``extend_track_slots`` returns.
  - Decode: ``track_mamba_state_decode`` copies both states after the step.

  A backend that skips this leaves stale states in the prefix cache.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class LinearAttnModelSpec:
    """Specification for a hybrid (softmax + linear attention) model."""

    config_class: type
    backend_class_name: str  # fully-qualified class name, lazily imported
    arch_names: list[str] = field(default_factory=list)
    uses_mamba_radix_cache: bool = True
    support_mamba_cache: bool = True
    # The backend fills the extra_buffer track slots (see the module docstring).
    support_mamba_cache_extra_buffer: bool = False
    unwrap_text_config: bool = False  # call get_text_config() before isinstance check
    hybrid_backend_class_name: str | None = None
    # Dotted name of ``fn(runner, full_attn_backend) -> AttentionBackend`` that may
    # replace the full-attention side (e.g. with a sparse-attention backend).
    full_attn_backend_factory_name: str | None = None
    config_predicate: Callable[[Any], bool] | None = None
    # Wraps a matched config that lacks the hybrid bookkeeping (mamba2_cache_params,
    # full_attention_layer_ids), e.g. a checkpoint's remote-code config.
    config_view: Callable[[Any], Any] | None = None


_LINEAR_ATTN_MODEL_REGISTRY: list[LinearAttnModelSpec] = []


def register_linear_attn_model(spec: LinearAttnModelSpec) -> None:
    _LINEAR_ATTN_MODEL_REGISTRY.append(spec)
    logger.debug(
        "Registered linear attn model: config=%s, backend=%s, archs=%s",
        spec.config_class.__name__,
        spec.backend_class_name.rsplit(".", 1)[-1],
        spec.arch_names,
    )


def get_linear_attn_config(hf_config: Any) -> Optional[tuple[LinearAttnModelSpec, Any]]:
    for spec in _LINEAR_ATTN_MODEL_REGISTRY:
        config = hf_config.get_text_config() if spec.unwrap_text_config else hf_config
        if isinstance(config, spec.config_class) and (
            spec.config_predicate is None or spec.config_predicate(config)
        ):
            if spec.config_view is not None:
                config = spec.config_view(config)
            return spec, config
    return None


def get_linear_attn_spec_by_arch(arch_name: str) -> Optional[LinearAttnModelSpec]:
    for spec in _LINEAR_ATTN_MODEL_REGISTRY:
        if arch_name in spec.arch_names:
            return spec
    return None


def get_linear_attn_spec(hf_config: Any) -> Optional[LinearAttnModelSpec]:
    """Spec for ``hf_config``: by architecture name, else by config class and predicate."""
    spec = get_linear_attn_spec_by_arch(hf_config.architectures[0])
    if spec is not None:
        return spec
    result = get_linear_attn_config(hf_config)
    return result[0] if result is not None else None


def import_backend_class(dotted_name: str) -> type:
    module_path, class_name = dotted_name.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)
