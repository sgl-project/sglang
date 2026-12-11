# SPDX-License-Identifier: Apache-2.0

"""Strict/warning validation for uninitialized model parameters after weight loading."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator, Mapping, Optional

import msgspec
import torch
from torch import nn

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DERIVED_QUANT_PARAM_SUFFIXES = ("blockscale_swizzled",)
_ONLINE_FP8_MOE_SCALE_SUFFIXES = frozenset(
    {
        "w13_weight_scale",
        "w2_weight_scale",
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
        "w13_weight_scale1",
        "w2_weight_scale1",
    }
)
_ONLINE_INT8_MOE_SCALE_SUFFIXES = frozenset(
    {
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    }
)
_HIP_EXTRA_MOE_SCALE_SUFFIXES = frozenset(
    {
        "w13_weight_scale1",
        "w2_weight_scale1",
    }
)
_DRAFT_SHARED_PARAM_MARKERS = ("embed_tokens", "lm_head")


class _ValidationScope(msgspec.Struct):
    model_checked: bool = False
    checked_model_ids: set[int] = msgspec.field(default_factory=set)
    is_draft_model: bool = False


_ALLOW_PARTIAL_WEIGHT_LOAD: ContextVar[bool] = ContextVar(
    "_ALLOW_PARTIAL_WEIGHT_LOAD", default=False
)
_VALIDATION_SCOPE: ContextVar[Optional[_ValidationScope]] = ContextVar(
    "_VALIDATION_SCOPE", default=None
)


@contextmanager
def allow_partial_weight_load() -> Iterator[None]:
    """Suppress unloaded-parameter checks during partial online weight updates."""
    token = _ALLOW_PARTIAL_WEIGHT_LOAD.set(True)
    try:
        yield
    finally:
        _ALLOW_PARTIAL_WEIGHT_LOAD.reset(token)


def is_partial_weight_load() -> bool:
    return _ALLOW_PARTIAL_WEIGHT_LOAD.get()


@contextmanager
def weight_load_validation_scope(
    *, is_draft_model: Optional[bool] = None
) -> Iterator[_ValidationScope]:
    parent = _VALIDATION_SCOPE.get()
    resolved_is_draft = (
        parent.is_draft_model
        if is_draft_model is None and parent is not None
        else bool(is_draft_model)
    )
    scope = _ValidationScope(is_draft_model=resolved_is_draft)
    token = _VALIDATION_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _VALIDATION_SCOPE.reset(token)
        if parent is not None:
            if scope.model_checked:
                parent.model_checked = True
            parent.checked_model_ids.update(scope.checked_model_ids)


def mark_model_weights_checked(model: Optional[nn.Module] = None) -> None:
    scope = _VALIDATION_SCOPE.get()
    if scope is None:
        return
    if model is not None:
        scope.checked_model_ids.add(id(model))
    else:
        scope.model_checked = True


def _is_model_checked(scope: _ValidationScope, model: nn.Module) -> bool:
    return scope.model_checked or id(model) in scope.checked_model_ids


def _is_expected_unloaded_param(
    name: str,
    param: Optional[torch.Tensor],
    quant_config: Any,
    *,
    is_draft_model: bool = False,
) -> bool:
    if param is not None and getattr(param, "_skip_weight_check", False):
        return True
    leaf = name.rsplit(".", 1)[-1]
    if leaf.endswith(_DERIVED_QUANT_PARAM_SUFFIXES):
        return True
    # ROCm allocates column-scale placeholders that only receive a weight_loader
    # on serialized HIP INT4 checkpoints.
    if (
        param is not None
        and leaf in _HIP_EXTRA_MOE_SCALE_SUFFIXES
        and getattr(param, "weight_loader", None) is None
    ):
        return True
    if quant_config is not None:
        if (
            getattr(quant_config, "is_checkpoint_fp8_serialized", True) is False
            and leaf in _ONLINE_FP8_MOE_SCALE_SUFFIXES
        ):
            return True
        if (
            getattr(quant_config, "is_checkpoint_int8_serialized", True) is False
            and leaf in _ONLINE_INT8_MOE_SCALE_SUFFIXES
        ):
            return True
    if is_draft_model and any(marker in name for marker in _DRAFT_SHARED_PARAM_MARKERS):
        return True
    return False


def _format_unloaded_message(
    unloaded: list[str],
    *,
    message_prefix: str,
    max_display: Optional[int] = None,
) -> str:
    if max_display is not None and len(unloaded) > max_display:
        shown = unloaded[:max_display]
        return (
            f"{message_prefix} ({len(unloaded)} total, showing first "
            f"{max_display}): {shown}"
        )
    return f"{message_prefix}: {unloaded}"


def handle_unloaded_weights(
    unloaded_params: Iterable[str],
    *,
    model: Optional[nn.Module] = None,
    params_dict: Optional[Mapping[str, torch.Tensor]] = None,
    message_prefix: str = "Some weights are not initialized from checkpoints",
    log: Optional[logging.Logger] = None,
    max_display: Optional[int] = None,
) -> None:
    """Enforce or warn on unloaded model parameters according to env config."""
    mark_model_weights_checked(model)
    if is_partial_weight_load():
        return

    quant_config = getattr(model, "quant_config", None) if model is not None else None
    resolved_params = params_dict
    if resolved_params is None and model is not None:
        resolved_params = dict(model.named_parameters(remove_duplicate=False))

    remaining = []
    for name in unloaded_params:
        param = resolved_params.get(name) if resolved_params is not None else None
        if _is_expected_unloaded_param(name, param, quant_config):
            continue
        remaining.append(name)

    if not remaining:
        return

    sorted_remaining = sorted(set(remaining))
    msg = _format_unloaded_message(
        sorted_remaining,
        message_prefix=message_prefix,
        max_display=max_display,
    )
    if not envs.SGLANG_DISABLE_STRICT_WEIGHT_LOAD.get():
        raise RuntimeError(
            f"{msg}. Set SGLANG_DISABLE_STRICT_WEIGHT_LOAD=true to downgrade to a warning."
        )
    (log or logger).warning("%s", msg)


def validate_model_loaded_weights(
    model: nn.Module,
    loaded_params: Any,
    *,
    is_draft_model: bool = False,
    log: Optional[logging.Logger] = None,
) -> None:
    """Loader-level fallback check for models returning loaded parameter names."""
    if is_partial_weight_load():
        return
    if not isinstance(model, nn.Module):
        return
    if not isinstance(loaded_params, (set, frozenset, list, tuple)):
        return
    if not all(isinstance(name, str) for name in loaded_params):
        return

    loaded_set = set(loaded_params)
    quant_config = getattr(model, "quant_config", None)

    # Group alias names by Parameter identity so tied weights count as loaded
    # whichever alias the model recorded in loaded_params.
    names_by_param_id: dict[int, list[str]] = {}
    param_by_id: dict[int, torch.Tensor] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        pid = id(param)
        names_by_param_id.setdefault(pid, []).append(name)
        param_by_id[pid] = param

    unloaded: list[str] = []
    for pid, alias_names in names_by_param_id.items():
        if any(alias in loaded_set for alias in alias_names):
            continue
        param = param_by_id[pid]
        if any(
            _is_expected_unloaded_param(
                alias, param, quant_config, is_draft_model=is_draft_model
            )
            for alias in alias_names
        ):
            continue
        unloaded.append(alias_names[0])

    if not unloaded:
        mark_model_weights_checked(model)
        return

    handle_unloaded_weights(
        unloaded,
        model=model,
        message_prefix=(
            f"Some weights are not initialized from checkpoints in "
            f"{type(model).__name__}"
        ),
        log=log,
    )


def run_model_load_weights(
    model: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    is_draft_model: Optional[bool] = None,
    log: Optional[logging.Logger] = None,
) -> Any:
    """Invoke model.load_weights and run fallback validation if not checked."""
    with weight_load_validation_scope(is_draft_model=is_draft_model) as scope:
        loaded_params = model.load_weights(weights)
    if not _is_model_checked(scope, model):
        validate_model_loaded_weights(
            model,
            loaded_params,
            is_draft_model=scope.is_draft_model,
            log=log,
        )
    return loaded_params
