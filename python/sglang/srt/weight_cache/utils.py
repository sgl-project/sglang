# SPDX-License-Identifier: Apache-2.0
"""Helpers for the weights a weight cache daemon shares: the guard of every
operation that changes them in place, and the quantization method of a weight."""

from __future__ import annotations

from typing import Any, Optional

from sglang.srt.runtime_context import get_model


def assert_weight_cache_inactive(op: str) -> None:
    """Refuse ``op`` while the weight cache is active: the model weights are the
    daemon's, shared with every engine attached to it, so changing them in place
    would change them for all of them."""
    mode = get_model().weight_cache_mode
    if mode != "off":
        raise RuntimeError(
            f"[weight_cache] {op} is not supported while the weight cache is "
            f"active (--weight-cache-mode {mode}): model weights are shared with "
            "the daemon and every co-attached engine, so changing them in place "
            "would corrupt them all. Restart with --weight-cache-mode off to use "
            "this operation."
        )


def weight_quant_method(model: Any, name: str) -> tuple[Any, str, Any]:
    """The module that holds weight ``name``, the weight's name in it, and that
    module's quantization method (None if it has none); the module and the
    method are None when ``model`` has no such module."""
    module_name, _, param_name = name.rpartition(".")
    try:
        module = model.get_submodule(module_name)
    except AttributeError:
        return None, param_name, None
    return module, param_name, getattr(module, "quant_method", None)


def post_load_packing(model: Any, name: str) -> Optional[str]:
    """The digest of the in-place re-layout process_weights_after_loading gave
    weight ``name``, when its module's quantization method declares one (see
    UnquantizedFusedMoEMethod.post_load_weight_packing); None otherwise."""
    module, param_name, quant_method = weight_quant_method(model, name)
    packing = getattr(quant_method, "post_load_weight_packing", None)
    return None if packing is None else packing(module, param_name)
