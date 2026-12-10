"""Config-time override declarations for lara_mini."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view


@_register_for("LaraMiniForCausalLM")
def _lara_mini_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    # The shared expert is TP-sharded and completed by the layer's all-reduce,
    # which all-to-all expert dispatch replaces.
    if cfg.moe_a2a_backend != "none":
        raise ValueError("Lara Mini does not support --moe-a2a-backend.")
    return {}
