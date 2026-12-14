"""Config-time override declarations for ModernBERT.

Architectures: ModernBertModel, ModernBertForMaskedLM.
"""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    MODEL_OVERRIDES,
    _register_for,
    resolving_view,
)

# One KV pool and no prefix cache: the window runs inside the attention module, so
# the local layers never write a window pool and cannot see a cached prefix. Declared
# here because the --enable-hierarchical-cache check runs before the embedding spec.
MODEL_OVERRIDES.update(
    {
        "ModernBertModel": {
            "disable_hybrid_swa_memory": True,
            "disable_radix_cache": True,
        },
        "ModernBertForMaskedLM": {
            "disable_hybrid_swa_memory": True,
            "disable_radix_cache": True,
        },
    }
)


@_register_for("ModernBertModel", "ModernBertForMaskedLM")
def _modernbert_overrides(server_args: Any, hf_config: Any) -> dict:
    """Name ModernBERT when a flag it forces off collides with the user's, and
    refuse the attention layout its KV pool cannot size."""
    cfg = resolving_view(server_args)
    if cfg.enable_hierarchical_cache:
        # HiCache extends the radix cache this model declares off; the generic
        # check names only the flag it forced, not the model that forced it.
        raise ValueError(
            "ModernBERT has no usable prefix cache: its local layers window "
            "inside the attention module, so it runs with --disable-radix-cache "
            "and does not support --enable-hierarchical-cache."
        )
    if cfg.attn_dp_size > 1:
        # The model shards its heads over --tp and the KV pool over the
        # attention-TP width, so the two only agree at attention DP 1.
        raise ValueError(
            f"ModernBERT shards its attention over --tp while the KV pool sizes "
            f"over the attention-TP width, so --attn-dp-size {cfg.attn_dp_size} "
            "would give the pool more heads than each rank writes. Serve it with "
            "--attn-dp-size 1."
        )
    return {}
