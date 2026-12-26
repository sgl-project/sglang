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
    # Reads the resolved widths: a writer of them added after this step would
    # bypass the refusal. A non-positive width is named by the generic
    # --attn-dp-size check, not here.
    if cfg.attn_dp_size < 1 or cfg.attn_cp_size < 1:
        return {}
    attn_tp_size = cfg.tp_size // cfg.attn_dp_size // cfg.attn_cp_size
    if attn_tp_size != cfg.tp_size or cfg.dcp_size > 1:
        # The model shards its heads over --tp-size; the KV pool sizes over the
        # attention-TP width left after the DP, CP and DCP splits, so any split
        # narrower than TP makes the pool hold more heads than a rank writes.
        culprits = []
        if cfg.attn_dp_size > 1:
            culprits.append("--dwdp-size" if cfg.dwdp_size > 1 else "--attn-dp-size")
        if cfg.attn_cp_size > 1:
            culprits.append("--attn-cp-size")
        if cfg.dcp_size > 1:
            culprits.append("--dcp-size")
        width = attn_tp_size // max(1, cfg.dcp_size)
        width_text = f"{width} rank(s)" if width else "no attention rank"
        raise ValueError(
            f"ModernBERT shards its heads over --tp-size ({cfg.tp_size} ranks) while "
            f"the KV pool sizes over {width_text} after {' '.join(culprits)}, so the "
            "pool would hold more heads than each rank writes. Serve it with "
            f"{' '.join(f'{flag} 1' for flag in culprits)}."
        )
    return {}
