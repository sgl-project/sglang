"""Validate the parallel configuration for Apertus 1.5."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    register_model_override,
    resolving_view,
)


@register_model_override("Apertus1p5ForConditionalGeneration")
def _apertus1p5_overrides(server_args: Any, hf_config: Any) -> dict:
    # Media code lookups reduce across the full TP group. Attention DP ranks
    # can receive different modalities and enter different collectives.
    if resolving_view(server_args).attn_dp_size > 1:
        raise ValueError(
            "Apertus 1.5 does not support attention data parallelism. "
            "Use --attn-dp-size 1."
        )
    return {}
