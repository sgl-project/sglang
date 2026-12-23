"""Config-time override declarations for Molmo2."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    resolving_view,
)

logger = logging.getLogger(__name__)


@_register_for("Molmo2ForConditionalGeneration")
def _molmo2_overrides(server_args: Any, hf_config: Any) -> Dict[str, Any]:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if is_attention_backend_not_set(cfg):
        logger.info(
            "Use triton as default attention backend for Molmo2 "
            "(required for bidirectional image attention during prefill)."
        )
        overrides["attention_backend"] = "triton"
    elif cfg.attention_backend is None and cfg.prefill_attention_backend is None:
        overrides["prefill_attention_backend"] = "triton"
    return overrides
