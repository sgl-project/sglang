"""Config-time override declarations for IQuestLoopCoder."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)

logger = logging.getLogger(__name__)

# Avoid over-provisioning the SWA pool under the 0.8 fallback on small-window checkpoints.
_SMALL_WINDOW_MAX = 1024
_SMALL_WINDOW_SWA_FULL_TOKENS_RATIO = 0.2


@_register_for("IQuestLoopCoderForCausalLM")
def _iquest_loopcoder_overrides(server_args: Any, hf_config: Any) -> Dict[str, Any]:
    from sglang.srt.configs.model_config import _loop_swa_params

    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    loop_swa = _loop_swa_params(getattr(hf_config, "architectures", None), hf_config)
    if (
        cfg.swa_full_tokens_ratio is None
        and not cfg.disable_hybrid_swa_memory
        and loop_swa is not None
        and loop_swa[1] <= _SMALL_WINDOW_MAX
    ):
        overrides["swa_full_tokens_ratio"] = _SMALL_WINDOW_SWA_FULL_TOKENS_RATIO
        logger.info(
            "Setting swa_full_tokens_ratio to %s for IQuestLoopCoderForCausalLM "
            "(loop_window_size=%s).",
            _SMALL_WINDOW_SWA_FULL_TOKENS_RATIO,
            loop_swa[1],
        )
    return overrides
