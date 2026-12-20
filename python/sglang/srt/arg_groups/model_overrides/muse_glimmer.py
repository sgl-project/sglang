"""Config-time override declarations for muse_glimmer."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM")
def _muse_glimmer_fp4_gemm_runner_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    platform = get_platform()
    if platform.is_sm120 and cfg.fp4_gemm_runner_backend == "auto":
        if platform.device_sm == 121:
            # GB10: Marlin takes 64 rows per launch and re-reads the weight for
            # the rest, so DFlash decode stops scaling past 12 requests.
            logger.info(
                "Use flashinfer_cutlass as FP4 GEMM runner backend on SM121 "
                "for Muse Glimmer"
            )
            return {"fp4_gemm_runner_backend": "flashinfer_cutlass"}
        logger.info("Use marlin as FP4 GEMM runner backend on SM120 for Muse Glimmer")
        return {"fp4_gemm_runner_backend": "marlin"}
    return {}
