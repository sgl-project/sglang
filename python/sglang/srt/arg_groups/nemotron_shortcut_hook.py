from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    is_attention_backend_not_set,
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

_NVFP4_QUANTIZATIONS = ("modelopt_fp4", "modelopt_mixed")
_CUTEDSL_QUANTIZATIONS = (*_NVFP4_QUANTIZATIONS, "mxfp8")


def apply_nemotron_shortcut_launch_defaults(server_args: Any) -> None:
    """Defaults that serve the checkpoint without backend flags; explicit flags
    take precedence."""
    model_config = model_config_of(server_args)
    if model_config.hf_text_config.model_type != TEXT_MODEL_TYPE:
        return
    cfg = resolving_view(server_args)
    defaults = {}
    quantization = cfg.quantization
    if quantization is None and not cfg._quantization_explicitly_unset:
        # The CuTe-DSL MoE check runs before the checkpoint's quantization is
        # detected, so resolve it here.
        quantization = model_config.quantization
        if quantization is not None:
            defaults["quantization"] = quantization
    moe_runner_backend = cfg.moe_runner_backend
    if moe_runner_backend == "auto":
        moe_runner_backend = _experts_backend(quantization)
        defaults["moe_runner_backend"] = moe_runner_backend
    if get_platform().is_sm90 and is_attention_backend_not_set(cfg):
        # SDSA subclasses the TRT-LLM MHA backend; its sparse core runs on FA4 here.
        defaults["attention_backend"] = "trtllm_mha"
    if cfg.speculative_algorithm is not None:
        defaults.update(_mtp_defaults(cfg, model_config.hf_text_config, quantization))
    if defaults:
        declare_resolution(server_args, "nemotron_shortcut_launch_defaults", **defaults)
        logger.info("Nemotron Shortcut launch defaults: %s", defaults)
    _default_per_token_activation(moe_runner_backend, quantization)


def _experts_backend(quantization) -> str:
    """The experts' soft-clamped squared ReLU runs on CuTe-DSL (quantized, Blackwell),
    Marlin (NVFP4 as W4A16, Hopper) or Triton (BF16); auto would pick
    flashinfer_trtllm, which lacks it."""
    if get_platform().is_sm90 and quantization in _NVFP4_QUANTIZATIONS:
        return "marlin"
    return "flashinfer_cutedsl" if quantization in _CUTEDSL_QUANTIZATIONS else "triton"


def _mtp_defaults(cfg: Any, text_config: Any, quantization) -> dict:
    """The MTP head ships in the target checkpoint with one repeated layer
    trained for num_nextn_predict_layers chain steps."""
    defaults = {}
    if cfg.speculative_draft_model_path is None:
        defaults["speculative_draft_model_path"] = cfg.model_path
    if cfg.speculative_moe_runner_backend is None:
        # Hopper: the MTP head's NVFP4 experts run on Marlin like the target's.
        defaults["speculative_moe_runner_backend"] = (
            "marlin"
            if get_platform().is_sm90 and quantization in _NVFP4_QUANTIZATIONS
            else "triton"
        )
    if (
        cfg.speculative_num_steps is None
        and cfg.speculative_eagle_topk is None
        and cfg.speculative_num_draft_tokens is None
    ):
        steps = text_config.num_nextn_predict_layers
        defaults.update(
            speculative_num_steps=steps,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=steps + 1,
        )
    return defaults


def _default_per_token_activation(moe_runner_backend: str, quantization) -> None:
    """Per-token NVFP4 activation scales for the experts on CuTe-DSL MoE; an
    explicit SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION takes precedence."""
    if (
        moe_runner_backend != "flashinfer_cutedsl"
        or quantization not in _NVFP4_QUANTIZATIONS
        or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.is_set()
    ):
        return
    # The checkpoint calibrated the down_proj input scale on router-weighted
    # activations; FlashInfer applies the router weight after GEMM2, so a
    # static scale can saturate.
    envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set(True)
    logger.info(
        "Nemotron Shortcut NVFP4 experts on flashinfer_cutedsl: "
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True"
    )
