"""Config-time override declarations for ergo."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.runtime_context import get_platform

register_dspark_dp_a2a_backends("ErgoForCausalLM", ("none", "deepep_v2"))


@_register_for("ErgoForCausalLM")
def _ergo_overrides(server_args: Any, hf_config: Any) -> dict:
    """The CONTROL-token protocol has one reasoning and one tool-call format."""
    cfg = resolving_view(server_args)
    overrides = {}
    if cfg.reasoning_parser is None:
        overrides["reasoning_parser"] = "ergo"
    if cfg.tool_call_parser is None:
        overrides["tool_call_parser"] = "ergo"
    # Ergo is a reasoning model: a request reasons unless it, or this server
    # default, sets chat_template_kwargs.thinking to false.
    default_chat_template_kwargs = cfg.default_chat_template_kwargs or {}
    if "thinking" not in default_chat_template_kwargs:
        overrides["default_chat_template_kwargs"] = {
            "thinking": True,
            **default_chat_template_kwargs,
        }
    if cfg.grammar_backend is None:
        overrides["grammar_backend"] = "xgrammar"
    if server_args.enable_strict_thinking is None and not cfg.skip_tokenizer_init:
        tokenizer = get_tokenizer(
            cfg.tokenizer_path or cfg.model_path,
            tokenizer_mode=cfg.tokenizer_mode,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.revision,
            tokenizer_backend=cfg.tokenizer_backend,
        )
        overrides["enable_strict_thinking"] = (
            getattr(tokenizer, "control_protocol", None) is not None
        )
    # A pre-quantized checkpoint declares its quantization in config.json
    # instead of the flag.
    quantization = cfg.quantization or get_quantization_config(hf_config)
    # Ergo's experts are non-gated and normalized per route before a token's
    # routes are summed: the DeepGEMM runner returns those routes, and with
    # expert parallelism DeepEP v2 carries them between ranks.
    if cfg.moe_runner_backend == "flashinfer_prims_ts":
        checkpoint_quantization = get_quantization_config(hf_config)
        if quantization != "mxfp8" and not (
            quantization == "mxfp4" and checkpoint_quantization == "mxfp4"
        ):
            raise ValueError(
                "flashinfer_prims_ts requires MXFP8 or a static MXFP4 checkpoint."
            )
        if not get_platform().is_sm100:
            raise ValueError("flashinfer_prims_ts requires SM100-family GPUs.")
        if (
            cfg.ep_size <= 1
            or cfg.moe_a2a_backend != "none"
            or not cfg._moe_a2a_backend_explicitly_set
        ):
            raise ValueError(
                "flashinfer_prims_ts requires --ep-size > 1 and explicit --moe-a2a-backend none."
            )
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "deep_gemm"
    # DeepGEMM's packed-FP4 GEMM exists for Blackwell only.
    if quantization == "mxfp4" and not get_platform().is_sm100:
        raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
    if cfg.ep_size > 1:
        if cfg.moe_a2a_backend == "none":
            if not cfg._moe_a2a_backend_explicitly_set:
                overrides["moe_a2a_backend"] = "deepep_v2"
        elif cfg.moe_a2a_backend != "deepep_v2":
            raise ValueError(
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                "(default) or none (all-reduce EP); "
                f"got {cfg.moe_a2a_backend!r}."
            )
    # Only the target's experts are quantized; by now a draft has inherited
    # --quantization unless the user chose one for it.
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # The Ergo DSpark draft's context-projection values exceed FP8 E4M3 range,
    # so keep draft KV in BF16 to preserve acceptance rate with FP8 target KV.
    if (
        cfg.speculative_algorithm or ""
    ).upper() == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    return overrides
