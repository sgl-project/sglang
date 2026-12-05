from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.runtime_context import get_platform

register_dspark_dp_a2a_backends("ErgoForCausalLM", ("none", "deepep_v2", "megamoe"))


@_register_for("ErgoForCausalLM")
def _ergo_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides = {}
    if cfg.reasoning_parser is None:
        overrides["reasoning_parser"] = "ergo"
    if cfg.tool_call_parser is None:
        overrides["tool_call_parser"] = "ergo"
    default_kwargs = cfg.default_chat_template_kwargs or {}
    if "thinking" not in default_kwargs:
        overrides["default_chat_template_kwargs"] = {"thinking": True, **default_kwargs}
    if cfg.grammar_backend is None:
        overrides["grammar_backend"] = "xgrammar"
    if (
        server_args.enable_strict_thinking is None
        and not cfg.skip_tokenizer_init
        and cfg.grammar_backend in (None, "xgrammar")
    ):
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
    quantization = cfg.quantization or get_quantization_config(hf_config)
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "deep_gemm"
    if quantization == "mxfp4" and not get_platform().is_sm100:
        raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
    if cfg.moe_a2a_backend == "megamoe":
        if not get_platform().is_sm100:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires a Blackwell GPU."
            )
        if quantization not in ("mxfp4", "mxfp8"):
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires mxfp4 or mxfp8 "
                f"quantization; got {quantization!r}."
            )
        if cfg.enable_w4a4_mxfp4_megamoe:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe does not support "
                "--enable-w4a4-mxfp4-megamoe (ReLU2 MegaMoE uses FP8 activations)."
            )
    if cfg.ep_size > 1:
        if cfg.moe_a2a_backend == "none":
            overrides["moe_a2a_backend"] = "deepep_v2"
        elif cfg.moe_a2a_backend not in ("deepep_v2", "megamoe"):
            raise ValueError(
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                f"(default) or megamoe; got {cfg.moe_a2a_backend!r}."
            )
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # Draft context-projection values exceed FP8 E4M3 range; keep draft KV in BF16.
    if (
        cfg.speculative_algorithm or ""
    ).upper() == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    return overrides
