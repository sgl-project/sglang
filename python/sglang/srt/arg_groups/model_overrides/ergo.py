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


def _has_routed_moe_layers(hf_config: Any) -> bool:
    if hf_config is None:
        return False
    num_experts = getattr(hf_config, "num_experts", 0) or 0
    if num_experts <= 0:
        return False
    num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    num_dense_blocks = getattr(hf_config, "num_dense_blocks", 0) or 0
    return num_hidden_layers is None or num_dense_blocks < num_hidden_layers


@_register_for("ErgoForCausalLM")
def _ergo_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg, overrides = resolving_view(server_args), {}
    for k in ("reasoning_parser", "tool_call_parser"):
        if getattr(cfg, k) is None:
            overrides[k] = "ergo"
    dk = cfg.default_chat_template_kwargs or {}
    if "thinking" not in dk:
        overrides["default_chat_template_kwargs"] = {"thinking": True, **dk}
    if cfg.grammar_backend is None:
        overrides["grammar_backend"] = "xgrammar"
    if (
        server_args.enable_strict_thinking is None
        and not cfg.skip_tokenizer_init
        and cfg.grammar_backend in (None, "xgrammar")
    ):
        tkw = {"tokenizer_mode": cfg.tokenizer_mode, "revision": cfg.revision}
        tkw |= {"trust_remote_code": cfg.trust_remote_code}
        tkw |= {"tokenizer_backend": cfg.tokenizer_backend}
        tok = get_tokenizer(cfg.tokenizer_path or cfg.model_path, **tkw)
        has_cp = getattr(tok, "control_protocol", None) is not None
        overrides["enable_strict_thinking"] = has_cp
    quantization = cfg.quantization or get_quantization_config(hf_config)
    platform = get_platform()
    on_hip = platform.is_hip
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "aiter" if on_hip else "deep_gemm"
    elif (
        not on_hip
        and cfg.moe_runner_backend == "flashinfer_mxfp4"
        and _has_routed_moe_layers(hf_config)
    ):
        raise ValueError(
            "Ergo non-gated relu2 experts with per-expert RMSNorm are not "
            "supported with --moe-runner-backend flashinfer_mxfp4; use "
            "--moe-runner-backend deep_gemm (default)."
        )
    if quantization == "mxfp4" and not (platform.is_sm100 or on_hip):
        raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
    a2a_backend = cfg.moe_a2a_backend or "none"
    a2a_explicit = server_args.moe_a2a_backend is not None
    if on_hip:
        runner = overrides.get("moe_runner_backend", cfg.moe_runner_backend)
        if quantization != "mxfp4" or runner != "aiter":
            raise ValueError(
                "Ergo on ROCm requires MXFP4 experts on --moe-runner-backend "
                f"aiter; got quantization={quantization!r}, runner={runner!r}."
            )
        if a2a_backend != "none":
            raise ValueError(
                "Ergo on ROCm requires --moe-a2a-backend none "
                f"(all-reduce EP); got {a2a_backend!r}."
            )
    if cfg.ep_size > 1:
        if a2a_backend == "none":
            if not a2a_explicit and not on_hip:
                overrides["moe_a2a_backend"] = "deepep_v2"
        elif a2a_backend != "deepep_v2":
            raise ValueError(
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                "(default) or none (all-reduce EP); "
                f"got {a2a_backend!r}."
            )
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # Draft context-projection values exceed FP8 E4M3 range; keep draft KV in BF16.
    alg = (cfg.speculative_algorithm or "").upper()
    if alg == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    return overrides
