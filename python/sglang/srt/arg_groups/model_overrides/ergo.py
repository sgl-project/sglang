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
    quant = cfg.quantization or get_quantization_config(hf_config)
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "deep_gemm"
    if quant == "mxfp4" and not get_platform().is_sm100:
        raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
    if cfg.moe_a2a_backend == "megamoe":
        if not get_platform().is_sm100:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires a Blackwell GPU."
            )
        if quant not in ("mxfp4", "mxfp8"):
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires mxfp4 or mxfp8 "
                f"quantization; got {quant!r}."
            )
        if cfg.enable_w4a4_mxfp4_megamoe:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe does not support "
                "--enable-w4a4-mxfp4-megamoe (ReLU2 MegaMoE uses FP8 activations)."
            )
        if cfg.attn_dp_size > 1:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe does not support attention DP "
                f"(got --attn-dp-size {cfg.attn_dp_size})."
            )
        runner = overrides.get("moe_runner_backend", cfg.moe_runner_backend)
        if runner != "deep_gemm":
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires "
                f"--moe-runner-backend deep_gemm (or auto); got {runner!r}."
            )
        # lazy: arg_groups stays torch/model_config-free at import time
        import torch

        from sglang.srt.configs.model_config import _get_and_verify_dtype

        dtype_cfg = hf_config
        if (
            dtype_cfg is not None
            and not isinstance(dtype_cfg, dict)
            and getattr(dtype_cfg, "dtype", None) is None
            and (legacy_dtype := getattr(dtype_cfg, "__dict__", {}).get("torch_dtype"))
            is not None
        ):
            dtype_cfg = {
                "dtype": legacy_dtype,
                "model_type": getattr(dtype_cfg, "model_type", ""),
            }
        resolved_dtype = _get_and_verify_dtype(dtype_cfg or {}, cfg.dtype)
        if resolved_dtype != torch.bfloat16:
            raise ValueError(
                "Ergo with --moe-a2a-backend megamoe requires bfloat16 dtype; "
                f"got {resolved_dtype} (from --dtype {cfg.dtype!r})."
            )
    if cfg.ep_size > 1:
        if cfg.moe_a2a_backend == "none":
            overrides["moe_a2a_backend"] = "deepep_v2"
        elif cfg.moe_a2a_backend not in ("deepep_v2", "megamoe"):
            msg = (
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                f"(default) or megamoe; got {cfg.moe_a2a_backend!r}."
            )
            raise ValueError(msg)
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # Draft context-projection values exceed FP8 E4M3 range; keep draft KV in BF16.
    alg = (cfg.speculative_algorithm or "").upper()
    if alg == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    return overrides
