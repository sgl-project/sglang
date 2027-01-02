from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

register_dspark_dp_a2a_backends("ErgoForCausalLM", ("none", "deepep_v2"))


def get_tokenizer(*args: Any, **kwargs: Any) -> Any:
    # lazy: arg_groups stays torch/model_config-free at import time
    from sglang.srt.hf_transformers import tokenizer

    return tokenizer.get_tokenizer(*args, **kwargs)


def _require_bfloat16(cfg: Any, hf_config: Any) -> None:
    """Raise unless --dtype resolved against the checkpoint is bfloat16 (ROCm)."""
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
    dtype = _get_and_verify_dtype(dtype_cfg or {}, cfg.dtype)
    if dtype != torch.bfloat16:
        raise ValueError(
            "Ergo on ROCm requires bfloat16 dtype; "
            f"got {dtype} (from --dtype {cfg.dtype!r})."
        )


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
    ckpt_quant = get_quantization_config(hf_config)
    quant = cfg.quantization or ckpt_quant
    nvfp4 = False
    if quant == ckpt_quant == "modelopt_mixed":
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptMixedPrecisionConfig,
        )

        nvfp4 = ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
            hf_config.quantization_config, ckpt_quant
        )
    platform = get_platform()
    on_rocm = platform.is_hip
    default_runner = (
        "marlin"
        if (quant == "mxfp4" and platform.is_sm90 and not platform.is_sm100)
        else "deep_gemm"
    )
    if on_rocm:
        # AITER's gfx950 A16W4 ReLU² MoE is the only expert path here: the Triton
        # runner would dequantize all 1.1T expert parameters to BF16.
        if not platform.is_gfx95:
            raise ValueError("Ergo on ROCm requires gfx950 (MI350X/MI355X).")
        # The checkpoint itself must be MXFP4: --quantization mxfp4 on a BF16 or FP8
        # checkpoint would build the gated online-quant MoE and fail late in the load.
        if ckpt_quant != "mxfp4" or cfg.quantization not in (None, "mxfp4"):
            raise ValueError(
                "Ergo on ROCm supports the MXFP4 checkpoint only; got checkpoint "
                f"quantization {ckpt_quant!r} and --quantization {cfg.quantization!r}."
            )
        # The AITER A16W4 route kernel takes bf16 activations only.
        _require_bfloat16(cfg, hf_config)
        if cfg.moe_runner_backend not in ("auto", "aiter"):
            raise ValueError(
                "Ergo on ROCm requires --moe-runner-backend aiter (default); "
                f"got {cfg.moe_runner_backend!r}."
            )
        if cfg.moe_runner_backend == "auto":
            overrides["moe_runner_backend"] = "aiter"
    elif nvfp4:
        if not platform.is_sm100:
            raise ValueError("Ergo NVFP4 requires a Blackwell GPU")
        if cfg.moe_runner_backend not in ("auto", "flashinfer_trtllm"):
            raise ValueError(
                "Ergo NVFP4 requires --moe-runner-backend flashinfer_trtllm"
            )
        if cfg.moe_a2a_backend not in (None, "none"):
            raise ValueError("Ergo NVFP4 requires --moe-a2a-backend none")
        overrides.update(moe_runner_backend="flashinfer_trtllm", moe_a2a_backend="none")
    elif cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = default_runner
    elif cfg.moe_runner_backend == "flashinfer_mxfp4":
        if quant != "mxfp4":
            raise ValueError(
                "Ergo with --moe-runner-backend flashinfer_mxfp4 requires "
                f"MXFP4 quantization; got {quant!r}."
            )
        if not platform.is_sm100:
            raise ValueError("Ergo with --quantization mxfp4 requires a Blackwell GPU.")
        if cfg.flashinfer_mxfp4_moe_precision not in ("default", "bf16"):
            raise ValueError(
                "Ergo with --moe-runner-backend flashinfer_mxfp4 requires "
                "--flashinfer-mxfp4-moe-precision 'default' or 'bf16'; "
                f"got {cfg.flashinfer_mxfp4_moe_precision!r}."
            )
        a2a_backend = cfg.moe_a2a_backend or "none"
        if a2a_backend != "none":
            raise ValueError(
                "Ergo with --moe-runner-backend flashinfer_mxfp4 requires "
                f"--moe-a2a-backend none (all-reduce EP); got {a2a_backend!r}."
            )
    runner = overrides.get("moe_runner_backend", cfg.moe_runner_backend)
    if (
        not on_rocm
        and quant == "mxfp4"
        and not platform.is_sm100
        and not (platform.is_sm90 and runner == "marlin")
    ):
        raise ValueError(
            "Ergo with --quantization mxfp4 requires a Blackwell GPU "
            "or Hopper (SM90) with --moe-runner-backend marlin."
        )
    if cfg.dwdp_size > 1:
        raise ValueError(
            "Ergo does not support DWDP (--dwdp-size > 1): DWDP skips the "
            "cross-DP metadata exchange required by Ergo's token gather."
        )
    a2a_backend = cfg.moe_a2a_backend or "none"
    a2a_explicit = server_args.moe_a2a_backend is not None
    if a2a_backend == "megamoe":
        if not platform.is_sm100:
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
    if on_rocm and a2a_backend != "none":
        raise ValueError(
            "Ergo on ROCm supports all-reduce expert parallelism only "
            f"(--moe-a2a-backend none); got {a2a_backend!r}."
        )
    if runner == "marlin" and a2a_backend != "none":
        raise ValueError(
            "Ergo with --moe-runner-backend marlin requires "
            "--moe-a2a-backend none (all-reduce EP); "
            f"got {a2a_backend!r}."
        )
    if cfg.ep_size > 1 and not on_rocm:
        if cfg.moe_runner_backend == "flashinfer_mxfp4":
            if not a2a_explicit:
                overrides["moe_a2a_backend"] = "none"
        elif a2a_backend == "none":
            if not a2a_explicit and runner != "marlin" and not nvfp4:
                overrides["moe_a2a_backend"] = "deepep_v2"
        elif a2a_backend not in ("deepep_v2", "megamoe"):
            raise ValueError(
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                "(default), megamoe, or none (all-reduce EP); "
                f"got {a2a_backend!r}."
            )
    if not cfg._speculative_draft_quantization_explicitly_set:
        overrides["speculative_draft_model_quantization"] = None
    # Draft context-projection values exceed FP8 E4M3 range; keep draft KV in BF16.
    alg = (cfg.speculative_algorithm or "").upper()
    if alg == "DSPARK" and cfg.speculative_draft_kv_cache_dtype in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = "bf16"
    if not on_rocm and cfg.moe_runner_backend == "flashinfer_prims_ts":
        _apply_flashinfer_prims_ts_overrides(server_args, cfg, hf_config, overrides)
    resolved_a2a = overrides.get("moe_a2a_backend", a2a_backend)
    if (
        cfg.ep_size > 1
        and cfg.attn_dp_size > 1
        and resolved_a2a == "none"
        and envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
    ):
        raise ValueError(
            "Ergo all-reduce EP with attention DP requires scheduler all-gather "
            "metadata (SGLANG_SCHEDULER_SKIP_ALL_GATHER is unsupported)."
        )
    return overrides


def _apply_flashinfer_prims_ts_overrides(
    server_args: Any, cfg: Any, hf_config: Any, overrides: dict
) -> None:
    checkpoint_quant = get_quantization_config(hf_config)
    quant = cfg.quantization or checkpoint_quant
    if quant != "mxfp8" and not (quant == "mxfp4" and checkpoint_quant == "mxfp4"):
        raise ValueError(
            "flashinfer_prims_ts requires MXFP8 or a static MXFP4 checkpoint."
        )
    if not get_platform().is_sm100:
        raise ValueError("flashinfer_prims_ts requires SM100-family GPUs.")
    if cfg.ep_size <= 1:
        raise ValueError("flashinfer_prims_ts requires --ep-size > 1.")
    a2a_backend = cfg.moe_a2a_backend or "none"
    if a2a_backend != "none":
        raise ValueError(
            "flashinfer_prims_ts requires --moe-a2a-backend none "
            f"(all-reduce EP); got {a2a_backend!r}."
        )
    if server_args.moe_a2a_backend is None:
        overrides["moe_a2a_backend"] = "none"
