"""Config-time override declarations for ergo."""

import importlib.util
import logging
from pathlib import Path
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
from sglang.srt.configs.quant_utils import get_quantization_config
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_capability

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends("ErgoForCausalLM", ("none", "deepep_v2", "megamoe"))

# Ergo has one KV head per attention-TP rank, so FlashInfer gives each request
# only max(1, sm_count // (rows * kv_heads)) KV-split CTAs in the trtllm-gen
# target-verify and DSpark draft (ENCODER_ONLY) verify calls, and the longest
# request's KV ends up on one CTA. These floors only ever raise the split count;
# FlashInfer's own choice stays where it is higher. An explicitly set env var
# (0 disables) wins. Floors by compute capability, (SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS,
# ..._FULL_ATTN_KV_SPLITS_MIN_BS, SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS):
#   (10, 7) Vera Rubin, 212 SMs: 16 / 1 / 16 (VR AgentX, c46-c64 +3 to +10% x).
#   (10, 3) GB300 and B300, 148 SMs: 32 / 1 / 32 (GB300 AgentX 1200 s, MegaMoE base:
#       KV splits alone c46 +21.8% x / +8.5% y; neutral at c1 and c16).
# Other GPUs keep FlashInfer's own choice.
ERGO_TRTLLM_MHA_KV_SPLIT_FLOORS = {
    (10, 7): (16, 1, 16),
    (10, 3): (32, 1, 32),
}


def _device_capability():
    try:
        return tuple(get_device_capability())
    except Exception:
        return None


def _is_rubin() -> bool:
    """SM107 (Vera Rubin). The Prims-TS runner auto-selection was measured on
    Rubin only; other SM10x parts keep DeepGEMM unless asked
    (--moe-runner-backend flashinfer_prims_ts)."""
    return _device_capability() == (10, 7)


def _apply_ergo_env_defaults() -> None:
    floors = ERGO_TRTLLM_MHA_KV_SPLIT_FLOORS.get(_device_capability())
    if floors is None:
        return
    fields = (
        envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS,
        envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_MIN_BS,
        envs.SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS,
    )
    applied = []
    for field, value in zip(fields, floors):
        if not field.is_set():
            field.set(value)
            applied.append(f"{field.name}={value}")
    if applied:
        logger.info(f"ErgoForCausalLM environment defaults: {' '.join(applied)}")


def _ergo_rocm_overrides(cfg: Any, quantization: Optional[str]) -> dict:
    """ROCm: the experts run on the Triton MoE runner (MXFP4 weights x BF16
    activations, per-route rows), expert parallelism all-reduces their outputs
    (--moe-a2a-backend none), and attention runs on the Triton backend over the
    hybrid sliding-window pool."""
    overrides = {}
    if quantization not in (None, "mxfp4"):
        raise ValueError(
            "Ergo on ROCm supports BF16 or MXFP4 experts; got "
            f"--quantization {quantization!r}."
        )
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = "triton"
    elif cfg.moe_runner_backend != "triton":
        raise ValueError(
            "Ergo on ROCm requires --moe-runner-backend triton (or auto); got "
            f"{cfg.moe_runner_backend!r}."
        )
    if cfg.moe_a2a_backend != "none":
        raise ValueError(
            "Ergo on ROCm requires --moe-a2a-backend none (all-reduce expert "
            f"parallelism); got {cfg.moe_a2a_backend!r}."
        )
    if is_attention_backend_not_set(cfg):
        overrides["attention_backend"] = "triton"
    return overrides


@_register_for("ErgoForCausalLM")
def _ergo_overrides(server_args: Any, hf_config: Any) -> dict:
    """The CONTROL-token protocol has one reasoning and one tool-call format."""
    cfg = resolving_view(server_args)
    overrides = {}
    _apply_ergo_env_defaults()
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
    # The model was trained and is served with the reasoning block closed by
    # <ctrl2> only; strict thinking masks the other CONTROL ids inside the block
    # and the tool-call grammar is anchored on CONTROL ids, which the Ergo
    # tokenizer registers with xgrammar.
    if cfg.grammar_backend is None:
        overrides["grammar_backend"] = "xgrammar"
    elif cfg.grammar_backend != "xgrammar":
        raise ValueError(
            "Ergo requires --grammar-backend xgrammar (strict thinking and the "
            f"CONTROL-id tool grammar are built on it); got {cfg.grammar_backend!r}."
        )
    if not cfg.enable_strict_thinking:
        overrides["enable_strict_thinking"] = True
    # A pre-quantized checkpoint declares its quantization in config.json
    # instead of the flag.
    checkpoint_quantization = get_quantization_config(hf_config)
    quantization = cfg.quantization or checkpoint_quantization
    if get_platform().is_hip:
        overrides.update(_ergo_rocm_overrides(cfg, quantization))
        return _ergo_draft_overrides(cfg, overrides)
    # Ergo's experts are non-gated and normalized per route before a token's
    # routes are summed: the DeepGEMM and FlashInfer Prims-TS runners return
    # those routes, and with expert parallelism DeepEP v2 (DeepGEMM only) carries
    # them between ranks. MXFP8 experts and a static MXFP4 checkpoint's experts
    # under all-reduce EP (--ep-size > 1 with an explicit --moe-a2a-backend none)
    # on Rubin (SM107) run Prims-TS (faster at every measured point; other SM10x
    # parts: pass --moe-runner-backend flashinfer_prims_ts); --moe-runner-backend
    # deep_gemm opts out. flashinfer_mxfp4 (trtllm-gen, SM100, opt-in) returns the
    # routes too, through the standard dispatcher only.
    prims_ts_experts = quantization == "mxfp8" or (
        quantization == "mxfp4" and checkpoint_quantization == "mxfp4"
    )
    # The a2a backend the expert-parallel rules below settle on: an implicit
    # "none" becomes DeepEP v2.
    effective_a2a_backend = (
        "deepep_v2"
        if cfg.ep_size > 1
        and cfg.moe_a2a_backend == "none"
        and not cfg._moe_a2a_backend_explicitly_set
        else cfg.moe_a2a_backend
    )
    if cfg.moe_runner_backend == "auto":
        overrides["moe_runner_backend"] = (
            "flashinfer_prims_ts"
            if prims_ts_experts
            and cfg.ep_size > 1
            # DeepEP v2 runs deep_gemm only; MegaMoE runs the experts itself and
            # was validated with deep_gemm.
            and effective_a2a_backend == "none"
            and get_platform().is_sm100
            and _is_rubin()
            and _has_flashinfer_prims_ts_moe(quantization)
            else "deep_gemm"
        )
    # DeepGEMM's packed-FP4 GEMM exists for Blackwell only.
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
    if cfg.ep_size > 1:
        if cfg.moe_a2a_backend == "none":
            if not cfg._moe_a2a_backend_explicitly_set:
                overrides["moe_a2a_backend"] = "deepep_v2"
        elif cfg.moe_a2a_backend not in ("deepep_v2", "megamoe"):
            # megamoe runs dispatch, experts, per-expert norm, and combine in one kernel.
            raise ValueError(
                "Ergo with --ep-size > 1 requires --moe-a2a-backend deepep_v2 "
                "(default), megamoe (SM100) or none (all-reduce "
                f"EP); got {cfg.moe_a2a_backend!r}."
            )
        if (
            cfg.moe_runner_backend == "flashinfer_mxfp4"
            and overrides.get("moe_a2a_backend", cfg.moe_a2a_backend) != "none"
        ):
            raise ValueError(
                "Ergo with --moe-runner-backend flashinfer_mxfp4 and --ep-size > 1 "
                "requires --moe-a2a-backend none (all-reduce EP)."
            )
        if (
            cfg.moe_runner_backend == "flashinfer_prims_ts"
            and effective_a2a_backend == "deepep_v2"
        ):
            raise ValueError(
                "Ergo with --moe-runner-backend flashinfer_prims_ts and --ep-size > 1 "
                "requires --moe-a2a-backend none (all-reduce EP); DeepEP v2 runs "
                "--moe-runner-backend deep_gemm only."
            )
    return _ergo_draft_overrides(cfg, overrides)


def _ergo_draft_overrides(cfg: Any, overrides: dict) -> dict:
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


def _has_flashinfer_prims_ts_moe(quantization: str = "mxfp8") -> bool:
    """FlashInfer ships the Prims-TS FP8 block-scale MoE (MXFP8 experts) or FP4
    block-scale MoE (MXFP4 experts; both 0.7.4 and later) and its CUDA driver
    bindings are installed. Checked without importing either: this runs before
    the GPU workers start."""
    try:
        flashinfer = importlib.util.find_spec("flashinfer")
        cuda_bindings = importlib.util.find_spec("cuda.bindings")
    except (ImportError, ValueError):
        return False
    if flashinfer is None or flashinfer.origin is None or cuda_bindings is None:
        return False
    package = Path(flashinfer.origin).parent
    op = "fp4_op.py" if quantization == "mxfp4" else "fp8_op.py"
    return (package / "fused_moe" / "backends" / "prims_ts" / op).is_file()
