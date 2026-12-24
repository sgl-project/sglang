"""ROCm part of the minimax_m3 override declarations: the gfx950 defaults of the M3.1
NVFP4 and Quark checkpoints, the NVFP4 KV format and the TP guards. minimax_m3 calls it on
HIP; it is pure Python and never imports aiter."""

import importlib.util
import logging
import os
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import is_attention_backend_not_set
from sglang.srt.environ import envs
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform

logger = logging.getLogger(__name__)


def uses_nvfp4_kv(
    quantization: Optional[str],
    *,
    speculative_algorithm: Optional[str],
    hf_config: Any = None,
) -> bool:
    """Whether gfx950 keeps the M3.1 KV cache in the packed NVFP4 (MSA-v1) pool."""
    platform = get_platform()
    if not (platform.is_hip and platform.is_gfx95):
        return False
    native = quantization == "minimax_m3_nvfp4"
    if not native and not (quantization == "quark" and is_m31_quark_export(hf_config)):
        return False

    # Both the native NVFP4 checkpoint and the M3.1 Quark export default to packed
    # NVFP4 attention pages on gfx950 when DSpark is active; set =fp8 to opt out.
    kv_format = envs.SGLANG_MINIMAX_M3_AMD_KV_FORMAT.get().strip().lower()
    if kv_format not in ("auto", "fp8", "nvfp4"):
        raise ValueError(
            "SGLANG_MINIMAX_M3_AMD_KV_FORMAT must be auto, fp8 or nvfp4, "
            f"got {kv_format!r}"
        )
    if kv_format == "nvfp4" and speculative_algorithm != "DSPARK":
        raise ValueError("MiniMax-M3.1 NVFP4 KV on ROCm requires DSPARK")
    return kv_format == "nvfp4" or (
        kv_format == "auto" and speculative_algorithm == "DSPARK"
    )


def validate_nvfp4(cfg: Any) -> None:
    """The M3.1 NVFP4 checks of ROCm."""
    # the ROCm stack is aiter's gfx950 MXFP4 experts; elsewhere the CUDA backends would load
    if not get_platform().is_gfx95:
        raise ValueError("M3.1 NVFP4 on ROCm requires gfx950 (MI350X / MI355X)")
    if cfg.speculative_algorithm == "DFLASH":
        raise ValueError("M3.1 NVFP4 DFLASH requires Blackwell")
    # TP8 with attention DP ran away on whitespace in GSM8K answers on MI350X
    if cfg.tp_size > 4:
        raise ValueError("M3.1 NVFP4 on ROCm is validated at --tp-size 4 or less")


def nvfp4_overrides(cfg: Any, overrides: dict) -> dict:
    """The gfx950 serving stack of M3.1 NVFP4: aiter MXFP4 experts and the Triton attention
    and DSpark draft backends."""
    if (
        cfg.speculative_algorithm == "DSPARK"
        and cfg.speculative_draft_attention_backend is None
    ):
        # trtllm_mha is CUDA-only; triton serves the dense MHA draft here
        overrides["speculative_draft_attention_backend"] = "triton"
    overrides.update(page_size=128)
    if cfg.moe_runner_backend == "auto":
        # name the runner MiniMaxM3Nvfp4MoE builds: the dispatcher keeps global
        # expert ids (EP) only for aiter
        overrides["moe_runner_backend"] = "aiter"
    if is_attention_backend_not_set(cfg):
        overrides["attention_backend"] = "triton"
    # the DSpark draft's plain Fp8Config converts its MXFP8 projections to block-FP8 like
    # the target's MiniMaxM3Nvfp4Config, instead of running Triton dot_scaled
    if not envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.is_set():
        envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.set(True)
    _m31_gfx950_fast_defaults(cfg)
    _m31_gfx950_all_reduce(cfg)
    return overrides


def rocm_overrides(
    cfg: Any, hf_config: Any, quantization: Optional[str], overrides: dict
) -> bool:
    """The other MiniMax-M3 checkpoints on ROCm: the M3.1 Quark export's gfx950 defaults.
    Returns whether custom all-reduce stays on: on gfx950, quark_mxfp4 and the M3.1 Quark
    export are measured faster with it at equal accuracy; MXFP8 is not. On gfx942 the
    M3.1 Quark export is measured faster with it too, at an attention TP within its KV
    heads; past that it keeps NCCL as before."""
    gfx950 = get_platform().is_gfx95
    m31_quark = gfx950 and quantization == "quark" and is_m31_quark_export(hf_config)
    if m31_quark:
        if uses_nvfp4_kv(
            quantization,
            speculative_algorithm=cfg.speculative_algorithm,
            hf_config=hf_config,
        ):
            if cfg.page_size not in (None, 128):
                raise ValueError("MiniMax-M3.1 NVFP4 KV requires --page-size 128")
            if cfg.kv_cache_dtype not in ("auto", "fp8_e4m3"):
                raise ValueError("MiniMax-M3.1 NVFP4 KV requires auto or fp8_e4m3")
            overrides["page_size"] = 128
        _m31_quark_gfx950_overrides(cfg, overrides)
    keeps_custom_all_reduce = m31_quark or (gfx950 and quantization == "quark_mxfp4")
    if keeps_custom_all_reduce:
        _require_attention_tp_within_kv_heads(cfg, hf_config)
    elif (
        get_platform().is_gfx942
        and quantization == "quark"
        and is_m31_quark_export(hf_config)
    ):
        kv_heads = getattr(hf_config, "text_config", hf_config).num_key_value_heads
        keeps_custom_all_reduce = (
            derive_attn_tp_size(
                tp_size=cfg.tp_size,
                attn_cp_size=cfg.attn_cp_size,
                attn_dp_size=cfg.attn_dp_size,
            )
            <= kv_heads
        )
    return keeps_custom_all_reduce


def is_m31_quark_export(hf_config: Any) -> bool:
    """A Quark export of M3.1: its attention, dense and shared-expert linears stay
    MXFP8 (fp8 per_block [1, 32], e8m0 scales) next to the MXFP4 routed experts,
    byte-identical to the NVFP4 checkpoint's. The M3 Quark export keeps those
    linears bf16 and lists no per-layer config."""
    quant_config = getattr(hf_config, "quantization_config", None)
    if quant_config is None:
        text_config = getattr(hf_config, "text_config", None)
        quant_config = getattr(text_config, "quantization_config", None)
    if not isinstance(quant_config, dict):
        return False
    if str(quant_config.get("quant_method", "")).lower() != "quark":
        return False
    for layer in (quant_config.get("layer_quant_config") or {}).values():
        weight = (layer or {}).get("weight") or {}
        if (
            weight.get("dtype") in ("fp8_e4m3", "fp8_e4m3fn")
            and weight.get("block_size") == [1, 32]
            and "e8m0" in str(weight.get("scale_type") or "")
        ):
            return True
    return False


def _set_default_env(field: Any, value: Any) -> None:
    if not field.is_set():
        field.set(value)


def _m31_gfx950_fast_defaults(cfg: Any) -> None:
    """Default to the verified fastest gfx950 FlyDSL / sgl-amd-mono execution path
    for MiniMax-M3.1 without requiring env-var boilerplate. Every knob remains
    overridable when explicitly set in the environment."""
    _set_default_env(envs.SGLANG_OPT_USE_BF16_ROUTER_GEMM, False)
    _set_default_env(envs.SGLANG_ROCM_CUSTOM_AR_CAPTURE_COPY, True)
    has_mono = importlib.util.find_spec("sgl_amd_mono") is not None
    if cfg.tp_size == 1 and envs.SGLANG_M31_AMD_TP1_TUNED.get():
        # The FP8 page scoring the TP4 decoders use, for the four index heads of a TP1 rank.
        _set_default_env(envs.SGLANG_MINIMAX_M3_AMD_FP8_PREFILL_INDEX, has_mono)
        # FlyDSL layout GEMM2 in the gfx950 TP1 MXFP4 routed expert rows.
        os.environ.setdefault("MXFP4_G2_SPART", "201")
        os.environ.setdefault("MXFP4_G2_BF16_LDS", "0")
    if cfg.tp_size > 1:
        _set_default_env(envs.SGLANG_SYNC_TOKEN_IDS_ACROSS_TP, True)

    attn_tp = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    if not (has_mono and cfg.tp_size == 4 and attn_tp == 4):
        return

    # Fused TP4 FlyDSL collectives (sgl-amd-mono) replace quick-reduce INT4.
    _set_default_env(envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4, False)
    if (
        not envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4.get()
        and not envs.SGLANG_MINIMAX_M3_AMD_AKR_POST_NORM.is_set()
    ):
        # Override base-image ROCM_QUICK_REDUCE_QUANTIZATION=INT8 when auto-enabling AKR post-norm.
        os.environ["ROCM_QUICK_REDUCE_QUANTIZATION"] = "NONE"

    for field in (
        envs.SGLANG_MINIMAX_M3_AMD_MOE,
        envs.SGLANG_MINIMAX_M3_AMD_LM_HEAD,
        envs.SGLANG_MINIMAX_M3_AMD_MXFP8_QKV,
        envs.SGLANG_MINIMAX_M3_AMD_MXFP8_O,
        envs.SGLANG_MINIMAX_M3_AMD_MXFP8_O_FUSE,
        envs.SGLANG_MINIMAX_M3_AMD_MXFP8_DENSE,
        envs.SGLANG_MINIMAX_M3_AMD_SP_PREFILL,
        envs.SGLANG_MINIMAX_M3_AMD_SP_SDMA,
        envs.SGLANG_MINIMAX_M3_AMD_SP_TORCH_HIP,
        envs.SGLANG_MINIMAX_M3_AMD_AKR_POST_NORM,
        envs.SGLANG_MINIMAX_M3_AMD_AKR_FFN_NORM,
        envs.SGLANG_MINIMAX_M3_AMD_AKR_NORM_ROPE,
        envs.SGLANG_MINIMAX_M3_INDEXER_CP,
        envs.SGLANG_MINIMAX_M3_AMD_FP8_INDEX_CP,
        envs.SGLANG_MINIMAX_M3_AMD_FP8_PREFILL_INDEX,
        envs.SGLANG_MINIMAX_M3_AMD_PREFILL_FP16_DOT,
    ):
        _set_default_env(field, True)

    if cfg.speculative_algorithm == "DSPARK":
        for field in (
            envs.SGLANG_MINIMAX_M3_AMD_MXFP8_DRAFT,
            envs.SGLANG_MINIMAX_M3_AMD_DRAFT_LIVE_FP8,
            envs.SGLANG_MINIMAX_M3_AMD_DRAFT_BF16_DOT,
            envs.SGLANG_ROCM_DSPARK_BATCH_SHARDED_VERIFY,
            envs.SGLANG_ROCM_DSPARK_LOCAL_VERIFY_GRAPH,
            envs.SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX,
            envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE,
            envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD,
            envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD,
            envs.SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS,
            envs.SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW,
        ):
            _set_default_env(field, True)


def _m31_quark_gfx950_overrides(cfg: Any, overrides: dict) -> None:
    """The gfx950 defaults minimax_m3_nvfp4 resolves, for an M3.1 Quark export: same
    MXFP8 linears, same MXFP4 aiter experts."""
    # the aiter block-scale GEMMs: the Triton MXFP8 linear kernel measured slower on MI355X
    if not envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.is_set():
        envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.set(True)
    if cfg.kv_cache_dtype == "auto":
        overrides["kv_cache_dtype"] = "fp8_e4m3"
    draft_kv = cfg.speculative_draft_kv_cache_dtype
    has_mono = importlib.util.find_spec("sgl_amd_mono") is not None
    attn_tp = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    if cfg.speculative_algorithm == "DSPARK" and draft_kv in (None, "auto"):
        overrides["speculative_draft_kv_cache_dtype"] = (
            "fp8_e4m3" if (has_mono and cfg.tp_size == 4 and attn_tp == 4) else "bf16"
        )
    if cfg.speculative_algorithm == "DSPARK" and not envs.SGLANG_SPEC_TP_SYNC.is_set():
        envs.SGLANG_SPEC_TP_SYNC.set("rng")
    _m31_gfx950_fast_defaults(cfg)
    _m31_gfx950_all_reduce(cfg)


def _m31_gfx950_all_reduce(cfg: Any) -> None:
    """The quick all-reduce both M3.1 checkpoints take at TP4, where it was measured."""
    if cfg.tp_size != 4:
        return
    # INT4 measured faster on the long-prefill all-reduce with GSM8K unchanged. A level
    # already set stays: an INT8 the ROCm images export reads the same as one the user chose
    level = "ROCM_QUICK_REDUCE_QUANTIZATION"
    if envs.SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4.get():
        if level not in os.environ:
            os.environ[level] = "INT4"
            logger.info(
                "MiniMax-M3.1: quick all-reduce INT4; "
                "SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4=0 leaves it off"
            )
        elif os.environ[level] == "INT8":
            logger.info(
                "MiniMax-M3.1: keeping %s=INT8; INT4 measured faster on long prefills",
                level,
            )
    if (
        os.environ.get(level) not in ("INT4", "INT8")
        # the JIT build reduces bf16 cast to fp16 only, as QuickAllReduce sets it up
        or cfg.dtype not in ("auto", "bfloat16")
        or os.environ.get("ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", "1") == "0"
    ):
        return
    # the JIT build is faster at TP4; it matches sgl-kernel's bitwise at the level it runs,
    # which for INT4 is INT8 below SGLANG_ROCM_QUICK_REDUCE_INT8_BELOW_MB
    if not envs.SGLANG_ROCM_QUICK_ALL_REDUCE_JIT.is_set():
        envs.SGLANG_ROCM_QUICK_ALL_REDUCE_JIT.set(True)
    if envs.SGLANG_ROCM_QUICK_ALL_REDUCE_JIT.get():
        # custom AR stops at 2.4 MiB instead of 64 MiB: past that the JIT INT8 measured faster
        os.environ.setdefault("AITER_CUSTOM_AR_MAX_SIZE", "2516582")


def _require_attention_tp_within_kv_heads(cfg: Any, hf_config: Any) -> None:
    # on ROCm, past one KV / index head per rank the server returns NUL bytes
    kv_heads = getattr(hf_config, "text_config", hf_config).num_key_value_heads
    attn_tp = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    if attn_tp > kv_heads:
        raise ValueError(
            f"M3.1 attention TP is {attn_tp} but the model has {kv_heads} KV "
            "heads, which are not replicated: every request would return "
            f"garbage. Use --tp-size {kv_heads} or fewer, or divide the attention "
            f"TP with --attn-dp-size {cfg.tp_size // kv_heads}."
        )
