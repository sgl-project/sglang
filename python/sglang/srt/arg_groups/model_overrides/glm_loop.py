"""Config-time override declarations for glm_loop."""

import importlib.util
import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

_PRIMS_TS_MIN_LOCAL_HEADS = 64
_PRIMS_TS_MLA_DIMS = (512, 64)


def _prims_ts_available() -> bool:
    try:
        return importlib.util.find_spec("flashinfer.attention.prims_ts") is not None
    except ModuleNotFoundError:
        return False


def _use_sm103_h64_prims_ts_prefill(
    cfg: Any, text_config: Any, *, kv_cache_dtype: str
) -> bool:
    """Select Prims-TS for SM103 raw-FP8 GLM-Loop prefill when local heads >= 64.

    Prims-TS shares the 576B raw-FP8 KV layout with trtllm decode while fusing
    dual-bank softmax in one CuTe-DSL launch; on SM103 it beats trtllm at H>=64
    (attention-DP 4P/DEP) and trails at H<=16 (TP4/TP8).
    """
    platform = get_platform()
    if not (platform.is_sm100 and platform.device_sm == 103):
        return False
    if (
        kv_cache_dtype != "fp8_e4m3"
        or cfg.enable_unified_memory
        or cfg.enable_hisparse
        or cfg.enable_prefill_cp
        or cfg.disaggregation_mode == "decode"
    ):
        return False
    if cfg.dsa_decode_backend not in (None, "trtllm", "prims_ts"):
        return False
    kv_lora_rank = getattr(text_config, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(text_config, "qk_rope_head_dim", None)
    if (kv_lora_rank, qk_rope_head_dim) != _PRIMS_TS_MLA_DIMS:
        return False
    num_heads = getattr(text_config, "num_attention_heads", None)
    if not isinstance(num_heads, int) or num_heads <= 0:
        return False
    tp_size = getattr(cfg, "tp_size", 1) or 1
    attn_dp_size = getattr(cfg, "attn_dp_size", 1) or 1
    if tp_size <= 0 or attn_dp_size <= 0 or tp_size % attn_dp_size != 0:
        return False
    prefill_head_tp = tp_size // attn_dp_size
    if num_heads // prefill_head_tp < _PRIMS_TS_MIN_LOCAL_HEADS:
        return False
    return _prims_ts_available()


def _is_hopper_sm90() -> bool:
    platform = get_platform()
    return platform.is_cuda and (platform.is_sm90 or platform.device_sm == 90)


def _default_kv_cache_dtype(cfg: Any) -> str:
    """Resolve kv_cache_dtype='auto' to fp8_e4m3 on compatible CUDA SM90+ deployments."""
    platform = get_platform()
    if not platform.is_cuda or cfg.enable_hisparse:
        return "bfloat16"
    if platform.is_sm100:
        if cfg.dsa_prefill_backend in (
            None,
            "trtllm",
            "prims_ts",
        ) and cfg.dsa_decode_backend in (None, "trtllm", "prims_ts"):
            return "fp8_e4m3"
        return "bfloat16"
    if _is_hopper_sm90():
        if (
            not cfg.enable_unified_memory
            and cfg.disaggregation_mode == "null"
            and cfg.dsa_prefill_backend in (None, "flashmla_sparse")
            and cfg.dsa_decode_backend in (None, "flashmla_sparse")
        ):
            return "fp8_e4m3"
    return "bfloat16"


@_register_for("GlmLoopForConditionalGeneration")
def _glm_loop_overrides(server_args: Any, hf_config: Any) -> dict:
    """Default a repeated loop onto a route its dual-bank read runs on.

    On CUDA SM90+ (Hopper SM90 and Blackwell SM100/SM103), ``kv_cache_dtype=auto``
    defaults to ``fp8_e4m3`` when compatible with explicit backend/feature flags,
    falling back to ``bfloat16`` otherwise. With ``fp8_e4m3``, Hopper SM90 uses
    ``flashmla_sparse``, and SM100/SM103 defaults decode to ``trtllm`` and prefill
    to ``prims_ts`` on SM103 with >=64 local heads (``trtllm`` otherwise). Prefill
    CP defaults ``cp_strategy`` to ``interleave``, MegaMoE DP-attention defaults
    ``moe_dense_tp_size=1`` and ``enable_dp_lm_head=True``, and the hybrid SWA
    window sub-pool defaults to 0.1. Explicit values are left alone;
    ``glm_loop_hook`` rejects unsupported ones.
    """
    from sglang.srt.configs.glm_loop import glm_loop_window_slots, is_glm_loop_config

    cfg = resolving_view(server_args)
    if not is_glm_loop_config(hf_config) or cfg.encoder_only:
        return {}
    overrides = {}
    if cfg.enable_prefill_cp and cfg.cp_strategy is None:
        overrides["cp_strategy"] = "interleave"
    attn_dp_size = getattr(cfg, "attn_dp_size", 1) or 1
    if attn_dp_size > 1 and getattr(cfg, "moe_a2a_backend", None) == "megamoe":
        if getattr(cfg, "moe_dense_tp_size", None) is None:
            overrides["moe_dense_tp_size"] = 1
        if not getattr(cfg, "enable_dp_lm_head", False) and not getattr(
            cfg, "enable_tp_lm_head_all_to_all", None
        ):
            overrides["enable_dp_lm_head"] = True
    text_config = hf_config.text_config
    if text_config.loop_cycles <= 1:
        return overrides
    kv_cache_dtype = cfg.kv_cache_dtype
    if kv_cache_dtype == "auto":
        kv_cache_dtype = _default_kv_cache_dtype(cfg)
        overrides["kv_cache_dtype"] = kv_cache_dtype
    backend = (
        "trtllm"
        if kv_cache_dtype == "fp8_e4m3" and not _is_hopper_sm90()
        else "flashmla_sparse"
    )
    prefill_backend = (
        "prims_ts"
        if cfg.dsa_prefill_backend is None
        and _use_sm103_h64_prims_ts_prefill(
            cfg, text_config, kv_cache_dtype=kv_cache_dtype
        )
        else backend
    )
    if cfg.dsa_prefill_backend is None:
        overrides["dsa_prefill_backend"] = prefill_backend
        if prefill_backend == "prims_ts":
            logger.info(
                "Use prims_ts as DSA prefill backend on sm103 for "
                "GlmLoopForConditionalGeneration (local_heads>=%d)",
                _PRIMS_TS_MIN_LOCAL_HEADS,
            )
    if cfg.dsa_decode_backend is None:
        overrides["dsa_decode_backend"] = backend
    if (
        glm_loop_window_slots(hf_config) is not None
        and not cfg.disable_hybrid_swa_memory
        and cfg.swa_full_tokens_ratio is None
    ):
        # A window slot holds about a window plus a page per running request
        # and per cached prefix tail, far below a full slot; 0.1 is what the
        # reference deployment of this layout uses.
        overrides["swa_full_tokens_ratio"] = 0.1
    return overrides
