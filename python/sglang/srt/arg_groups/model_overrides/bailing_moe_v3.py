"""Config-time override declarations for bailing_moe_v3."""

import logging
from importlib.util import find_spec
from typing import Any

from torch import bfloat16, float16

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    attention_backends_of,
    model_config_of,
    register_dspark_dp_a2a_backends,
    require_static_dspark_ragged_verify,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

register_dspark_dp_a2a_backends(
    "BailingMoeV3ForCausalLM", ("none", "megamoe", "mori", "deepep")
)
register_dspark_dp_a2a_backends(
    "BailingMoeV3VLForConditionalGeneration", ("none", "megamoe", "mori", "deepep")
)


@_register_for(
    "BailingMoeV3ForCausalLM",
    "BailingMoeV3VLForConditionalGeneration",
)
def _bailing_moe_v3_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    overrides = {}
    if sparse := getattr(model_config, "ling_sparse_config", None):
        overrides = _ling_csa_overrides(cfg, model_config.dtype, sparse)
    if (
        cfg.moe_runner_backend != "auto"
        or cfg.device != "cuda"
        or cfg.moe_a2a_backend not in (None, "none")
        or get_platform().is_hip
        or envs.SGLANG_DSV4_FP4_DEQUANT.get()
    ):
        return overrides
    if not (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    ):
        return overrides

    if model_config.quantization != "fp8" or not model_config.is_fp4_experts:
        return overrides

    # Humming pads whole MXFP4 groups after the logical TP split.
    backend = "flashinfer_mxfp4"
    if (
        get_platform().is_sm90
        and cfg.flashinfer_mxfp4_moe_precision == "default"
        and cfg.ep_size == cfg.moe_dp_size == 1
        and model_config.dtype in (bfloat16, float16)
        and model_config.hf_text_config.hidden_size % 128 == 0
        and model_config.hf_text_config.moe_intermediate_size % (32 * cfg.tp_size) == 0
        and find_spec("humming") is not None
    ):
        backend = "humming"
    logger.info(
        "Mixed FP8/MXFP4 checkpoint: moe_runner_backend=%s for %s.",
        backend,
        hf_config.architectures[0],
    )
    overrides["moe_runner_backend"] = backend
    return overrides


@_register_for("BailingMoeV3VLForConditionalGeneration")
def _bailing_moe_v3_vl_nextn_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if (
        cfg.speculative_algorithm not in ("NEXTN", "EAGLE")
        or cfg.speculative_draft_model_path not in (None, cfg.model_path)
        or cfg.speculative_draft_attention_backend is not None
        or cfg.page_size is not None
        or not get_platform().is_sm100
    ):
        return {}

    # The FlashInfer MLA draft-extend forward has no CUDA graph; trtllm_mla has
    # one and requires page_size 32 or 64.
    logger.info(
        "Bailing V3 VL with NEXTN: speculative_draft_attention_backend=trtllm_mla, "
        "page_size=64."
    )
    return {"speculative_draft_attention_backend": "trtllm_mla", "page_size": 64}


def _ling_csa_overrides(cfg, dtype, sparse):
    if get_platform().is_hip:
        return _ling_csa_hip_overrides(cfg, dtype, sparse)

    if cfg.device != "cuda" or not (get_platform().is_sm90 or get_platform().is_sm100):
        raise ValueError("CSA requires FlashMLA on CUDA SM90 or SM10x")
    if set(attention_backends_of(cfg)) - {None, "dsa"}:
        raise ValueError("CSA requires DSA for both prefill and decode")
    if dtype != bfloat16 or cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("CSA requires BF16 activations and KV")
    if cfg.page_size not in (None, 64) or sparse.compress_ratio != 4:
        raise ValueError("CSA requires 16 index keys per 64-token page")
    cp = cfg.enable_prefill_cp or cfg.dcp_size != 1 or cfg.attn_cp_size != 1
    if cfg.enable_mixed_chunk or cp:
        raise ValueError("CSA requires unmixed chunks and replicated index keys")
    if cfg.enable_lmcache or cfg.enable_unified_memory or cfg.enable_kv_cache_sharding:
        raise ValueError("CSA requires local paged KV with request-owned tails")
    if cfg.speculative_algorithm and cfg.speculative_algorithm.upper() != "DSPARK":
        raise ValueError("CSA speculative decoding requires DSpark")
    require_static_dspark_ragged_verify(cfg, "CSA")
    if cfg.disaggregation_mode != "null" and (
        cfg.disaggregation_transfer_backend
        not in ("mooncake", "mooncake_tcp", "nixl", "mori")
        or cfg.disaggregation_decode_host_receive_threshold < 1
        or cfg.disaggregation_decode_retraction_backup == "host_pool"
        or cfg.disaggregation_decode_enable_offload_kvcache
    ):
        raise ValueError("CSA requires PD device receive and CPU tensor retraction")
    return {
        "page_size": 64,
        "kv_cache_dtype": "bf16",
        "attention_backend": "dsa",
        "dsa_prefill_backend": "flashmla_sparse",
        "dsa_decode_backend": "flashmla_sparse",
    }


def _ling_csa_hip_overrides(cfg, dtype, sparse):
    if set(attention_backends_of(cfg)) - {None, "dsa"}:
        raise ValueError("ROCm CSA requires DSA for both prefill and decode")
    if dtype != bfloat16 or cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("ROCm CSA requires BF16 activations and latent KV")
    if cfg.page_size not in (None, 64) or sparse.compress_ratio != 4:
        raise ValueError("ROCm CSA requires 16 index keys per 64-token page")
    cp = (
        cfg.enable_prefill_cp
        or cfg.dcp_size != 1
        or cfg.attn_cp_size != 1
        or cfg.dp_size != 1
        or cfg.attn_dp_size != 1
    )
    if cfg.enable_mixed_chunk or cp:
        raise ValueError("ROCm CSA requires replicated index keys and unmixed chunks")
    if cfg.linear_attn_backend != "triton":
        raise ValueError("ROCm CSA requires --linear-attn-backend triton")
    if cfg.cuda_graph_backend_prefill != "disabled":
        raise ValueError(
            "ROCm CSA currently requires --cuda-graph-backend-prefill disabled"
        )
    if cfg.enable_deterministic_inference:
        raise ValueError("ROCm CSA does not yet support deterministic inference")
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        raise ValueError("ROCm CSA supports only DSpark for speculative verification")
    require_static_dspark_ragged_verify(cfg, "ROCm CSA")
    if cfg.enable_lmcache or cfg.enable_unified_memory or cfg.enable_kv_cache_sharding:
        raise ValueError("ROCm CSA requires local paged KV with request-owned tails")
    if cfg.disaggregation_mode != "null":
        raise ValueError("ROCm CSA does not yet support disaggregated serving")
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )

    if not aiter_can_use_preshuffle_paged_mqa():
        raise ValueError("ROCm CSA requires AITER preshuffled paged MQA support")
    logger.info(
        "Ling CSA on ROCm: AITER index storage/MQA, Triton sparse MLA and KDA; "
        "eager execution and request-tail indexed caching."
    )
    return {
        "page_size": 64,
        "kv_cache_dtype": "bf16",
        "attention_backend": "dsa",
        "dsa_prefill_backend": "triton",
        "dsa_decode_backend": "triton",
    }
