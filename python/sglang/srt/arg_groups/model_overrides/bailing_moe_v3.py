"""Config-time override declarations for bailing_moe_v3."""

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    model_config_of,
    register_dspark_dp_a2a_backends,
    resolving_view,
)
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
    if (
        cfg.moe_runner_backend != "auto"
        or cfg.device != "cuda"
        or cfg.moe_a2a_backend not in (None, "none")
        or get_platform().is_hip
    ):
        return {}
    if not (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    ):
        return {}

    model_config = model_config_of(server_args)
    if model_config.quantization != "fp8" or not model_config.is_fp4_experts:
        return {}

    model_arch = hf_config.architectures[0]
    logger.info(
        "Bailing V3 mixed FP8/MXFP4 checkpoint: "
        "moe_runner_backend=flashinfer_mxfp4 for %s.",
        model_arch,
    )
    return {"moe_runner_backend": "flashinfer_mxfp4"}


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


@_register_for("BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration")
def _ling_csa_overrides(server_args: Any, hf_config: Any) -> dict:
    from sglang.srt.configs.ling import ling_sparse_config_of

    model_config = model_config_of(server_args)
    sparse = ling_sparse_config_of(model_config)
    if sparse is None:
        return {}
    cfg = resolving_view(server_args)
    sparse.validate_model_dtype(model_config.dtype)
    sparse.validate_page_size(cfg.page_size or 64)
    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("Ling CSA requires BF16 KV cache")
    if cfg.enable_mixed_chunk:
        raise ValueError("Ling CSA does not support mixed chunk execution")
    if cfg.speculative_algorithm:
        from sglang.srt.environ import envs

        if cfg.speculative_algorithm.upper() != "DSPARK":
            raise ValueError("Ling CSA speculative decoding requires DSPARK")
        if envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static":
            raise ValueError("Ling CSA requires SGLANG_RAGGED_VERIFY_MODE=static")
        if cfg.attention_backend not in (None, "dsa"):
            raise ValueError("Ling CSA speculative decoding requires the DSA backend")
        if sparse.index_quant_group_size == 32:
            raise ValueError("Ling CSA DSpark requires an FP8 indexer")
    if cfg.dcp_size != 1 or cfg.attn_cp_size != 1 or cfg.enable_prefill_cp:
        raise ValueError("Ling CSA requires replicated index keys on each TP rank")
    if cfg.enable_lmcache or cfg.enable_unified_memory or cfg.enable_kv_cache_sharding:
        raise ValueError("Ling CSA requires local paged KV with request-owned tails")
    if (
        cfg.enable_hierarchical_cache
        or cfg.enable_unified_cache_external_linker
        or cfg.disaggregation_mode != "null"
    ) and (sparse.compress_ratio != 4 or sparse.index_quant_group_size != 128):
        raise ValueError("Ling CSA cache transfers require ratio 4 and FP8 group 128")
    if cfg.disaggregation_mode != "null":
        if cfg.disaggregation_transfer_backend not in (
            "mooncake",
            "mooncake_tcp",
            "nixl",
            "mori",
        ):
            raise ValueError(
                "Ling CSA PD requires a backend that transfers request tails"
            )
        if (
            cfg.disaggregation_decode_host_receive_threshold < 1
            or cfg.disaggregation_decode_retraction_backup == "host_pool"
            or cfg.disaggregation_decode_enable_offload_kvcache
        ):
            raise ValueError(
                "Ling CSA PD requires device receive and CPU tensor retraction"
            )
    if cfg.device != "cuda" or get_platform().is_hip:
        raise ValueError("Ling CSA requires CUDA")
    if sparse.index_quant_group_size == 32 and not get_platform().is_sm100:
        raise ValueError("Ling CSA group-32 indexer requires SM10x")
    # Use the direct sparse path only when FA3 is explicitly requested.
    backend = cfg.attention_backend or "dsa"
    if backend not in ("dsa", "fa3") or any(
        name not in (None, backend)
        for name in (cfg.prefill_attention_backend, cfg.decode_attention_backend)
    ):
        raise ValueError("Ling CSA requires a single DSA or FA3 attention backend")
    settings = {"page_size": 64, "kv_cache_dtype": "bf16", "attention_backend": backend}
    if backend == "fa3":
        if cfg.dsa_prefill_backend or cfg.dsa_decode_backend:
            raise ValueError(
                "Ling CSA DSA sub-backends require --attention-backend dsa"
            )
        return settings
    prefill = cfg.dsa_prefill_backend or "flashmla_sparse"
    decode = cfg.dsa_decode_backend or (
        "fa3" if get_platform().is_sm90 else "flashmla_sparse"
    )
    if prefill != "flashmla_sparse" or decode not in ("fa3", "flashmla_sparse"):
        raise ValueError(
            "Ling CSA BF16 requires flashmla_sparse prefill and fa3 or flashmla_sparse decode"
        )
    if decode == "fa3" and not get_platform().is_sm90:
        raise ValueError("Ling CSA FA3 decode requires SM90")
    return dict(settings, dsa_prefill_backend=prefill, dsa_decode_backend=decode)
