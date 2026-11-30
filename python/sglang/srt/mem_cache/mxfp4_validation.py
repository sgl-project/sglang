# SPDX-License-Identifier: Apache-2.0
"""Pure launch guards for the native Kimi-K3.1 packed latent KV cache."""


def validate_mxfp4_args(cfg, *, is_hip: bool) -> None:
    label = "mxfp4_ds_mla KV cache"
    if cfg.speculative_draft_kv_cache_dtype == "mxfp4_ds_mla":
        raise ValueError(f"{label} does not support speculative draft pools.")
    if cfg.kv_cache_dtype != "mxfp4_ds_mla":
        return
    if not is_hip or cfg.device != "cuda":
        raise ValueError(f"{label} requires ROCm on --device cuda.")
    if cfg.model_path.lower() in ("none", "dummy"):
        raise ValueError(f"{label} requires a Kimi-K3.1 model.")
    if cfg.dcp_size != 1 or (cfg.attn_cp_size or 1) != 1 or cfg.enable_prefill_cp:
        raise ValueError(f"{label} requires DCP1 and no prefill context parallelism.")

    flags = (
        "enable_hisparse enable_hierarchical_cache enable_lmcache enable_flexkv "
        "enable_session_radix_cache enable_unified_memory enable_page_major_kv_layout "
        "enable_unified_cache_external_linker enable_linker_mla_dedup "
        "enable_kv_cache_sharding enable_pd_role_switch prefill_only_disable_kv_cache "
        "disaggregation_decode_enable_radix_cache "
        "disaggregation_decode_enable_offload_kvcache "
        "enable_dsa_fp4_indexer enable_fp4_indexer enable_amd_monokernel"
    ).split()
    defaults = {
        "radix_cache_backend": None,
        "disaggregation_mode": "null",
        "disaggregation_decode_host_receive_threshold": 1.0,
        "speculative_algorithm": None,
        "quantization_param_path": None,
    }
    rejected = [name for name in flags if getattr(cfg, name)]
    rejected += [key for key, value in defaults.items() if getattr(cfg, key) != value]
    if cfg.disaggregation_decode_retraction_backup not in (None, "none"):
        rejected.append("disaggregation_decode_retraction_backup")
    if rejected:
        options = ", ".join("--" + name.replace("_", "-") for name in rejected)
        raise ValueError(f"{label} does not support {options}.")
    if cfg.page_size not in (1, 64):
        raise ValueError(f"{label} requires --page-size 1 or 64.")
    if cfg.dsa_paged_mqa_logits_backend not in ("auto", "aiter"):
        raise ValueError(f"{label} requires --dsa-paged-mqa-logits-backend auto/aiter.")
    phase_backends = (
        cfg.prefill_attention_backend or cfg.attention_backend,
        cfg.decode_attention_backend or cfg.attention_backend,
    )
    if any(b != "dsa" for b in phase_backends):
        raise ValueError(f"{label} requires the DSA attention backend for both phases.")
    for phase in ("prefill", "decode"):
        if getattr(cfg, f"dsa_{phase}_backend") != "triton":
            raise ValueError(f"{label} requires --dsa-{phase}-backend triton.")


def validate_mxfp4_model(model_config) -> None:
    from sglang.srt.configs.model_config import is_kimi_k31

    label = "mxfp4_ds_mla KV cache"
    arch = (model_config.hf_config.architectures or [None])[0]
    if arch != "KimiK31ForConditionalGeneration" or not is_kimi_k31(
        model_config.hf_config
    ):
        raise ValueError(
            f"{label} only supports KimiK31ForConditionalGeneration with DSA."
        )
    if (model_config.kv_lora_rank, model_config.qk_rope_head_dim) != (512, 64):
        raise ValueError(f"{label} requires latent512 + RoPE64 (400-byte rows).")
    if str(model_config.dtype) != "torch.bfloat16":
        raise ValueError(f"{label} requires BF16 model computation.")
