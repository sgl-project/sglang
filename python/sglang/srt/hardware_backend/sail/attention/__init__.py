from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform


def indexer_format(index_kpool=1, *, fp4_requested=False):
    """Shared SAIL format selection for the model, cache and capacity budget."""
    fp4_requested = fp4_requested or (
        index_kpool == 1 and envs.SGLANG_OPT_USE_FP4_INDEXER_CACHE.get()
    )
    if index_kpool == 1 and envs.SGLANG_SAIL_BF16_INDEXER.get():
        if fp4_requested:
            raise ValueError("BF16 indexer and FP4 indexer are mutually exclusive")
        return "bf16"
    if get_platform().device_sm < 89:
        if fp4_requested:
            raise ValueError("SAIL FP4 indexer requires SM89 or newer")
        return "int8"
    if index_kpool == 1 and fp4_requested:
        return "fp4"
    return "fp8"


def indexer_bytes_per_token(head_dim, index_kpool=1, *, fp4_requested=False):
    fmt = indexer_format(index_kpool, fp4_requested=fp4_requested)
    if fmt == "bf16":
        return head_dim * 2
    if fmt == "fp4":
        return head_dim // 2 + head_dim // 32
    return head_dim + 4


def validate_fp4_indexer():
    indexer_format(fp4_requested=True)


def configure_dsa(view, hf_config):
    """Resolve SAIL defaults only for V3.2/GLM DSA, leaving other attention families unchanged."""
    from sglang.srt.configs.model_config import get_dsa_index_kpool, is_deepseek_dsa

    if not is_deepseek_dsa(hf_config):
        return {}
    indexer_format(
        get_dsa_index_kpool(hf_config), fp4_requested=view.enable_fp4_indexer
    )
    if not envs.SGLANG_OPT_USE_TOPK_V2.is_set():
        envs.SGLANG_OPT_USE_TOPK_V2.set(False)
    if not envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.is_set():
        envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.set(False)
    if view.enable_prefill_cp:
        if view.cp_strategy != "interleave":
            raise ValueError("SAIL DSA prefill CP requires --cp-strategy interleave")
        if view.dp_size != 1:
            raise ValueError("SAIL DSA context parallelism requires dp_size=1")
        if view.tp_size > 16:
            raise ValueError("SAIL DSA context parallelism supports at most 16 devices")
    return {}


def dsa_flashmla_sparse_backend_overrides(view):
    """Allow SAIL FlashMLA sparse/KV pairing for ordinary Kimi DSA with shared compute KV."""
    fields = ("dsa_prefill_backend", "dsa_decode_backend")
    chosen = {getattr(view, field) for field in fields} - {None}
    if "flashmla_sparse" not in chosen:
        return None
    if not chosen <= {"flashmla_sparse", "flashmla_kv"}:
        raise ValueError(
            "SAIL DSA flashmla_sparse cannot share KV cache with a raw-FP8 backend; "
            "pair it with flashmla_kv."
        )
    if view.enable_hisparse:
        raise ValueError("SAIL DSA HiSparse requires flashmla_kv in both phases.")
    return {
        field: "flashmla_sparse" for field in fields if getattr(view, field) is None
    }


def dsa_decode_backend_defaults(view, hf_config):
    """Declare SAIL decode defaults for ordinary DSA before generic split-backend resolution."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if not is_deepseek_dsa(hf_config):
        return {}
    if view.dsa_decode_backend == "fa3":
        raise ValueError(
            "SAIL DSA decode requires q_v, which the vendor FA3 backend does not "
            "support. Use --dsa-decode-backend flashmla_kv instead."
        )
    return (
        {"dsa_decode_backend": "flashmla_kv"} if view.dsa_decode_backend is None else {}
    )


def refresh_pooled_mqa_schedule(pool_seqlens, schedule):
    """Preserve the typed schedule's dtype, heads and SM configuration during KPool replay."""
    from sglang.kernels.ops.attention.dsa.sail.mqa_logits import (
        PagedMQAMetadata,
        paged_mqa_metadata,
    )
    from sglang.srt.layers.deep_gemm_wrapper import configure_deep_gemm_num_sms

    if not isinstance(schedule, PagedMQAMetadata):
        return None
    _, page, heads, dim, dtype, sms = schedule.config
    with configure_deep_gemm_num_sms(sms):
        return paged_mqa_metadata(pool_seqlens, page, heads, dim, dtype)


def quantize_dsa_k_cache_separate(k_nope, k_rope, *, scale_ue8m0=False):
    """SAIL MLA byte layout; UE8M0 retains the original Triton path."""
    if envs.SGLANG_OPT_USE_CUDA_MLA_K_CACHE_QUANT.get() and not scale_ue8m0:
        from sglang.kernels.ops.quantization.sail.dsa import quantize_mla_cache_separate

        return quantize_mla_cache_separate(k_nope, k_rope)
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
        quantize_k_cache_separate,
    )

    return quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=scale_ue8m0)


def dsa_fp8_cache_incompatibilities(view):
    from sglang.srt.arg_groups.model_override_base import attention_backends_of

    if "dsa" not in attention_backends_of(view):
        return []
    if (
        view.kv_cache_dtype == "fp8_e4m3"
        and get_platform().device_sm >= 89
        and view.dsa_prefill_backend == view.dsa_decode_backend == "flashmla_kv"
    ):
        return []
    backends = ("flashmla_sparse", "flashmla_sparse_q8", "flashmla_kv", "flashmla_auto")
    return [
        f"--{phase.replace('_', '-')} {getattr(view, phase)}"
        for phase in ("dsa_prefill_backend", "dsa_decode_backend")
        if getattr(view, phase) in backends
    ]
