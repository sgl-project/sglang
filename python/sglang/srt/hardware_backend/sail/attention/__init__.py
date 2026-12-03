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
