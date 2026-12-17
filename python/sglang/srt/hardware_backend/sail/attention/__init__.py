from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform


def indexer_format(index_kpool=1, *, fp4_requested=False):
    """Shared SAIL format selection for the model, cache and capacity budget."""
    fp4_requested = fp4_requested or (
        index_kpool == 1 and envs.SGLANG_OPT_USE_FP4_INDEXER_CACHE.get()
    )
    if index_kpool != 1:
        # Pooled index keys never take the packed FP4 layout: an FP4 request
        # with index_kpool > 1 resolves to the compressed path (int8 on
        # SM80-class parts, fp8 otherwise) instead of refusing to start.
        fp4_requested = False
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


def dsa_graph_variants_supported(hf_config):
    from sglang.srt.configs.model_config import get_dsa_index_kpool, is_deepseek_dsa

    return (
        is_deepseek_dsa(hf_config)
        and get_dsa_index_kpool(hf_config) == 1
        and not envs.SGLANG_SAIL_BF16_INDEXER.get()
    )


def prepare_mla_dcp_lse(lse):
    # FlashMLA LSE may be a padded-head view; collectives require contiguous input.
    return lse.contiguous()


def dcp_push_combine_num_blocks(world_size):
    import torch

    from sglang.kernels.ops.attention.dsa.sail.indexer import (
        dcp_push_combine_max_active_blocks,
    )

    return dcp_push_combine_max_active_blocks(world_size, torch.cuda.current_device())


def dcp_push_combine_required(model):
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().dcp_comm_backend == "a2a" and any(
        getattr(module, "dcp_v_preproject", False) for module in model.modules()
    )


def dsa_dcp_lse_base_on_e(decode_backend, sharded_index_k):
    return sharded_index_k and decode_backend not in ("trtllm", "flashmla_sparse_q8")


def dsa_uses_raw_fp8_kv_layout(prefill_backend, decode_backend):
    return (
        get_platform().device_sm == 89
        and prefill_backend == decode_backend == "flashmla_sparse_q8"
    )


def configure_mla_forward(module):
    module.mla_fp8_bmm_supported = False


def configure_dflash_mla(module):
    module.dcp_v_preproject = True


def mla_dcp_preproject_policy(attn_output, comm_backend):
    """Return backend eligibility and small-batch eligibility for MLA preprojection."""
    import torch

    return True, comm_backend == "a2a" and attn_output.dtype == torch.bfloat16


def mla_absorb_core_attention_backends():
    # SailFlashMLABackend takes the absorbed q/k split into nope and rope parts.
    return ("flashmla",)


def dequantize_mla_channelwise_weight(weight, weight_scale):
    import torch

    return weight.to(torch.bfloat16) * weight_scale.to(torch.bfloat16)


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
    if "flashmla_sparse_q8" in chosen:
        if not chosen <= {"flashmla_sparse", "flashmla_sparse_q8", "flashmla_kv"}:
            raise ValueError("SAIL DSA q8 cannot share KV with this backend")
        if view.enable_hisparse:
            raise ValueError("SAIL DSA flashmla_sparse_q8 does not support HiSparse")
        return {
            field: "flashmla_sparse_q8"
            for field in fields
            if getattr(view, field) is None
        }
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


def dsa_cp_prefix_cache_supported():
    from sglang.srt.runtime_context import get_disagg, get_parallel

    # PD + prefill-CP workers must bypass the radix prefix cache: CP-aware KV
    # resharding cannot serve radix hits. Keep the topology-based check and
    # also honor an explicit --enable-prefill-cp flag.
    return not (
        get_disagg().disaggregation_mode != "null"
        and (get_parallel().enable_prefill_cp or get_parallel().attn_cp_size > 1)
    )


def configure_dsa_mtp_index_share(worker, backend_factory):
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if not is_deepseek_dsa(worker.draft_runner.model_config.hf_config):
        return
    compatible = (
        backend_factory.resolve_decode_backend_type() == "dsa"
        and backend_factory.resolve_draft_extend_backend_type() == "dsa"
    )
    worker.index_share_for_mtp_iteration &= compatible
    worker.seed_dsa_topk_from_draft_extend = (
        worker.index_share_for_mtp_iteration and worker.dsa_seed_topk_width is not None
    )
    backend_factory.seed_dsa_topk_from_draft_extend = (
        worker.seed_dsa_topk_from_draft_extend
    )


def dsa_draft_metadata_replan_equivalent(backend):
    from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
        SailDeepseekSparseAttnMultiStepBackend,
    )

    return isinstance(backend, SailDeepseekSparseAttnMultiStepBackend)


def init_dsa_cp_overlap_group(
    primary, group_ranks, local_rank, backend, **rank_options
):
    """The primary coordinator owns the attention-KV communicator with the same ranks."""
    from sglang.srt.configs.model_config import is_deepseek_dsa
    from sglang.srt.distributed.parallel_state import init_model_parallel_group
    from sglang.srt.runtime_context import process_model_config

    if primary.world_size <= 1 or not is_deepseek_dsa(process_model_config().hf_config):
        return
    if getattr(primary, "attn_cp_overlap_group", None) is not None:
        raise RuntimeError("SAIL DSA CP overlap group is already initialized")
    overlap = init_model_parallel_group(
        group_ranks,
        local_rank,
        backend,
        use_message_queue_broadcaster=False,
        use_custom_allreduce=False,
        use_quick_allreduce=False,
        group_name="attn_cp_overlap",
        **rank_options,
    )
    if overlap.ranks != primary.ranks:
        overlap.destroy()
        raise RuntimeError(
            "SAIL CP primary and overlap communicators must span the same ranks"
        )
    primary.attn_cp_overlap_group = overlap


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
        return paged_mqa_metadata(
            pool_seqlens, page, heads, dim, dtype, indices=schedule.indices
        )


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
    from sglang.srt.arg_groups.model_override_base import (
        attention_backends_of,
        model_config_of,
    )

    backends_by_phase = attention_backends_of(view)
    if "dsa" not in backends_by_phase:
        return []
    if (
        view.kv_cache_dtype == "fp8_e4m3"
        and get_platform().device_sm >= 89
        and view.dsa_prefill_backend == view.dsa_decode_backend == "flashmla_kv"
    ):
        return []
    if (
        view.kv_cache_dtype == "fp8_e4m3"
        and get_platform().device_sm == 89
        and backends_by_phase == ("dsa", "dsa")
        and view.dsa_prefill_backend == view.dsa_decode_backend == "flashmla_sparse_q8"
    ):
        return []
    if (
        view.kv_cache_dtype == "fp8_e4m3"
        and get_platform().device_sm == 89
        and backends_by_phase == ("dsa", "dsa")
        and not getattr(view, "enable_mixed_chunk", False)
        and not getattr(view, "enable_hisparse", False)
        and not getattr(view, "enable_pdmux", False)
        and getattr(model_config_of(view).hf_config, "qk_rope_head_dim", None) == 64
        and view.dsa_prefill_backend in ("flashmla_sparse", "flashmla_sparse_q8")
        and view.dsa_decode_backend == "flashmla_kv"
        and getattr(view, "speculative_draft_attention_backend", None) != "flashmla"
    ):
        return []
    backends = ("flashmla_sparse", "flashmla_sparse_q8", "flashmla_kv", "flashmla_auto")
    return [
        f"--{phase.replace('_', '-')} {getattr(view, phase)}"
        for phase in ("dsa_prefill_backend", "dsa_decode_backend")
        if getattr(view, phase) in backends
    ]


def dsv4_indexer_query_dtype(fp4_indexer: bool):
    """Match the weighted indexer's query format at schedule construction."""
    import torch

    if (
        fp4_indexer
        or get_platform().device_sm < 89
        or envs.SGLANG_SAIL_DSV4_USE_INT8.get()
    ):
        return torch.int8
    return torch.float8_e4m3fn
