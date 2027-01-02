"""Config-time override declarations for deepseek_v2."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    is_attention_backend_not_set,
    model_config_of,
    reject_dp_size_under_context_parallel,
    require_static_dspark_ragged_verify,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform

logger = logging.getLogger(__name__)


def _reject_unsupported_hyv4_prefill_cp(cfg: Any, model_arch: str) -> None:
    unsupported = []
    if model_arch != "HYV4VLForConditionalGeneration":
        unsupported.append(f"architecture={model_arch!r}")
    cp_strategy = getattr(cfg, "cp_strategy", None)
    if cp_strategy != "interleave":
        unsupported.append(f"cp_strategy={cp_strategy!r}")
    if cfg.pp_size > 1:
        unsupported.append(f"pp_size={cfg.pp_size!r}")
    if cfg.speculative_algorithm is not None:
        unsupported.append(f"speculative_algorithm={cfg.speculative_algorithm!r}")
    attn_dp_size = getattr(cfg, "attn_dp_size", 1) * getattr(cfg, "dp_size", 1)
    if attn_dp_size > 1:
        unsupported.append(f"attention DP size {attn_dp_size!r}")
    if cfg.disaggregation_mode != "null":
        unsupported.append(f"disaggregation_mode={cfg.disaggregation_mode!r}")
    if unsupported:
        raise ValueError(
            "--enable-prefill-cp for HYV4 is qualified only for "
            "HYV4VLForConditionalGeneration with --cp-strategy interleave, "
            "without pipeline parallelism, speculative decoding, attention DP "
            "or PD disaggregation. Got " + ", ".join(unsupported) + "."
        )


def _reject_unsupported_hyv4_dcp(cfg: Any, model_arch: str) -> None:
    unsupported = []
    if model_arch != "HYV4VLForConditionalGeneration":
        unsupported.append(f"architecture={model_arch!r}")
    if cfg.pp_size > 1:
        unsupported.append(f"pp_size={cfg.pp_size!r}")
    attn_dp_size = getattr(cfg, "attn_dp_size", 1) * getattr(cfg, "dp_size", 1)
    if attn_dp_size > 1:
        unsupported.append(f"attention DP size {attn_dp_size!r}")
    # DCP auto-disables the prefill graph, but an explicit backend bypasses that
    # cascade and capture then fails on the DCP-gathered q.
    prefill_backend = cfg.cuda_graph_config.prefill.backend
    if prefill_backend != Backend.DISABLED:
        unsupported.append(f"prefill CUDA graph backend={prefill_backend!r}")
    if unsupported:
        raise ValueError(
            "--dcp-size > 1 for HYV4 is qualified only for "
            "HYV4VLForConditionalGeneration without pipeline parallelism, "
            "attention DP or a prefill CUDA graph. Got " + ", ".join(unsupported) + "."
        )


def _hyv4_serves_media(cfg: Any, model_arch: str) -> bool:
    # is_lm_only folds in both --language-model-only and the checkpoint flag.
    return (
        model_arch == "HYV4VLForConditionalGeneration"
        and not model_config_of(cfg).is_lm_only
    )


def _reject_unsupported_hyv4_parallelism(cfg: Any, model_arch: str) -> None:
    if cfg.enable_prefill_cp:
        _reject_unsupported_hyv4_prefill_cp(cfg, model_arch)
    if getattr(cfg, "dcp_size", 1) > 1:
        _reject_unsupported_hyv4_dcp(cfg, model_arch)
    if cfg.pp_size > 1 and cfg.speculative_algorithm is not None:
        if not envs.SGLANG_ENABLE_PP_SPEC.get() or cfg.disaggregation_mode != "null":
            raise ValueError(
                "--pp-size > 1 with speculative decoding is supported for HYV4 "
                "only in aggregated serving with SGLANG_ENABLE_PP_SPEC=1, where "
                "the last pipeline stage drafts; PD-prefill pipeline MTP is "
                f"unqualified. Got architecture={model_arch!r}, "
                f"pp_size={cfg.pp_size!r}, "
                f"speculative_algorithm={cfg.speculative_algorithm!r}, "
                f"disaggregation_mode={cfg.disaggregation_mode!r} and "
                f"SGLANG_ENABLE_PP_SPEC={envs.SGLANG_ENABLE_PP_SPEC.get()!r}."
            )
        prefill_backend = cfg.cuda_graph_config.prefill.backend
        if prefill_backend != Backend.DISABLED and _hyv4_serves_media(cfg, model_arch):
            raise ValueError(
                "A prefill CUDA graph with --pp-size > 1 and speculative decoding "
                "is not supported for HYV4 VL multimodal serving: the graph captures the stage "
                "hand-off without the media embeddings that the last-stage MTP "
                "draft reads. Drop --cuda-graph-backend-prefill; pipeline "
                "parallelism disables the prefill graph by default. "
                f"Got prefill backend={prefill_backend!r}."
            )


def _reject_unsupported_hyv4_flash_parallelism(cfg: Any, model_arch: str) -> None:
    if cfg.pp_size > 1:
        raise ValueError(
            "--pp-size > 1 is not supported for Hy4-Flash. "
            f"Got architecture={model_arch!r} and pp_size={cfg.pp_size!r}."
        )
    if cfg.enable_prefill_cp:
        raise ValueError(
            "--enable-prefill-cp is not supported for HYV4 because its "
            "attention path does not implement DSA context-parallel metadata "
            f"and sharding. Got architecture={model_arch!r} and "
            f"enable_prefill_cp={cfg.enable_prefill_cp!r}."
        )
    dcp_size = getattr(cfg, "dcp_size", 1)
    if dcp_size > 1:
        raise ValueError(
            "--dcp-size > 1 is not supported for HYV4 because decode context "
            "parallelism gathers query heads across DCP ranks but does not "
            "provide single-owner semantics for learnable attention sinks. "
            f"Got architecture={model_arch!r} and dcp_size={dcp_size!r}."
        )


def _dsa_dcp_overrides(cfg: Any) -> dict:
    if cfg.dcp_size <= 1:
        return {}
    if cfg.enable_hisparse:
        raise ValueError("DSA DCP does not support HiSparse.")
    platform = get_platform()
    if cfg.enable_hierarchical_cache and not platform.is_hip:
        raise ValueError("DSA DCP supports HiCache only on ROCm.")
    if cfg.disaggregation_mode != "null" and not platform.is_npu:
        raise ValueError("DSA DCP does not support PD disaggregation.")
    if cfg.speculative_eagle_topk not in (None, 1):
        raise ValueError("DSA DCP requires --speculative-eagle-topk 1.")
    require_static_dspark_ragged_verify(cfg, "DSA DCP with DSPARK")
    # NPU has its own DSA DCP attention path; these split backends are CUDA/ROCm.
    overrides = {}
    if not platform.is_npu:
        if platform.is_hip:
            backend = "triton"
        elif platform.is_xpu:
            backend = "intel_xpu"
        else:
            backend = "trtllm"
        overrides.update(
            {
                name: backend
                for name in ("dsa_prefill_backend", "dsa_decode_backend")
                if getattr(cfg, name) is None
            }
        )
    if cfg.dcp_replicate_q_proj is None and cfg.dcp_comm_backend in ("a2a", "fi_a2a"):
        overrides["dcp_replicate_q_proj"] = True
    return overrides


def _glm_split_index_k_dcp_overrides(cfg: Any) -> dict:
    topk_backends = [cfg.dsa_topk_backend]
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec_algorithm = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
    # NGRAM drafts without a model, so it has no draft indexer.
    if not (spec_algorithm.is_none() or spec_algorithm.is_ngram()):
        topk_backends.append(cfg.speculative_dsa_topk_backend)
    if (
        any(backend != "sgl-kernel" for backend in topk_backends)
        or not envs.SGLANG_OPT_USE_TOPK_V2.get()
        or not envs.SGLANG_DSA_FUSE_TOPK.get()
    ):
        raise ValueError(
            "GLM-5 DSA DCP on SM90 needs the fused sgl-kernel v2 DSA top-k "
            "(--dsa-topk-backend and --speculative-dsa-topk-backend sgl-kernel, "
            "SGLANG_OPT_USE_TOPK_V2 and SGLANG_DSA_FUSE_TOPK on)."
        )
    if cfg.enable_return_indexer_topk or envs.SGLANG_DSA_TOPK_BROADCAST.get():
        # The sharded indexer returns only this rank's local KV slots.
        raise ValueError(
            "GLM-5 DSA DCP on SM90 does not support --enable-return-indexer-topk "
            "or SGLANG_DSA_TOPK_BROADCAST."
        )
    if cfg.dsa_prefill_backend not in (None, "flashmla_sparse_q8", "flashmla_kv"):
        raise ValueError(
            "GLM-5 DSA DCP on SM90 supports --dsa-prefill-backend "
            f"flashmla_sparse_q8 / flashmla_kv; got {cfg.dsa_prefill_backend!r}."
        )
    if cfg.dsa_decode_backend not in (None, "flashmla_kv"):
        raise ValueError(
            "GLM-5 DSA DCP on SM90 requires --dsa-decode-backend flashmla_kv; "
            f"got {cfg.dsa_decode_backend!r}."
        )
    if cfg.kv_cache_dtype not in ("auto", "fp8_e4m3"):
        raise ValueError(
            "GLM-5 DSA DCP on SM90 requires --kv-cache-dtype fp8_e4m3; "
            f"got {cfg.kv_cache_dtype!r}."
        )
    return {
        "dsa_prefill_backend": cfg.dsa_prefill_backend or "flashmla_sparse_q8",
        "dsa_decode_backend": "flashmla_kv",
        "kv_cache_dtype": "fp8_e4m3",
    }


def cap_glm_split_index_k_dcp_context_length(server_args: Any) -> None:
    from sglang.srt.arg_groups.overrides import (
        declare_resolution,
        max_speculative_num_draft_tokens,
    )
    from sglang.srt.configs.model_config import glm_dsa_shards_index_k
    from sglang.srt.mem_cache.allocation_sizing import decode_ahead_for_config

    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    if not glm_dsa_shards_index_k(model_config.hf_config, cfg.dcp_size):
        return
    alloc_page_size = cfg.page_size * cfg.dcp_size
    max_decode_ahead = decode_ahead_for_config(
        alloc_page_size=alloc_page_size,
        speculative_algorithm=cfg.speculative_algorithm,
        speculative_num_steps=cfg.speculative_num_steps,
        speculative_eagle_topk=cfg.speculative_eagle_topk,
        max_draft_tokens=max_speculative_num_draft_tokens(server_args),
    ) + (alloc_page_size - 1)
    # The merge takes rows of at most 2^20 scores; a row spans the request
    # table rounded up to whole allocator pages.
    max_context_len = (1 << 20) // alloc_page_size * alloc_page_size - max_decode_ahead
    if cfg.context_length is None:
        if model_config.context_len > max_context_len:
            declare_resolution(
                server_args,
                "cap_glm_split_index_k_dcp_context_length",
                context_length=max_context_len,
            )
    elif cfg.context_length > max_context_len:
        raise ValueError(
            "GLM-5 DSA DCP on SM90 supports --context-length "
            f"{max_context_len} or less with this --dcp-size and speculative "
            f"decoding setup; got {cfg.context_length}."
        )


def _dsa_only_attention_overrides(cfg: Any) -> dict:
    unsupported = {
        name: backend
        for name in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
        )
        if (backend := getattr(cfg, name)) not in (None, "dsa", "nsa")
    }
    if unsupported:
        raise ValueError(
            "This model's NoPE, SSMax or KV-sharing attention is implemented only "
            f"by the dsa attention backend; got {unsupported}."
        )
    # A split field alone leaves the other phase to the generic dense default.
    return {"attention_backend": "dsa"} if cfg.attention_backend is None else {}


def _reject_unsupported_hyv4_flash(cfg: Any) -> None:
    unsupported = {
        "speculative decoding other than DFLY": cfg.speculative_algorithm
        not in (None, "DFLY"),
        "DP attention": attn_dp_enabled_of(cfg),
        "--moe-a2a-backend": cfg.moe_a2a_backend not in (None, "none")
        or cfg.enable_waterfill,
        "--enable-hisparse": cfg.enable_hisparse,
        "--enable-unified-memory": cfg.enable_unified_memory,
        "two-batch overlap": cfg.enable_two_batch_overlap,
        "single-batch overlap": cfg.enable_single_batch_overlap,
        "host-pool PD decode retraction": (
            cfg.disaggregation_decode_retraction_backup == "host_pool"
            or cfg.disaggregation_decode_host_receive_threshold < 1
        ),
    }
    names = [name for name, enabled in unsupported.items() if enabled]
    if names:
        raise ValueError(f"Hy4-Flash does not support {', '.join(names)}.")


@_register_for(
    "DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM",
    "KimiK25ForConditionalGeneration",
    "MistralLarge3ForCausalLM",
    "MistralLarge4ForCausalLM",
    "PixtralForConditionalGeneration",
    "GlmMoeDsaForCausalLM",
    "Glm5NextForConditionalGeneration",
    "HYV4ForCausalLM",
    "HYV4ForCausalLMNextN",
    "HYV4VLForConditionalGeneration",
    "HYV4FlashForConditionalGeneration",
    "LongcatFlashForCausalLM",
    "LongcatFlashForCausalLMNextN",
    "Dots3NoteForCausalLM",
    "Xing4_0ForCausalLM",
    "KimiK31ForConditionalGeneration",
    "GigaChat4ForCausalLM",
    "GigaChat4ForCausalLMNextN",
)
def _deepseek_family_overrides(server_args: Any, hf_config: Any) -> dict:
    """Declare DeepSeek/DSA defaults; ordered CP, KV-cache, and MoE passes run in model_hook."""
    cfg = resolving_view(server_args)
    from sglang.srt.configs.model_config import (
        HYV4_ARCHS,
        dsa_supports_dense_attention,
        get_dsa_index_kpool,
        glm_dsa_shards_index_k,
        hyv4_routed_experts_are_mxfp4,
        is_deepseek_dsa,
        is_kimi_k31,
        unwrap_modelopt_quantization_config,
    )

    model_arch = (getattr(hf_config, "architectures", None) or [None])[0]
    if model_arch in HYV4_ARCHS:
        _reject_unsupported_hyv4_parallelism(cfg, model_arch)
    elif model_arch == "HYV4FlashForConditionalGeneration":
        _reject_unsupported_hyv4_flash_parallelism(cfg, model_arch)
        _reject_unsupported_hyv4_flash(cfg)

    overrides: Dict[str, Any] = {}

    if model_arch in HYV4_ARCHS:
        quant_cfg = getattr(hf_config, "quantization_config", None) or {}
        quant_algo = unwrap_modelopt_quantization_config(quant_cfg).get(
            "quant_algo", ""
        )
        if str(quant_algo).upper() == "MXFP8":
            from sglang.srt.layers import deep_gemm_wrapper

            # auto would otherwise select an unqualified FP8/MoE path for HYV4 MXFP8.
            if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
                if cfg.moe_runner_backend == "auto":
                    overrides["moe_runner_backend"] = "deep_gemm"
                if cfg.fp8_gemm_runner_backend == "auto":
                    overrides["fp8_gemm_runner_backend"] = "deep_gemm"
                if overrides:
                    logger.info(
                        "HYV4 MXFP8: defaulting MoE/FP8 GEMM backends to deep_gemm."
                    )
        elif (
            hyv4_routed_experts_are_mxfp4(quant_cfg)
            and cfg.moe_runner_backend == "auto"
            and cfg.device == "cuda"
            and cfg.moe_a2a_backend == "none"
            and (get_platform().is_sm90 or get_platform().is_sm100)
        ):
            overrides["moe_runner_backend"] = "flashinfer_mxfp4"
            logger.info(
                "HYV4 MXFP4 experts: defaulting MoE backend to flashinfer_mxfp4."
            )

    if is_deepseek_dsa(hf_config):  # DeepSeek 3.2/GLM 5
        if not dsa_supports_dense_attention(hf_config):
            overrides.update(_dsa_only_attention_overrides(cfg))
        if not is_kimi_k31(hf_config):
            overrides.update(_dsa_dcp_overrides(cfg))
        if glm_dsa_shards_index_k(hf_config, cfg.dcp_size):
            # Replaces the trtllm defaults above, which need SM100.
            overrides.update(_glm_split_index_k_dcp_overrides(cfg))
        # Set attention backend for DeepSeek
        if is_attention_backend_not_set(cfg):
            overrides["attention_backend"] = "dsa"
            logger.info("Use dsa attention backend for DeepSeek with DSA.")
        if (
            not get_platform().is_npu
            and not get_platform().is_xpu
            and not get_platform().is_mlu
        ):  # CUDA or ROCm GPU
            if cfg.enable_prefill_cp:
                logger.warning(
                    "Context parallel feature is still under experiment. It has only been verified on Hopper platform."
                )
                reject_dp_size_under_context_parallel(cfg, "DSA context parallelism")
                if cfg.cp_strategy == "zigzag":
                    overrides["moe_dense_tp_size"] = 1
                    overrides["moe_a2a_backend"] = "deepep"
                    overrides["ep_size"] = cfg.tp_size
                    logger.warning(
                        "zigzag DSA CP requires moe_dense_tp_size=1, "
                        "moe_a2a_backend=deepep, ep_size=tp_size, batch_size=1."
                    )
                assert cfg.tp_size <= 8, (
                    "Context parallel only supports single machine (tp_size <= 8). Cross-machine CP has precision issues."
                )
                # Interleave can shard attention heads within each CP rank.
                # Keep an explicit CP width; default to attention TP1 as before.
                # Zigzag still requires attention TP1.
                attn_cp_size = (
                    cfg.attn_cp_size
                    if cfg.cp_strategy == "interleave" and cfg.attn_cp_size > 1
                    else cfg.tp_size // cfg.attn_dp_size
                )
                overrides["attn_cp_size"] = attn_cp_size
                logger.warning(
                    "Enabled DSA context parallel: "
                    f"strategy={cfg.cp_strategy}, attn_dp_size={cfg.attn_dp_size}, "
                    f"moe_dense_tp_size={overrides.get('moe_dense_tp_size', cfg.moe_dense_tp_size)}, "
                    f"ep_size={overrides.get('ep_size', cfg.ep_size)}, tp_size={cfg.tp_size}, "
                    f"attn_cp_size={attn_cp_size}, "
                    f"kv_cache_dtype={cfg.kv_cache_dtype}, "
                    f"moe_a2a_backend={overrides.get('moe_a2a_backend', cfg.moe_a2a_backend)}"
                )

            # Deferred import to avoid a circular import at module-load
            # time (dsa.utils imports the runtime-context accessors).
            from sglang.srt.layers.attention.dsa.utils import (
                aiter_can_use_preshuffle_paged_mqa,
            )

            if get_platform().is_hip and not aiter_can_use_preshuffle_paged_mqa():
                # AITER needs its Gluon paged-MQA kernel for multi-token pages.
                overrides["page_size"] = 1
                logger.warning(
                    "Setting page size to 1 for DeepSeek DSA on ROCm "
                    "(aiter preshuffle paged-MQA path unavailable: "
                    "needs Triton>=3.5.0 or AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1)."
                )
            else:
                index_kpool = get_dsa_index_kpool(hf_config)
                if index_kpool > 1 and cfg.dcp_size > 1:
                    raise ValueError(
                        "--dcp-size > 1 is not supported for DSA with "
                        f"index_kpool={index_kpool}: a pooled index key spans "
                        "positions owned by different DCP ranks."
                    )
                # A logical page must own a whole pooled index group so that a
                # prefix hit never ends inside one.
                page_size = 64 * index_kpool
                overrides["page_size"] = page_size
                logger.warning(f"Setting page size to {page_size} for DeepSeek DSA.")
        elif get_platform().is_npu:
            index_kpool = get_dsa_index_kpool(hf_config)
            if index_kpool > 1:
                if cfg.dcp_size > 1:
                    raise ValueError("NPU DSA KPool does not support --dcp-size > 1.")
                overrides["page_size"] = 128 * index_kpool
                logger.warning(
                    "Setting logical page size to %d for NPU DSA KPool.",
                    overrides["page_size"],
                )
        elif get_platform().is_xpu:
            overrides["page_size"] = 128
            logger.warning("Setting page size to 128 for DeepSeek DSA on XPU.")
    else:
        # DeepSeek V3/R1/V3.1
        if get_platform().is_sm100:
            if (
                cfg.attention_backend is None
                and cfg.prefill_attention_backend is None
                and cfg.decode_attention_backend is None
            ):
                overrides["attention_backend"] = "trtllm_mla"
                logger.info(
                    "Use trtllm_mla as attention backend on sm100 for DeepseekV3ForCausalLM"
                )
        # MLA prefill CP auto-config. Mirrors the NSA CP block above
        # (minus the in-seq/round-robin mode split, which MLA CP does not support)
        if cfg.enable_prefill_cp and use_mla_backend(server_args):
            logger.warning(
                "MLA prefill context parallel is still experimental. "
                "Verified on Hopper with the fa3 backend."
            )
            reject_dp_size_under_context_parallel(cfg, "MLA context parallelism")
            # TODO(kpham-sgl) Supports moe_dense_tp_size != 1.
            overrides["moe_dense_tp_size"] = 1
            overrides["moe_a2a_backend"] = "deepep"
            overrides["ep_size"] = cfg.tp_size
            logger.warning(
                "For MLA CP, we have the following restrictions: moe_dense_tp_size == 1, moe_a2a_backend == deepep, ep_size == tp_size, batch_size == 1"
            )
            # FIXME(kpham-sgl): Keep attn_tp_size == 1 under MLA CP.
            # The DSA / MLA CP gather and reduce-scatter
            # (the dsa_cp_* helpers in adapters/context_parallel.py) assume it.
            attn_cp_size = cfg.tp_size // cfg.attn_dp_size
            overrides["attn_cp_size"] = attn_cp_size
            logger.warning(
                f"Enable Context Parallel opt for MLA, "
                f"Setting attn_dp_size == {cfg.attn_dp_size} and "
                f"attn_cp_size == {attn_cp_size}, "
                f"moe_dense_tp_size == {overrides['moe_dense_tp_size']}, "
                f"ep_size == {overrides['ep_size']}, "
                f"tp_size == {cfg.tp_size}, "
                f"moe_a2a_backend {overrides['moe_a2a_backend']}, "
                f"cuda_graph_config[prefill].backend=disabled"
            )
    return overrides
