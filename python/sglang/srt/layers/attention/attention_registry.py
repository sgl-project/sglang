import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
)
from sglang.srt.configs.hybrid_arch import (
    glm5_next_config,
    hybrid_gdn_config,
    hybrid_lightning_config,
    kimi_linear_config,
    mamba2_config,
    mambaish_config,
)
from sglang.srt.configs.linear_attn_model_registry import (
    get_linear_attn_config,
    import_backend_class,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_platform,
    get_spec,
)
from sglang.srt.utils import get_device_capability, is_hip, is_musa, is_npu, is_sail

_is_musa = is_musa()
_is_npu = is_npu()
_is_hip = is_hip()
_is_sail = is_sail()

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    # evade circular imports
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.model_runner import ModelRunner

ATTENTION_BACKENDS = {}
# Filled by register_attention_backend's flags.
PAGE_MAJOR_KV_LAYOUT_BACKENDS = set()
FULL_PREFILL_CUDA_GRAPH_BACKENDS = set()
OOT_LINEAR_ATTENTION_BACKENDS = {}
HYBRID_GDN_SM100_BACKENDS = {"triton", "trtllm_mha", "fa4", "flashinfer"}


def register_attention_backend(
    name, *, page_major_kv_layout: bool = False, full_prefill_cuda_graph: bool = False
):
    """Register an attention backend factory under ``name``.

    ``page_major_kv_layout``: the backend's kernels read the per-layer K/V views
    of ``--enable-page-major-kv-layout`` (which ``--enable-unified-memory``
    implies) by their strides, so it may run on that layout.

    ``full_prefill_cuda_graph``: the backend builds full prefill CUDA graph
    metadata (``_init_full_cg_prefill_metadata``, as ``FlashAttentionBackend``
    does), so ``--enable-unified-memory`` keeps FULL prefill graphs for it.
    """

    def decorator(fn):
        ATTENTION_BACKENDS[name] = fn
        # Re-registering a name replaces its flags too: a stale flag would let the
        # new factory run on a layout or graph mode it never declared.
        for flag, backends in (
            (page_major_kv_layout, PAGE_MAJOR_KV_LAYOUT_BACKENDS),
            (full_prefill_cuda_graph, FULL_PREFILL_CUDA_GRAPH_BACKENDS),
        ):
            if flag:
                backends.add(name)
            else:
                backends.discard(name)
        return fn

    return decorator


def register_oot_linear_attention_backend(backend_class_name, factory, platform_key):
    """Register a platform factory for a linear-attention backend class."""
    OOT_LINEAR_ATTENTION_BACKENDS.setdefault(platform_key, {})[backend_class_name] = (
        factory
    )


def _check_runner_linear_attn_facts(runner) -> None:
    """Fail unless this runner's model, and the recurrent state it binds, are
    the ones its role's linear-attention kernels were resolved for."""
    from sglang.srt.layers.attention.linear.selection import (
        LinearAttnFamily,
        linear_attn_model_facts,
    )
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.utils import is_cuda

    role = runner.model_role.value
    entry = runner.execution_config
    if entry is None or entry.linear_attn_backends is None:
        raise RuntimeError(
            f"No linear-attention kernel choice was resolved for the {role} "
            "model before its runner was built."
        )
    resolved = entry.linear_attn_facts

    def bound_state_dtype():
        # The state this runner's GDN kernels read: a draft's is the target's.
        if not is_cuda():
            return resolved.state_dtype
        part = runner.token_to_kv_pool.layer_router.part_view(STATE_PART)
        return part.mamba_cache.temporal.dtype

    facts = linear_attn_model_facts(
        runner.model_config, state_dtype_of=bound_state_dtype
    )
    if facts == resolved:
        return
    if (
        facts.family is LinearAttnFamily.GDN
        and resolved.family is LinearAttnFamily.GDN
        and facts.state_dtype != resolved.state_dtype
    ):
        raise RuntimeError(
            f"The {role} runner's SSM state pool holds {facts.state_dtype}, but "
            f"its linear-attention kernels were resolved for {resolved.state_dtype}."
        )
    raise RuntimeError(
        f"The {role} runner's model ({facts}) differs from the one its "
        f"linear-attention kernels were resolved for ({resolved})."
    )


def oot_linear_attention_backend_factory(backend_class_name):
    """The current platform's replacement for a backend class, or None."""
    from sglang.srt.platforms import current_platform

    if not current_platform.is_out_of_tree():
        return None
    return OOT_LINEAR_ATTENTION_BACKENDS.get(
        current_platform.get_dispatch_key_name(), {}
    ).get(backend_class_name)


def linear_attention_backend_factory(fallback):
    """Resolve the backend for construction and pre-capture model preparation."""
    factory = oot_linear_attention_backend_factory(
        f"{fallback.__module__}.{fallback.__qualname__}"
    )
    if factory is not None:
        return factory
    if _is_sail:
        from sglang.srt.hardware_backend.sail.attention.kda_backend import (
            get_linear_attention_backend,
        )

        return get_linear_attention_backend(fallback)
    return fallback


def _create_linear_attention_backend(runner, fallback):
    factory = linear_attention_backend_factory(fallback)
    backend = factory(runner)
    if factory is not fallback:
        logger.info("Using linear attention backend: %s", type(backend).__name__)
    return backend


def _check_flashinfer_mla_dcp_target_verify(runner):
    """Reject FlashInfer MLA target verify under decode context parallelism.

    FlashInfer MLA plans target verify with the local head count and returns
    no LSE, but under DCP verify gathers the whole DCP group's heads and
    merges partial outputs across ranks, so the combination crashes on the
    first verify forward. Reject it at startup, like FA3 and trtllm_mla do,
    but only when FlashInfer is the backend speculative_attention_mode
    selects for target verify: a hybrid setup that verifies on another
    backend (e.g. cutedsl_mla) and uses FlashInfer only for the other side
    is unaffected. Draft runners never run target verify.
    """
    if (
        not runner.use_mla_backend
        or runner.is_draft_worker
        or not get_parallel().dcp_enabled
        or get_spec().speculative_algorithm is None
    ):
        return
    # The runner's stamped pair carries the resolved default (flashinfer on
    # SM100 MLA) even when no backend flag was passed; fall back to the
    # configured pair for runners built without stamping.
    prefill_backend = getattr(runner, "prefill_attention_backend_str", None)
    decode_backend = getattr(runner, "decode_attention_backend_str", None)
    if prefill_backend is None or decode_backend is None:
        prefill_backend, decode_backend = attention_backends_of(
            resolved_view(runner.server_args)
        )
    verify_backend = (
        decode_backend
        if get_spec().speculative_attention_mode == "decode"
        else prefill_backend
    )
    if verify_backend == "flashinfer":
        raise ValueError(
            "FlashInfer MLA does not support decode context parallelism "
            "with speculative decoding: its target-verify path plans "
            "the local head count and returns no LSE for the cross-rank "
            "merge. Use a backend that supports DCP target verify "
            "(cutedsl_mla) for the side that verifies, or disable "
            "--dcp-size / speculative decoding."
        )


@register_attention_backend("flashinfer")
def create_flashinfer_backend(runner):
    _check_flashinfer_mla_dcp_target_verify(runner)
    if not runner.use_mla_backend:
        from sglang.srt.beam_search.shared_context_backend import (
            flashinfer_backend_cls,
        )
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )

        return flashinfer_backend_cls(FlashInferAttnBackend)(
            runner, init_new_workspace=runner.init_new_workspace
        )
    else:
        from sglang.srt.layers.attention.flashinfer_mla_backend import (
            FlashInferMLAAttnBackend,
        )

        return FlashInferMLAAttnBackend(runner)


@register_attention_backend("llada2_cfg_flashinfer")
def create_llada2_cfg_flashinfer_backend(runner):
    if runner.use_mla_backend:
        raise ValueError("LLaDA2 CFG attention does not use an MLA backend")

    from sglang.srt.layers.attention.llada2_cfg_flashinfer_backend import (
        LLaDA2CFGFlashInferAttnBackend,
    )

    return LLaDA2CFGFlashInferAttnBackend(
        runner, init_new_workspace=runner.init_new_workspace
    )


@register_attention_backend("trtllm_mla")
def create_trtllm_mla_backend(runner):
    if not runner.use_mla_backend:
        raise ValueError("trtllm_mla backend can only be used with MLA models.")
    _, decode_backend = attention_backends_of(resolved_view(runner.server_args))
    if get_parallel().dcp_enabled and get_spec().speculative_algorithm is not None:
        if decode_backend == "trtllm_mla":
            raise ValueError(
                "trtllm_mla cannot serve decode context parallelism with speculative "
                "decoding: it does not forward the cyclic DCP metadata to its decode "
                "kernel and returns no rank-local LSE for the cross-rank merge. "
                "Select cutedsl_mla."
            )
    if decode_backend == "cutedsl_mla" and runner.kv_cache_dtype == torch.float8_e4m3fn:
        from sglang.srt.layers.attention.cutedsl_mla_backend import (
            CuteDslMLAPrefillBackend,
        )

        return CuteDslMLAPrefillBackend(runner)
    from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

    return TRTLLMMLABackend(runner)


@register_attention_backend("cutedsl_mla")
def create_cutedsl_mla_backend(runner):
    if not runner.use_mla_backend:
        raise ValueError("cutedsl_mla backend can only be used with MLA models.")
    from sglang.srt.layers.attention.cutedsl_mla_backend import CuteDslMLABackend

    return CuteDslMLABackend(runner)


@register_attention_backend("aiter")
def create_aiter_backend(runner):
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

    return AiterAttnBackend(runner)


@register_attention_backend("wave")
def create_wave_backend(runner):
    from sglang.srt.layers.attention.wave_backend import WaveAttnBackend

    return WaveAttnBackend(runner)


@register_attention_backend("ascend")
def create_ascend_backend(runner):
    from sglang.srt.configs.model_config import (
        get_dsa_index_kpool,
        is_deepseek_dsa,
        is_llada_image_text_encoder,
    )
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
    )

    config = runner.model_config.hf_config
    if is_deepseek_dsa(config) and get_dsa_index_kpool(config) > 1:
        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
            AscendDSAAttnBackend,
        )

        return AscendDSAAttnBackend(runner)

    if is_llada_image_text_encoder(config):
        from sglang.srt.hardware_backend.npu.attention.ascend_llada2_cfg_backend import (
            AscendLLaDA2CFGAttnBackend,
        )

        return AscendLLaDA2CFGAttnBackend(runner)

    return AscendAttnBackend(runner)


@register_attention_backend("dsa")
def create_dsa_backend(runner):
    if getattr(runner.model_config, "ling_sparse_config", None) is not None:
        from sglang.srt.layers.attention.ling.csa_attention import LingCSABackend

        return LingCSABackend(runner)

    if _is_sail:
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        return SailDeepseekSparseAttnBackend(runner)

    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    return DeepseekSparseAttnBackend(runner)


@register_attention_backend("qsa")
def create_qsa_backend(runner):
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )

    return QwenSparseAttnBackend(runner)


@register_attention_backend("sparse_mqa")
def create_sparse_mqa_backend(runner):
    from sglang.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend

    return SparseMqaAttnBackend(runner)


@register_attention_backend("dsv4")
def create_dsv4_backend(runner):
    if (_is_hip or _is_npu) and get_exec().kernel.dsv4_prefill_backend == "cutedsl_h16":
        platform = "HIP" if _is_hip else "NPU"
        raise ValueError(
            f"DeepSeek-V4 cutedsl_h16 prefill requires CUDA SM90, not {platform}."
        )
    if _is_npu:
        from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
            DeepseekV4AscendAttnBackend,
        )

        return DeepseekV4AscendAttnBackend(runner)
    elif _is_hip:
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
            DeepseekV4HipRadixBackend,
        )

        logger.info(
            "Using DeepseekV4HipRadixBackend for compressed attention backend (HIP)."
        )
        return DeepseekV4HipRadixBackend(runner)
    else:
        from sglang.srt.layers.attention.deepseek_v4_trtllm_backend import (
            create_deepseek_v4_attn_backend,
        )

        backend = create_deepseek_v4_attn_backend(runner)
        logger.info(
            f"Using {type(backend).__name__} for dsv4 attention backend (CUDA)."
        )
        return backend


@register_attention_backend("ernie55")
def create_ernie55_backend(runner):
    from sglang.srt.layers.attention.ernie55_backend import Ernie5_5AttnBackend

    return Ernie5_5AttnBackend(runner)


@register_attention_backend("triton")
def create_triton_backend(runner):
    assert not runner.model_config.is_encoder_decoder, (
        "Cross attention is not supported in the triton attention backend. "
        "Please use `--attention-backend flashinfer`."
    )
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    return TritonAttnBackend(runner)


@register_attention_backend("unlimited_ocr_v2")
def create_unlimited_ocr_v2_backend(runner):
    """Build the DASH block-sparse attention backend for Unlimited-OCR v2."""
    from sglang.srt.layers.attention.unlimited_ocr_v2_backend import (
        UnlimitedOCRV2AttnBackend,
    )

    return UnlimitedOCRV2AttnBackend(runner)


@register_attention_backend("torch_native")
def create_torch_native_backend(runner):
    from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend

    return TorchNativeAttnBackend(runner)


@register_attention_backend("flex_attention")
def create_flex_attention_backend(runner):
    from sglang.srt.layers.attention.torch_flex_backend import TorchFlexAttnBackend

    return TorchFlexAttnBackend(runner)


@register_attention_backend("flashmla")
def create_flashmla_backend(runner):
    if _is_sail:
        from sglang.srt.hardware_backend.sail.attention.flashmla_backend import (
            SailFlashMLABackend,
        )

        return SailFlashMLABackend(runner)

    from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

    return FlashMLABackend(runner)


@register_attention_backend("fa3")
def create_flashattention_v3_backend(runner):

    major, minor = get_device_capability()
    if not _is_musa:
        assert (
            major == 8 and (_is_sail or not runner.use_mla_backend)
        ) or major == 9, (
            "FlashAttention v3 Backend requires SM>=80 and SM<=90. "
            "Please use `--attention-backend flashinfer`."
        )
        if _is_sail:
            from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
                SailFlashAttentionBackend,
            )

            return SailFlashAttentionBackend(runner)

        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        return FlashAttentionBackend(runner)
    else:
        assert major == 3 and minor >= 1, (
            "FlashAttention v3 Backend requires MP>=31. "
            "Please use `--attention-backend triton`."
        )
        from sglang.srt.hardware_backend.musa.attention import (
            MusaFlashAttentionBackend,
        )

        return MusaFlashAttentionBackend(runner)


@register_attention_backend("fa4")
def create_flashattention_v4_backend(runner):
    architectures = runner.model_config.hf_config.architectures or []
    if "DiffusionGemmaForBlockDiffusion" in architectures:
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

        return TritonAttnBackend(runner, dllm_fa4=True)
    if (
        "NemotronLabsDiffusionModel" in architectures
        and get_exec().dllm.dllm_algorithm is not None
    ):
        from sglang.srt.layers.attention.nemotron_labs_diffusion_backend import (
            NemotronLabsDiffusionAttentionBackend,
        )

        return NemotronLabsDiffusionAttentionBackend(runner)
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    return FlashAttentionBackend(runner, fa_impl_ver=4)


@register_attention_backend("trtllm_mha")
def create_trtllm_mha_backend(runner):
    if runner.use_mla_backend:
        raise ValueError("trtllm_mha backend can only be used with non-MLA models.")
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

    return TRTLLMHAAttnBackend(runner)


@register_attention_backend("hpc_ops")
def create_hpc_ops_backend(runner):
    if runner.use_mla_backend:
        raise ValueError("hpc_ops backend can only be used with non-MLA models.")
    if runner.model_config.is_encoder_decoder:
        raise ValueError(
            "Cross attention is not supported in the hpc_ops attention backend."
        )
    if get_spec().speculative_algorithm is not None:
        raise ValueError(
            "hpc_ops backend does not support speculative decoding for now."
        )
    from sglang.srt.layers.attention.hpc_ops_backend import HPCOpsAttnBackend

    return HPCOpsAttnBackend(runner)


@register_attention_backend("intel_amx")
def create_intel_amx_backend(runner):
    from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend

    return IntelAMXAttnBackend(runner)


def attn_backend_wrapper_for_draft_extend(
    runner: "ModelRunner", full_attn_backend: "AttentionBackend"
):
    """Apply the model's attention wrapper to a DRAFT-EXTEND backend, if it needs one.

    ``DraftBackendFactory`` skips :func:`attn_backend_wrapper`, which is right for
    the mamba hybrids whose MTP draft is all softmax attention. Inkling's draft has
    its own short convs, so it must expose ``conv_state_metadata`` too.
    """
    from sglang.srt.configs.dots3 import Dots3Config
    from sglang.srt.configs.inkling import InklingMMConfig, InklingModelConfig

    if isinstance(runner.model_config.hf_config, (InklingModelConfig, InklingMMConfig)):
        return attn_backend_wrapper(runner, full_attn_backend)
    if isinstance(runner.model_config.hf_text_config, Dots3Config):
        return attn_backend_wrapper(runner, full_attn_backend)
    return full_attn_backend


def attn_backend_wrapper_for_draft_decode(runner: "ModelRunner", backend):
    """Apply the Dots model wrapper to per-step draft backends."""
    from sglang.srt.configs.dots3 import Dots3Config

    if not hasattr(runner, "model_config"):
        return backend
    hf_text_config = runner.model_config.hf_text_config
    if isinstance(hf_text_config, Dots3Config):
        return hf_text_config.wrap_draft_decode_attention_backend(backend)
    return backend


@register_attention_backend("minicpm_flashattn")
def create_minicpm_flashattn_backend(runner):
    from sglang.srt.layers.attention.minicpm.backend import MiniCPMSparseBackend

    return MiniCPMSparseBackend(runner, use_flashinfer=False)


@register_attention_backend("minicpm_flashinfer")
def create_minicpm_flashinfer_backend(runner):
    from sglang.srt.layers.attention.minicpm.backend import MiniCPMSparseBackend

    return MiniCPMSparseBackend(runner, use_flashinfer=True)


def attn_backend_wrapper(runner: "ModelRunner", full_attn_backend: "AttentionBackend"):
    """
    Wrapper for special models like hybrid GDN, so we don't
    need to change the code of the original attention backend.
    """
    assert not (
        hybrid_gdn_config(runner.model_config) is not None and runner.use_mla_backend
    ), "hybrid_gdn can only be used with non-MLA models."

    from sglang.srt.configs.dots3 import Dots3Config
    from sglang.srt.configs.model_config import is_minimax_sparse
    from sglang.srt.configs.step5 import Step5Config

    if isinstance(runner.model_config.hf_text_config, (Dots3Config, Step5Config)):
        return runner.model_config.hf_text_config.wrap_attention_backend(
            runner, full_attn_backend
        )

    if is_minimax_sparse(runner.model_config.hf_config):
        from sglang.srt.layers.attention.minimax_sparse import (
            build_minimax_attn_backend,
        )

        return build_minimax_attn_backend(runner, full_attn_backend)

    if cfg := mambaish_config(runner.model_config):
        from sglang.srt.configs.inkling import InklingMMConfig, InklingModelConfig

        if isinstance(
            runner.model_config.hf_config, (InklingModelConfig, InklingMMConfig)
        ):
            from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
                InklingShortConvAttnBackend,
                InklingShortConvHybridAttnBackend,
            )

            return InklingShortConvHybridAttnBackend(
                full_attn_backend,
                InklingShortConvAttnBackend(runner),
                cfg.full_attention_layer_ids,
            )

        from sglang.kernels.ops.attention.fla.utils import check_environments
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
        from sglang.srt.layers.attention.linear.lightning_backend import (
            LightningAttentionBackend,
        )
        from sglang.srt.utils import (
            is_blackwell,
            is_npu,
        )

        if not is_npu():
            from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
                HybridLinearAttnBackend,
                Mamba2AttnBackend,
            )
            from sglang.srt.layers.attention.linear.gdn_backend import (
                GDNAttnBackend,
            )

        else:
            from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
                AscendGDNAttnBackend as GDNAttnBackend,
            )
            from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
                AscendHybridLinearAttnBackend as HybridLinearAttnBackend,
            )
            from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
                AscendMamba2AttnBackend as Mamba2AttnBackend,
            )

        check_environments()
        _check_runner_linear_attn_facts(runner)
        hybrid_backend_cls = HybridLinearAttnBackend
        if hybrid_gdn_config(runner.model_config) is not None:
            if is_blackwell():
                if get_platform().is_sm120:
                    allowed = {"triton", "trtllm_mha", "flashinfer"}
                else:
                    # FlashInfer paged prefill is also valid for SM100 hybrid
                    # GDN models. In particular, quantized KV recipes use it
                    # to expose an FP8 dequant workspace while a different
                    # backend (for example TRT-LLM GenMHA) owns decode.
                    allowed = HYBRID_GDN_SM100_BACKENDS
                prefill_be = runner.prefill_attention_backend_str
                decode_be = runner.decode_attention_backend_str
                assert prefill_be in allowed and decode_be in allowed, (
                    f"Only {allowed} backends are supported on Blackwell GPUs for hybrid GDN models. "
                    f"Got prefill={prefill_be}, decode={decode_be}."
                )
            elif is_npu():
                assert (
                    runner.prefill_attention_backend_str == "ascend"
                    and runner.decode_attention_backend_str == "ascend"
                ), (
                    "ascend backend is the only supported backend on NPU for hybrid GDN models, use --attention-backend ascend to specify the backend."
                )
            logger.info(f"Using hybrid linear attention backend for hybrid GDN models.")
            linear_attn_backend = _create_linear_attention_backend(
                runner, GDNAttnBackend
            )
            from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                    QwenSparseAttnBackend,
                )

                logger.info("Using QSA for sparse full-attention layers.")
                full_attn_backend = QwenSparseAttnBackend(runner)
        elif mamba2_config(runner.model_config) is not None:
            from sglang.srt.configs.lfm2 import Lfm2Config
            from sglang.srt.configs.lfm2_moe import Lfm2MoeConfig
            from sglang.srt.configs.lfm2_vl import Lfm2VlConfig
            from sglang.srt.configs.zaya import ZayaConfig

            # Short-conv hybrids (ZAYA1 CCA, LFM2 short conv) share a conv-state
            # sidecar that owns the per-request state plumbing and is invoked by
            # the model via conv_state_metadata (never as a full-vs-linear
            # alternative). Other mamba2 models keep the full Mamba2 SSM backend.
            short_conv_cfgs = (
                ZayaConfig,
                Lfm2Config,
                Lfm2MoeConfig,
                Lfm2VlConfig,
            )
            if isinstance(mamba2_config(runner.model_config), short_conv_cfgs):
                if is_npu():
                    # The model conv layers call
                    # get_attn_backend().conv_state_metadata() unconditionally,
                    # but the Ascend hybrid/mamba backend has no such method.
                    # Fail here (before model execution) with a clear message
                    # rather than an AttributeError deep in the first conv layer.
                    raise NotImplementedError(
                        "Short-conv hybrid models (ZAYA1 CCA, LFM2 / LFM2-MoE) "
                        "are not yet supported on NPU: the conv-state sidecar "
                        "(ShortConvAttnBackend.conv_state_metadata) has no Ascend "
                        "implementation. Add an Ascend conv-state backend before "
                        "serving these models on NPU."
                    )
                from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
                    ShortConvHybridAttnBackend,
                )
                from sglang.srt.layers.attention.linear.short_conv_backend import (
                    ShortConvAttnBackend,
                )

                linear_attn_backend = ShortConvAttnBackend(
                    runner,
                    torch_indexing=isinstance(
                        mamba2_config(runner.model_config), ZayaConfig
                    ),
                )
                hybrid_backend_cls = ShortConvHybridAttnBackend
            else:
                linear_attn_backend = Mamba2AttnBackend(runner)
        elif (
            kimi_linear_config(runner.model_config) is not None
            or glm5_next_config(runner.model_config) is not None
        ):
            if _is_npu:
                from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (
                    AscendKDAAttnBackend,
                    AscendKDAHybridLinearAttnBackend,
                )

                linear_attn_backend = _create_linear_attention_backend(
                    runner, AscendKDAAttnBackend
                )
                hybrid_backend_cls = AscendKDAHybridLinearAttnBackend
            else:
                linear_attn_backend = _create_linear_attention_backend(
                    runner, KDAAttnBackend
                )
        elif hybrid_lightning_config(runner.model_config) is not None:
            linear_attn_backend = LightningAttentionBackend(runner)
        else:
            spec_result = get_linear_attn_config(runner.model_config.hf_config)
            if spec_result is not None:
                spec, cfg = spec_result
                if spec.full_attn_backend_factory_name is not None:
                    full_attn_backend = import_backend_class(
                        spec.full_attn_backend_factory_name
                    )(runner, full_attn_backend)
                BackendClass = import_backend_class(spec.backend_class_name)
                linear_attn_backend = _create_linear_attention_backend(
                    runner, BackendClass
                )
                if spec.hybrid_backend_class_name is not None:
                    hybrid_backend_cls = import_backend_class(
                        spec.hybrid_backend_class_name
                    )
            else:
                raise ValueError(
                    "Expected hybrid GDN or NemotronH models, but got unknown model. "
                    "If this is a custom hybrid model, use register_linear_attn_model() "
                    "from sglang.srt.configs.linear_attn_model_registry."
                )
        if runner.is_draft_worker:
            # FIXME: we assume that MTP/NEXTN always use full-attention.
            full_attn_layers = [0]
        else:
            full_attn_layers = cfg.full_attention_layer_ids
        return hybrid_backend_cls(
            full_attn_backend, linear_attn_backend, full_attn_layers
        )

    return full_attn_backend


@register_attention_backend("intel_xpu")
def create_intel_xpu_backend(runner):
    from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend

    return XPUAttentionBackend(runner)


@register_attention_backend("mlu")
def create_mlu_backend(runner):
    if runner.use_mla_backend:
        from sglang.srt.configs.model_config import is_deepseek_dsa

        if is_deepseek_dsa(runner.model_config.hf_config):
            from sglang.srt.hardware_backend.mlu.attention.dsa_backend import (
                MLUDSABackend,
            )

            return MLUDSABackend(runner)
        from sglang.srt.hardware_backend.mlu.attention.mla_backend import (
            MLUMLABackend,
        )

        return MLUMLABackend(runner)
    from sglang.srt.hardware_backend.mlu.attention.mha_backend import MLUMHABackend

    return MLUMHABackend(runner)
