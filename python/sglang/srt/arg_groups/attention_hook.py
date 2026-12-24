# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the attention backends."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import (
    _INTEL_XPU_MAX_Q_GROUP_SIZE,
    attention_backends_of,
    mamba_extra_buffer_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.model_overrides.deepseek_v4 import DSV4_PAGE_SIZE
from sglang.srt.arg_groups.overrides import (
    _attention_backend_default,
    _attention_backend_fa3_fp8_fallback,
    _attention_backend_platform_fallbacks,
    _cutedsl_prefill_backend_fill,
    _deterministic_aiter_prefill_page_size,
    _deterministic_allreduce_fusion_disable,
    _deterministic_attention_backend,
    _deterministic_moe_runner_backend,
    _deterministic_rocm_rccl_check,
    _deterministic_sampling_backend,
    _fa4_page_constraint,
    _hybrid_swa_memory_backend_disable,
    _intel_xpu_page_constraint,
    _mla_backend_page_constraints,
    _mla_kv_cache_dtype_checks,
    declare_resolution,
    max_speculative_num_draft_tokens,
    run_post_process_pass,
)
from sglang.srt.arg_groups.platform_hook import (
    handle_mlu_attention_backend_compatibility,
    handle_mlu_graph_backend_compatibility,
    handle_sail_attention_backend_compatibility,
    handle_xpu_attention_backend_compatibility,
)
from sglang.srt.configs.model_config import (
    _hf_arch,
    _hf_attr,
    is_deepseek_dsa,
    is_deepseek_v4,
    uses_kda_attention,
)
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import derive_attn_tp_size, get_platform
from sglang.srt.utils.common import (
    parse_connector_type,
)

logger = logging.getLogger(__name__)


# DeepseekV4AttnBackend (CUDA/HIP) hardcodes qk_nope_head_dim(448) + qk_rope_head_dim(64).
_DSV4_HEAD_DIM = 512


def _hf_head_dim(hf_config: Any) -> Optional[int]:
    text_config = _hf_attr(hf_config, "text_config") or hf_config
    head_dim = _hf_attr(text_config, "head_dim")
    if head_dim is not None:
        return int(head_dim)
    qk_nope = _hf_attr(text_config, "qk_nope_head_dim")
    qk_rope = _hf_attr(text_config, "qk_rope_head_dim")
    if qk_nope is not None and qk_rope is not None:
        return int(qk_nope) + int(qk_rope)
    hidden_size = _hf_attr(text_config, "hidden_size")
    num_attention_heads = _hf_attr(text_config, "num_attention_heads")
    if hidden_size is not None and num_attention_heads:
        return int(hidden_size) // int(num_attention_heads)
    return None


def validate_deepseek_attention_backends(
    *,
    prefill_backend: Optional[str] = None,
    decode_backend: Optional[str] = None,
    draft_backend: Optional[str] = None,
    hf_config: Any,
    head_dim: Optional[int] = None,
    page_size: Optional[int],
    device: Optional[str],
) -> None:
    """Validate model-architecture and geometry requirements for DeepSeek-only backends.

    Mirrors the runtime checks in DeepseekSparseAttnBackend and DeepseekV4AttnBackend
    so incompatible configurations fail with ValueError before GPU weight loading.
    """
    backends = (prefill_backend, decode_backend, draft_backend)
    if "dsa" not in backends and "dsv4" not in backends:
        return

    arch_desc = _hf_arch(hf_config) or "unknown architecture"
    if draft_backend is not None and prefill_backend is None and decode_backend is None:
        backend_context = f"speculative_draft_attention_backend={draft_backend!r}"
    else:
        backend_context = f"prefill={prefill_backend!r}, decode={decode_backend!r}"
        if draft_backend is not None:
            backend_context += (
                f", speculative_draft_attention_backend={draft_backend!r}"
            )

    if "dsa" in backends and not is_deepseek_dsa(hf_config):
        raise ValueError(
            "The 'dsa' attention backend only supports DeepSeek DSA models, "
            f"but got {arch_desc} ({backend_context}). "
            "Use a compatible attention backend or omit the backend flag to use the default."
        )

    if "dsv4" in backends:
        if not is_deepseek_v4(hf_config):
            raise ValueError(
                "The 'dsv4' attention backend only supports DeepSeek-V4 models, "
                f"but got {arch_desc} ({backend_context}). "
                "Use a compatible attention backend or omit the backend flag to use the default."
            )
        # CUDA/HIP DeepseekV4AttnBackend hardcodes head_dim == 512 and page_size == 256;
        # NPU routes 'dsv4' to DeepseekV4AscendAttnBackend with page_size == 128.
        if device != "npu" and not get_platform().is_npu:
            resolved_head_dim = (
                _hf_head_dim(hf_config) if head_dim is None else head_dim
            )
            if resolved_head_dim is not None and resolved_head_dim != _DSV4_HEAD_DIM:
                raise ValueError(
                    f"The 'dsv4' attention backend requires head_dim == {_DSV4_HEAD_DIM} "
                    "(qk_nope_head_dim=448 + qk_rope_head_dim=64), "
                    f"got head_dim={resolved_head_dim}."
                )
            if page_size is not None and page_size != DSV4_PAGE_SIZE:
                raise ValueError(
                    f"The 'dsv4' attention backend requires page_size == {DSV4_PAGE_SIZE}, "
                    f"got page_size={page_size}."
                )


def _check_dcp_kv_head_layout(model_config: Any, tp_size: int, dcp_size: int) -> None:
    from sglang.srt.configs.model_config import is_qwen3_5

    # Every rank of a DCP group must hold the same KV heads: qwen3_5 shards qkv that
    # way, other models only when kv_heads <= tp / dcp. Otherwise KV silently corrupts.
    kv_head_layout_supported = is_qwen3_5(model_config.hf_config) or (
        model_config.get_num_kv_heads(tp_size, dcp_size)
        == model_config.get_num_kv_heads(tp_size)
    )
    if not kv_head_layout_supported:
        raise ValueError(
            f"--dcp-size {dcp_size} over {tp_size} TP ranks needs each rank to hold "
            f"its DCP group's KV heads, which "
            f"{(model_config.hf_config.architectures or [None])[0]} does not. Use a "
            "smaller --dcp-size."
        )


# MAX_HEADS in sgl-kernel-xpu's flash_mla_decode.
XPU_MLA_DECODE_MAX_HEADS = 128

# Dense architectures served by DeepseekV2AttentionMLA.
XPU_DCP_MLA_ARCHS = ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM")

# DSA architectures that run DeepseekV2ForCausalLM's decoder layers unmodified.
XPU_DCP_DSA_ARCHS = (
    "DeepseekV3ForCausalLM",
    "DeepseekV32ForCausalLM",
    "GlmMoeDsaForCausalLM",
)


def _check_xpu_dcp_mla(
    view: Any, model_config: Any, attn_tp_size: int, dcp_size: int
) -> None:
    """DCP admission for an absorbed-MLA model on the intel_xpu backend.

    The KV-head checks above do not apply: MLA has one latent KV head, which TP
    replicates on every rank, so a DCP group never spans distinct KV heads.
    """
    # Only DeepseekV2AttentionMLA gathers Q and the prefix latent across the DCP
    # group; other MLA attention classes would attend one rank's shard alone.
    arch = (model_config.hf_config.architectures or [None])[0]
    if arch not in XPU_DCP_MLA_ARCHS:
        raise ValueError(
            f"--dcp-size > 1 is not supported for {arch} on Intel XPU: its MLA "
            "attention has no decode-context-parallel path."
        )
    if view.disable_chunked_prefix_cache:
        raise ValueError(
            "--dcp-size > 1 with an MLA model on Intel XPU needs the chunked "
            "prefix cache: it is what gathers the DCP-sharded prefix latent so "
            "each rank can attend the whole sequence during prefill. Drop "
            "--disable-chunked-prefix-cache."
        )
    # The model all-gathers Q across the group before the decode kernel sees it.
    gathered_heads = (
        max(1, model_config.get_max_num_attention_heads() // attn_tp_size) * dcp_size
    )
    if gathered_heads > XPU_MLA_DECODE_MAX_HEADS:
        raise ValueError(
            f"--dcp-size {dcp_size} gives the intel_xpu MLA decode kernel "
            f"{gathered_heads} all-gathered query heads, above the "
            f"{XPU_MLA_DECODE_MAX_HEADS} it is built for. Use a smaller "
            "--dcp-size or a larger --tp-size."
        )


def _check_xpu_dcp_dsa(view: Any, model_config: Any) -> None:
    """DCP admission for a sparse-attention (DSA) MLA model on Intel XPU.

    Prefill and decode both merge per-rank partials over owned top-k slots, so
    neither the chunked prefix cache nor the dense decode head limit applies.
    """
    # Only DeepseekV2AttentionMLA gathers Q across the DCP group and merges the
    # partials; DSA models with their own attention or decoder layers do not,
    # and Kimi-K3.1 shards the index-K cache these partials need replicated.
    arch = (model_config.hf_config.architectures or [None])[0]
    if arch not in XPU_DCP_DSA_ARCHS:
        raise ValueError(
            f"--dcp-size > 1 is not supported for {arch} on Intel XPU: its sparse "
            "attention has no decode-context-parallel path."
        )
    dsa_backends = {view.dsa_prefill_backend, view.dsa_decode_backend}
    if dsa_backends != {"intel_xpu"}:
        raise ValueError(
            "--dcp-size > 1 with a DSA model on Intel XPU needs "
            "--dsa-prefill-backend and --dsa-decode-backend intel_xpu, got "
            f"{view.dsa_prefill_backend} and {view.dsa_decode_backend}."
        )
    if view.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError(
            "--dcp-size > 1 with a DSA model on Intel XPU needs a bfloat16 KV "
            f"cache, got --kv-cache-dtype {view.kv_cache_dtype}: the sparse MLA "
            "kernel reads bfloat16 only."
        )
    # A DSA model never builds XPUAttentionBackend, so the capture refusal in
    # its _assert_dcp_supported never runs; refuse it here instead.
    captured = [
        phase
        for phase in Phase.ALL
        if view.cuda_graph_config[phase].backend != Backend.DISABLED
    ]
    if captured:
        raise ValueError(
            "--dcp-size > 1 with a DSA model on Intel XPU needs graph capture "
            f"off, but it is enabled for {', '.join(captured)}: the per-forward "
            "DCP metadata is built only on the eager path, so a replayed graph "
            f"would attend one rank's shard. Pass --cuda-graph-backend-{captured[0]}"
            " disabled."
        )


def _check_xpu_dcp_mha(
    view: Any, model_config: Any, tp_size: int, dcp_size: int, attn_tp_size: int
) -> None:
    """DCP admission for a model whose KV heads TP shards."""
    # Other ranks' rows are written at -1, which only store_cache_xpu skips; unequal
    # K/V widths fall back to an indexed write that would hit the last slot.
    if model_config.v_head_dim != model_config.head_dim:
        raise ValueError("--dcp-size > 1 on Intel XPU needs equal K and V head dims.")
    _check_dcp_kv_head_layout(model_config, tp_size, dcp_size)

    q_heads = max(1, model_config.get_max_num_attention_heads() // attn_tp_size)
    kv_heads = max(1, model_config.get_num_kv_heads(attn_tp_size, dcp_size))
    q_group = q_heads * dcp_size // kv_heads
    if q_group > _INTEL_XPU_MAX_Q_GROUP_SIZE:
        raise ValueError(
            f"--dcp-size {dcp_size} gives the intel_xpu decode kernel a GQA group of "
            f"{q_group}, above the {_INTEL_XPU_MAX_Q_GROUP_SIZE} it is built for. Use "
            "a smaller --dcp-size or a larger --tp-size."
        )


def _check_xpu_dcp(server_args: Any, model_config: Any) -> None:
    from sglang.srt.configs.model_config import is_deepseek_dsa

    view = resolved_view(server_args)
    tp_size, dcp_size = view.tp_size, view.dcp_size
    # A DSA model resolves to the dsa backend, which runs intel_xpu kernels
    # behind --dsa-prefill-backend / --dsa-decode-backend.
    is_dsa = is_deepseek_dsa(model_config.hf_config)
    backend = "dsa" if is_dsa else "intel_xpu"
    if set(attention_backends_of(view)) != {backend}:
        raise ValueError(
            f"--dcp-size > 1 on Intel XPU needs --attention-backend {backend}."
        )
    if tp_size % dcp_size != 0:
        raise ValueError(f"--dcp-size {dcp_size} must divide --tp-size {tp_size}.")

    # Attention-architecture independent: these hold for MHA and MLA alike, so
    # they must precede the per-architecture split below.
    if view.speculative_algorithm is not None:
        raise ValueError(
            "--dcp-size > 1 with speculative decoding is not supported on Intel XPU."
        )
    if model_config.attention_chunk_size is not None:
        raise ValueError(
            "--dcp-size > 1 is not supported on Intel XPU for models with chunked "
            "local attention."
        )
    if model_config.is_encoder_decoder:
        raise ValueError(
            "--dcp-size > 1 is not supported on Intel XPU for encoder-decoder models."
        )

    attn_tp_size = derive_attn_tp_size(
        tp_size=tp_size, attn_cp_size=view.attn_cp_size, attn_dp_size=view.attn_dp_size
    )
    if is_dsa:
        # The dsa backend is outside handle_xpu_attention_backend_compatibility,
        # so drop the default decode graph here; an explicit one is refused.
        if (
            view.cuda_graph_config.decode.backend != Backend.DISABLED
            and (Phase.DECODE, "backend") not in server_args._cuda_graph_config_locked
        ):
            declare_resolution(
                server_args,
                "_check_xpu_dcp",
                cuda_graph_config=with_phase(
                    view.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )
            view = resolved_view(server_args)
        _check_xpu_dcp_dsa(view, model_config)
    elif use_mla_backend(server_args):
        _check_xpu_dcp_mla(view, model_config, attn_tp_size, dcp_size)
    else:
        _check_xpu_dcp_mha(view, model_config, tp_size, dcp_size, attn_tp_size)


def handle_attention_backend_compatibility(server_args: Any):

    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)

    # The attention_backend write clusters of this handler moved to the
    # resolution pipeline (arg_groups/overrides.py), each invoked below at
    # its legacy slot; the interleaved non-attention adjustments stay.

    # Split-backend override + default fill.
    run_post_process_pass(server_args, _attention_backend_default)

    handle_mlu_attention_backend_compatibility(server_args)
    handle_mlu_graph_backend_compatibility(server_args)
    handle_sail_attention_backend_compatibility(server_args)

    # Torch native and flex attention backends
    attention_backend = resolved_view(server_args).attention_backend
    if attention_backend == "torch_native":
        logger.warning(
            "Cuda graph is disabled because of using torch native attention backend"
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )

    if attention_backend == "flex_attention":
        logger.warning(
            "Cuda graph is disabled because of using torch Flex Attention backend"
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )
        assert cfg.speculative_algorithm is None, (
            "Speculative decoding is currently not supported with Flex Attention backend"
        )

    # Whisper's encoder token padding conflicts with prefix caching.
    # Only disable for Whisper; other encoder-decoder models (e.g., mllama) use radix cache.
    if (
        model_config.is_encoder_decoder
        and not cfg.disable_radix_cache
        and "WhisperForConditionalGeneration"
        in (model_config.hf_config.architectures or [])
    ):
        logger.info("Radix cache is disabled for Whisper")
        declare_resolution(
            server_args,
            "_handle_attention_backend_compatibility",
            disable_radix_cache=True,
        )

    # Major NVIDIA platforms backends: the page-size snaps of this family
    # moved to the resolution pipeline (arg_groups/overrides.py:
    # _mla_backend_page_constraints); the raises and the cutedsl prefill
    # fallback stay below.
    run_post_process_pass(server_args, _mla_backend_page_constraints)

    # The TRT-LLM MLA kv-dtype validations moved to the
    # resolution pipeline (arg_groups/overrides.py:
    # _mla_kv_cache_dtype_checks), invoked here at their legacy slot.

    run_post_process_pass(server_args, _mla_kv_cache_dtype_checks)

    # The CuteDSL MLA validation + prefill fill moved to the resolution
    # pipeline (arg_groups/overrides.py: _cutedsl_prefill_backend_fill),
    # invoked here at its legacy slot.

    run_post_process_pass(server_args, _cutedsl_prefill_backend_fill)

    view = resolved_view(server_args)
    prefill_backend, decode_backend = attention_backends_of(view)
    validate_deepseek_attention_backends(
        prefill_backend=prefill_backend,
        decode_backend=decode_backend,
        hf_config=model_config.hf_config,
        head_dim=model_config.head_dim,
        page_size=view.page_size,
        device=view.device,
    )
    if "trtllm_mha" in (prefill_backend, decode_backend):
        if prefill_backend == "trtllm_mha" and not (
            get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
        ):
            raise ValueError(
                "TRTLLM MHA backend for prefill requires Hopper (SM90), Blackwell (SM100), or SM120 GPUs. "
                "Please use a different prefill backend."
            )
        if (
            prefill_backend == "trtllm_mha"
            and get_platform().is_sm120
            and (
                cfg.kv_cache_dtype == "fp8_e4m3"
                or (
                    envs.SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR.get() or 0.0
                )
                > 0
            )
        ):
            raise ValueError(
                "TRTLLM FMHAv2 prefill on SM120 does not support "
                "fp8_e4m3 KV cache or skip-softmax."
            )
        if decode_backend == "trtllm_mha" and not (
            get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
        ):
            raise ValueError(
                "TRTLLM MHA backend for decode is only supported on Hopper (SM90), Blackwell (SM100) and (SM120) GPUs. Please use a different decode backend."
            )
        if (
            prefill_backend == "trtllm_mha"
            and not get_platform().is_sm100
            and cfg.attn_cp_size > 1
        ):
            raise ValueError(
                "Prefill context parallelism with the TRTLLM MHA prefill backend "
                "requires SM100 (trtllm-gen context kernel): the SM90/SM120 "
                "fmha_v2 prefill path does not implement CP shard masking."
            )
        if decode_backend == "trtllm_mha" and cfg.dcp_size > 1:
            # Only plain decode merges the per-rank LSE; trtllm-gen (SM100) returns it.
            if (
                prefill_backend == "trtllm_mha"
                or cfg.speculative_algorithm is not None
                or not get_platform().is_sm100
            ):
                raise ValueError(
                    "--dcp-size > 1 with the TRTLLM MHA decode backend needs SM100, "
                    "a separate prefill backend (e.g. --prefill-attention-backend "
                    "triton) and no speculative decoding."
                )

    run_post_process_pass(server_args, _attention_backend_fa3_fp8_fallback)

    run_post_process_pass(server_args, _fa4_page_constraint)

    # Other platforms backends
    run_post_process_pass(server_args, _attention_backend_platform_fallbacks)

    # Needs the final prefill and decode backends.
    run_post_process_pass(server_args, _hybrid_swa_memory_backend_disable)

    # XPU platforms backends
    if cfg.dcp_size > 1 and get_platform().is_xpu:
        _check_xpu_dcp(server_args, model_config)

    run_post_process_pass(server_args, _intel_xpu_page_constraint)
    handle_xpu_attention_backend_compatibility(server_args)

    run_post_process_pass(server_args, _deterministic_aiter_prefill_page_size)


def ssm_state_dtype(server_args: Any) -> str:
    """The SSM state dtype the model's linear-attention pool is built with:
    ``--mamba-ssm-dtype``, else ``linear_state_dtype``.
    """
    import torch

    from sglang.srt.configs.hybrid_arch import linear_state_dtype

    cfg = resolving_view(server_args)
    if cfg.mamba_ssm_dtype is not None:
        return cfg.mamba_ssm_dtype
    dtype = linear_state_dtype(model_config_of(server_args))
    return {
        torch.float32: "float32",
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
    }[dtype]


def _uses_kda_backend(server_args: Any) -> bool:
    """Whether the model builds ``KDAAttnBackend`` (Kimi-Linear, Bailing KDA,
    GLM-5-Next), using the same classification as backend construction."""
    from sglang.srt.configs.hybrid_arch import glm5_next_config, kimi_linear_config

    model_config = model_config_of(server_args)
    return (
        kimi_linear_config(model_config) is not None
        or glm5_next_config(model_config) is not None
    )


def _handle_npu_gdn_speculative_ssm_dtype(cfg: Any, server_args: Any) -> None:
    """Ensure GDN speculative verify on Ascend NPU uses bfloat16 SSM states.

    ``AscendGDNAttnBackend`` routes target verification through
    ``recurrent_gated_delta_rule``, which requires ``bfloat16`` for both the
    persistent and intermediate SSM states across supported Ascend generations.
    Default ``mamba_ssm_dtype`` to ``bfloat16`` when the user did not
    explicitly request an incompatible dtype, and fail fast otherwise.
    """
    if not get_platform().is_npu:
        return
    algo = (cfg.speculative_algorithm or "").upper()
    if not algo or algo == "NONE":
        return

    from sglang.srt.configs.hybrid_arch import hybrid_gdn_config

    model_config = model_config_of(server_args)
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None or not hasattr(hf_config, "get_text_config"):
        return
    gdn_config = hybrid_gdn_config(model_config)
    if gdn_config is None:
        return

    if cfg.mamba_ssm_dtype is not None:
        if cfg.mamba_ssm_dtype != "bfloat16":
            raise ValueError(
                "GDN speculative decoding on Ascend NPU requires "
                "--mamba-ssm-dtype bfloat16 (recurrent_gated_delta_rule only "
                f"supports bfloat16 SSM states), got {cfg.mamba_ssm_dtype!r}."
            )
        return

    env_ssm_dtype = envs.SGLANG_MAMBA_SSM_DTYPE.get()
    if env_ssm_dtype:
        if env_ssm_dtype != "bfloat16":
            raise ValueError(
                "GDN speculative decoding on Ascend NPU requires "
                "bfloat16 SSM states (recurrent_gated_delta_rule only "
                f"supports bfloat16), got SGLANG_MAMBA_SSM_DTYPE={env_ssm_dtype!r}. "
                "Pass --mamba-ssm-dtype bfloat16 or set "
                "SGLANG_MAMBA_SSM_DTYPE=bfloat16."
            )
        return

    if ssm_state_dtype(server_args) == "bfloat16":
        return

    checkpoint_dtype = getattr(gdn_config, "mamba_ssm_dtype", None)
    if checkpoint_dtype is not None:
        logger.warning(
            "Checkpoint configures mamba_ssm_dtype=%r, which is not "
            "supported by Ascend NPU GDN speculative verify "
            "(recurrent_gated_delta_rule requires bfloat16); "
            "using --mamba-ssm-dtype bfloat16 instead.",
            checkpoint_dtype,
        )
    else:
        logger.info(
            "Ascend NPU detected with GDN speculative decoding; "
            "defaulting --mamba-ssm-dtype to bfloat16 "
            "(recurrent_gated_delta_rule requires bfloat16 SSM states)."
        )
    declare_resolution(
        server_args,
        "_handle_linear_attn_backend",
        mamba_ssm_dtype="bfloat16",
    )


def handle_linear_attn_backend(server_args: Any):
    cfg = resolving_view(server_args)
    import torch

    # ReplaySSM-spec builds a float32 state unless --mamba-ssm-dtype picks
    # one; settle it before the defaults and checks below read the dtype.
    if cfg.enable_linear_replayssm_spec and cfg.mamba_ssm_dtype is None:
        logger.info(
            "--enable-linear-replayssm-spec: setting --mamba-ssm-dtype "
            "float32 (cached replay uses compensated checkpoint "
            "projection and materialization)."
        )
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            mamba_ssm_dtype="float32",
        )

    _handle_npu_gdn_speculative_ssm_dtype(cfg, server_args)

    # SM100+: default to FlashInfer GDN decode (and MTP verify, via pool API)
    # when the user hasn't explicitly chosen a decode backend and
    # mamba-ssm-dtype is bf16 (required by FlashInfer GDN on SM100+).
    # ReplaySSM decodes on Triton (or Helion), so no default overrides it.
    # Fixed in FlashInfer v0.6.7: flashinfer-ai/flashinfer#2810
    if (
        cfg.linear_attn_decode_backend is None
        and cfg.linear_attn_backend != "helion"
        and not cfg.enable_linear_replayssm
        and get_platform().is_sm100
        and cfg.mamba_ssm_dtype == "bfloat16"
        # FlashInfer's recurrent_kda computes slot offsets in 32 bits, which a
        # unified-memory state view (strided by the whole entry) can overflow.
        and not (cfg.enable_unified_memory and _uses_kda_backend(server_args))
    ):
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_decode_backend="flashinfer",
        )
        logger.info(
            "SM100+ detected with mamba-ssm-dtype=bfloat16, "
            "defaulting --linear-attn-decode-backend to flashinfer."
        )

    # SM100+ FlashInfer GDN decode requires bf16 state; SM90 uses float32.
    decode = cfg.linear_attn_decode_backend or cfg.linear_attn_backend

    # FlashKDA is a prefill-only KDA kernel (no decode kernel) but shares the
    # backend choice list, so guard it from being selected for decode: error
    # on an explicit --linear-attn-decode-backend flashkda, and fall back to
    # triton decode when it was only inherited from base=flashkda (prefill
    # keeps FlashKDA).
    if decode == "flashkda":
        if cfg.linear_attn_decode_backend == "flashkda":
            raise ValueError(
                "--linear-attn-decode-backend flashkda is not supported: "
                "FlashKDA is prefill-only. Use "
                "--linear-attn-prefill-backend flashkda (decode stays on triton)."
            )
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_decode_backend="triton",
        )
        decode = "triton"
        logger.info(
            "FlashKDA is prefill-only; using triton for KDA decode "
            "(FlashKDA stays on prefill)."
        )

    # FlyDSL also shares the choice list but has only a GDN prefill kernel.
    if decode == "flydsl" or cfg.linear_attn_verify_backend == "flydsl":
        raise ValueError(
            "FlyDSL supports linear-attention prefill only. Use "
            "--linear-attn-prefill-backend flydsl and keep decode/verify on triton."
        )

    if (
        decode == "flashinfer"
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
        and (state_dtype := ssm_state_dtype(server_args)) != "bfloat16"
    ):
        raise ValueError(
            "--linear-attn-decode-backend flashinfer on SM100+ requires "
            "--mamba-ssm-dtype bfloat16, "
            f"got an SSM state dtype of {state_dtype!r}"
        )

    verify = cfg.linear_attn_verify_backend
    if verify is None and decode == "flashinfer":
        verify = "flashinfer"
    if (
        cfg.enable_linear_replayssm_spec
        and verify == "flashinfer"
        and _uses_kda_backend(server_args)
    ):
        if cfg.linear_attn_verify_backend == "flashinfer":
            raise ValueError(
                "--enable-linear-replayssm-spec with KDA cannot use "
                "--linear-attn-verify-backend flashinfer: FlashInfer KDA "
                "verify does not write ReplaySSM rings and requires "
                "intermediate_ssm. Use --linear-attn-verify-backend triton "
                "or nv_cutedsl (FlashInfer decode is still supported)."
            )
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_verify_backend="triton",
        )
        verify = "triton"
        logger.info(
            "--enable-linear-replayssm-spec with KDA does not support the "
            "FlashInfer verify kernel; falling back "
            "--linear-attn-verify-backend to triton. FlashInfer decode is "
            "unchanged."
        )
    if (
        pp_spec_stable_rows_enabled()
        and verify == "flashinfer"
        and uses_kda_attention(model_config_of(server_args).hf_config)
    ):
        declare_resolution(
            server_args,
            "_handle_linear_attn_backend",
            linear_attn_verify_backend="triton",
        )
        verify = "triton"
        logger.warning(
            "SGLANG_ENABLE_PP_SPEC with KDA does not support the FlashInfer "
            "target-verify row layout; falling back "
            "--linear-attn-verify-backend to triton. FlashInfer decode is "
            "unchanged."
        )
    if (
        verify == "flashinfer"
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
        and (state_dtype := ssm_state_dtype(server_args)) != "bfloat16"
    ):
        raise ValueError(
            "--linear-attn-verify-backend flashinfer on SM100+ requires "
            "--mamba-ssm-dtype bfloat16, "
            f"got an SSM state dtype of {state_dtype!r}"
        )

    # SM100+ FlashInfer GDN prefill requires CUDA 13+ (CuTe DSL kernel)
    # for correctness and best performance.
    prefill = cfg.linear_attn_prefill_backend or cfg.linear_attn_backend
    cuda_version = torch.version.cuda
    cuda_major = int(cuda_version.split(".")[0]) if cuda_version is not None else 0
    if (
        prefill == "flashinfer"
        and get_platform().is_cuda
        and torch.cuda.get_device_capability()[0] >= 10
        and cuda_major < 13
    ):
        raise ValueError(
            "--linear-attn-prefill-backend flashinfer on SM100+ requires CUDA 13+, "
            f"got CUDA {cuda_version or 'unknown'}"
        )

    # ReplaySSM buffered decode guards. Runs on Triton, or Helion for KDA.
    # cuda-graph is supported (slice 1b: CUDA-graph-safe static
    # write-cursor buffers). The RADIX prefix cache is now supported (slice
    # 2b: the decode kernel force-flushes the ring into temporal[slot] on
    # the radix track boundary `seq_lens % mamba_track_interval == 0`, and
    # the COW copy-into-slot path resets the ring cursor) -- so the
    # --disable-radix-cache requirement is dropped.
    #
    # Slice 2b only wires the no_buffer mamba scheduler strategy (the
    # default). The extra_buffer strategy donates the track snapshot via
    # `donate_mamba_ping_pong_slot` with a separate ping-pong slot swap that
    # does NOT route through MambaPool.copy_from, so the ReplaySSM ring
    # cursor of the donated/kept slot would not be reset there. Handling
    # that donation path is a follow-up; for now require no_buffer.
    if cfg.enable_linear_replayssm:
        if decode not in {"triton", "helion"}:
            raise ValueError(
                "--enable-linear-replayssm requires Triton, or Helion for "
                "KDA, as the linear-attn decode backend; got "
                f"--linear-attn-decode-backend={decode!r}."
            )

        if mamba_extra_buffer_of(resolved_view(server_args)):
            raise ValueError(
                "--enable-linear-replayssm requires --mamba-radix-cache-strategy "
                "no_buffer (the default); the extra_buffer ping-pong "
                "donation path is not yet supported (follow-up). Got "
                f"--mamba-radix-cache-strategy={cfg.mamba_radix_cache_strategy!r}."
            )
        if cfg.disaggregation_mode != "null":
            # The disaggregated decode pool (HybridMambaDecodeReqToTokenPool)
            # is not wired for the ReplaySSM ring, so the flag would silently
            # no-op there; disagg also runs a different cache/coordination
            # flow that is not yet validated for ReplaySSM (follow-up).
            raise ValueError(
                "--enable-linear-replayssm is not supported under PD "
                "disaggregation yet (follow-up). Got "
                f"--disaggregation-mode={cfg.disaggregation_mode!r}."
            )
        if cfg.linear_replayssm_cache_len < 1:
            raise ValueError(
                "--linear-replayssm-cache-len must be >= 1, got "
                f"{cfg.linear_replayssm_cache_len}."
            )

    # ReplaySSM spec-verify (Part B of #28511): linear-chain target verify via
    # compact cached replay. Verify stores normalized keys, update vectors,
    # and fp32 log-decays; accepted BF16 windows are materialized with
    # compensated hi/lo accumulation. The intra-window interaction
    # uses a strictly-lower causal mask, so it is valid ONLY for a linear
    # draft chain (speculative_eagle_topk in {None, 1}, i.e. NEXTN / MTP);
    # EAGLE tree verify (topk > 1) must fall back to the recurrent verify.
    # GDN keeps a --linear-replayssm-cache-len ring that must hold the draft
    # window (MambaPool checks it); KDA (kda_backend) keeps a window of the
    # same length and folds via its own fused verify ring-write +
    # commit_kda_replayssm_after_verify.
    if cfg.enable_linear_replayssm_spec and verify == "aiter":
        raise ValueError(
            "--enable-linear-replayssm-spec verifies through its own "
            "ReplaySSM kernels and cannot use "
            "--linear-attn-verify-backend aiter."
        )
    if cfg.enable_linear_replayssm_spec and _is_mamba2_ssd_model(server_args):
        _validate_mamba2_replayssm_spec(cfg, server_args)
    elif cfg.enable_linear_replayssm_spec:
        if cfg.speculative_eagle_topk not in (None, 1):
            raise ValueError(
                "--enable-linear-replayssm-spec requires a linear draft chain "
                "(--speculative-eagle-topk in {None, 1}); the chunked verify "
                "kernel uses a strictly-lower causal mask and is invalid for "
                "EAGLE tree verify. Got "
                f"--speculative-eagle-topk={cfg.speculative_eagle_topk!r}."
            )
        if decode not in ("triton", "flashinfer"):
            raise ValueError(
                "--enable-linear-replayssm-spec requires the triton or "
                "flashinfer linear-attn decode backend, got "
                f"--linear-attn-decode-backend={decode!r}."
            )
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        ragged_mode = read_ragged_verify_mode()
        if ragged_mode is not RaggedVerifyMode.STATIC:
            # Ragged ring-writes need the KDA fold-every-commit family
            # (DSPARK/DFLASH) + the triton verify kernel (nv_cutedsl falls
            # back to it for ragged layouts). The GDN ring-write kernels do
            # not take the ragged layout and the flashinfer verify kernel
            # never writes the ring -> a stale ring would be folded; keep
            # refusing those combinations.
            _algo = (cfg.speculative_algorithm or "").upper()
            verify = cfg.linear_attn_verify_backend
            if _algo not in ("DSPARK", "DFLASH") or verify not in (
                "triton",
                "nv_cutedsl",
            ):
                raise ValueError(
                    "--enable-linear-replayssm-spec with "
                    f"SGLANG_RAGGED_VERIFY_MODE={ragged_mode.value} requires the "
                    "KDA fold-every-commit family (DSPARK/DFLASH) and a "
                    "ring-writing verify kernel (--linear-attn-verify-backend "
                    "triton or nv_cutedsl); got "
                    f"algorithm={cfg.speculative_algorithm!r}, "
                    f"verify={verify!r}. Use SGLANG_RAGGED_VERIFY_MODE=static."
                )
        if cfg.disaggregation_mode == "prefill":
            raise ValueError(
                "--enable-linear-replayssm-spec is not supported on a PD "
                "prefill server: the ring is spec-verify-only scratch and "
                "the prefill server never runs spec verify."
            )
        if cfg.enable_linear_replayssm:
            raise ValueError(
                "--enable-linear-replayssm-spec and --enable-linear-replayssm are "
                "mutually exclusive: they share the ring storage but drive it "
                "with incompatible cursor protocols (per-decode-forward vs "
                "per-verify-commit advance)."
            )
        if cfg.mamba_ssm_dtype != "float32":
            logger.warning(
                "--enable-linear-replayssm-spec with --mamba-ssm-dtype=%s: the "
                "compact checkpoint is materialized after each accepted "
                "verify window; validate long-sequence accuracy and throughput.",
                cfg.mamba_ssm_dtype,
            )


def _is_mamba2_ssd_model(server_args: Any) -> bool:
    from sglang.srt.configs.hybrid_arch import mamba2_config
    from sglang.srt.configs.nemotron_h import NemotronHConfig

    return isinstance(mamba2_config(model_config_of(server_args)), NemotronHConfig)


def _validate_mamba2_replayssm_spec(cfg: Any, server_args: Any) -> None:
    import torch

    from sglang.kernels.ops.mamba.mamba2_replayssm_spec import (
        MAX_DRAFT_TOKENS as MAMBA2_REPLAYSSM_MAX_DRAFT_TOKENS,
    )
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    if cfg.speculative_algorithm is None:
        raise ValueError(
            "--enable-linear-replayssm-spec requires --speculative-algorithm."
        )
    if cfg.speculative_eagle_topk not in (None, 1):
        raise ValueError(
            "--enable-linear-replayssm-spec requires a linear draft chain "
            "(--speculative-eagle-topk in {None, 1}), got "
            f"{cfg.speculative_eagle_topk!r}."
        )
    if not get_platform().is_cuda:
        raise ValueError("--enable-linear-replayssm-spec for Mamba2 requires CUDA.")
    from sglang.srt.configs.hybrid_arch import mamba2_config
    from sglang.srt.configs.mamba_utils import mamba2_state_dtype

    model_config = model_config_of(server_args)
    config = mamba2_config(model_config)
    conv_dtype = mamba2_state_dtype(config).conv
    if model_config.dtype != torch.bfloat16 or conv_dtype != torch.bfloat16:
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 requires BF16 activations "
            f"and conv state, got --dtype {model_config.dtype} and "
            f"SGLANG_MAMBA_CONV_DTYPE {conv_dtype}."
        )
    if getattr(config, "num_nextn_predict_layers", 0) and "mamba" in (
        config.mtp_layers_block_type or []
    ):
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 does not support MTP "
            "draft layers with Mamba mixers yet."
        )
    if pp_spec_stable_rows_enabled():
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 does not support "
            "SGLANG_ENABLE_PP_SPEC yet."
        )
    if cfg.mamba_backend != "flashinfer":
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 runs FlashInfer's "
            "checkpointing SSU; pass --mamba-backend flashinfer, got "
            f"{cfg.mamba_backend!r}."
        )
    if cfg.enable_mamba_cache_stochastic_rounding:
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 does not support "
            "--enable-mamba-cache-stochastic-rounding yet."
        )
    max_draft_tokens = max_speculative_num_draft_tokens(server_args)
    if (max_draft_tokens or 0) > MAMBA2_REPLAYSSM_MAX_DRAFT_TOKENS:
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 supports at most "
            f"{MAMBA2_REPLAYSSM_MAX_DRAFT_TOKENS} draft tokens, got "
            f"{max_draft_tokens}."
        )
    if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 requires "
            "SGLANG_RAGGED_VERIFY_MODE=static."
        )
    if cfg.enable_unified_memory:
        raise ValueError(
            "--enable-linear-replayssm-spec for Mamba2 does not support "
            "--enable-unified-memory yet."
        )
    if cfg.disaggregation_mode == "prefill":
        raise ValueError(
            "--enable-linear-replayssm-spec is not supported on a PD prefill server."
        )
    if cfg.enable_linear_replayssm:
        raise ValueError(
            "--enable-linear-replayssm-spec and --enable-linear-replayssm are "
            "mutually exclusive."
        )


def handle_multi_item_scoring(server_args: Any):
    """Setup and validate multi-item scoring constraints.

    Auto-disables settings incompatible with MIS mechanics (CUDA graph,
    radix cache, chunked prefill). Asserts on attention backend since
    changing it silently could surprise users who intentionally picked
    a non-flashinfer backend.
    """

    cfg = resolving_view(server_args)
    if not cfg.enable_mis:
        return

    if cfg.cuda_graph_config.decode.backend != Backend.DISABLED:
        logger.warning("CUDA graph is disabled because --enable-mis is set.")
    declare_resolution(
        server_args,
        "_handle_multi_item_scoring",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
        ),
    )
    declare_resolution(
        server_args,
        "_handle_multi_item_scoring",
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )

    if not cfg.disable_radix_cache:
        logger.warning("Radix cache is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            disable_radix_cache=True,
        )

    if cfg.chunked_prefill_size != -1:
        logger.warning("Chunked prefill is disabled because --enable-mis is set.")
        declare_resolution(
            server_args,
            "_handle_multi_item_scoring",
            chunked_prefill_size=-1,
        )

    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    assert prefill_backend == "flashinfer" and decode_backend == "flashinfer", (
        "Multi-item scoring requires flashinfer attention backend for custom attention mask support. "
        f"Please set --attention-backend flashinfer when using --enable-mis. "
        f"Current backends: prefill={prefill_backend}, decode={decode_backend}"
    )


def handle_deterministic_inference(server_args: Any):
    from sglang.srt.arg_groups.choices import (
        RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND,
    )

    cfg = resolving_view(server_args)
    if cfg.rl_on_policy_target is not None:
        logger.warning("Enable deterministic inference because of rl_on_policy_target.")
        declare_resolution(
            server_args,
            "_handle_deterministic_inference",
            enable_deterministic_inference=True,
        )

        # For VLM
        envs.SGLANG_VLM_CACHE_SIZE_MB.set(0)
        # TODO remove this environment variable as a whole
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.set(True)

    if cfg.enable_deterministic_inference:
        if cfg.enable_aiter_allreduce_fusion:
            logger.warning(
                "Disable --enable-aiter-allreduce-fusion because deterministic inference is enabled."
            )
            declare_resolution(
                server_args,
                "_handle_deterministic_inference",
                enable_aiter_allreduce_fusion=False,
            )

        # A mixed batch runs its decode tokens through the prefill (extend) kernels,
        # so a decode step's result would depend on whether a prefill shares the batch.
        if cfg.enable_mixed_chunk:
            logger.warning(
                "Disable --enable-mixed-chunk because deterministic inference is enabled."
            )
            declare_resolution(
                server_args,
                "_handle_deterministic_inference",
                enable_mixed_chunk=False,
            )

        # Moved to the resolution pipeline (arg_groups/overrides.py:
        # _deterministic_allreduce_fusion_disable), invoked here at its
        # legacy slot.

        run_post_process_pass(server_args, _deterministic_allreduce_fusion_disable)
        run_post_process_pass(server_args, _deterministic_moe_runner_backend)

        # The forced-pytorch sampling write and the attention backend
        # fill/validation moved to the resolution pipeline
        # (arg_groups/overrides.py), invoked at their legacy slots.

        run_post_process_pass(server_args, _deterministic_sampling_backend)
        is_deepseek_model = False
        if parse_connector_type(cfg.model_path) != ConnectorType.INSTANCE:
            try:
                hf_config = model_config_of(server_args).hf_config
                model_arch = hf_config.architectures[0]
                is_deepseek_model = model_arch in [
                    "DeepseekV2ForCausalLM",
                    "DeepseekV3ForCausalLM",
                    "DeepseekV32ForCausalLM",
                    "MistralLarge3ForCausalLM",
                    "MistralLarge4ForCausalLM",
                    "PixtralForConditionalGeneration",
                    "GlmMoeDsaForCausalLM",
                    "Glm4MoeLiteForCausalLM",
                    "Glm5NextForConditionalGeneration",
                ]
            except Exception:
                pass

        # Check attention backend
        run_post_process_pass(server_args, _deterministic_attention_backend)

        attention_backend = resolved_view(server_args).attention_backend
        radix_supported = (
            attention_backend in RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND
        )
        if is_deepseek_model:
            # dsa reaches this point only in the configuration the check above
            # accepted; it runs without the radix cache (turned off below), because
            # an extend from a cached prefix is not yet verified to match a cold one.
            if not radix_supported and attention_backend != "dsa":
                raise ValueError(
                    f"Currently only {RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND} attention backends are supported for deterministic inference with absorbed-MLA models. But you're using {attention_backend}."
                )
            if attention_backend == "fa4" and not get_platform().is_sm100_or_sm110:
                raise ValueError(
                    "Deterministic inference with absorbed-MLA models on the fa4 "
                    "attention backend requires SM100/SM110: it runs "
                    "absorbed MLA, whose qv argument flash_attn.cute only "
                    "implements on those archs."
                )

        if not radix_supported:
            # Currently, only certain backends support radix cache. Support for other backends is in progress
            declare_resolution(
                server_args,
                "_handle_deterministic_inference",
                disable_radix_cache=True,
            )
            logger.warning(
                f"Currently radix cache is not compatible with {attention_backend} attention backend for deterministic inference. It will be supported in the future."
            )

        # Check TP size
        if cfg.tp_size > 1:
            if get_platform().is_hip:
                # AMD: use 1-stage all-reduce kernel which is inherently deterministic
                # (each GPU reads all data from all GPUs, reduces locally in fixed order)
                run_post_process_pass(server_args, _deterministic_rocm_rccl_check)
                logger.info("AMD/ROCm: Using 1-stage all-reduce kernel (deterministic)")
            else:
                # CUDA: use NCCL tree algorithm
                os.environ["NCCL_ALGO"] = "allreduce:tree"
                # Not declared: set_default_server_args() writes this field
                # too, through its `args` parameter, so a declaration here
                # would be a second source for one field.
                declare_resolution(
                    server_args,
                    "_handle_deterministic_inference",
                    disable_custom_all_reduce=True,
                )
                # should_torch_symm_mem_allreduce() takes the
                # symmetric-memory path only below a byte threshold, so
                # which reduce runs would follow the token count.
                declare_resolution(
                    server_args,
                    "_handle_deterministic_inference",
                    enable_torch_symm_mem=False,
                )
                # Each channel carries a differently shaped tree and the
                # channel count is picked from the message size, so a
                # token's reduction order would follow the token count.
                nchannels = str(envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS.get())
                os.environ["NCCL_MIN_NCHANNELS"] = nchannels
                os.environ["NCCL_MAX_NCHANNELS"] = nchannels
                logger.warning(
                    "NCCL_ALGO is set to 'allreduce:tree', the NCCL channel count is pinned, and custom and symmetric-memory all reduce are disabled for deterministic inference when TP size > 1."
                )
