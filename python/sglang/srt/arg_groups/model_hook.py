# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for per-model and per-capability adjustments."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    build_attention_backend_request,
    decode_state_free_radix_of,
    format_unsupported_attention_backend_error,
    is_attention_backend_supported,
    is_out_of_tree_platform,
    mamba_extra_buffer_of,
    model_config_of,
    resolved_view,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.arg_groups.model_overrides.gemma4 import (
    GEMMA4_BUILTIN_ATTENTION_BACKENDS,
    gemma4_attention_backends,
)
from sglang.srt.arg_groups.overrides import (
    _DEEPSEEK_FAMILY_ARCHS,
    _deepseek_moe_quant_resolution,
    _deepseek_spec_moe_resolution,
    _dsa_kv_cache_dtype_default,
    _dsa_split_backend_resolution,
    _enforce_disable_allreduce_fusion,
    _flashinfer_allreduce_fusion_auto_enable,
    _hrm_text_attention_force,
    _mamba_radix_cache_resolution,
    _sparse_head_overlap_disable,
    collect_model_override_declarations,
    declare_resolution,
    mamba_cache_chunk_size,
    run_post_process_pass,
    validate_declarations,
)
from sglang.srt.arg_groups.resolution_hooks import run_hook
from sglang.srt.configs.embedding_model_spec import BCGPrefillPolicy
from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_spec
from sglang.srt.configs.nemotron_decision import is_nemotron_decision
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    derive_attn_tp_size,
    get_platform,
)
from sglang.srt.utils.common import parse_connector_type
from sglang.srt.utils.device import is_mps, is_npu

logger = logging.getLogger(__name__)


def _validate_dsa_tbo_index_sharing(server_args: Any, hf_config: Any) -> None:
    from sglang.srt.configs.model_config import get_dsa_config

    cfg = resolving_view(server_args)
    if not cfg.enable_two_batch_overlap:
        return

    hf_config = get_dsa_config(hf_config)

    index_topk_freq = getattr(hf_config, "index_topk_freq", 1) or 1
    index_topk_pattern = getattr(hf_config, "index_topk_pattern", None)
    indexer_types = getattr(hf_config, "indexer_types", None)
    if (
        index_topk_freq > 1
        or (index_topk_pattern is not None and "S" in index_topk_pattern)
        or (indexer_types is not None and "shared" in indexer_types)
    ):
        raise ValueError(
            "--enable-two-batch-overlap is not supported with DSA "
            "index-topk sharing: the TBO op path does not propagate topk "
            "indices across layers, so shared layers would run sparse "
            "attention without indices. Got "
            f"index_topk_freq={index_topk_freq!r}, "
            f"index_topk_pattern={index_topk_pattern!r}, and "
            f"indexer_types={indexer_types!r}."
        )


def _rocm_fp8_wo_a_supported() -> bool:
    """True when ROCm can run the DeepSeek-V4 fp8 wo_a GEMM (gfx950/gfx1250 + aiter)."""
    try:
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
            is_wo_a_fp8_mxscale_supported,
        )

        return is_wo_a_fp8_mxscale_supported()
    except Exception:  # pragma: no cover - env-dependent
        return False


def _probe_wo_a_weight_dtype(model_config: Any, download_dir: str | None) -> str | None:
    """Read one indexed wo_a dtype without downloading a weight shard."""
    try:
        from huggingface_hub import (
            parse_local_safetensors_file_metadata,
            parse_safetensors_file_metadata,
        )
        from transformers.utils.hub import cached_file

        model_path = model_config.model_path
        revision = model_config.revision
        index_path = cached_file(
            model_path,
            "model.safetensors.index.json",
            revision=revision,
            cache_dir=download_dir,
        )
        with open(index_path) as f:
            weight_map = json.load(f).get("weight_map", {})
        name = next((key for key in weight_map if key.endswith(".wo_a.weight")), None)
        if name is None:
            return None

        shard = weight_map[name]
        local_shard = os.path.join(os.path.dirname(index_path), shard)
        metadata = (
            parse_local_safetensors_file_metadata(local_shard)
            if os.path.isfile(local_shard)
            else parse_safetensors_file_metadata(model_path, shard, revision=revision)
        )
        return getattr(metadata.tensors.get(name), "dtype", None)
    except Exception:
        logger.debug("Unable to inspect the checkpoint wo_a dtype", exc_info=True)
        return None


def _configure_rocm_fp8_wo_a_gemm(model_config: Any, download_dir: str | None) -> None:
    flag = envs.SGLANG_OPT_FP8_WO_A_GEMM
    if not _rocm_fp8_wo_a_supported():
        flag.set(False)
        return
    if flag.is_set():
        return

    dtype = _probe_wo_a_weight_dtype(model_config, download_dir)
    if dtype is not None and dtype != "F8_E4M3":
        flag.set(False)
        logger.info("Disabled ROCm fp8 wo_a GEMM for checkpoint dtype %s", dtype)


def handle_model_specific_adjustments(server_args: Any):
    cfg = resolving_view(server_args)
    from sglang.srt.configs.model_config import (
        NONCAUSAL_FULL_ATTENTION,
        _hf_arch,
        get_dsa_config,
        get_mimo_v2_fused_qkv_expected_tp_size,
        is_deepseek_dsa,
        is_deepseek_v4,
        is_kimi_k3,
    )

    if cfg.enable_deterministic_inference:
        declare_resolution(
            server_args,
            "_handle_model_specific_adjustments",
            enforce_disable_flashinfer_allreduce_fusion=True,
        )

    declare_resolution(
        server_args,
        "_handle_model_specific_adjustments",
        uses_mamba_radix_cache=False,
    )
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        # No model overrides for an instance connector: no hf_config to
        # key them on.
        return

    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    nemotron_decision = is_nemotron_decision(hf_config)
    model_arch = (
        "NemotronForDecision" if nemotron_decision else hf_config.architectures[0]
    )

    if (
        get_platform().is_npu
        and cfg.dcp_size > 1
        and not (is_deepseek_dsa(hf_config) or is_kimi_k3(hf_config))
    ):
        raise ValueError(
            "NPU decode context parallelism is currently implemented only for "
            "DeepSeek DSA and Kimi-K3 models; got "
            f"{model_arch}. Set --decode-context-parallel-size=1 or use a supported model."
        )

    if model_arch == "InternS2MobiusForConditionalGeneration":
        unsupported = []
        if cfg.pp_size != 1:
            unsupported.append("pipeline parallelism (--pp-size must be 1)")
        if cfg.ep_size != 1:
            unsupported.append("expert parallelism (--ep-size must be 1)")
        if unsupported:
            raise ValueError(
                "Intern-S2-Mobius does not support: " + "; ".join(unsupported) + "."
            )

    if cfg.enable_dsa_cache_layer_split:
        if not (is_deepseek_dsa(hf_config) or is_deepseek_v4(hf_config)):
            raise ValueError(
                "--enable-dsa-cache-layer-split is only supported for DSA "
                "(DeepSeek Sparse Attention) models and the DeepSeek-V4 "
                "compressed-KV family."
            )
        # DSA models run layer split on GPU and NPU alike; the DeepSeek-V4
        # compressed-KV split pool is currently only supported on NPU.
        if is_deepseek_v4(hf_config) and not is_npu():
            raise ValueError(
                "--enable-dsa-cache-layer-split for the DeepSeek-V4 "
                "compressed-KV family is only implemented on NPU."
            )

    if cfg.enable_cp_decode_attn_tp:
        from sglang.srt.layers.cp.cp_decode_attn_tp import (
            CP_DECODE_ATTN_TP_SUPPORTED_ARCHS,
        )

        if model_arch not in CP_DECODE_ATTN_TP_SUPPORTED_ARCHS:
            raise ValueError(
                "--enable-cp-decode-attn-tp is only supported for models "
                "whose attention linears are replicated across CP ranks "
                f"(attn_tp_size=1). Got {model_arch}; supported: "
                f"{sorted(CP_DECODE_ATTN_TP_SUPPORTED_ARCHS)}."
            )

    decision_config = model_config.decision_config
    if nemotron_decision:
        from sglang.srt.arg_groups.model_overrides.nemotron_decision import (
            apply_nemotron_decision_prefill_defaults,
        )

        apply_nemotron_decision_prefill_defaults(server_args, model_config)
    if (
        decision_config is not None
        and decision_config.get("attention_mode") == NONCAUSAL_FULL_ATTENTION
    ) or nemotron_decision:
        # A cached prefix or a prefill chunk would attend to only part of its prompt.
        logger.info(
            "Radix cache and chunked prefill are disabled for a decision "
            "checkpoint with noncausal full attention."
        )
        declare_resolution(
            server_args,
            "_handle_model_specific_adjustments",
            disable_radix_cache=True,
            chunked_prefill_size=-1,
        )

    if nemotron_decision:
        # Decision requests finish in prefill and never enter decode.
        declare_resolution(
            server_args,
            "_handle_model_specific_adjustments",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )

    _hybrid_spec = get_linear_attn_spec(hf_config)
    if _hybrid_spec is not None and _hybrid_spec.uses_mamba_radix_cache:
        handle_mamba_radix_cache(server_args, hf_config)

    # Collect the declarative model overrides (registry) on the
    # pristine config and stash them for publish-time flags resolution;
    # server_args is never mutated — mid-resolution readers see the
    # declared values through resolved_view, runtime readers through the
    # flags tier.

    model_overrides = collect_model_override_declarations(
        model_arch, server_args, hf_config
    )
    validate_declarations(server_args, model_overrides)
    server_args._resolved_overrides.extend(model_overrides)

    if model_arch in (
        "KimiLinearForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    ):
        from sglang.srt.arg_groups.kimi_k3_hook import (
            apply_kimi_k3_linear_attn_defaults,
            apply_kimi_k3_spec_backend_defaults,
        )

        apply_kimi_k3_linear_attn_defaults(server_args)
        apply_kimi_k3_spec_backend_defaults(server_args)
        if model_arch == "KimiK31ForConditionalGeneration" and get_platform().is_gfx95:
            from sglang.srt.models.kimi_k3_amd import env_defaults

            env_defaults.apply_kimi_k31_rocm_env_defaults()

    if model_arch == "UnlimitedOCRV2ForCausalLM":
        from sglang.srt.arg_groups.model_overrides.unlimited_ocr_v2 import (
            apply_unlimited_ocr_v2_mps_kv_pool_default,
        )

        apply_unlimited_ocr_v2_mps_kv_pool_default(server_args)

    if model_arch == "Glm5NextForConditionalGeneration":
        from sglang.srt.arg_groups.glm5_next_hook import (
            apply_glm5_next_spec_backend_defaults,
        )

        apply_glm5_next_spec_backend_defaults(server_args)

    if model_arch in [
        "DeepseekV4ForCausalLM",
    ]:
        from sglang.srt.arg_groups.deepseek_v4_hook import (
            apply_deepseek_v4_defaults,
        )

        apply_deepseek_v4_defaults(server_args, model_arch)

    dsa_config = get_dsa_config(hf_config)
    if (
        dsa_config is not hf_config
        and is_deepseek_dsa(hf_config)
        and model_arch not in _DEEPSEEK_FAMILY_ARCHS
    ):
        raise ValueError(
            f"{model_arch} hosts the DeepSeek sparse-attention text model "
            f"{_hf_arch(dsa_config)} but is not registered for the "
            "DeepSeek-family argument overrides that configure its DSA backends."
        )

    if model_arch in [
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
        "HYV4FlashForConditionalGeneration",
        "LongcatFlashForCausalLM",
        "Dots3NoteForCausalLM",
        "Xing4_0ForCausalLM",
        "KimiK31ForConditionalGeneration",
        "GigaChat4ForCausalLM",
        "GigaChat4ForCausalLMNextN",
    ]:
        # Set attention backend for DeepSeek
        if is_deepseek_dsa(hf_config):  # DeepSeek 3.2/GLM 5
            if envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.is_set():
                logger.warning(
                    f"Dense attention kv len threshold is manually set to {envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()} for DSA. Caution: This may cause performance regression if the threshold is larger than the index topk of model."
                )
            else:
                # When threshold is not manually set, set it to the index topk of model
                from sglang.srt.configs.model_config import get_dsa_index_topk

                envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.set(
                    get_dsa_index_topk(hf_config)
                )
                logger.warning(
                    f"Set dense attention kv len threshold to model index_topk={envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()} for DeepSeek with DSA."
                )
            _validate_dsa_tbo_index_sharing(server_args, hf_config)

            if (
                not get_platform().is_npu
                and not get_platform().is_xpu
                and not is_out_of_tree_platform()
            ):  # CUDA or ROCm GPU
                if cfg.enable_prefill_cp:
                    from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg

                    if not (
                        cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE
                        and supports_prefill_cp_bcg(server_args)
                    ):
                        declare_resolution(
                            server_args,
                            "_handle_model_specific_adjustments",
                            cuda_graph_config=with_phase(
                                cfg.cuda_graph_config,
                                Phase.PREFILL,
                                backend=Backend.DISABLED,
                            ),
                        )
                else:
                    # Pure TP and partial DP Attention mode is active for DSA, logging a warning
                    attn_tp_size = derive_attn_tp_size(
                        tp_size=cfg.tp_size,
                        attn_cp_size=cfg.attn_cp_size,
                        attn_dp_size=cfg.attn_dp_size,
                    )
                    if attn_tp_size > 1:
                        logger.warning(
                            f"DSA with TP mode is active, attn_dp_size={cfg.attn_dp_size}, tp_size={cfg.tp_size}, "
                            f"attn_tp_size={attn_tp_size}, attention weights will be sharded across {attn_tp_size} ranks."
                        )

                run_post_process_pass(server_args, _dsa_kv_cache_dtype_default)
                run_post_process_pass(server_args, _dsa_split_backend_resolution)

            elif get_platform().is_xpu:
                run_post_process_pass(server_args, _dsa_kv_cache_dtype_default)
                run_post_process_pass(server_args, _dsa_split_backend_resolution)
                # Disable fused topk (requires sgl-kernel ops not available on XPU)
                if (
                    envs.SGLANG_DSA_FUSE_TOPK.is_set()
                    and envs.SGLANG_DSA_FUSE_TOPK.get()
                ):
                    logger.warning(
                        "Disabling fused topk for DeepSeek DSA on XPU (SGLANG_DSA_FUSE_TOPK=0). Not supported yet."
                    )
                envs.SGLANG_DSA_FUSE_TOPK.set(False)
                # Disable CUDA-JIT topk-v2 (TileLang/TVM-based, requires CUDA)
                envs.SGLANG_OPT_USE_TOPK_V2.set(False)

            if cfg.enable_prefill_cp:
                assert cfg.disaggregation_mode != "decode", (
                    "CP is only supported for prefill when PD disaggregation, please remove --enable-prefill-cp."
                )
            if (
                cfg.enable_dsa_cache_layer_split
                and cfg.disaggregation_mode != "prefill"
            ):
                if cfg.disaggregation_mode == "decode":
                    raise ValueError(
                        "--enable-dsa-cache-layer-split is not supported on "
                        "decode workers. This flag is a prefill-CP "
                        "optimization; decode receives full cache shards "
                        "through PD transfer."
                    )
                raise ValueError(
                    "--enable-dsa-cache-layer-split is only supported on PD "
                    "prefill workers. Non-PD workers also run decode and "
                    "require ordinary local decode cache semantics."
                )
            if cfg.enable_dsa_cache_layer_split and (
                not cfg.enable_prefill_cp or cfg.cp_strategy != "interleave"
            ):
                raise ValueError(
                    "--enable-dsa-cache-layer-split requires "
                    "--enable-prefill-cp and --cp-strategy interleave."
                )
            # Layer split relies on an all-CP-rank KV/indexer transfer path:
            # mooncake on GPU/NPU, nixl on GPU.
            allowed_transfer_backends = (
                ("mooncake",) if get_platform().is_npu else ("mooncake", "nixl")
            )
            if (
                cfg.enable_dsa_cache_layer_split
                and cfg.disaggregation_transfer_backend not in allowed_transfer_backends
            ):
                raise ValueError(
                    "--enable-dsa-cache-layer-split currently only supports "
                    "the mooncake transfer backend, or nixl on GPU. Got "
                    f"--disaggregation-transfer-backend "
                    f"{cfg.disaggregation_transfer_backend!r}. mori "
                    "support will be added later by the community."
                )
            if cfg.enable_dsa_cache_layer_split and cfg.pp_size > 1:
                if not get_platform().is_npu:
                    raise ValueError(
                        "--enable-dsa-cache-layer-split is not supported with "
                        "pipeline parallelism (pp_size > 1) yet. It requires "
                        "prefill context parallelism, and CP + PP has not been "
                        "validated for this feature."
                    )

        else:
            # DeepSeek V3/R1/V3.1
            if cfg.cuda_graph_config.prefill.backend != Backend.DISABLED:
                logger.info("Piecewise CUDA graph is enabled, use MLA for prefill.")

            if cfg.enable_prefill_cp and use_mla_backend(server_args):
                declare_resolution(
                    server_args,
                    "_handle_model_specific_adjustments",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config,
                        Phase.PREFILL,
                        backend=Backend.DISABLED,
                    ),
                )

        # Set moe backend for DeepSeek: the sm100 quant/moe resolution
        # moved to the resolution pipeline (arg_groups/overrides.py:
        # _deepseek_moe_quant_resolution -- a slot pass, because the DSA
        # kv-cache-dtype default above must read the pristine
        # quantization). The HIP arm (fusion log + spec_moe writes, the
        # latter awaiting the speculative-hook migration) stays below.

        run_post_process_pass(server_args, _deepseek_moe_quant_resolution)
        if get_platform().is_hip:
            if is_deepseek_dsa(hf_config) and not envs.SGLANG_OPT_USE_TOPK_V2.is_set():
                # Prefer HIP top-k by default while honoring an explicit selection;
                # gfx950 k-pool indexers take the top-k v2 kernel.
                from sglang.srt.configs.model_config import get_dsa_index_kpool

                envs.SGLANG_OPT_USE_TOPK_V2.set(
                    get_platform().is_gfx95 and get_dsa_index_kpool(hf_config) > 1
                )
            if not attn_dp_enabled_of(resolved_view(server_args)) and cfg.nnodes == 1:
                # TODO (Hubert): Put this back later
                # server_args.enable_aiter_allreduce_fusion = True

                if model_arch == "GlmMoeDsaForCausalLM":
                    declare_resolution(
                        server_args,
                        "_handle_model_specific_adjustments",
                        enable_aiter_allreduce_fusion=True,
                    )
                    declare_resolution(
                        server_args,
                        "_handle_model_specific_adjustments",
                        disable_aiter_allreduce_fusion_in_prefill=True,
                    )
                    logger.info(
                        "Enable Aiter AllReduce Fusion on decode phase for GlmMoeDsaForCausalLM"
                    )

            # The fp4-checkpoint draft spec-MoE resolution moved to the
            # resolution pipeline (arg_groups/overrides.py:
            # _deepseek_spec_moe_resolution), invoked here at its legacy
            # slot.

            run_post_process_pass(server_args, _deepseek_spec_moe_resolution)

    elif model_arch in [
        "DeepseekV4ForCausalLM",
    ]:
        from sglang.srt.arg_groups.deepseek_v4_hook import (
            validate_deepseek_v4_cp,
            validate_deepseek_v41_features,
        )

        # Before the CP validation: V4.1 rejects CP outright, the actionable message.
        validate_deepseek_v41_features(server_args)
        validate_deepseek_v4_cp(server_args)

        if get_platform().is_sm120:
            # FP8 wo_a stays opt-in on SM120: only recent DeepGEMM builds ship
            # the SM120 kernels, and deep_gemm_wrapper.configurer validates them.
            if not envs.SGLANG_OPT_FP8_WO_A_GEMM.is_set():
                envs.SGLANG_OPT_FP8_WO_A_GEMM.set(False)
            # The default top-k v2 path still requires unsupported resources.
            if not envs.SGLANG_OPT_USE_TOPK_V2.is_set():
                envs.SGLANG_OPT_USE_TOPK_V2.set(False)
            if not envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.is_set():
                envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.set(False)
            if not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.is_set():
                envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.set(False)
            # Out of the box the indexer runs the TileLang kernel (works on
            # stock DeepGEMM); both knobs stay env-overridable so a DeepGEMM
            # build with SM120 attention support can opt into
            # fp8_paged_mqa_logits by setting them to 0.
            if not envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.is_set():
                envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.set(True)
            if not envs.SGLANG_OPT_USE_TILELANG_INDEXER.is_set():
                envs.SGLANG_OPT_USE_TILELANG_INDEXER.set(True)
        elif get_platform().is_hip:
            _configure_rocm_fp8_wo_a_gemm(model_config, cfg.download_dir)
            if not envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.is_set():
                envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.set(False)
            if not envs.SGLANG_OPT_USE_TILELANG_MHC_POST.is_set():
                envs.SGLANG_OPT_USE_TILELANG_MHC_POST.set(False)
            if not envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.is_set():
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.set(False)
            if not envs.SGLANG_EAGER_INPUT_NO_COPY.is_set():
                envs.SGLANG_EAGER_INPUT_NO_COPY.set(True)

    elif model_arch in ["Xing4_0ForCausalLM"]:
        # Xing4_0 uses the TileLang mhc_pre/mhc_post kernels
        # (sglang.kernels.ops.layernorm.mhc) for its mHC module. The
        # DeepGEMM tf32_hc_prenorm_gemm path is a raw C extension that
        # torch.compile (fullgraph=True, used by tc_piecewise prefill
        # backend) cannot trace, raising:
        #   torch._dynamo.exc.Unsupported: Dynamo does not know how to trace
        #   method `__call__` of class `Function`
        # Disable it so mhc_pre falls through to the TileLang splitk path
        # which already supports xing4_0's hc_hidden_size=14336 (4 * 3584).
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.set(False)

    elif model_arch in ["GptOssForCausalLM"]:
        # Exempt MLX only: none of these backends exist on MPS, and MLX runs
        # attention inside its own runner, so attention_backend is still
        # unset here.  Plain macOS stays on the list -- torch_native has
        # neither sliding window nor attention sinks.
        if not (is_mps() and use_mlx()):
            supported_backends = [
                "triton",
                "trtllm_mha",
                "fa3",
                "fa4",
                "ascend",
                "intel_amx",
                "intel_xpu",
                "aiter",
            ]
            prefill_attn_backend, decode_attn_backend = attention_backends_of(
                resolved_view(server_args)
            )
            prefill_req = build_attention_backend_request(
                server_args,
                hf_config,
                model_config=model_config,
                phase="prefill",
                has_sliding_window=True,
                has_attention_sinks=True,
            )
            decode_req = build_attention_backend_request(
                server_args,
                hf_config,
                model_config=model_config,
                phase="decode",
                has_sliding_window=True,
                has_attention_sinks=True,
            )
            assert is_attention_backend_supported(
                prefill_attn_backend, prefill_req, supported_backends
            ) and is_attention_backend_supported(
                decode_attn_backend, decode_req, supported_backends
            ), format_unsupported_attention_backend_error(
                "GptOssForCausalLM",
                supported_backends,
                prefill_req=prefill_req,
                decode_req=decode_req,
                prefill_backend=prefill_attn_backend,
                decode_backend=decode_attn_backend,
                builtin_message=(
                    f"GptOssForCausalLM requires one of {supported_backends} attention backend, but got the following backends\n"
                    f"- Prefill: {prefill_attn_backend}\n"
                    f"- Decode: {decode_attn_backend}\n"
                ),
            )

    elif model_arch in ("MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM"):
        if model_arch == "MiMoV2ForCausalLM" and not cfg.encoder_only:
            expected_attn_tp_size = get_mimo_v2_fused_qkv_expected_tp_size(hf_config)
            view = resolved_view(server_args)
            effective_attn_tp_size = derive_attn_tp_size(
                tp_size=cfg.tp_size,
                attn_cp_size=view.attn_cp_size,
                attn_dp_size=cfg.attn_dp_size,
            )
            if (
                expected_attn_tp_size is not None
                and expected_attn_tp_size % effective_attn_tp_size != 0
            ):
                raise ValueError(
                    "MiMoV2ForCausalLM requires effective attention TP "
                    f"size {expected_attn_tp_size} because its fused "
                    "qkv_proj weights are "
                    f"TP={expected_attn_tp_size}-interleaved; got "
                    f"{effective_attn_tp_size} "
                    f"(tp_size={cfg.tp_size}, attn_dp_size={cfg.attn_dp_size}, "
                    f"attn_cp_size={view.attn_cp_size}). "
                    "Set --tp, --attn-dp-size, and "
                    "--attention-context-parallel-size so the effective "
                    f"attention TP size is {expected_attn_tp_size}."
                )

        # MiMoV2 hierarchical cache runs on the unified radix tree, which
        # is the default tree cache now. MiMoV2 has head_dim != v_head_dim,
        # so the host KV pool uses asymmetric K/V allocation. Both
        # kernel/page_first and direct/page_first_direct have split K/V
        # transfer paths.
    elif (
        model_arch in ("Llama4ForConditionalGeneration", "Llama4ForCausalLM")
        and cfg.device != "cpu"
    ):
        llama4_allowed = {
            "fa3",
            "aiter",
            "triton",
            "ascend",
            "trtllm_mha",
            "intel_xpu",
        }
        view = resolved_view(server_args)
        if is_out_of_tree_platform():
            prefill_backend, decode_backend = attention_backends_of(view)
            prefill_req = build_attention_backend_request(
                server_args,
                hf_config,
                model_config=model_config,
                phase="prefill",
            )
            decode_req = build_attention_backend_request(
                server_args,
                hf_config,
                model_config=model_config,
                phase="decode",
            )
            assert is_attention_backend_supported(
                prefill_backend, prefill_req, llama4_allowed
            ) and is_attention_backend_supported(
                decode_backend, decode_req, llama4_allowed
            ), format_unsupported_attention_backend_error(
                "Llama4",
                ("fa3", "aiter", "triton", "ascend", "trtllm_mha", "intel_xpu"),
                prefill_req=prefill_req,
                decode_req=decode_req,
                prefill_backend=prefill_backend,
                decode_backend=decode_backend,
                builtin_message=(
                    f"fa3, aiter, triton, ascend, trtllm_mha or intel_xpu is required for Llama4 model "
                    f"but got prefill={prefill_backend}, decode={decode_backend}"
                ),
            )
        else:
            attention_backend = view.attention_backend
            llama4_req = build_attention_backend_request(
                server_args,
                hf_config,
                model_config=model_config,
                phase="both",
            )
            assert is_attention_backend_supported(
                attention_backend,
                llama4_req,
                llama4_allowed,
            ), format_unsupported_attention_backend_error(
                "Llama4",
                ("fa3", "aiter", "triton", "ascend", "trtllm_mha", "intel_xpu"),
                request=llama4_req,
                attention_backend=attention_backend,
                builtin_message=(
                    f"fa3, aiter, triton, ascend, trtllm_mha or intel_xpu is required for Llama4 model but got {attention_backend}"
                ),
            )
    elif model_arch in (
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
        "Gemma4UnifiedForConditionalGeneration",
    ):
        prefill_backend, decode_backend = attention_backends_of(
            resolved_view(server_args)
        )
        prefill_req = build_attention_backend_request(
            server_args,
            hf_config,
            model_config=model_config,
            phase="prefill",
            has_sliding_window=True,
        )
        decode_req = build_attention_backend_request(
            server_args,
            hf_config,
            model_config=model_config,
            phase="decode",
            has_sliding_window=True,
        )
        assert is_attention_backend_supported(
            prefill_backend, prefill_req, GEMMA4_BUILTIN_ATTENTION_BACKENDS
        ) and is_attention_backend_supported(
            decode_backend, decode_req, GEMMA4_BUILTIN_ATTENTION_BACKENDS
        ), format_unsupported_attention_backend_error(
            "Gemma4",
            GEMMA4_BUILTIN_ATTENTION_BACKENDS,
            prefill_req=prefill_req,
            decode_req=decode_req,
            prefill_backend=prefill_backend,
            decode_backend=decode_backend,
            builtin_message=(
                f"Gemma4 only supports attention backends in "
                f"{gemma4_attention_backends(server_args=server_args, hf_config=hf_config, model_config=model_config)}, "
                f"got prefill={prefill_backend}, decode={decode_backend}"
            ),
        )
    elif model_arch in [
        "Exaone4ForCausalLM",
        "ExaoneMoEForCausalLM",
        "ExaoneMoeForCausalLM",
    ]:
        if hf_config.sliding_window_pattern is not None:
            # disable_hybrid_swa_memory moved to the override registry
            # (arg_groups/model_overrides/exaone.py).
            # https://docs.sglang.ai/advanced_features/attention_backend.html
            accepted_backends = ["fa3", "triton", "trtllm_mha", "intel_xpu"]
            view = resolved_view(server_args)
            if is_out_of_tree_platform():
                prefill_backend, decode_backend = attention_backends_of(view)
                prefill_req = build_attention_backend_request(
                    server_args,
                    hf_config,
                    model_config=model_config,
                    phase="prefill",
                    has_sliding_window=True,
                )
                decode_req = build_attention_backend_request(
                    server_args,
                    hf_config,
                    model_config=model_config,
                    phase="decode",
                    has_sliding_window=True,
                )
                assert is_attention_backend_supported(
                    prefill_backend, prefill_req, accepted_backends
                ) and is_attention_backend_supported(
                    decode_backend, decode_req, accepted_backends
                ), format_unsupported_attention_backend_error(
                    model_arch,
                    accepted_backends,
                    prefill_req=prefill_req,
                    decode_req=decode_req,
                    prefill_backend=prefill_backend,
                    decode_backend=decode_backend,
                    builtin_message=(
                        f"One of the attention backends in {accepted_backends} is required for {model_arch}, "
                        f"but got prefill={prefill_backend}, decode={decode_backend}"
                    ),
                )
            else:
                attention_backend = view.attention_backend
                exaone_req = build_attention_backend_request(
                    server_args,
                    hf_config,
                    model_config=model_config,
                    phase="both",
                    has_sliding_window=True,
                )
                assert is_attention_backend_supported(
                    attention_backend, exaone_req, accepted_backends
                ), format_unsupported_attention_backend_error(
                    model_arch,
                    accepted_backends,
                    request=exaone_req,
                    attention_backend=attention_backend,
                    builtin_message=(
                        f"One of the attention backends in {accepted_backends} is required for {model_arch}, but got {attention_backend}"
                    ),
                )
    elif model_arch in ["Olmo2ForCausalLM"]:
        # The attention backend selection moved to the override registry
        # (arg_groups/model_overrides/olmo2.py).

        # Flashinfer appears to degrade performance when sliding window attention
        # is used for the Olmo2 architecture. Olmo2 does not use sliding window attention
        # but Olmo3 does.
        view = resolved_view(server_args)
        if is_out_of_tree_platform():
            prefill_backend, decode_backend = attention_backends_of(view)
            assert "flashinfer" not in (prefill_backend, decode_backend), (
                "FlashInfer backend can significantly degrade the performance of Olmo3 models."
            )
            resolved_label = (
                prefill_backend
                if prefill_backend == decode_backend
                else f"prefill={prefill_backend}, decode={decode_backend}"
            )
            logger.info(
                f"Using {resolved_label} as attention backend for {model_arch}."
            )
        else:
            attention_backend = view.attention_backend
            assert attention_backend != "flashinfer", (
                "FlashInfer backend can significantly degrade the performance of Olmo3 models."
            )

            logger.info(
                f"Using {attention_backend} as attention backend for {model_arch}."
            )
    elif model_arch in ["Lfm2ForCausalLM", "Lfm2MoeForCausalLM"]:
        assert resolved_view(server_args).attention_backend != "triton", (
            f"{model_arch} does not support triton attention backend, "
            "as the first layer might not be an attention layer"
        )

    # Hybrid-mamba radix cache handling for the per-arch branch call sites
    # dissolved above: the resolution pass self-guards on the arch union
    # (and the Granite layer_types probe), so one call covers them all.
    # Hybrid-spec archs already resolved at the pre-dispatch call above;
    # for them this re-invocation is an idempotent no-op plus validation.
    # Kept ahead of the sparse-head pass: the legacy per-branch calls
    # resolved before that tail write of disable_overlap_schedule.
    handle_mamba_radix_cache(server_args, hf_config)

    run_post_process_pass(server_args, _sparse_head_overlap_disable)

    # The FlashInfer AllReduce Fusion auto-enable and the enforce-disable
    # terminal moved to the resolution pipeline (arg_groups/overrides.py:
    # _flashinfer_allreduce_fusion_auto_enable /
    # _enforce_disable_allreduce_fusion), invoked here at their legacy
    # slots.

    run_post_process_pass(server_args, _flashinfer_allreduce_fusion_auto_enable)
    run_post_process_pass(server_args, _enforce_disable_allreduce_fusion)


def handle_model_capability_adjustments(server_args: Any):
    from sglang.srt.arg_groups.cuda_graph_hook import (
        generate_prefill_cuda_graph_batch_sizes,
    )
    from sglang.srt.arg_groups.kv_cache_hook import (
        validate_prefill_only_disable_kv_cache_args,
    )

    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return

    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config

    # HRM-Text needs bidirectional prompt attention (prefill), which only
    # the Triton backend honors at the kernel level. Radix/prefix reuse is
    # also unsafe: the recurrent forward writes direction-dependent KV
    # across many slots.
    is_hrm_text = getattr(
        hf_config, "model_type", None
    ) == "hrm_text" or "HrmTextForCausalLM" in getattr(hf_config, "architectures", [])
    # prefix_lm defaults to True upstream; defaulting False would skip the
    # bidirectional-attention forcing and silently produce junk output.
    if is_hrm_text and getattr(hf_config, "prefix_lm", True):
        run_post_process_pass(server_args, _hrm_text_attention_force)
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            chunked_prefill_size=-1,
        )
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            disable_radix_cache=True,
        )
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            disable_cuda_graph=True,
        )
        # cuda_graph_config was already parsed from the legacy boolean, so
        # flipping the boolean alone would not stop graph capture.
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )
        logger.warning(
            "HRM-Text (prefix_lm) detected: forcing --attention-backend "
            "triton, --chunked-prefill-size -1, --disable-radix-cache, and "
            "--disable-decode-cuda-graph --disable-prefill-cuda-graph for correctness of the bidirectional "
            "prompt attention."
        )

    # EmbeddingGemma is a Gemma3TextModel with bidirectional prompt
    # attention. Prefix reuse and split prefills would reuse K/V states
    # whose values depend on later prompt tokens, so both are invalid.
    # Breakable CUDA Graph captures one complete prefill and is the graph
    # mode validated for this encoder-style attention.
    # Native encoder architectures declare a pooling-only task and do not
    # need the legacy --is-embedding intent flag. Decoder checkpoints still
    # require that explicit opt-in because their architecture alone does
    # not distinguish embedding from generation serving.
    #
    # ``_handle_model_capability_adjustments`` is also exercised directly
    # by a few focused tests that use a small ModelConfig stand-in. Keep
    # the old predicate as a compatibility fallback while production
    # ModelConfig instances use the central capability contract.
    embedding_model_spec = getattr(model_config, "embedding_model_spec", None)
    if (
        embedding_model_spec is not None
        and embedding_model_spec.auto_enable_embedding
        and not cfg.is_embedding
    ):
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            is_embedding=True,
        )
        logger.info(
            "Embedding architecture detected: enabling embedding mode automatically."
        )
    if (
        embedding_model_spec is not None
        and embedding_model_spec.safe_disable_radix_cache
    ):
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            disable_radix_cache=True,
        )
    if (
        embedding_model_spec is not None
        and embedding_model_spec.safe_disable_chunked_prefill
    ):
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            chunked_prefill_size=-1,
        )
    # Encoder-only embedding models run one bidirectional prefill per request,
    # so the KV pool is never read back; the FA backend then uses raw K/V.
    if (
        embedding_model_spec is not None
        and embedding_model_spec.safe_disable_kv_cache
        and embedding_model_spec.encoder_only_attention
        and attention_backends_of(cfg)[0] in ("fa3", "fa4")
    ):
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            prefill_only_disable_kv_cache=True,
        )
        run_hook(validate_prefill_only_disable_kv_cache_args, server_args)

    is_embedding_gemma = (
        embedding_model_spec is not None
        and embedding_model_spec.bcg_prefill_policy == BCGPrefillPolicy.FULL_ENCODER
    )
    if embedding_model_spec is None:
        is_embedding_gemma = getattr(model_config, "is_embedding_gemma", False)
    if is_embedding_gemma:
        # This is an encoder-only model even though its HF architecture is
        # named Gemma3TextModel. Marking it as embedding mode enables the
        # FlashAttention raw-K/V fast path, which does not write or read
        # the paged KV cache during its single prefill forward.
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            is_embedding=True,
        )
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            disable_radix_cache=True,
        )
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            chunked_prefill_size=-1,
        )
        # Submit a list-valued embeddings request atomically so BCG can
        # replay its full prefill batch instead of starting item zero
        # while the remaining texts are still being tokenized.
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            enable_tokenizer_batch_encode=True,
        )
        requested_prefill_backend = (
            cfg.prefill_attention_backend or cfg.attention_backend
        )
        if (
            get_platform().is_cuda
            and (get_platform().is_sm90 or get_platform().is_sm100)
            and requested_prefill_backend in (None, "fa3", "fa4")
        ):
            # Hopper/Blackwell's default FA backend can consume raw K/V
            # tensors for a single embedding prefill. Enable its no-KV
            # pool path before memory-pool sizing; an explicit non-FA
            # backend retains the existing paged-KV behavior.
            declare_resolution(
                server_args,
                "_handle_model_capability_adjustments",
                prefill_only_disable_kv_cache=True,
            )
            # Through the registry, not a bare call: an out-of-tree
            # replacement registered at this validator's own pipeline
            # position must also win here, at this later re-validation after
            # the Hopper/Blackwell no-KV-pool default declares itself.
            run_hook(validate_prefill_only_disable_kv_cache_args, server_args)
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )
        if (
            get_platform().is_cuda
            and cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
        ):
            declare_resolution(
                server_args,
                "_handle_model_capability_adjustments",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.BREAKABLE
                ),
            )
            # CUDA-graph sizing has already run by this point and derives
            # its generic maximum from the 8K chunked-prefill default.
            # On the Hopper/Blackwell FA raw-K/V path, raise the unlocked
            # default to a full eight-way 2K embedding batch; callers can
            # still override this for larger aggregate prefills.
            prefill_config = cfg.cuda_graph_config.prefill
            # Unit-level capability tests may invoke this hook without
            # running the full CUDA-graph configuration parser, which is
            # where this internal lock set is normally initialized.
            # Treat that minimal construction as having no user-locked
            # graph settings.
            cuda_graph_config_locked = getattr(
                server_args, "_cuda_graph_config_locked", set()
            )
            if (Phase.PREFILL, "max_bs") not in cuda_graph_config_locked:
                sizing = {
                    "max_bs": max(
                        prefill_config.max_bs or 0,
                        model_config.context_len,
                        16384,
                    )
                }
                if (Phase.PREFILL, "bs") not in cuda_graph_config_locked:
                    sizing["bs"] = generate_prefill_cuda_graph_batch_sizes(
                        sizing["max_bs"]
                    )
                declare_resolution(
                    server_args,
                    "_handle_model_capability_adjustments",
                    cuda_graph_config=with_phase(
                        cfg.cuda_graph_config, Phase.PREFILL, **sizing
                    ),
                )
        elif not get_platform().is_cuda:
            # BCG is CUDA-only. Other graph backends do not support this
            # encoder-style prefill, so retain the eager Triton path.
            declare_resolution(
                server_args,
                "_handle_model_capability_adjustments",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
        logger.info(
            "EmbeddingGemma detected: disabling radix cache and chunked "
            "prefill; using breakable CUDA graph for CUDA prefill."
        )

    # A Clef checkpoint's joint schema head reads the final hidden state of
    # every prompt token in one pass, so each request is one complete prefill
    # with no decode: embedding mode, without prefix reuse or chunking. This
    # also puts the FA backend on its raw K/V path, which skips the KV pool. A
    # Kev checkpoint's pointer head reads two positions of each question's
    # prompt and is served the same way.
    if model_config.joint_head_config is not None:
        name, head = "Clef", "joint schema head"
        tp_reason = ", since the joint schema head reads full LM head rows"
    elif model_config.pointer_head is not None:
        name, head, tp_reason = "Kev", "pointer head", ""
    else:
        name = None
    if name is not None:
        if cfg.tp_size != 1 or cfg.pp_size != 1:
            raise ValueError(
                f"{name} checkpoints are served with --tp-size 1 and --pp-size 1"
                f"{tp_reason}"
            )
        for key, value in (
            ("is_embedding", True),
            ("disable_radix_cache", True),
            ("chunked_prefill_size", -1),
        ):
            declare_resolution(
                server_args, "_handle_model_capability_adjustments", **{key: value}
            )
        for phase in (Phase.DECODE, Phase.PREFILL):
            declare_resolution(
                server_args,
                "_handle_model_capability_adjustments",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, phase, backend=Backend.DISABLED
                ),
            )
        logger.info(
            f"{name} {head} detected: serving /v1/systemone decisions in "
            "embedding mode without radix cache, chunked prefill, or CUDA graphs."
        )

    if (
        model_config.is_multimodal
        and not model_config.is_multimodal_chunked_prefill_supported
    ):
        declare_resolution(
            server_args,
            "_handle_model_capability_adjustments",
            chunked_prefill_size=-1,
        )
        logger.info(
            f"Automatically turn off --chunked-prefill-size as it is not supported for "
            f"{hf_config.model_type}"
        )

    if getattr(hf_config, "model_type", None) == "deepseek_v41":
        from sglang.srt.arg_groups.deepseek_v4_hook import (
            validate_deepseek_v41_encoder_replay_budget,
        )

        validate_deepseek_v41_encoder_replay_budget(server_args)
    elif cfg.enable_encoder_swa_bounded_replay:
        raise ValueError("--enable-encoder-swa-bounded-replay requires DeepSeek-V4.1")


def handle_mamba_radix_cache(server_args: Any, hf_config: Any):
    # Resolution moved to the resolution pipeline (arg_groups/overrides.py:
    # _mamba_radix_cache_resolution), invoked here at each legacy call
    # slot; this handler keeps the validation.
    from sglang.srt.arg_groups.mamba_hook import (
        validate_mamba_extra_buffer,
        validate_mamba_no_buffer,
    )

    run_post_process_pass(server_args, _mamba_radix_cache_resolution)
    view = resolved_view(server_args)
    if not view.uses_mamba_radix_cache:
        # auto is arch-gated, so only an explicit strategy reaches a non-mamba
        # arch here, where it would arm the mamba paths and crash at prefill.
        if mamba_extra_buffer_of(view):
            raise ValueError(
                f"--mamba-radix-cache-strategy {view.mamba_radix_cache_strategy} "
                f"needs mamba state, got {hf_config.architectures[0]}."
            )
        return

    if mamba_extra_buffer_of(view):
        validate_mamba_extra_buffer(
            view,
            hf_config,
            mamba_cache_chunk_size_of=lambda: mamba_cache_chunk_size(server_args),
        )
    elif not decode_state_free_radix_of(view):
        # A state-free decode tree caches no state, so no_buffer's limits do not apply.
        validate_mamba_no_buffer(view, hf_config.architectures[0])


def handle_language_model_only(server_args: Any):
    cfg = resolving_view(server_args)
    if not cfg.language_model_only:
        return
    for flag, name in (
        (cfg.encoder_only, "--encoder-only"),
        (cfg.language_only, "--language-only"),
        (cfg.enable_prefix_mm_cache, "--enable-prefix-mm-cache"),
        (
            cfg.enable_broadcast_mm_inputs_process,
            "--enable-broadcast-mm-inputs-process",
        ),
        (cfg.mm_enable_dp_encoder, "--mm-enable-dp-encoder"),
    ):
        if flag:
            raise ValueError(f"--language-model-only cannot be combined with {name}")
    hf_config = model_config_of(server_args).hf_config
    # V4.1 text-only workers use the standard PD KV transfer path.
    if cfg.disaggregation_mode != "null" and hf_config.model_type != "deepseek_v41":
        raise ValueError(
            "--language-model-only is incompatible with --disaggregation-mode "
            "prefill/decode"
        )
    architectures = hf_config.architectures
    if not any(
        a in server_args.LANGUAGE_MODEL_ONLY_ARCHITECTURES for a in architectures
    ):
        raise ValueError(
            f"--language-model-only does not support {architectures}. "
            f"Supported: {list(server_args.LANGUAGE_MODEL_ONLY_ARCHITECTURES)}."
        )
