# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the MoE kernel configuration."""

from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    record_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    _a2a_backend_overrides,
    _a2a_ep_size,
    _a2a_fusion_adjustments,
    _moe_runner_backend_quant_constraints,
    _moe_runner_fusion_disable,
    declare_resolution,
    flashinfer_a2a_max_dispatch_tokens_per_rank,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
    run_post_process_pass,
)
from sglang.srt.configs.moe_model_registry import (
    model_deepep_v2_prefill_dispatch_breaks_graph,
    model_deepep_v2_prefill_dispatch_tokens,
    model_supports_deepep_v2,
)
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import get_bool_env_var, parse_connector_type
from sglang.srt.utils.device import (
    get_device_sm,
    is_gfx1250_supported,
    is_sm100_supported,
)

logger = logging.getLogger(__name__)


def _flashinfer_a2a_topology_is_supported(
    *,
    architecture: str | None,
    tp_size: int,
    ep_size: int,
    attn_dp_size: int,
    attn_dp_enabled: bool,
    attn_cp_size: int,
    enable_layernorm_sp: bool,
) -> bool:
    """Return whether FlashInfer A2A has a rank-uniform source geometry.

    The ordinary path obtains that geometry from DP attention. With attention
    TP > 1 inside DP attention, each EP source sends
    ``ceil(max DP group tokens / attn_tp_size)`` rows, which is rank-uniform as
    well; attention CP would add sources the dispatcher does not count. Muse
    prefill sequence parallelism instead assigns one uniform sequence shard to
    every TP/EP rank, so its dedicated dispatch/combine lifecycle can safely use
    the same TP4/EP4 or TP8/EP8 process group without enabling DP attention.
    """
    if attn_dp_enabled and attn_dp_size == tp_size:
        return True
    if attn_dp_size > 1 and attn_cp_size == 1:
        return True
    return (
        architecture == "MuseSparkForConditionalGeneration"
        and enable_layernorm_sp
        and not attn_dp_enabled
        and attn_dp_size == 1
        and (tp_size, ep_size) in ((4, 4), (8, 8))
    )


def handle_moe_kernel_config(server_args: Any):
    # The quantization-driven runner resolutions moved to the pipeline
    # (arg_groups/overrides.py: _moe_runner_backend_quant_constraints);
    # the compatibility asserts and fusion writes stay below.

    cfg = resolving_view(server_args)

    if cfg.paged_experts_enable_disk and not cfg.enable_paged_experts:
        raise ValueError(
            "The argument paged-experts-enable-disk requires --enable-paged-experts."
        )
    if cfg.paged_experts_host_memory_gb is not None:
        if not cfg.enable_paged_experts:
            raise ValueError(
                "The argument paged-experts-host-memory-gb requires --enable-paged-experts."
            )
        if not 0 < cfg.paged_experts_host_memory_gb < float("inf"):
            raise ValueError(
                "--paged-experts-host-memory-gb must be a finite number greater than 0."
            )

    run_post_process_pass(server_args, _moe_runner_backend_quant_constraints)

    view = resolved_view(server_args)
    if view.moe_runner_backend == "flashinfer_cutlass":
        # Hybrid checkpoints declare FP8 but use ModelOpt NVFP4 for routed experts.
        platform = get_platform()
        if (
            view.quantization == "fp8"
            and view.device == "cuda"
            and platform.is_cuda
            and not platform.is_sm100
        ):
            assert model_config_of(server_args).nvfp4_moe_meta is not None, (
                "Invalid quantization 'fp8'. FlashInfer CUTLASS MoE requires "
                "NVFP4 experts for FP8 checkpoints."
            )
        else:
            supported = (
                "modelopt_fp4",
                "modelopt_fp8",
                "modelopt_mixed",
                "w4afp8",
                None,
            )
            assert view.quantization in supported, (
                f"Invalid quantization '{view.quantization}'. \n"
                "FlashInfer Cutlass MOE supports only: 'modelopt_fp4', "
                "'modelopt_fp8', 'modelopt_mixed', 'w4afp8', or bfloat16 (None)."
            )
        assert view.ep_size in [
            1,
            cfg.tp_size,
        ], "The expert parallel size must be 1 or the same as the tensor parallel size"

        if view.quantization == "w4afp8" and view.moe_a2a_backend != "none":
            raise ValueError(
                "FlashInfer W4AFP8 supports only --moe-a2a-backend none. "
                "For DeepEP, use --moe-runner-backend cutlass."
            )

    if view.moe_runner_backend == "flashinfer_cutedsl":
        # modelopt_mixed with non-NVFP4 MoE layers is rejected at load time.
        assert (
            view.quantization
            in [
                "modelopt_fp4",
                "modelopt_mixed",
                "nvfp4_online",
                "mxfp8",
                "mxfp4",
                "minimax_m3_nvfp4",
                "mistral5_mx",
            ]
            or model_config_of(server_args).nvfp4_moe_meta is not None
        ), (
            f"Invalid quantization '{view.quantization}'. \nFlashInfer CuteDSL MOE currently supports only: 'modelopt_fp4', 'modelopt_mixed' (with NVFP4 MoE layers), 'nvfp4_online', 'mxfp8', 'mxfp4', 'minimax_m3_nvfp4', 'mistral5_mx', or hybrid NVFP4 models."
        )
        if view.moe_a2a_backend == "none":
            # The standard runner uses both the local expert range and the
            # per-partition intermediate size for tensor-sharded experts.
            assert view.ep_size > 0 and cfg.tp_size % view.ep_size == 0, (
                f"flashinfer_cutedsl requires --ep-size ({view.ep_size}) to be "
                f"a positive divisor of --tp-size ({cfg.tp_size})."
            )
        else:
            assert view.ep_size in (1, cfg.tp_size), (
                "The expert parallel size must be 1 or the same as the tensor parallel size"
            )
        assert view.moe_a2a_backend in [
            "none",
            "deepep",
            "flashinfer_nvlink_one_sided",
        ], (
            "flashinfer_cutedsl supports moe_a2a_backend='none', 'deepep', or "
            "'flashinfer_nvlink_one_sided', "
            f"got '{view.moe_a2a_backend}'."
        )
        if view.moe_a2a_backend == "deepep" and (
            view.quantization == "nvfp4_online"
            or envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
        ):
            raise ValueError(
                "flashinfer_cutedsl per-token NVFP4 activation requires "
                "moe_a2a_backend='none' or 'flashinfer_nvlink_one_sided'."
            )
        if view.quantization == "minimax_m3_nvfp4":
            if view.moe_a2a_backend != "deepep":
                raise ValueError(
                    "MiniMax-M3 NVFP4 on flashinfer_cutedsl requires "
                    "--moe-a2a-backend deepep."
                )
            if cfg.deepep_dispatcher_output_dtype not in ("auto", "nvfp4"):
                raise ValueError(
                    "MiniMax-M3 NVFP4 on flashinfer_cutedsl dispatches per-token "
                    "NVFP4 activations; --deepep-dispatcher-output-dtype must be "
                    "auto or nvfp4."
                )

    if view.moe_runner_backend in ["flashinfer_trtllm", "experimental_sgl_trtllm"]:
        assert view.quantization in [
            "modelopt_fp4",
            "nvfp4_online",
            "fp8",
            "mxfp8",
            "modelopt_fp8",
            "modelopt_mixed",
            "compressed-tensors",
            None,
        ], (
            f"Invalid quantization '{view.quantization}'. \nFlashInfer TRTLLM MOE supports only: 'modelopt_fp4', 'nvfp4_online', 'fp8', 'modelopt_fp8', 'modelopt_mixed', 'compressed-tensors', or bfloat16 (None)."
        )

    if view.moe_runner_backend == "flashinfer_trtllm_routed":
        assert view.quantization in [
            "fp8",
            "mxfp8",
            "modelopt_fp4",
            "modelopt_mixed",
            "nvfp4_online",
            "minimax_m3_nvfp4",
            None,
        ], (
            f"Invalid quantization '{view.quantization}'. \nFlashInfer TRTLLM routed MOE supports only: 'fp8', 'mxfp8', 'modelopt_fp4', 'modelopt_mixed', 'nvfp4_online', 'minimax_m3_nvfp4', or bfloat16 (None)."
        )

    if view.moe_runner_backend == "flashinfer_prims_ts":
        architectures = (
            getattr(model_config_of(server_args).hf_config, "architectures", None) or []
        )
        if "ErgoForCausalLM" not in architectures:
            raise ValueError(
                "flashinfer_prims_ts returns unweighted permuted routes "
                "(no_combine=True) and requires a model with a route "
                "finalizer (ErgoForCausalLM); "
                f"got architectures={list(architectures)!r}."
            )

    if view.moe_runner_backend == "flashinfer_batch_invariant":
        from sglang.srt.arg_groups.overrides import (
            _SUPPORTED_BI_MOE_QUANTIZATIONS,
            _effective_moe_quantization,
            _flashinfer_bi_moe_platform_reason,
            _flashinfer_bi_moe_unsupported_arch,
            _has_mixed_fp4_experts,
            _lora_targets_moe_experts,
        )

        if not view.enable_deterministic_inference:
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant requires "
                "--enable-deterministic-inference."
            )
        if _has_mixed_fp4_experts(view):
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant does not support "
                "mixed FP8 checkpoints with MXFP4-packed routed experts "
                "(is_fp4_experts=True)."
            )
        effective_quant = _effective_moe_quantization(view)
        if effective_quant not in _SUPPORTED_BI_MOE_QUANTIZATIONS:
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant supports "
                "quantization in "
                f"{list(_SUPPORTED_BI_MOE_QUANTIZATIONS)}, "
                f"got quantization={effective_quant!r}."
            )
        platform_reason = _flashinfer_bi_moe_platform_reason(effective_quant)
        if platform_reason is not None:
            raise ValueError(
                f"--moe-runner-backend flashinfer_batch_invariant {platform_reason}."
            )
        unsupported_arch = _flashinfer_bi_moe_unsupported_arch(view)
        if unsupported_arch is not None:
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant does not support "
                f"architecture {unsupported_arch!r}."
            )
        if view.moe_a2a_backend != "none":
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant requires "
                f"--moe-a2a-backend none, got {view.moe_a2a_backend!r}."
            )
        if view.ep_size != 1:
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant does not support "
                f"expert parallelism (ep_size={view.ep_size})."
            )
        if view.enable_eplb:
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant does not support "
                "--enable-eplb."
            )
        if _lora_targets_moe_experts(view):
            raise ValueError(
                "--moe-runner-backend flashinfer_batch_invariant does not support "
                "LoRA targeting MoE expert modules."
            )

    # The runner-driven shared-experts fusion disables moved to the
    # pipeline (arg_groups/overrides.py: _moe_runner_fusion_disable),
    # invoked here at the legacy write slots.
    run_post_process_pass(server_args, _moe_runner_fusion_disable)

    if (
        resolved_view(server_args).moe_runner_backend == "cutlass"
        and resolved_view(server_args).quantization == "fp8"
    ):
        assert resolved_view(server_args).ep_size == 1, (
            "FP8 Cutlass MoE is only supported with ep_size == 1"
        )


def handle_flashinfer_a2a_dispatch_type(server_args: Any):
    cfg = resolving_view(server_args)
    cli_dispatch_type = cfg.flashinfer_a2a_dispatch_type
    nvfp4_dispatch_env_is_set = envs.SGLANG_MOE_NVFP4_DISPATCH.is_set()

    if nvfp4_dispatch_env_is_set:
        raise ValueError(
            "SGLANG_MOE_NVFP4_DISPATCH cannot be set together with "
            "--flashinfer-a2a-dispatch-type."
        )

    dispatch_type = cli_dispatch_type or "auto"

    supports_nvfp4_dispatch = (
        cfg.quantization == "modelopt_fp4"
        or model_config_of(server_args).nvfp4_moe_meta is not None
    )
    if dispatch_type == "auto":
        if cfg.quantization == "mxfp8":
            dispatch_type = "mxfp8"
        elif supports_nvfp4_dispatch:
            dispatch_type = "nvfp4"
        else:
            dispatch_type = "bf16"

    if dispatch_type == "mxfp8":
        if cfg.quantization != "mxfp8":
            raise ValueError(
                "--flashinfer-a2a-dispatch-type mxfp8 requires --quantization mxfp8."
            )
        if cfg.moe_runner_backend != "flashinfer_trtllm_routed":
            raise ValueError(
                "--flashinfer-a2a-dispatch-type mxfp8 requires "
                "--moe-runner-backend flashinfer_trtllm_routed."
            )
    elif dispatch_type == "nvfp4" and not supports_nvfp4_dispatch:
        raise ValueError(
            "--flashinfer-a2a-dispatch-type nvfp4 requires NVFP4/"
            "modelopt-FP4 quantization or hybrid NVFP4 MoE metadata."
        )

    declare_resolution(
        server_args,
        "_handle_flashinfer_a2a_dispatch_type",
        flashinfer_a2a_dispatch_type=dispatch_type,
    )


def validate_flashinfer_megamoe_envs() -> None:
    combine_dtype = envs.SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE.get().strip().lower()
    if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get() and combine_dtype != "bf16":
        raise ValueError(
            "FlashInfer MegaMOE NVFP4 W4A16 requires "
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE=bf16."
        )
    if combine_dtype not in ("bf16", "mxfp8", "nvfp4"):
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE must be one of "
            f"'bf16', 'mxfp8', or 'nvfp4', got {combine_dtype!r}."
        )
    if (
        combine_dtype != "bf16"
        and envs.SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE.get()
    ):
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE="
            f"{combine_dtype!r} is incompatible with "
            "SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE=1."
        )
    decode_tokens = envs.SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK.get()
    if decode_tokens < 0:
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK="
            f"{decode_tokens} must be 0 (off) or positive."
        )
    # 0 derives the main capacity from resolved limits; the first MegaMoE layer
    # build checks the decode capacity against that derived value.
    max_tokens = envs.SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK.get()
    if 0 < max_tokens <= decode_tokens:
        raise ValueError(
            "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK="
            f"{decode_tokens} must be below "
            f"SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK={max_tokens}."
        )


def validate_flashinfer_megamoe_w4a4(server_args: Any) -> None:
    if not model_config_of(server_args).is_fp4_experts:
        raise ValueError(
            "--enable-w4a4-mxfp4-megamoe with --moe-a2a-backend flashinfer_megamoe "
            "needs an FP4-expert (MXFP4) checkpoint."
        )
    if get_device_sm() != 107:
        raise ValueError(
            "--enable-w4a4-mxfp4-megamoe with --moe-a2a-backend flashinfer_megamoe "
            "needs an SM107 GPU: FlashInfer's MXFP4 x MXFP4 MegaMoE is SM107-only."
        )


def validate_flashinfer_megamoe_model(server_args: Any) -> None:
    model_config = model_config_of(server_args)
    architectures = model_config.hf_config.architectures or []
    validated_architectures = (
        "BeamForCausalLM",
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "Glm4MoeForCausalLM",
        "GlmMoeDsaForCausalLM",
        "NemotronHForCausalLM",
        "NemotronHPuzzleForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK3LinearForCausalLM",
    )
    if not any(
        architecture in validated_architectures for architecture in architectures
    ):
        raise ValueError(
            "FlashInfer MegaMOE is not validated for model architectures "
            f"{architectures}. Supported architectures: "
            f"{sorted(validated_architectures)}."
        )

    quantization = resolved_view(server_args).quantization
    supports_megamoe_quantization = (
        quantization in ("mxfp8", "modelopt_fp4")
        or (
            quantization == "nvfp4_online"
            and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
        )
        or model_config.is_fp4_experts
        or model_config.nvfp4_moe_meta is not None
    )
    if not supports_megamoe_quantization:
        raise ValueError(
            "FlashInfer MegaMOE currently supports only MXFP8, ModelOpt "
            "NVFP4, FP4-expert, hybrid NVFP4 MoE checkpoints, or nvfp4_online "
            "with SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1; got "
            f"quantization={quantization!r}. Standard FP8 MoE checkpoints "
            "are not supported."
        )
    # These are the configs whose MoE layers build ModelOptNvFp4FusedMoEMethod
    # or its nvfp4_online subclass, the only path with a decode workspace.
    uses_modelopt_nvfp4_moe = (
        quantization in ("modelopt_fp4", "nvfp4_online")
        or model_config.nvfp4_moe_meta is not None
    )
    if (
        envs.SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK.get() > 0
        and not uses_modelopt_nvfp4_moe
    ):
        logger.warning(
            "SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK is ignored: "
            "FlashInfer MegaMOE builds the decode workspace only for ModelOpt "
            "NVFP4 MoE layers, got quantization=%r.",
            quantization,
        )


def validate_mscclpp_model(server_args: Any) -> None:
    architectures = model_config_of(server_args).hf_config.architectures or []
    # Models whose MSCCL++ path, including replicated shared experts, is validated.
    validated_architectures = (
        "Qwen3MoeForCausalLM",
        "Qwen2MoeForCausalLM",
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
    )
    if not any(
        architecture in validated_architectures for architecture in architectures
    ):
        raise ValueError(
            "MSCCL++ MoE A2A is not validated for model architectures "
            f"{architectures}. Supported architectures: "
            f"{sorted(validated_architectures)}."
        )


def validate_ascend_ops_config(view: Any) -> dict:
    """Validate and report the configuration for the Ascend Ops backend."""
    a2a_backend = view.moe_a2a_backend
    draft_a2a_backend = view.speculative_moe_a2a_backend
    main_uses_ascend_ops = a2a_backend == "ascend_ops"
    draft_uses_ascend_ops = draft_a2a_backend == "ascend_ops"
    ascend_ops_selected = main_uses_ascend_ops or draft_uses_ascend_ops
    moe_ascend_ops_config = view.moe_ascend_ops_config

    if moe_ascend_ops_config is not None and not ascend_ops_selected:
        raise ValueError(
            "--moe-ascend-ops-config requires the main or speculative MoE backend "
            f"to be ascend_ops; got main={a2a_backend!r}, "
            f"draft={draft_a2a_backend!r}."
        )
    if not ascend_ops_selected:
        return {}

    if not get_platform().is_npu:
        raise ValueError(
            "--moe-a2a-backend ascend_ops is only supported on NPU "
            "for both the main and speculative draft model."
        )
    try:
        parsed_moe_ascend_ops_config = AscendOpsConfig.from_json_str(
            moe_ascend_ops_config
        )
    except ValueError as exc:
        raise ValueError(
            f"Invalid --moe-ascend-ops-config for ascend_ops MoE backend: {exc}"
        ) from exc
    logger.info(
        "ascend_ops MoE backend enabled for main=%s, draft=%s with "
        "prefill=%s, decode=%s, low_latency comm_alg dispatch=%r combine=%r.",
        main_uses_ascend_ops,
        draft_uses_ascend_ops,
        parsed_moe_ascend_ops_config.prefill,
        parsed_moe_ascend_ops_config.decode,
        parsed_moe_ascend_ops_config.ll_dispatch_alg,
        parsed_moe_ascend_ops_config.ll_combine_alg,
    )
    return {}


def validate_flashinfer_megamoe_sm120(server_args: Any) -> None:
    """SM120 runs FP4-expert checkpoints on FlashInfer's cake MegaMOE kernel."""
    cfg = resolving_view(server_args)
    model_config = model_config_of(server_args)
    if (
        resolved_view(server_args).quantization in ("mxfp8", "modelopt_fp4")
        or not model_config.is_fp4_experts
    ):
        raise ValueError(
            "FlashInfer MegaMOE on SM120 supports only FP4-expert (MXFP4) "
            "checkpoints such as DeepSeek-V4-Flash."
        )
    if cfg.tp_size < 2:
        raise ValueError(
            "FlashInfer MegaMOE on SM120 requires an expert-parallel size of at "
            "least 2."
        )
    if cfg.enable_eplb:
        raise ValueError(
            "FlashInfer MegaMOE on SM120 does not support --enable-eplb; static "
            "expert placement (--init-expert-location, "
            "--ep-num-redundant-experts) is supported."
        )
    if cfg.speculative_algorithm and cfg.speculative_moe_runner_backend is None:
        raise ValueError(
            "Speculative decoding is not validated with FlashInfer MegaMOE on "
            "SM120: the default draft MoE runner (flashinfer_trtllm) is "
            "SM100-only. Set --speculative-moe-runner-backend explicitly."
        )
    try:
        from flashinfer.moe_ep import (  # noqa: F401
            Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
        )
    except ImportError as e:
        raise ValueError(
            "FlashInfer MegaMOE on SM120 requires a FlashInfer build with the "
            "sm120_mxfp4_mxfp8_bf16_cake backend (flashinfer-ai/flashinfer#6346)."
        ) from e


def validate_mlu_moe_config(view: Any) -> dict:
    """Validate MLU MoE backend and execution-mode compatibility."""
    if view.device == "mlu" and view.enforce_shared_experts_fusion:
        raise NotImplementedError(
            "MLU MoE does not support --enforce-shared-experts-fusion."
        )
    if view.device == "mlu" and view.expert_distribution_recorder_mode == "stat_approx":
        raise NotImplementedError(
            "MLU MoE does not support --expert-distribution-recorder-mode stat_approx yet. "
            "Use --expert-distribution-recorder-mode stat."
        )

    def validate_runner(backend: str, flag: str) -> None:
        if view.device == "mlu" and backend not in ("auto", "mlu", "triton"):
            raise ValueError(f"MLU MoE requires {flag} auto, mlu, or triton.")
        if backend == "mlu" and view.device != "mlu":
            raise ValueError(f"{flag} mlu requires --device mlu.")

    validate_runner(view.moe_runner_backend, "--moe-runner-backend")
    draft_runner = view.speculative_moe_runner_backend
    draft_a2a = view.speculative_moe_a2a_backend
    if view.speculative_algorithm and view.device == "mlu":
        # All supported MLU draft algorithms use both backend overrides.
        if draft_runner is not None:
            validate_runner(draft_runner, "--speculative-moe-runner-backend")
        if draft_a2a not in (None, "none"):
            raise ValueError(
                "MLU speculative decoding requires --speculative-moe-a2a-backend none."
            )
    elif view.speculative_algorithm and "mlu" in (draft_runner, draft_a2a):
        # Other devices only need to reject MLU overrides the draft actually uses.
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        algorithm = SpeculativeAlgorithm.from_string(view.speculative_algorithm)
        if draft_runner == "mlu" and (
            algorithm.is_eagle() or algorithm.is_standalone()
        ):
            validate_runner(draft_runner, "--speculative-moe-runner-backend")
        # Multi-layer EAGLE uses the target's A2A backend.
        if draft_a2a == "mlu" and (
            algorithm.is_standalone()
            or algorithm.is_frozen_kv_mtp()
            or (algorithm.is_eagle() and not view.enable_multi_layer_eagle)
        ):
            raise ValueError("--speculative-moe-a2a-backend mlu requires --device mlu.")

    moe_a2a_backend = view.moe_a2a_backend
    # Waterfill may already have rewritten the requested backend to DeepEP.
    if view.enable_waterfill and record_of(view).moe_a2a_backend == "mlu":
        raise ValueError("MLU MoE A2A does not support --enable-waterfill.")
    if view.device == "mlu" and moe_a2a_backend not in ("none", "mlu"):
        raise ValueError("MLU MoE requires --moe-a2a-backend none or mlu.")
    if (
        view.device == "mlu"
        and moe_a2a_backend == "none"
        and envs.SGLANG_OPT_MASK_DP_PAD_MOE.get()
    ):
        raise NotImplementedError(
            "MLU StandardDispatcher does not support SGLANG_OPT_MASK_DP_PAD_MOE=1."
        )
    if (
        view.device == "mlu"
        and view.moe_runner_backend in ("auto", "mlu")
        and (view.enable_lora or (view.enable_lora is None and view.lora_paths))
    ):
        from sglang.srt.arg_groups.lora_hook import _has_routed_experts

        if _has_routed_experts(model_config_of(view)):
            raise NotImplementedError("The MLU MoE runner does not support LoRA.")
    if moe_a2a_backend != "mlu":
        return {}

    if view.device != "mlu":
        raise ValueError("--moe-a2a-backend mlu requires --device mlu.")
    if view.moe_runner_backend != "mlu":
        raise ValueError("MLU MoE A2A requires --moe-runner-backend mlu.")
    if view.moe_dp_size != 1:
        raise ValueError("MLU MoE A2A requires --moe-dp-size 1.")
    if view.ep_size == 1 and view.deepep_mode != "normal":
        raise ValueError(
            "MLU CNCLEP requires EP > 1. Use --moe-a2a-backend none for TP1."
        )
    if (
        view.attn_dp_size > 1
        and view.deepep_mode == "auto"
        and envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
    ):
        raise ValueError(
            "MLU MoE A2A with --deepep-mode auto and attention DP > 1 requires "
            "all ranks to agree on the transport. Unset SGLANG_SCHEDULER_SKIP_ALL_GATHER."
        )
    if view.tp_size > 1 and "HunYuanMoEV1ForCausalLM" in (
        model_config_of(view).hf_config.architectures or []
    ):
        raise ValueError(
            "HunYuan V1 MoE would reduce routed expert outputs twice with MLU A2A "
            "and TP > 1. Use --moe-a2a-backend none."
        )
    if view.enable_torch_compile:
        raise ValueError("MLU MoE A2A does not support --enable-torch-compile.")
    if view.speculative_algorithm is not None:
        raise ValueError(
            "MLU MoE A2A does not support speculative decoding. "
            "Use --moe-a2a-backend none."
        )
    if view.enable_single_batch_overlap or view.enable_two_batch_overlap:
        raise ValueError(
            "MLU MoE A2A does not support --enable-single-batch-overlap "
            "or --enable-two-batch-overlap."
        )
    if (
        view.deepep_mode == "normal"
        and view.cuda_graph_config.decode.backend != Backend.DISABLED
    ):
        raise ValueError(
            "MLU All2AllV does not support decode graph capture. "
            "Use --deepep-mode auto or disable decode graphs."
        )
    return {}


def handle_a2a_moe(server_args: Any):
    # The backend overrides and the ep_size=tp_size adjustments moved to
    # the resolution pipeline (arg_groups/overrides.py:
    # _a2a_backend_overrides / _a2a_ep_size); the per-backend logs,
    # asserts, fusion/deepep_mode/env/cuda-graph writes stay below.

    cfg = resolving_view(server_args)

    # Check the requested backend before Waterfill's backend override. Waterfill
    # currently supports DeepEP/MegaMOE only; otherwise the override below would
    # hide an explicitly incompatible ascend_ops selection.
    if cfg.enable_waterfill and cfg.moe_a2a_backend in (
        "ascend_ops",
        "flashinfer_rdma",
    ):
        raise ValueError(
            f"--enable-waterfill is incompatible with --moe-a2a-backend {cfg.moe_a2a_backend}."
        )

    run_post_process_pass(server_args, _a2a_backend_overrides)
    run_post_process_pass(server_args, _a2a_ep_size)

    if (
        cfg.moe_a2a_backend == "mlu"
        and cfg.deepep_mode == "auto"
        and cfg.disaggregation_mode == "prefill"
        and cfg.cuda_graph_config.decode.backend == Backend.DISABLED
    ):
        declare_resolution(server_args, "_handle_a2a_moe", deepep_mode="normal")
        logger.warning("auto set deepep_mode=`normal` for MLU prefill-only MoE")

    # The a2a-driven shared-experts fusion adjustments moved to the
    # pipeline (arg_groups/overrides.py: _a2a_fusion_adjustments),
    # invoked here at the legacy write slots.
    run_post_process_pass(server_args, _a2a_fusion_adjustments)
    run_post_process_pass(server_args, validate_ascend_ops_config)
    run_post_process_pass(server_args, validate_mlu_moe_config)

    a2a_backend = cfg.moe_a2a_backend
    if cfg.enable_waterfill:
        declare_resolution(
            server_args, "_handle_a2a_moe", enforce_shared_experts_fusion=True
        )
        logger.info(f"Waterfill is enabled with moe_a2a_backend='{a2a_backend}'.")

    if a2a_backend != "flashinfer_nvlink_one_sided" and (
        cfg.flashinfer_a2a_dispatch_type not in (None, "auto")
    ):
        raise ValueError(
            "--flashinfer-a2a-dispatch-type requires "
            "--moe-a2a-backend flashinfer_nvlink_one_sided."
        )

    if a2a_backend == "flashinfer_rdma":
        handle_flashinfer_rdma(server_args)

    if a2a_backend == "flashinfer_megamoe":
        validate_flashinfer_megamoe_model(server_args)
        validate_flashinfer_megamoe_envs()
        if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
            import torch

            if get_device_sm() == 107:
                raise ValueError("FlashInfer MegaMOE NVFP4 W4A16 requires Blackwell.")
            if model_config_of(server_args).dtype != torch.bfloat16:
                raise ValueError(
                    "FlashInfer MegaMOE NVFP4 W4A16 requires --dtype bfloat16."
                )
        assert attn_dp_enabled_of(cfg) and cfg.attn_dp_size == cfg.tp_size, (
            "FlashInfer MegaMOE is only supported with --attn-dp-size equal to --tp-size"
        )
        if resolved_view(server_args).moe_runner_backend == "auto":
            declare_resolution(
                server_args, "_handle_a2a_moe", moe_runner_backend="flashinfer_megamoe"
            )
        assert resolved_view(server_args).moe_runner_backend == "flashinfer_megamoe", (
            "FlashInfer MegaMOE a2a backend requires --moe-runner-backend flashinfer_megamoe"
        )
        if get_platform().device_sm == 120:
            validate_flashinfer_megamoe_sm120(server_args)
            # The cake kernel joins the EP group's ncclComm through NCCL's
            # Device API, which needs cuMem-backed NCCL buffers.
            os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
            if cfg.disaggregation_mode != "prefill":
                logger.info(
                    "FlashInfer MegaMOE on SM120 targets prefill; decode batches "
                    "of a few requests per rank run slower than "
                    "--moe-runner-backend flashinfer_mxfp4. Consider it for the "
                    "prefill server of a PD-disaggregated deployment."
                )
        elif not is_sm100_supported():
            raise ValueError(
                "FlashInfer MegaMOE currently requires an SM100-family "
                "CUDA device, or an SM120 device with an FP4-expert checkpoint."
            )
        if cfg.enable_w4a4_mxfp4_megamoe:
            validate_flashinfer_megamoe_w4a4(server_args)
        if cfg.nnodes == 1 and (
            cfg.speculative_algorithm is None
            or cfg.speculative_moe_a2a_backend in (None, "none")
        ):
            # An unset draft A2A backend defaults to none for this target.
            # MegaMoE kernels use directly mapped peer memory. Avoid NVSHMEM's
            # uninitialized proxy global-exit request; see
            # https://github.com/NVIDIA/nvshmem/pull/110.
            # Disable remote transports too: the local-only flag cannot disable
            # a full transport proxy.
            # Device-side global_exit and proxy timeout polling are unavailable
            # with these defaults. Preserve explicit NVSHMEM configuration and
            # exclude drafts with their own A2A backend: these are process-wide.
            os.environ.setdefault("NVSHMEM_REMOTE_TRANSPORT", "none")
            os.environ.setdefault("NVSHMEM_IB_ENABLE_IBGDA", "0")
            os.environ.setdefault("NVSHMEM_DISABLE_LOCAL_ONLY_PROXY", "1")
        logger.info(
            "FlashInfer MegaMOE is enabled. The expert parallel size is "
            "adjusted to be the same as the tensor parallel size[%s].",
            cfg.tp_size,
        )

    if a2a_backend == "deepep":
        if cfg.moe_runner_backend == "flashinfer_cutedsl":
            if cfg.deepep_mode == "auto":
                declare_resolution(
                    server_args,
                    "_handle_a2a_moe",
                    deepep_mode="low_latency",
                )
                logger.warning(
                    "Forcing --deepep-mode low_latency: flashinfer_cutedsl "
                    "FP4 MoE has no DeepEP normal-dispatch handler, so "
                    "deepep auto mode would crash during prefill. "
                    "low_latency covers both prefill and decode."
                )
            elif cfg.deepep_mode == "normal":
                raise ValueError(
                    "flashinfer_cutedsl FP4 MoE only supports DeepEP "
                    "low_latency dispatch (masked layout). DeepEP normal "
                    "(prefill) dispatch has no CuteDSL FP4 handler. Pass "
                    "--deepep-mode low_latency or auto."
                )
        if cfg.deepep_mode == "normal":
            logger.warning("Cuda graph is disabled because deepep_mode=`normal`")
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
                ),
            )
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )

    if a2a_backend == "mscclpp" and (
        cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap
    ):
        raise ValueError(
            "MSCCL++ MoE does not support TBO/SBO overlap. Disable "
            "--enable-two-batch-overlap and --enable-single-batch-overlap "
            "when using --moe-a2a-backend mscclpp."
        )
    if a2a_backend == "mscclpp" and cfg.enforce_shared_experts_fusion:
        raise ValueError(
            "MSCCL++ MoE does not support fused shared experts. Remove "
            "--enforce-shared-experts-fusion when using --moe-a2a-backend mscclpp."
        )
    # Skipped DP gathers leave stale per-rank counts, so buffers diverge (#30242).
    if (
        a2a_backend == "mscclpp"
        and attn_dp_enabled_of(cfg)
        and envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
    ):
        raise ValueError(
            "MSCCL++ MoE with DP attention requires the scheduler DP all-gather. "
            "Unset SGLANG_SCHEDULER_SKIP_ALL_GATHER when using "
            "--moe-a2a-backend mscclpp."
        )
    if a2a_backend == "mscclpp":
        validate_mscclpp_model(server_args)
        # Pair auto with the layout's runner; initialize_moe_config still
        # rejects unsupported combinations.
        view = resolved_view(server_args)
        layout_runner = {
            "expert_major": "triton",
            "rank_major": "flashinfer_cutlass",
        }.get(view.mscclpp_ep_layout)
        if view.moe_runner_backend == "auto" and layout_runner is not None:
            declare_resolution(
                server_args, "_handle_a2a_moe", moe_runner_backend=layout_runner
            )
            logger.info(
                f"MSCCL++ MoE: resolved --moe-runner-backend auto -> {layout_runner} "
                f"for --mscclpp-ep-layout {view.mscclpp_ep_layout}."
            )

    if a2a_backend == "deepep_v2":
        validate_deepep_v2_model_architecture(server_args)
        # ElasticBuffer requires CUMEM, but not NVLS or its preallocation.
        os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
        # Respect model-level runner declarations before resolving auto.
        resolved_runner = resolved_view(server_args).moe_runner_backend
        if resolved_runner == "auto":
            declare_resolution(
                server_args, "_handle_a2a_moe", moe_runner_backend="deep_gemm"
            )
            logger.warning(
                "DeepEP v2 MoE: resolved --moe-runner-backend auto -> deep_gemm."
            )
        elif resolved_runner != "deep_gemm":
            raise ValueError(
                "DeepEP v2 MoE currently supports only "
                f"--moe-runner-backend deep_gemm. Got {resolved_runner!r}. "
                "Add a runner adapter before enabling DeepEP v2 with other "
                "MoE runners."
            )
        if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
            raise ValueError(
                "DeepEP v2 MoE has not implemented the TBO/SBO overlap hooks yet. "
                "Disable --enable-two-batch-overlap and "
                "--enable-single-batch-overlap when using --moe-a2a-backend deepep_v2."
            )
        if cfg.enforce_shared_experts_fusion:
            raise ValueError(
                "DeepEP v2 MoE has not validated fused shared experts yet. "
                "Remove --enforce-shared-experts-fusion when using "
                "--moe-a2a-backend deepep_v2."
            )
        if cfg.deepep_v2_mode == "direct" and cfg.nnodes > 1:
            # Nodes of one NVLink rack (e.g. NVL72) share an NVLink domain, which
            # cannot be told from here; other topologies need hybrid mode.
            logger.warning(
                "--deepep-v2-mode direct is NVLink-only: all %d nodes must share "
                "one NVLink domain, otherwise pass --deepep-v2-mode hybrid.",
                cfg.nnodes,
            )
        # Host receive counts require an eager break between captured segments.
        if not _deepep_v2_prefill_graph_enabled(
            cfg, model_config_of(server_args).hf_config
        ):
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
                ),
            )
        logger.warning(
            f"DeepEP v2 MoE is enabled. The expert parallel size is adjusted to be the same as the tensor parallel size[{cfg.tp_size}]."
        )
        logger.warning(
            "DeepEP v2 MoE is using deepep_v2_mode=%s. This controls "
            "ElasticBuffer direct/hybrid mode and is independent from "
            "--deepep-mode normal/low_latency. DeepEP v2 MoE enables the "
            "decode CUDA graph on the masked decode path (any comm mode) "
            "and disables shared expert fusion. "
            "SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK is a "
            "per-rank communication buffer capacity, not a model limit; "
            "increase it for large prefill/chunked-prefill workloads.",
            cfg.deepep_v2_mode,
        )

    # The resolving view, not the field: `_a2a_backend_overrides` may have
    # moved this already (waterfill forces `deepep`).
    a2a_now = resolved_view(server_args).moe_a2a_backend

    if a2a_now == "flashinfer_nvlink_one_sided":
        view = resolved_view(server_args)
        architectures = model_config_of(server_args).hf_config.architectures
        architecture = architectures[0] if architectures else None
        assert _flashinfer_a2a_topology_is_supported(
            architecture=architecture,
            tp_size=cfg.tp_size,
            ep_size=view.ep_size,
            attn_dp_size=cfg.attn_dp_size,
            attn_dp_enabled=attn_dp_enabled_of(cfg),
            attn_cp_size=view.attn_cp_size,
            enable_layernorm_sp=view.enable_layernorm_sp,
        ), (
            "Flashinfer MoE A2A requires DP attention (--attn-dp-size > 1) "
            "without attention CP, except for Muse Spark TP4/EP4 or TP8/EP8 "
            "prefill sequence parallelism."
        )
        if cfg.deepep_mode != "auto":
            logger.warning("--deepep-mode is ignored for Flashinfer MoE A2A")
        use_cutedsl_w4a16 = (
            resolved_view(server_args).moe_runner_backend == "flashinfer_cutedsl"
            and envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
        )
        if use_cutedsl_w4a16 and envs.SGLANG_MOE_NVFP4_DISPATCH.get():
            raise ValueError(
                "CuTe DSL NVFP4 W4A16 requires BF16 FlashInfer MoE "
                "dispatch; unset SGLANG_MOE_NVFP4_DISPATCH."
            )
        if cfg.flashinfer_a2a_dispatch_type is None:
            if (
                not use_cutedsl_w4a16
                and not envs.SGLANG_MOE_NVFP4_DISPATCH.is_set()
                and (
                    resolved_view(server_args).quantization == "modelopt_fp4"
                    or model_config_of(server_args).nvfp4_moe_meta is not None
                )
            ):
                envs.SGLANG_MOE_NVFP4_DISPATCH.set(True)
                logger.warning(
                    "SGLANG_MOE_NVFP4_DISPATCH is set to True for Flashinfer MoE A2A"
                )
        else:
            if resolved_view(server_args).moe_runner_backend == "flashinfer_trtllm":
                declare_resolution(
                    server_args,
                    "_handle_a2a_moe",
                    moe_runner_backend="flashinfer_trtllm_routed",
                )
                logger.warning(
                    "Flashinfer MoE A2A is enabled with flashinfer_trtllm. "
                    "Using flashinfer_trtllm_routed because A2A dispatch "
                    "provides top-k ids and weights."
                )
            if use_cutedsl_w4a16 and cfg.flashinfer_a2a_dispatch_type in (
                "auto",
                "nvfp4",
            ):
                raise ValueError(
                    "CuTe DSL NVFP4 W4A16 requires --flashinfer-a2a-dispatch-type bf16."
                )
            handle_flashinfer_a2a_dispatch_type(server_args)
        assert resolved_view(server_args).moe_runner_backend in [
            "flashinfer_cutlass",
            "flashinfer_cutedsl",
            "flashinfer_trtllm",
            "flashinfer_trtllm_routed",
            "deep_gemm",
        ], (
            "FlashInfer MoE A2A is supported with flashinfer_cutlass, "
            "flashinfer_cutedsl, flashinfer_trtllm, "
            "flashinfer_trtllm_routed, or deep_gemm."
        )

    if a2a_backend == "mori":
        is_epv2 = _resolve_mori_ep_v2(server_args)
        if cfg.deepep_mode == "auto":
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                deepep_mode="normal",
            )
            logger.warning("auto set deepep_mode=`normal` for MORI EP")
        elif is_epv2 and cfg.deepep_mode == "low_latency":
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                deepep_mode="normal",
            )
            logger.warning(
                "MORI EPv2 has no separate low-latency kernel; "
                "using deepep_mode=`normal` for deepep_mode=`low_latency`"
            )

        # Check chunked prefill for mori
        # Skip validation if chunked prefill is disabled (i.e., size <= 0).
        # Skip validation if disaggregation mode is decode.
        if cfg.chunked_prefill_size > 0 and cfg.disaggregation_mode != "decode":
            assert (
                required_mori_dispatch_tokens_per_rank(server_args)
            ) <= envs.SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get(), (
                "SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK (default 4096) "
                "must be >= the per-rank MoRI dispatch tokens "
                "(chunked_prefill_size by default)"
            )

    if a2a_backend == "pplx":
        if cfg.deepep_mode == "normal":
            raise ValueError(
                "moe_a2a_backend='pplx' only supports low-latency mode; "
                "set --deepep-mode to 'low_latency' or 'auto'."
            )
        if cfg.deepep_mode == "auto":
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                deepep_mode="low_latency",
            )
            logger.warning("auto set deepep_mode=`low_latency` for PPLX EP")
        # pplx-kernels' AllToAll needs numDPGroups (== attn_dp_size) > 1;
        # without DP attention numDPGroups == 1 and construction fails deep in
        # the kernel. This also implies ep_size >= 2.
        assert cfg.attn_dp_size >= 2, (
            "moe_a2a_backend='pplx' requires attention DP with at least 2 "
            "groups (--attn-dp-size >= 2)."
        )
        # pplx runs the masked DeepGEMM expert path (sm_90a): reject other
        # runners and resolve auto -> deep_gemm. Unquantized bf16 pplx needs
        # an explicit deep_gemm backend, otherwise the expert layer falls
        # through to the deprecated masked path and asserts at runtime.
        assert resolved_view(server_args).moe_runner_backend in ("deep_gemm", "auto"), (
            "moe_a2a_backend='pplx' is only supported with --moe-runner-backend "
            "deep_gemm (or auto)."
        )
        if cfg.moe_runner_backend == "auto":
            declare_resolution(
                server_args,
                "_handle_a2a_moe",
                moe_runner_backend="deep_gemm",
            )
            logger.warning("auto set moe_runner_backend=`deep_gemm` for PPLX EP")

        # Check per-rank dispatch tokens for pplx
        # Skip validation if chunked prefill is disabled (i.e., size <= 0)
        # Skip validation if disaggregation mode is decode
        if cfg.chunked_prefill_size > 0 and cfg.disaggregation_mode != "decode":
            assert (
                required_pplx_dispatch_tokens_per_rank(server_args)
            ) <= envs.SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get(), (
                "SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK (default 128) "
                "must be >= the per-rank pplx dispatch tokens "
                "(chunked_prefill_size, or the decode cuda-graph batch size)"
            )

    if (
        a2a_backend == "mlu"
        and cfg.deepep_mode != "normal"
        and cfg.disaggregation_mode != "prefill"
        and cfg.max_running_requests is None
    ):
        # CNCLEP buffers are fixed before KV sizing. Bound eager decode too.
        max_requests = cfg.cuda_graph_config.decode.max_bs * cfg.attn_dp_size
        declare_resolution(
            server_args, "_handle_a2a_moe", max_running_requests=max_requests
        )
        logger.info(
            "Defaulting --max-running-requests to %d for MLU CNCLEP decode.",
            max_requests,
        )


def validate_deepep_v2_speculative_draft(server_args: Any) -> None:
    """Reject DeepEP v2 drafts except Ergo's validated dense DSpark draft."""
    view = resolved_view(server_args)
    draft_backend = view.speculative_moe_a2a_backend
    if draft_backend is None and view.speculative_algorithm:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        algorithm = SpeculativeAlgorithm.from_string(view.speculative_algorithm)
        if not algorithm.is_ngram():
            draft_backend = view.moe_a2a_backend
    if draft_backend == "deepep_v2":
        arch = model_config_of(server_args).hf_config.architectures
        if view.speculative_algorithm == "DSPARK" and arch == ["ErgoForCausalLM"]:
            from sglang.srt.hf_transformers import get_config

            d = get_config(
                view.speculative_draft_model_path,
                trust_remote_code=view.trust_remote_code,
                revision=view.speculative_draft_model_revision,
            )
            ef = ("num_experts", "num_local_experts", "n_routed_experts")
            if (
                getattr(d, "architectures", None) == ["DSparkDraftModel"]
                and getattr(d, "model_type", None) == "qwen3"
                and not any(getattr(d, f, 0) for f in ef)
            ):
                return
        raise ValueError(
            "DeepEP v2 MoE is not validated as a speculative draft backend. "
            "Select another --speculative-moe-a2a-backend."
        )


def resolve_ascend_ops_speculative_draft(view: Any) -> dict:
    """Keep the Ascend Ops target and speculative backends consistent."""
    if view.moe_a2a_backend == "ascend_ops":
        if view.speculative_moe_a2a_backend != "ascend_ops":
            logger.info(
                "The main MoE backend is ascend_ops; setting the speculative "
                "draft MoE backend to ascend_ops."
            )
        return {"speculative_moe_a2a_backend": "ascend_ops"}

    assert view.speculative_moe_a2a_backend != "ascend_ops", (
        "The speculative draft MoE backend cannot be ascend_ops when the main "
        f"MoE backend is {view.moe_a2a_backend!r}."
    )
    return {}


def _deepep_v2_prefill_graph_enabled(cfg: Any, hf_config: Any) -> bool:
    cg_config = cfg.cuda_graph_config
    return (
        cg_config is not None
        and cg_config.prefill.backend == Backend.BREAKABLE
        and model_deepep_v2_prefill_dispatch_breaks_graph(hf_config)
    )


def _prefill_graph_dispatch_tokens(
    view: Any, model_config: Any, prefill_cfg: Any
) -> int:
    """Largest prefill graph bucket that survives cuda_graph_setup's pool/context filter."""
    max_capture_tokens: int | None = None
    context_length = getattr(model_config, "context_len", None) or view.context_length
    if (
        view.max_running_requests is not None
        and context_length is not None
        and context_length > 0
    ):
        max_capture_requests = max(1, view.max_running_requests // view.attn_dp_size)
        max_capture_tokens = max_capture_requests * context_length
    if prefill_cfg.bs is not None:
        if max_capture_tokens is not None:
            return max(
                (n for n in prefill_cfg.bs if n <= max_capture_tokens),
                default=0,
            )
        return max(prefill_cfg.bs, default=0)
    max_bs = prefill_cfg.max_bs or 0
    if max_capture_tokens is not None:
        return min(max_bs, max_capture_tokens)
    return max_bs


def required_deepep_v2_prefill_tokens_per_rank(server_args: Any) -> int:
    """Largest prefill dispatch on one rank, after topology and model sharding."""
    view = resolved_view(server_args)
    model_config = model_config_of(server_args)
    hf_config = model_config.hf_config
    ceiling = max_prefill_buffer_tokens(server_args) or (view.max_prefill_tokens or 0)
    if _deepep_v2_prefill_graph_enabled(view, hf_config):
        prefill_graph_tokens = _prefill_graph_dispatch_tokens(
            view, model_config, view.cuda_graph_config.prefill
        )
        ceiling = max(ceiling, prefill_graph_tokens)
    # A per-DP chunk is scattered across tp_size // attn_dp_size ranks before
    # dispatch, so that is the per-EP-rank divisor (pure TP scatters across all).
    scatter_ranks = max(1, view.tp_size // view.attn_dp_size)
    return model_deepep_v2_prefill_dispatch_tokens(
        hf_config=hf_config,
        cfg=view,
        ceiling=ceiling,
        default_tokens=-(-ceiling // scatter_ranks),
    )


def _decode_graph_dispatch_tokens_per_rank(server_args: Any) -> tuple[int, int]:
    """(requests, tokens per request) of the largest decode/verify CUDA graph on
    one DP rank; (0, 1) when this instance captures no decode graph."""
    view = resolved_view(server_args)
    cg_config = view.cuda_graph_config
    if (
        view.disaggregation_mode == "prefill"
        or cg_config is None
        or cg_config.decode.backend == Backend.DISABLED
    ):
        return 0, 1
    graph_bs = (
        max(cg_config.decode.bs)
        if cg_config.decode.bs
        else (cg_config.decode.max_bs or 0)
    )
    if view.max_running_requests is not None:
        per_rank_pool_bs = max(1, view.max_running_requests // view.attn_dp_size)
        graph_bs = min(graph_bs, per_rank_pool_bs)
    tokens_per_req = (
        max_speculative_num_draft_tokens(server_args) or 1
        if view.speculative_algorithm
        else 1
    )
    return graph_bs, tokens_per_req


def validate_deepep_v2_dispatch_token_budget(server_args: Any) -> None:
    """Check the configured prefill and decode-graph buffer bounds."""
    view = resolved_view(server_args)
    if view.moe_a2a_backend != "deepep_v2":
        return

    capacity = envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
    if view.disaggregation_mode != "decode":
        prefill_tokens = required_deepep_v2_prefill_tokens_per_rank(server_args)
        if prefill_tokens > capacity:
            raise ValueError(
                "DeepEP v2 per-rank prefill budget exceeds "
                "SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"required={prefill_tokens}, capacity={capacity}. Raise the "
                "environment value or lower --chunked-prefill-size/"
                "--max-prefill-tokens/--cuda-graph-max-bs-prefill."
            )

    graph_bs, tokens_per_req = _decode_graph_dispatch_tokens_per_rank(server_args)
    graph_tokens = graph_bs * tokens_per_req
    if graph_tokens > capacity:
        raise ValueError(
            "DeepEP v2 per-rank decode CUDA graph exceeds "
            "SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK: "
            f"required={graph_tokens}, capacity={capacity} "
            f"(requests={graph_bs}, tokens/request={tokens_per_req}). Raise "
            "the environment value or lower --cuda-graph-max-bs-decode."
        )


def validate_deepep_v2_model_architecture(server_args: Any) -> None:
    """Allow DeepEP v2 only for registered model architectures."""

    if (
        parse_connector_type(resolved_view(server_args).model_path)
        == ConnectorType.INSTANCE
    ):
        raise ValueError(
            "DeepEP v2 MoE cannot validate a model loaded through an instance "
            "connector. Load it from a model path or use "
            "--moe-a2a-backend deepep."
        )

    hf_config = model_config_of(server_args).hf_config
    if not model_supports_deepep_v2(hf_config):
        architectures = getattr(hf_config, "architectures", None) or []
        architecture = architectures[0] if architectures else None
        raise ValueError(
            f"DeepEP v2 MoE is not validated for {architecture!r}. The model "
            "package must register its architecture with "
            "register_deepep_v2_model, because its combine and post-expert "
            "reduction semantics must be validated first."
        )


def validate_mlu_cnclep_prefill(server_args: Any) -> None:
    view = resolving_view(server_args)
    if (
        view.moe_a2a_backend == "mlu"
        and view.deepep_mode == "low_latency"
        and view.disaggregation_mode != "decode"
        and (view.chunked_prefill_size or 0) <= 0
    ):
        raise ValueError(
            "MLU CNCLEP prefill requires --chunked-prefill-size > 0 "
            "to size its fixed buffers. Enable chunked prefill or "
            "use --deepep-mode auto."
        )


def handle_flashinfer_rdma(server_args: Any) -> None:
    """Resolve the SM120 RDMA backend's supported compute and capture paths."""
    cfg = resolved_view(server_args)
    architectures = model_config_of(server_args).hf_config.architectures or []
    supported = {
        "Glm4MoeForCausalLM",
        "GlmMoeDsaForCausalLM",
        "Glm5NextForConditionalGeneration",
    }
    if not architectures or architectures[0] not in supported:
        raise ValueError(
            "flashinfer_rdma currently supports GLM MoE models with ModelOpt NVFP4 experts."
        )
    if (
        cfg.tp_size < 2
        or cfg.attn_dp_size != cfg.tp_size
        or not attn_dp_enabled_of(cfg)
        or cfg.attn_cp_size != 1
        or cfg.dcp_size != 1
        or cfg.moe_dp_size != 1
        or cfg.pp_size != 1
        or cfg.dwdp_size != 1
    ):
        raise ValueError(
            "flashinfer_rdma requires TP=attention DP=EP with at least two ranks, "
            "with PP1, CP1, DCP1, MoE-DP1 and DWDP1."
        )
    for name in (
        "enable_two_batch_overlap",
        "enable_single_batch_overlap",
        "enable_eplb",
        "enable_layernorm_sp",
        "enable_paged_experts",
    ):
        if getattr(cfg, name):
            raise ValueError(
                f"flashinfer_rdma does not support --{name.replace('_', '-')}."
            )
    # A static permutation of the experts keeps slot p on rank p // local experts,
    # which is all the dispatcher relies on, so --init-expert-location is allowed.
    if cfg.ep_num_redundant_experts or cfg.ep_dispatch_algorithm not in (
        None,
        "static",
    ):
        raise ValueError(
            "flashinfer_rdma requires non-redundant, statically placed experts."
        )
    if cfg.elastic_ep_backend is not None:
        raise ValueError("flashinfer_rdma does not support elastic expert parallelism.")
    if cfg.moe_runner_backend not in ("auto", "flashinfer_cutlass"):
        raise ValueError("flashinfer_rdma requires flashinfer_cutlass.")
    if cfg.speculative_algorithm and cfg.speculative_moe_a2a_backend not in (
        None,
        "none",
    ):
        raise ValueError("flashinfer_rdma requires --speculative-moe-a2a-backend none.")
    if cfg.flashinfer_rdma_max_tokens_per_rank <= 0:
        raise ValueError("--flashinfer-rdma-max-tokens-per-rank must be positive.")
    declare_resolution(
        server_args,
        "_handle_a2a_moe",
        moe_runner_backend=(
            "flashinfer_cutlass"
            if cfg.moe_runner_backend == "auto"
            else cfg.moe_runner_backend
        ),
        disable_overlap_schedule=True,
        speculative_moe_a2a_backend=(
            "none" if cfg.speculative_algorithm else cfg.speculative_moe_a2a_backend
        ),
        cuda_graph_config=with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        ),
    )


def _required_flashinfer_a2a_dispatch_tokens_per_rank(server_args: Any) -> int:
    """Largest token count one DP rank dispatches through FlashInfer A2A in one
    forward: eager prefill chunks, prefill CUDA graphs, and decode/verify graphs.
    """
    view = resolved_view(server_args)
    tokens = 0
    cg_config = view.cuda_graph_config
    if view.disaggregation_mode != "decode":
        tokens = max_prefill_buffer_tokens(server_args)
        if cg_config is not None and cg_config.prefill.backend != Backend.DISABLED:
            tokens = max(tokens, cg_config.prefill.max_bs or 0)
    graph_bs, tokens_per_req = _decode_graph_dispatch_tokens_per_rank(server_args)
    return max(tokens, graph_bs * tokens_per_req)


def validate_flashinfer_a2a_token_budget(server_args: Any) -> None:
    """Fail fast if the per-rank FlashInfer A2A workspace cannot hold the
    largest forward; at runtime the dispatcher asserts on the first such batch."""
    view = resolved_view(server_args)
    if view.moe_a2a_backend == "flashinfer_rdma":
        if view.enable_layernorm_sp:
            raise ValueError(
                "flashinfer_rdma does not support layernorm sequence parallelism."
            )
        if view.cuda_graph_config.decode.backend == Backend.BREAKABLE:
            raise ValueError(
                "flashinfer_rdma requires full or disabled decode CUDA graphs."
            )
        capacity = view.flashinfer_rdma_max_tokens_per_rank
        tokens_per_req = (
            max_speculative_num_draft_tokens(server_args) or 1
            if view.speculative_algorithm
            else 1
        )
        if capacity < tokens_per_req:
            raise ValueError(
                "FlashInfer RDMA capacity cannot hold one request's verification tokens."
            )
        if server_args.max_running_requests is None:
            # Bound eager admission and graph capture, preserving any lower
            # default already chosen by speculative decoding.
            limit = (capacity // tokens_per_req) * view.attn_dp_size
            declare_resolution(
                server_args,
                "validate_flashinfer_a2a_token_budget",
                max_running_requests=min(view.max_running_requests or limit, limit),
            )
            view = resolved_view(server_args)
        per_rank_requests = max(1, view.max_running_requests // view.attn_dp_size)
        graph_requests, _ = _decode_graph_dispatch_tokens_per_rank(server_args)
        required = max(per_rank_requests, graph_requests) * tokens_per_req
        if required > capacity:
            raise ValueError(
                f"FlashInfer RDMA decode/verify requires {required} tokens per rank, "
                f"but capacity is {capacity}. Set --flashinfer-rdma-max-tokens-per-rank "
                f"to at least {required}, or reduce --max-running-requests and the decode graph batch size."
            )
        return
    if view.moe_a2a_backend != "flashinfer_nvlink_one_sided":
        return
    if view.disaggregation_mode != "decode" and view.chunked_prefill_size <= 0:
        raise ValueError(
            "FlashInfer MoE A2A requires chunked prefill: eager prefill "
            "dispatches the whole per-rank extend batch through a fixed-size "
            "workspace, so --chunked-prefill-size must be > 0."
        )

    required = _required_flashinfer_a2a_dispatch_tokens_per_rank(server_args)
    capacity = flashinfer_a2a_max_dispatch_tokens_per_rank(
        max_prefill_buffer_tokens(server_args)
    )
    if required > capacity:
        raise ValueError(
            "FlashInfer MoE A2A per-rank token budget exceeds its workspace: "
            f"required={required} tokens per rank (prefill chunk, prefill "
            f"graph, or decode/verify graph), capacity={capacity}. Set "
            f"SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK>={required}, "
            "or unset it to size from --chunked-prefill-size, or lower "
            "--chunked-prefill-size / the CUDA graph max batch sizes."
        )


def _resolve_mori_ep_v2(server_args: Any) -> bool:
    """Whether to use MORI EPv2.

    Unset prefers EPv2 and falls back to EPv1 where it is unsupported; an explicit
    true keeps EPv2 regardless, and false selects EPv1.
    """
    if not envs.SGLANG_MORI_EP_V2.get():
        return False

    reason = _mori_epv2_unsupported_reason(server_args)
    if reason is None:
        return True
    if envs.SGLANG_MORI_EP_V2.is_set():
        logger.warning(
            "SGLANG_MORI_EP_V2=true is set explicitly, so MORI EPv2 is used even "
            "though it does not support %s.",
            reason,
        )
        return True

    logger.warning(
        "MORI EPv2 does not support %s; falling back to MORI EPv1. "
        "Set SGLANG_MORI_EP_V2=true to force EPv2, or false to select EPv1.",
        reason,
    )
    # Worker processes inherit the env, so every reader agrees on EPv1.
    envs.SGLANG_MORI_EP_V2.set(False)
    return False


def _mori_epv2_unsupported_reason(server_args: Any) -> str | None:
    # The dispatcher falls back from unsupported dispatch/combine dtypes once it
    # knows the weight dtype.
    import torch

    from sglang.srt.configs.model_config import is_deepseek_v4

    cfg = resolved_view(server_args)
    # gfx1250 forms its LSA team from the UALink vPOD, which can span hosts and is
    # only known once cco is up, so init_mori_epv2_op checks that EP fits in it.
    if cfg.tp_size > 8 and not is_gfx1250_supported():
        return f"ep_size={cfg.tp_size} across hosts (EPv2 is validated within one host)"
    if not use_aiter():
        return "SGLANG_USE_AITER=0 (EPv2 experts run on the aiter MoE runner)"
    if get_bool_env_var("MORI_ENABLE_SDMA", "false"):
        return "MORI_ENABLE_SDMA=1 (SDMA is EPv1-only)"
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return "a model loaded through an instance connector (cannot validate it)"
    model_config = model_config_of(server_args)
    if model_config.dtype != torch.bfloat16:
        return f"dtype={model_config.dtype} (EPv2 requires bfloat16)"
    if not is_deepseek_v4(model_config.hf_config):
        architecture = (model_config.hf_config.architectures or [None])[0]
        return f"{architecture} (EPv2 is validated on DeepSeek-V4 only)"
    return None


def required_mori_dispatch_tokens_per_rank(server_args: Any) -> int:
    """Max tokens a single rank dispatches through MoRI in one forward."""
    cfg = resolving_view(server_args)
    return cfg.chunked_prefill_size


def required_pplx_dispatch_tokens_per_rank(server_args: Any) -> int:
    """Max tokens a single rank dispatches through pplx in one forward."""
    cfg = resolving_view(server_args)
    required = cfg.chunked_prefill_size
    if cfg.cuda_graph_max_bs_decode is not None:
        required = max(required, cfg.cuda_graph_max_bs_decode)
    return required
