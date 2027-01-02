# SPDX-License-Identifier: Apache-2.0
"""Ordered configuration resolution, called by ``ServerArgs.resolve_once``."""

from __future__ import annotations

from typing import Any

from sglang.srt.arg_groups.arg_utils import record_fields
from sglang.srt.arg_groups.kv_shard_hook import handle_kv_cache_sharding
from sglang.srt.arg_groups.memory_hook import finalize_prefill_token_budget
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import (
    _page_size_default,
    _pipeline_parallel_overlap_disable,
    _sampling_backend_default,
    _shortest_prefill_age_cap_default,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.arg_groups.resolution_hooks import run_hook
from sglang.srt.environ import validate_env_values


def run_resolution_pipeline(server_args: Any) -> None:
    """Resolve and validate server arguments in dependency order.

    Keep model-independent validation before the dummy-model return. Call steps
    through ``run_hook`` so plugins can replace them without changing their order.
    """

    from sglang.srt.kernel_plugins.nvidia.kimi_k31_gb_runtime_optimization import (
        apply_k31_gb_runtime_optimization,
    )

    validate_env_values()

    # Before any step reads the environment; spawned processes inherit it.
    apply_k31_gb_runtime_optimization()

    # What the caller asked for, before any handler runs; this plus the
    # stash is the resolution result the projection reads.
    server_args._raw_input = {
        field.name: getattr(server_args, field.name)
        for field in record_fields(type(server_args))
    }

    # Preserve launcher-stage declarations made before Engine starts. They are
    # part of the same resolution result as the declarations accumulated below.
    server_args._resolved_overrides = list(
        getattr(server_args, "_resolved_overrides", ())
    )

    cfg = resolving_view(server_args)
    if cfg.max_prefill_tokens is None:
        declare_resolution(
            server_args, "prefill_token_default", max_prefill_tokens=16384
        )

    from sglang.srt.arg_groups.validation_hook import validate_removed_options

    run_hook(validate_removed_options, server_args)

    from sglang.srt.arg_groups.mega_moe_hook import handle_mega_moe

    run_hook(handle_mega_moe, server_args)

    from sglang.srt.arg_groups.validation_hook import (
        validate_rust_server_unsupported_args,
    )

    # Early, on the arguments as given: before the handlers below derive
    # others from them (e.g. `--lora-paths` turning on `enable_lora`).
    run_hook(validate_rust_server_unsupported_args, server_args)
    from sglang.srt.arg_groups.serving_hook import (
        handle_admin_api_key_env,
        handle_asr_validation,
        handle_crash_dump_env,
        handle_debug_utils,
        handle_environment_variables,
        handle_grammar_backend,
        handle_grpc_args,
        handle_load_balance_method,
        handle_media_url_security,
        handle_missing_default_values,
        handle_multimodal,
        handle_other_validations,
        handle_return_hidden_states_mode,
        handle_ssl_validation,
        handle_tokenizer_batching,
        handle_watermark_config,
    )

    # Before any hook reads admin_api_key (the gRPC check in handle_grpc_args).
    run_hook(handle_admin_api_key_env, server_args)
    run_hook(handle_return_hidden_states_mode, server_args)
    run_hook(handle_media_url_security, server_args)
    run_hook(handle_watermark_config, server_args)
    from sglang.srt.arg_groups.hicache_hook import (
        handle_hicache,
        handle_hicache_ratio_default,
    )

    run_hook(handle_hicache_ratio_default, server_args)
    from sglang.srt.arg_groups.memory_hook import handle_offload_compatibility

    run_hook(handle_offload_compatibility, server_args)
    from sglang.srt.arg_groups.validation_hook import (
        default_unset_prefill_decode_interval,
        handle_aux_hidden_state_capture,
        validate_experimental_sgl_marlin,
        validate_metrics_server_port,
        validate_prefill_decode_interval,
        validate_response_store,
        validate_sampling_mask_max_tokens,
        validate_uocr_document_config,
    )

    run_hook(validate_prefill_decode_interval, server_args)
    run_hook(validate_response_store, server_args)
    run_hook(validate_uocr_document_config, server_args)
    run_hook(validate_sampling_mask_max_tokens, server_args)
    run_hook(validate_metrics_server_port, server_args)
    # Before any reader of speculative_algorithm: the flag may reset it.
    run_hook(handle_aux_hidden_state_capture, server_args)

    # Reject an explicitly enabled but incompatible hardware runtime before
    # model path resolution, downloads, or the dummy-model short circuit.
    from sglang.srt.arg_groups.parallel_hook import validate_prefill_cp_platform
    from sglang.srt.arg_groups.platform_hook import (
        handle_hardware_runtime_validation,
    )

    run_hook(validate_prefill_cp_platform, server_args)
    run_hook(handle_hardware_runtime_validation, server_args)
    # Model-independent: reads only the schedule, pipeline and dLLM flags.
    run_post_process_pass(server_args, _shortest_prefill_age_cap_default)
    if cfg.model_path.lower() in ["none", "dummy"]:
        from sglang.srt.arg_groups.boundary_reduction import resolve_boundary_reduction

        run_post_process_pass(server_args, resolve_boundary_reduction)
        finalize_prefill_token_budget(server_args)
        return

    from sglang.srt.arg_groups.model_path_hook import (
        handle_load_format,
        handle_model_source_paths,
    )

    run_hook(handle_model_source_paths, server_args)

    run_hook(handle_multimodal, server_args)
    run_hook(handle_ssl_validation, server_args)
    run_hook(handle_asr_validation, server_args)

    run_hook(handle_grpc_args, server_args)

    run_hook(handle_missing_default_values, server_args)

    # expert_pack may replace a raw GGUF input with its generated local
    # model metadata before any model-specific handler calls model_config_of.
    # It also establishes eager-only invariants before CUDA graph parsing.
    from sglang.srt.arg_groups.expert_pack_hook import handle_expert_pack

    run_hook(handle_expert_pack, server_args)

    # Validate PD disaggregation flags before CUDA graph config.
    from sglang.srt.arg_groups.pd_disaggregation_hook import (
        handle_encoder_disaggregation,
        handle_pd_disaggregation,
    )

    run_hook(handle_pd_disaggregation, server_args)

    # LoRA v2 picks its MoE runner before any handler consumes "auto".
    from sglang.srt.arg_groups.lora_hook import resolve_lora_moe_runner_backend

    run_post_process_pass(server_args, resolve_lora_moe_runner_backend)

    # Resolve checkpoint/hardware defaults after explicit quantization opt-outs,
    # but before GPU memory sizing and the generic backend defaults consume them.
    from sglang.srt.arg_groups.muse_spark_hook import apply_muse_spark_env_defaults

    apply_muse_spark_env_defaults(server_args)

    from sglang.srt.arg_groups.nemotron_shortcut_hook import (
        apply_nemotron_shortcut_launch_defaults,
    )

    apply_nemotron_shortcut_launch_defaults(server_args)

    from sglang.srt.arg_groups.kv_cache_hook import (
        handle_cache_compatibility,
        handle_indexer_kv_cache_compatibility,
        handle_int8_kv_cache_compatibility,
        handle_kv4_compatibility,
        handle_mxfp8_kv_cache_compatibility,
        handle_nvfp4_prefill_kv_dequant_dtype,
        handle_page_major_kv_layout,
        handle_platform_kv_cache_dtype_compatibility,
        handle_prefill_only_disable_kv_cache,
        handle_unified_memory_pool,
        validate_prefill_only_disable_kv_cache_args,
    )
    from sglang.srt.arg_groups.parallel_hook import (
        handle_context_parallelism,
        handle_data_parallelism,
        handle_decode_context_parallelism,
        handle_dense_dwdp,
        handle_dwdp,
        handle_elastic_ep,
        handle_eplb_and_dispatch,
        handle_expert_distribution_metrics,
        handle_lm_head_vp,
        handle_shared_experts_dwdp,
        handle_shared_experts_tp,
    )

    run_hook(validate_prefill_only_disable_kv_cache_args, server_args)
    run_hook(handle_decode_context_parallelism, server_args)

    # Model-arch prefill CUDA-graph default must land before cuda-graph
    # resolution (the declarative registry materializes too late to affect
    # it). Inkling opts into full-graph prefill capture here.
    from sglang.srt.arg_groups.cuda_graph_hook import (
        apply_inkling_prefill_cuda_graph_default,
        apply_muse_glimmer_prefill_cuda_graph_max_bs_default,
        apply_prefill_cp_cuda_graph_default,
        apply_unlimited_ocr_v2_cuda_graph_default,
        disable_prefill_cuda_graph_for_deepseek_trtllm_mla,
        finalize_cuda_graph_prefill_max_context,
        handle_cuda_graph_config,
        handle_cuda_graph_persistence,
        validate_cuda_graph_persistence,
    )

    run_hook(handle_cuda_graph_persistence, server_args)
    run_hook(apply_inkling_prefill_cuda_graph_default, server_args)
    run_hook(apply_muse_glimmer_prefill_cuda_graph_max_bs_default, server_args)
    run_hook(apply_unlimited_ocr_v2_cuda_graph_default, server_args)

    # must run before _handle_cuda_graph_config and _handle_data_parallelism
    run_hook(handle_dwdp, server_args)

    run_hook(handle_cuda_graph_config, server_args)

    from sglang.srt.arg_groups.platform_hook import (
        handle_amd_specifics,
        handle_cpu_backends,
        handle_hpu_backends,
        handle_mlu_backends,
        handle_mps_backends,
        handle_nccl_pre_warm,
        handle_npu_backends,
        handle_platform_defaults,
        handle_sail_backends,
        handle_symm_mem_device_support,
        handle_xpu_backends,
    )

    run_hook(handle_hpu_backends, server_args)
    run_hook(handle_cpu_backends, server_args)
    run_hook(handle_npu_backends, server_args)
    run_hook(handle_mps_backends, server_args)
    run_hook(handle_xpu_backends, server_args)
    run_hook(handle_sail_backends, server_args)
    # Must precede handle_gpu_memory_settings: its symm-mem prealloc default
    # keys off enable_symm_mem.
    run_hook(handle_symm_mem_device_support, server_args)

    run_hook(handle_mlu_backends, server_args)
    run_hook(handle_platform_defaults, server_args)

    from sglang.srt.arg_groups.memory_hook import (
        handle_gpu_memory_settings,
        handle_mem_fraction_static,
    )

    run_hook(handle_gpu_memory_settings, server_args)

    from sglang.srt.arg_groups.model_hook import (
        handle_model_capability_adjustments,
        handle_model_specific_adjustments,
    )

    run_hook(handle_model_specific_adjustments, server_args)

    from sglang.srt.kernel_plugins.megakernel import (
        select_oot_megakernel,
        validate_oot_megakernel,
    )

    run_hook(select_oot_megakernel, server_args)
    run_hook(default_unset_prefill_decode_interval, server_args)
    # After the model overrides: Qwen4-Exp declares the PLE offload default there.
    run_hook(handle_offload_compatibility, server_args)

    run_post_process_pass(server_args, _sampling_backend_default)
    # Must run before _handle_attention_backend_compatibility so the
    # deterministic backend is set before auto-detection fills it in.
    from sglang.srt.arg_groups.attention_hook import (
        handle_attention_backend_compatibility,
        handle_deterministic_inference,
        handle_linear_attn_backend,
        handle_multi_item_scoring,
    )

    run_hook(handle_deterministic_inference, server_args)
    run_hook(handle_nvfp4_prefill_kv_dequant_dtype, server_args)
    run_hook(handle_attention_backend_compatibility, server_args)
    # Platform fallbacks must settle before Mamba chooses its cache strategy.
    from sglang.srt.arg_groups.model_hook import handle_mamba_radix_cache
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.arg_groups.overrides import _sparse_head_overlap_disable

    handle_mamba_radix_cache(server_args, model_config_of(server_args).hf_config)
    run_post_process_pass(server_args, _sparse_head_overlap_disable)
    # Must run after the attention backend is resolved so the trtllm_mla
    # default (auto-selected for DeepseekV3ForCausalLM on sm100) is visible.
    run_hook(disable_prefill_cuda_graph_for_deepseek_trtllm_mla, server_args)
    from sglang.srt.arg_groups.mamba_hook import (
        handle_int8_mamba_checkpoint,
        handle_mamba_backend,
    )

    run_hook(handle_mamba_backend, server_args)
    run_hook(handle_int8_mamba_checkpoint, server_args)
    run_hook(handle_linear_attn_backend, server_args)
    run_hook(handle_kv4_compatibility, server_args)
    run_hook(handle_mxfp8_kv_cache_compatibility, server_args)
    run_hook(handle_int8_kv_cache_compatibility, server_args)
    run_hook(handle_indexer_kv_cache_compatibility, server_args)
    run_hook(handle_platform_kv_cache_dtype_compatibility, server_args)
    run_post_process_pass(server_args, _page_size_default)
    run_hook(handle_amd_specifics, server_args)
    run_hook(handle_nccl_pre_warm, server_args)
    run_hook(handle_grammar_backend, server_args)

    # Handle multi-item scoring constraints. Must run after the above so
    # the final attention backend and chunked_prefill_size are in effect.
    run_hook(handle_multi_item_scoring, server_args)

    # Backend-dependent half of --prefill-only-disable-kv-cache validation.
    # Must stay after _handle_attention_backend_compatibility() (above) and
    # _handle_multi_item_scoring() so the resolved prefill backend is final;
    # the flag/precondition half runs earlier in
    # _validate_prefill_only_disable_kv_cache_args().
    run_hook(handle_prefill_only_disable_kv_cache, server_args)

    run_hook(handle_hicache, server_args)

    run_hook(handle_data_parallelism, server_args)

    run_hook(handle_load_balance_method, server_args)

    run_hook(handle_context_parallelism, server_args)
    if cfg.enable_prefill_cp:
        run_hook(apply_prefill_cp_cuda_graph_default, server_args)

    run_hook(handle_mem_fraction_static, server_args)

    # Validate logical-page KV cache sharding after its page size, attention
    # backend, memory budget, and shard topology have all resolved.
    run_hook(handle_kv_cache_sharding, server_args)

    from sglang.srt.arg_groups.moe_hook import (
        handle_a2a_moe,
        handle_moe_kernel_config,
        resolve_ascend_ops_speculative_draft,
        validate_deepep_v2_dispatch_token_budget,
        validate_deepep_v2_speculative_draft,
        validate_flashinfer_a2a_token_budget,
        validate_mlu_cnclep_prefill,
    )

    run_hook(handle_moe_kernel_config, server_args)
    run_hook(handle_a2a_moe, server_args)
    run_hook(handle_shared_experts_tp, server_args)
    run_hook(handle_lm_head_vp, server_args)
    run_hook(handle_dense_dwdp, server_args)
    run_hook(handle_shared_experts_dwdp, server_args)
    run_hook(handle_eplb_and_dispatch, server_args)
    run_hook(handle_expert_distribution_metrics, server_args)
    run_hook(validate_experimental_sgl_marlin, server_args)

    run_post_process_pass(server_args, _pipeline_parallel_overlap_disable)

    from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding

    run_hook(handle_speculative_decoding, server_args)
    run_post_process_pass(server_args, resolve_ascend_ops_speculative_draft)

    from sglang.srt.arg_groups.boundary_reduction import resolve_boundary_reduction

    run_post_process_pass(server_args, resolve_boundary_reduction)

    # After the speculative hook so speculative_algorithm is final.
    from sglang.srt.arg_groups.layernorm_sp_hook import handle_layernorm_sp

    run_hook(handle_layernorm_sp, server_args)

    # Validate the FlashInfer A2A token budget now that draft-token counts are final.
    run_hook(validate_flashinfer_a2a_token_budget, server_args)

    from sglang.srt.arg_groups.mega_moe_hook import (
        validate_mega_moe_token_budget_for_model,
    )

    run_hook(validate_mega_moe_token_budget_for_model, server_args)

    run_hook(handle_load_format, server_args)

    run_hook(handle_encoder_disaggregation, server_args)

    run_hook(handle_tokenizer_batching, server_args)

    run_hook(handle_environment_variables, server_args)

    run_hook(handle_cache_compatibility, server_args)

    run_hook(handle_page_major_kv_layout, server_args)

    run_hook(handle_unified_memory_pool, server_args)

    from sglang.srt.arg_groups.dllm_hook import handle_dllm_inference

    run_hook(handle_dllm_inference, server_args)

    # Handle crash dump environment variables (must run before CUDA init).
    run_hook(handle_crash_dump_env, server_args)

    run_hook(handle_debug_utils, server_args)

    run_hook(handle_other_validations, server_args)
    run_hook(validate_cuda_graph_persistence, server_args)

    # Apply model-capability constraints after backend selection.
    run_hook(handle_model_capability_adjustments, server_args)

    # needs the resolved CUDA-graph, attention-backend and speculative settings
    from sglang.srt.kernel_plugins.amd.binding import handle_monokernel
    from sglang.srt.kernel_plugins.nvidia.binding import (
        handle_nvidia_megakernel,
    )

    # first, so a server with both kernel flags gets every reason in one error
    run_hook(handle_nvidia_megakernel, server_args)
    run_hook(handle_monokernel, server_args)

    finalize_cuda_graph_prefill_max_context(server_args)

    # Capability adjustments can late-force a different attention backend or
    # disable chunked prefill. Re-run the idempotent sharding gate over the
    # final resolving view.
    run_hook(handle_kv_cache_sharding, server_args)

    # The chunk size is final here, after attention-DP division and alignment.
    finalize_prefill_token_budget(server_args)

    # Validate after all batch-size declarations are visible.
    run_hook(validate_deepep_v2_speculative_draft, server_args)
    run_hook(validate_deepep_v2_dispatch_token_budget, server_args)
    run_hook(validate_oot_megakernel, server_args)
    run_hook(validate_mlu_cnclep_prefill, server_args)

    # Elastic live serving depends on the final graph and overlap settings.
    run_hook(handle_elastic_ep, server_args)

    # Reads the final speculative, overlap, offload and parallel settings.
    from sglang.srt.arg_groups.validation_hook import validate_training_free_loop

    run_hook(validate_training_free_loop, server_args)
    from sglang.srt.arg_groups.scala_hook import (
        apply_scala_prefill_buckets,
        validate_scala_final_configuration,
    )

    # Bare calls: a plugin must not be able to replace the final validation.
    apply_scala_prefill_buckets(server_args)
    validate_scala_final_configuration(server_args)

    server_args._resolution_finished = True
