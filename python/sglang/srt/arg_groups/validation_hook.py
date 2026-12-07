# SPDX-License-Identifier: Apache-2.0
"""Server-argument validation that spans no single family."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Collection, Dict, List, Optional

from sglang.srt.arg_groups.arg_utils import (
    _field_default,
    _field_to_cli_name,
    record_fields,
)
from sglang.srt.arg_groups.choices import (
    BUILT_IN_SAMPLING_BACKENDS,
    REMOVED_CHOICES,
    WATERMARK_ALGORITHM_CHOICES,
    removed_choice_message,
)
from sglang.srt.arg_groups.model_override_base import (
    ep_offset_joiner_of,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    _hisparse_validation,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.configs.unlimited_ocr_v2 import UocrDocumentConfig
from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
    parse_ib_device_config,
)
from sglang.srt.environ import REMOVED_ENVS, envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    attn_tp_size_of,
    describe_kv_events_publisher,
    get_platform,
    num_dp_ranks_of,
)
from sglang.srt.sampling.watermarking.config import ALGORITHM_CONFIG_FIELDS
from sglang.srt.utils.runai_utils import is_runai_obj_uri

logger = logging.getLogger(__name__)


def check_watermark_server_args(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.watermark_config is not None and not cfg.enable_watermark:
        raise ValueError("--watermark-config requires --enable-watermark")
    # Checked even with watermarking off: every request resolves its watermark
    # policy through the configured algorithm.
    if cfg.watermark_algorithm not in WATERMARK_ALGORITHM_CHOICES:
        raise ValueError(
            f"unknown --watermark-algorithm {cfg.watermark_algorithm!r}; "
            f"choose from {WATERMARK_ALGORITHM_CHOICES}"
        )

    if not cfg.enable_watermark:
        return

    if cfg.device != "cuda":
        raise ValueError(
            f"--enable-watermark requires --device cuda, got {cfg.device!r}"
        )
    if cfg.enable_custom_logit_processor:
        raise ValueError(
            "--enable-watermark is incompatible with --enable-custom-logit-processor"
        )
    if (
        cfg.sampling_backend is not None
        and cfg.sampling_backend not in BUILT_IN_SAMPLING_BACKENDS
    ):
        raise ValueError(
            "--enable-watermark does not support custom sampling backends; "
            f"got --sampling-backend {cfg.sampling_backend!r}"
        )
    if cfg.dllm_algorithm is not None:
        raise ValueError("--enable-watermark is not supported with diffusion LLM")
    if cfg.disaggregation_mode in ("prefill", "decode") and cfg.pp_size > 1:
        raise ValueError(
            "--enable-watermark with PD disaggregation requires --pp-size 1"
        )
    if cfg.speculative_algorithm not in {None, "NGRAM", "EAGLE", "EAGLE3", "DSPARK"}:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        algorithm = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
        if not algorithm.supports_watermark_block_verify():
            raise ValueError(
                f"--enable-watermark does not support speculative algorithm {algorithm.name}"
            )
        if envs.SGLANG_SIMULATE_ACC_LEN.get() > 0:
            raise ValueError(
                f"{algorithm.name} watermarking requires real draft acceptance"
            )
        if (
            cfg.speculative_accept_threshold_single != 1.0
            or cfg.speculative_accept_threshold_acc != 1.0
        ):
            raise ValueError(
                f"{algorithm.name} watermarking requires acceptance thresholds of 1"
            )
    if cfg.pp_size > 1 and cfg.speculative_algorithm is not None:
        raise ValueError(
            "--enable-watermark is not supported with pipeline-parallel "
            "speculative decoding"
        )
    if envs.SGLANG_RUST_SERVER.get():
        raise ValueError("--enable-watermark is not supported with SGLANG_RUST_SERVER")
    # Another algorithm's fields, set directly as server arguments; the config
    # loader refuses them in the file.
    allowed = ALGORITHM_CONFIG_FIELDS[cfg.watermark_algorithm]
    others = sorted(
        f"watermark_{name}"
        for name in set().union(*ALGORITHM_CONFIG_FIELDS.values()) - allowed
    )
    fields = {field.name: field for field in record_fields(type(server_args))}
    unread = [
        name for name in others if getattr(cfg, name) != _field_default(fields[name])
    ]
    if unread:
        raise ValueError(
            f"server arguments {unread} are not supported with "
            f"--watermark-algorithm {cfg.watermark_algorithm}"
        )
    # lazy: the algorithm's adapter imports torch and its kernels.
    from sglang.srt.sampling.watermarking.runtime import check_watermark_algorithm_args

    check_watermark_algorithm_args(cfg)


# Server arguments Rust-server mode (SGLANG_RUST_SERVER=1) does not honor, or
# honors only in part: the Rust server reads only what
# `rust_server/config.py::_build_server_args` passes, and these act in the
# Python frontend (with `--enable-trace`, its request spans; the scheduler's
# own spans alone would be an incomplete trace).
RUST_SERVER_UNSUPPORTED_ARGS = (
    "ssl_keyfile",
    "ssl_certfile",
    "ssl_ca_certs",
    "ssl_keyfile_password",
    "enable_ssl_refresh",
    "allowed_local_media_paths",
    "enable_trace",
    "completion_template",
    "hf_chat_template_name",
    "enable_custom_logit_processor",
    "enable_return_routed_experts",
    # The Rust server drops the request fields these act on
    # (`return_indexer_topk`, `multi_item_delimiter_indices`).
    "enable_return_indexer_topk",
    "enable_mis",
    "enable_lora",
    "lora_paths",
    "tokenizer_mode",
    "tokenizer_metrics_allowed_custom_labels",
    # The Rust multimodal pipelines keep no preprocessing-artifact cache, and
    # Python's changes the pad values of the items it serves. A model package
    # whose Rust server caches honors it (`rust_server_unsupported_args`).
    "mm_preprocess_cache_size_mb",
    # The Rust server has no encoder dispatch; an external router can supply
    # one (SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF).
    "language_only",
    # The Rust listener reports ready without waiting for weight updates.
    "checkpoint_engine_wait_weights_before_ready",
    "delete_ckpt_after_loading",
    # The Rust server does not serve the /checkpoint routes.
    "checkpoint_prepare_on_startup",
    # Chat responses would lack the server-default sglext token ids.
    "return_input_ids",
    "return_output_ids",
    # Rust-server generation bypasses the TokenizerManager that records.
    "speculative_token_map_record",
)


def rust_server_unsupported_args(
    server_args: Any, honored: Collection[str] = ()
) -> List[str]:
    """The CLI names of the ``RUST_SERVER_UNSUPPORTED_ARGS`` that are set,
    except those a model package's Rust server ``honored`` itself.

    An argument counts as set when it differs from its default; where the
    default is off (``None``, ``False`` or empty), a falsy value is normally off too.
    """
    cfg = resolving_view(server_args)
    defaults = {
        field.name: _field_default(field) for field in record_fields(type(server_args))
    }
    if envs.SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF.get():
        honored = (*honored, "language_only")
    offending = []
    for name in RUST_SERVER_UNSUPPORTED_ARGS:
        if name in honored:
            continue
        value, default = getattr(cfg, name), defaults[name]
        if name == "allowed_local_media_paths":
            # An explicit empty allowlist denies every local media file.
            is_set = value is not None
        elif default is None or default is False or default == []:
            is_set = bool(value)
        else:
            is_set = value != default
        if is_set:
            offending.append(_field_to_cli_name(name))
    # The Rust chat route applies only each tool's own `strict`.
    if envs.SGLANG_TOOL_STRICT_LEVEL.get() > 0:
        offending.append("SGLANG_TOOL_STRICT_LEVEL")
    return offending


def rust_server_refusal(offending: List[str], separator: str = ", ") -> ValueError:
    """The startup error refusing the ``offending`` settings in Rust-server
    mode."""
    many = len(offending) > 1
    return ValueError(
        "Rust-server mode (SGLANG_RUST_SERVER=1) does not support "
        f"{separator.join(offending)}: the Rust server would silently ignore "
        f"{'these settings' if many else 'this setting'}. "
        f"Remove {'them' if many else 'it'} or unset SGLANG_RUST_SERVER."
    )


def _validate_external_encoder_handoff(cfg: Any) -> None:
    if not cfg.language_only or not envs.SGLANG_RUST_SERVER.get():
        raise ValueError(
            "SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF requires --language-only and "
            "SGLANG_RUST_SERVER=1."
        )
    if cfg.pp_size != 1 or num_dp_ranks_of(cfg) != 1:
        raise ValueError("External encoder handoff requires PP=1 and one DP rank.")
    if cfg.encoder_transfer_backend not in ("auto", "zmq_to_scheduler"):
        raise ValueError(
            "External encoder handoff requires --encoder-transfer-backend "
            f"zmq_to_scheduler, got {cfg.encoder_transfer_backend}."
        )
    if cfg.enable_adaptive_dispatch_to_encoder:
        raise ValueError(
            "--enable-adaptive-dispatch-to-encoder is incompatible with external "
            "encoder handoff."
        )


def validate_rust_server_unsupported_args(server_args: Any) -> None:
    """Refuse, in Rust-server mode, every argument the Rust server would ignore
    (``rust_server_unsupported_args``)."""
    if envs.SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF.get():
        _validate_external_encoder_handoff(resolving_view(server_args))
    if not envs.SGLANG_RUST_SERVER.get():
        return
    offending = rust_server_unsupported_args(server_args)
    if offending:
        raise rust_server_refusal(offending)


# MoE runners that run select_experts' top-k; the others route inside their kernels.
_ROUTED_EXPERTS_FORCING_MOE_RUNNERS = (
    "triton",
    "flashinfer_cutlass",
    "flashinfer_trtllm_routed",
)


def check_routed_experts_forcing_server_args(server_args: Any) -> None:
    """Reject server options that routed-experts forcing does not support."""
    cfg = resolving_view(server_args)
    if not cfg.enable_routed_experts_forcing:
        return
    if not cfg.enable_return_routed_experts:
        raise ValueError(
            "--enable-routed-experts-forcing requires --enable-return-routed-experts"
        )
    if cfg.moe_runner_backend not in _ROUTED_EXPERTS_FORCING_MOE_RUNNERS:
        raise ValueError(
            "--enable-routed-experts-forcing requires --moe-runner-backend in "
            f"{', '.join(_ROUTED_EXPERTS_FORCING_MOE_RUNNERS)}, "
            f"got {cfg.moe_runner_backend!r}"
        )
    conflicts = []
    if cfg.enable_return_indexer_topk:
        conflicts.append("--enable-return-indexer-topk (indexers are not forced)")
    if attn_dp_enabled_of(cfg):
        conflicts.append("DP attention")
    if cfg.dp_size > 1:
        # Each replica's scheduler keeps its own held routes, and the DP
        # controller can send a session's turns to different replicas.
        conflicts.append("--dp-size > 1")
    if cfg.pp_size > 1:
        conflicts.append("pipeline parallelism")
    if cfg.attn_cp_size > 1:
        conflicts.append("context parallelism")
    if cfg.dcp_size > 1:
        conflicts.append("decode context parallelism")
    if cfg.speculative_algorithm is not None:
        conflicts.append("speculative decoding")
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        conflicts.append("two- or single-batch overlap")
    if cfg.disaggregation_mode != "null":
        conflicts.append("PD disaggregation")
    if cfg.true_on_policy_contract is not None:
        # Some models (e.g. Qwen3-MoE) then pick experts with torch.topk, outside select_experts.
        conflicts.append("a true-on-policy contract")
    if attn_tp_size_of(cfg) > 1 and (
        cfg.moe_a2a_backend != "none"
        or cfg.dwdp_size > 1
        or cfg.enable_attn_tp_input_scattered
        or cfg.moe_dense_tp_size is not None
    ):
        # Each attention-TP rank would route only its own slice of the tokens.
        conflicts.append(
            "attention TP > 1 with its tokens split across ranks (an MoE "
            "all-to-all backend, DWDP, --enable-attn-tp-input-scattered or "
            "--moe-dense-tp-size)"
        )
    if envs.SGLANG_RUST_SERVER.get():
        conflicts.append("SGLANG_RUST_SERVER")
    if envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get():
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        if lora_envs.SGLANG_OPT_LORA_FUSED_TOPK_PACK.get():
            conflicts.append(
                "SGLANG_EXPERIMENTAL_LORA_OPTI's packed top-k "
                "(set SGLANG_OPT_LORA_FUSED_TOPK_PACK=0)"
            )
    if conflicts:
        raise ValueError(
            "--enable-routed-experts-forcing is not supported with "
            + "; ".join(conflicts)
        )


def validate_response_store(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.enable_response_store and cfg.disaggregation_mode != "null":
        raise ValueError(
            "--enable-response-store is not supported with "
            "--disaggregation-mode=prefill or decode; response storage must "
            "remain disabled in PD mode."
        )


def validate_uocr_document_config(server_args: Any) -> None:
    UocrDocumentConfig.from_args(resolving_view(server_args))


def validate_training_free_loop(server_args: Any) -> None:
    """--training-free-loop: a valid config, for a model whose decoder stack
    can loop, in a configuration the loop supports."""
    from sglang.srt.layers.utils.looped_layers import loopable_call_contract
    from sglang.srt.layers.utils.training_free_loop import (
        check_loop_placement,
        parse_loop_config,
        unsupported_with,
    )

    cfg = resolving_view(server_args)
    config = parse_loop_config(cfg.training_free_loop)
    if config is None:
        return
    model_config = model_config_of(server_args)
    loopable_call_contract(model_config.hf_config.architectures or [])
    check_loop_placement(
        config,
        num_hidden_layers=model_config.num_hidden_layers,
        pp_size=cfg.pp_size,
    )
    chunk = cfg.chunked_prefill_size
    unsupported = unsupported_with(
        config,
        enabled=(
            ("speculative decoding", cfg.speculative_algorithm is not None),
            ("--enable-return-aux-hidden-states", cfg.enable_return_aux_hidden_states),
            ("DP attention", attn_dp_enabled_of(cfg)),
            ("PD disaggregation", cfg.disaggregation_mode != "null"),
            ("--enable-two-batch-overlap", cfg.enable_two_batch_overlap),
            ("--cpu-offload-gb", cfg.cpu_offload_gb > 0),
            ("--offload-group-size", cfg.offload_group_size > 0),
            (
                "--enable-mixed-chunk",
                cfg.enable_mixed_chunk and chunk is not None and chunk > 0,
            ),
            ("--enable-eplb", cfg.enable_eplb),
            (
                "--expert-distribution-recorder-mode",
                cfg.expert_distribution_recorder_mode is not None,
            ),
            ("--enable-torch-compile", cfg.enable_torch_compile),
            # Only the SGLang implementations build their stack with make_layers.
            (
                f"--model-impl {cfg.model_impl}",
                cfg.model_impl not in ("auto", "sglang"),
            ),
        ),
        layernorm_sp=cfg.enable_layernorm_sp,
    )
    if unsupported:
        raise ValueError(
            "--training-free-loop is not supported with " + ", ".join(unsupported)
        )


def check_pipeline_parallel_compat(cfg: Any) -> None:
    """Validate features used with pipeline parallelism."""
    assert cfg.disable_overlap_schedule, (
        "Pipeline parallelism is not compatible with overlap schedule"
    )
    if cfg.speculative_algorithm in ("DSPARK", "DFLASH"):
        assert cfg.disaggregation_mode == "prefill", (
            f"Pipeline parallel {cfg.speculative_algorithm} requires "
            "disaggregation-mode=prefill"
        )
        assert not envs.SGLANG_ENABLE_PP_SPEC.get(), (
            f"SGLANG_ENABLE_PP_SPEC does not support {cfg.speculative_algorithm} "
            "PD prefill"
        )
    elif cfg.speculative_algorithm is not None:
        assert (
            cfg.speculative_algorithm.upper() == "EAGLE"
            and not cfg.enable_multi_layer_eagle
        ), (
            "Pipeline parallelism currently only supports EAGLE "
            "(non-multi-layer) speculative decoding"
        )
        if envs.SGLANG_ENABLE_PP_SPEC.get():
            # The aggregate relay carries an EAGLE-shaped tree and only
            # EAGLEWorkerV2 tail-drafts. PD prefill relays topk_p /
            # topk_index / hidden states through RelayPayload; the gated
            # flow replaces that relay with its own and does not carry
            # those fields.
            assert cfg.disaggregation_mode == "null", (
                "SGLANG_ENABLE_PP_SPEC is not compatible with --disaggregation-mode"
            )
            # The PP relay slices spec results with the configured
            # num_draft_tokens; adaptive spec changes it at runtime.
            assert not cfg.speculative_adaptive, (
                "SGLANG_ENABLE_PP_SPEC is not compatible with --speculative-adaptive"
            )
            # Every stage rebuilds the same verify input from the relayed
            # per-request state, so all stages must see the same batch.
            # DP attention partitions it per DP rank.
            assert not attn_dp_enabled_of(cfg), (
                "SGLANG_ENABLE_PP_SPEC is not compatible with attention DP "
                "(--attn-dp-size)"
            )
            assert not cfg.enable_return_routed_experts, (
                "SGLANG_ENABLE_PP_SPEC is not compatible with "
                "--enable-return-routed-experts"
            )
        else:
            assert cfg.disaggregation_mode == "prefill", (
                "PP + speculative decoding (MTP) is only supported on prefill nodes "
                "(disaggregation-mode=prefill)"
            )
    # Stage 0 relays its received requests to the next stage every
    # iteration, but later stages only receive on the iterations the recv
    # skipper lets through, so the stages fall out of step.
    assert cfg.scheduler_recv_interval <= 1, (
        "--scheduler-recv-interval > 1 is not supported with pipeline "
        "parallelism; use --scheduler-recv-interval 1"
    )
    assert cfg.min_free_slots_delay is None, (
        "--min-free-slots-delay is not supported with pipeline "
        "parallelism: allocatable slots per microbatch are bounded by "
        "pp-max-micro-batch-size, so the threshold may never be reached"
    )
    assert not cfg.enable_return_indexer_topk, (
        "--enable-return-indexer-topk is not supported with pipeline parallelism: "
        "each stage captures only its own layers and only the first stage's "
        "capture reaches the response, so the other stages' layers would be "
        "returned as zeros"
    )


def check_server_args(server_args: Any):
    from sglang.srt.arg_groups.lora_hook import check_lora_server_args

    cfg = resolving_view(server_args)

    # Check parallel size constraints (offset joiners run per-cohort tp_size).
    if widths := getattr(cfg, "pp_stage_tp_sizes", None):
        if (
            any(w <= 0 for w in widths)
            or len(widths) != cfg.pp_size
            or sum(widths) % cfg.nnodes
        ):
            raise ValueError(
                "--pp-stage-tp-sizes requires one positive width per stage and equal GPU counts per node"
            )
        # Prefill CP resolves --attn-cp-size to the first stage's width; the
        # per-stage sizes of --pp-stage-cp-sizes replace it at launch.
        sizes = (
            cfg.dp_size,
            cfg.attn_dp_size,
            1 if cfg.pp_stage_cp_sizes else cfg.attn_cp_size,
            cfg.dcp_size,
            cfg.moe_dp_size,
            # An all-to-all backend rewrites --ep-size to the TP size; the stage
            # sizes of --pp-stage-ep-sizes replace it at launch.
            1 if cfg.pp_stage_ep_sizes else cfg.ep_size,
        )
        if sizes != (1, 1, 1, 1, 1, 1):
            raise ValueError(
                "unequal-width pipeline stages require TP-only attention and MoE; "
                f"got dp, attn_dp, attn_cp, dcp, moe_dp, ep = {sizes}"
            )
        # A PD prefill maps each stage to decode as its own TP group; a decode
        # server would need the reverse mapping, which is not implemented.
        if cfg.enable_unified_memory or cfg.disaggregation_mode == "decode":
            raise ValueError(
                "unequal-width pipeline stages support integrated serving and PD "
                "prefill with static KV pools"
            )
        # PP does not relay draft_probs, which rejection sampling and block
        # verification need at the verify step.
        single_layer_eagle = (
            bool(cfg.speculative_algorithm)
            and cfg.speculative_algorithm.upper() == "EAGLE"
            and not cfg.enable_multi_layer_eagle
            and not cfg.speculative_use_rejection_sampling
            and not cfg.speculative_use_block_verification
        )
        if cfg.disaggregation_mode == "null":
            # Integrated serving verifies on the PP pipeline itself.
            if cfg.speculative_algorithm and not (
                single_layer_eagle and envs.SGLANG_ENABLE_PP_SPEC.get()
            ):
                raise ValueError(
                    "unequal-width pipeline stages support EAGLE speculative "
                    "decoding only when SGLANG_ENABLE_PP_SPEC=1 without "
                    "--speculative-use-rejection-sampling or "
                    "--speculative-use-block-verification"
                )
        elif cfg.speculative_algorithm and not single_layer_eagle:
            # Only single-layer EAGLE has been validated on a PD prefill.
            raise ValueError(
                "unequal-width pipeline stages on a PD prefill support only "
                "single-layer EAGLE, without --speculative-use-rejection-sampling "
                "or --speculative-use-block-verification"
            )
        # TODO(yz-wqf): without loop CP, MegaMoE's local rows reach
        # blend_cycle_output with the wrong count (64 vs 256 on 2/4/2).
        if cfg.moe_a2a_backend == "megamoe" and not any(
            size > 1 for size in cfg.pp_stage_cp_sizes or ()
        ):
            raise ValueError(
                "unequal-width pipeline stages with MegaMoE require prefill CP on "
                "the loop stage (e.g. --pp-stage-cp-sizes 1 4 1)"
            )
    elif not ep_offset_joiner_of(cfg):
        assert (cfg.tp_size * cfg.pp_size) % cfg.nnodes == 0, (
            "tp_size must be divisible by number of nodes"
        )

    assert cfg.pp_max_micro_batch_size is None or cfg.pp_max_micro_batch_size >= 1, (
        "pp_max_micro_batch_size must be a positive integer or None (for auto-compute). "
        f"Got: {cfg.pp_max_micro_batch_size}"
    )
    if cfg.max_running_requests_cap is not None:
        assert cfg.max_running_requests_cap >= 1, (
            "max_running_requests_cap must be a positive integer or None. "
            f"Got: {cfg.max_running_requests_cap}"
        )
        assert cfg.pp_size == 1, (
            "max_running_requests_cap does not support pipeline parallelism; "
            "use --pp-max-micro-batch-size instead."
        )

    if cfg.device == "npu":
        from sglang.srt.hardware_backend.npu.compile_backend import (
            validate_npugraph_ex_config,
        )

        # Local import: server_args imports this module at load time.
        from sglang.srt.server_args import compute_world_size

        # cuda_graph_config stays None until handle_cuda_graph_config runs, which
        # the resolution pipeline skips for a "none"/"dummy" model path.
        graph_cfg = cfg.cuda_graph_config

        validate_npugraph_ex_config(
            enable_compile=cfg.enable_torch_compile,
            graph_enabled=(
                graph_cfg is not None and graph_cfg.decode.backend != Backend.DISABLED
            ),
            world_size=compute_world_size(
                dp_size=cfg.dp_size,
                tp_size=cfg.tp_size,
                pp_size=cfg.pp_size,
            ),
        )

    assert not (cfg.disable_cuda_graph_padding and cfg.enable_torch_compile), (
        "--disable-cuda-graph-padding is incompatible with --enable-torch-compile. "
        "With padding disabled, every distinct batch size gets its own torch.compile + "
        "Triton autotune cycle (O(max_batch_size) compilations) instead of the small fixed "
        "set of padded bucket sizes, causing engine initialisation to stall for many minutes. "
        "Remove --disable-cuda-graph-padding or --enable-torch-compile."
    )

    if cfg.pp_size > 1:
        check_pipeline_parallel_compat(cfg)

    if cfg.checkpoint_prepare_on_startup:
        assert cfg.enable_memory_saver, (
            "--checkpoint-prepare-on-startup requires --enable-memory-saver"
        )
        # /checkpoint/prepare and /checkpoint/restore are ADMIN_FORCE.
        assert cfg.admin_api_key, (
            "--checkpoint-prepare-on-startup requires --admin-api-key "
            "(or SGLANG_ADMIN_API_KEY)"
        )

    assert not (cfg.dp_size > 1 and cfg.nnodes != 1), (
        "multi-node data-parallel replicas are not supported; use attention DP "
        "(--attn-dp-size) across nodes"
    )

    # Rust-mode prefill registers per-listener bootstrap rows only under attention DP;
    # plain DP replicas all register with the --port listener.
    if (
        envs.SGLANG_RUST_SERVER.get()
        and cfg.disaggregation_mode == "prefill"
        and cfg.dp_size > 1
        and not attn_dp_enabled_of(cfg)
    ):
        raise ValueError(
            f"SGLANG_RUST_SERVER prefill does not support --dp-size {cfg.dp_size} "
            "replicas: every replica registers its KV bootstrap rows with the "
            "--port listener, so the other replicas' listeners advertise "
            "registries that never become ready. Launch one prefill server per "
            "replica, or unset SGLANG_RUST_SERVER."
        )

    if cfg.disable_multimodal and cfg.enable_multimodal:
        raise ValueError(
            "--disable-multimodal cannot be combined with --enable-multimodal"
        )

    assert cfg.base_gpu_id >= 0, "base_gpu_id must be non-negative"
    assert cfg.gpu_id_step >= 1, "gpu_id_step must be positive"

    assert cfg.moe_dense_tp_size in (
        None,
        1,
        cfg.tp_size,
    ), "moe_dense_tp_size only supports None, 1, or tp_size currently"

    # Check served model name to not have colon as it is reserved for LoRA adapter syntax
    if not is_runai_obj_uri(cfg.served_model_name):
        assert ":" not in cfg.served_model_name, (
            "served_model_name cannot contain a colon (':') character. "
            "The colon is reserved for the 'model:adapter' syntax used in LoRA adapter specification. "
            f"Invalid value: '{cfg.served_model_name}'"
        )

    # Check LoRA
    check_lora_server_args(server_args)

    # Check speculative decoding
    if cfg.speculative_algorithm is not None:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        # Running requests degrade to a plain 1-token decode inside a
        # mixed step; only workers with a verified resume path allow it.
        assert (
            not cfg.enable_mixed_chunk
            or SpeculativeAlgorithm.from_string(
                cfg.speculative_algorithm
            ).supports_mixed_chunk()
        ), (
            "enable_mixed_chunk is not supported with "
            f"speculative_algorithm={cfg.speculative_algorithm}"
        )

    # Check chunked prefill
    # Skip validation if chunked prefill is disabled (i.e., size <= 0).
    # Skip validation if disaggregation mode is decode.
    if cfg.chunked_prefill_size > 0 and cfg.disaggregation_mode != "decode":
        assert cfg.chunked_prefill_size % cfg.page_size == 0, (
            "chunked_prefill_size must be divisible by page_size"
        )

    assert cfg.tokenizer_worker_num > 0, "Tokenizer worker num must >= 1"
    assert cfg.detokenizer_worker_num > 0, "Detokenizer worker num must >= 1"
    assert cfg.mm_processor_worker_num >= 0, "Multimodal processor worker num must >= 0"
    assert cfg.mm_io_worker_num >= 0, "Multimodal I/O worker num must >= 0"
    assert cfg.mm_decode_slots >= 0, "Multimodal decode slots must >= 0"
    validate_mm_preprocessing_device(cfg)
    validate_buckets_rule("--prompt-tokens-buckets", cfg.prompt_tokens_buckets)
    validate_buckets_rule("--generation-tokens-buckets", cfg.generation_tokens_buckets)

    # Check scheduling policy
    # A PP stage whose transfer poll lags releases requests later, so its gamma diverges.
    assert not (
        cfg.enable_uniboost_gamma_ada
        and cfg.pp_size > 1
        and cfg.disaggregation_mode == "prefill"
    ), (
        "--enable-uniboost-gamma-ada is not supported with --pp-size > 1 on a PD prefill server"
    )
    if cfg.enable_priority_scheduling:
        assert cfg.schedule_policy in [
            "fcfs",
            "lof",
            "lpm",
            "shortest-prefill-first",
            "uniboost",
            "dfs-weight",
            "random",
            "routing-key",
        ], (
            f"To use priority scheduling, schedule_policy must be 'fcfs', 'lof', 'lpm', 'shortest-prefill-first', 'uniboost', 'dfs-weight', 'random' or 'routing-key'. "
            f"'{cfg.schedule_policy}' is not supported."
        )
        if cfg.enable_uniboost_gamma_ada:
            raise ValueError(
                "--enable-uniboost-gamma-ada is incompatible with --enable-priority-scheduling"
            )
        if cfg.enable_unified_memory and not cfg.disable_priority_preemption:
            logger.warning(
                "--enable-unified-memory turns priority preemption off: a "
                "higher-priority request is admitted first but does not retract "
                "running requests. Pass --disable-priority-preemption to silence "
                "this warning."
            )
        if cfg.default_priority_value is None:
            logger.warning(
                "--default-priority-value is not set while --enable-priority-scheduling is enabled. "
                "Requests without explicit priority will have priority=None, "
                "resulting in priority='None' string labels in Prometheus metrics."
            )
    else:
        if cfg.disable_priority_preemption:
            logger.warning(
                "--disable-priority-preemption has no effect without --enable-priority-scheduling"
            )
        if cfg.default_priority_value is not None:
            logger.warning(
                "--default-priority-value has no effect without --enable-priority-scheduling"
            )
    if cfg.retraction_policy == "priority" and not cfg.enable_priority_scheduling:
        raise ValueError(
            "--retraction-policy priority requires --enable-priority-scheduling"
        )

    # Check hisparse
    # Moved to the resolution pipeline (arg_groups/overrides.py:
    # _hisparse_validation), invoked here at its legacy slot.

    run_post_process_pass(server_args, _hisparse_validation)

    assert cfg.schedule_conservativeness >= 0, (
        "schedule_conservativeness must be non-negative"
    )

    if cfg.model_impl == "mindspore":
        assert get_platform().is_npu, (
            "MindSpore model impl is only supported on Ascend npu."
        )

    # ROCm also uses PyTorch's "cuda" device type.
    if cfg.load_format == "instanttensor" and cfg.device != "cuda":
        raise ValueError(
            "InstantTensor requires a CUDA-compatible device (including CUDA and ROCm); "
            f"got {cfg.device!r}."
        )

    # Mooncake's custom memory pools (NVLINK, BAREX, INTRA_NODE_NVLINK) use CUDA
    # allocators, which XPU lacks; MUSA and Ascend NPU have their own paths.
    if cfg.device == "xpu":
        from sglang.srt.disaggregation.mooncake.utils import (
            check_mooncake_custom_mem_pool_enabled,
        )

        if check_mooncake_custom_mem_pool_enabled()[0]:
            raise ValueError(
                "SGLANG_MOONCAKE_CUSTOM_MEM_POOL is not supported on --device xpu; "
                "unset it."
            )

    # Check metrics labels
    if (
        not cfg.tokenizer_metrics_custom_labels_header
        and cfg.tokenizer_metrics_allowed_custom_labels
    ):
        raise ValueError(
            "Please set --tokenizer-metrics-custom-labels-header when setting --tokenizer-metrics-allowed-custom-labels."
        )

    # Check metrics exporters
    if cfg.export_metrics_to_file and cfg.export_metrics_to_file_dir is None:
        raise ValueError(
            "--export-metrics-to-file-dir is required when --export-metrics-to-file is enabled"
        )

    # Check two batch overlap backend requirement.
    check_two_batch_overlap(server_args)

    # Check communications compression
    if cfg.enable_quant_communications and cfg.tp_size == 1:
        raise ValueError("Communications quantization is only used with tp_size != 1")

    if cfg.enable_quant_communications and cfg.device != "npu":
        raise ValueError("Communications quantization is only supported for NPU device")

    validate_device_sampling_backend(cfg.sampling_backend, cfg.device)
    validate_device_lora_backend(cfg.lora_backend, cfg.device)

    # grpc_port is None for HTTP-only launches, so the == comparison is
    # already False there; no explicit None check needed.
    if cfg.grpc_port == cfg.port:
        raise ValueError(
            f"--grpc-port ({cfg.grpc_port}) must differ from --port ({cfg.port})"
        )

    # TODO: Also validate grpc_port != metrics_http_port and grpc_port != nccl_port
    # to avoid opaque bind errors at runtime. Deferred because metrics_http_port
    # and nccl_port have dynamic defaults that may not be resolved yet here.

    if cfg.gc_threshold:
        if not (1 <= len(cfg.gc_threshold) <= 3):
            raise ValueError(
                "When setting gc_threshold, it must contain 1 to 3 integers."
            )
    if cfg.gc_freeze_on_idle_secs < 0:
        raise ValueError("--gc-freeze-on-idle-secs must be >= 0.")
    if cfg.gc_freeze_after_batches < 0 or cfg.gc_freeze_every_batches < 0:
        raise ValueError(
            "--gc-freeze-after-batches and --gc-freeze-every-batches must be >= 0."
        )
    if cfg.gc_freeze_every_batches > 0 and cfg.gc_freeze_after_batches == 0:
        raise ValueError(
            "--gc-freeze-every-batches requires --gc-freeze-after-batches > 0."
        )

    if cfg.kv_canary_sweep_interval > 0 and cfg.kv_canary == "none":
        raise ValueError(
            "--kv-canary-sweep-interval requires --kv-canary in {log, raise}"
        )

    check_watermark_server_args(server_args)

    check_routed_experts_forcing_server_args(server_args)

    check_load_publish_args(server_args)
    warn_multi_node_kv_events(server_args)


def validate_mm_preprocessing_device(cfg: Any) -> None:
    # The CLI restricts the value through its choices; programmatic
    # construction reaches this check directly.
    if cfg.mm_preprocessing_device not in ("auto", "cpu", "cuda"):
        raise ValueError(
            "--mm-preprocessing-device must be one of auto, cpu, cuda; got "
            f"{cfg.mm_preprocessing_device!r}."
        )
    if cfg.mm_preprocessing_device == "cuda" and cfg.device != "cuda":
        raise ValueError(
            "--mm-preprocessing-device=cuda requires --device=cuda; "
            f"the server device is {cfg.device!r}."
        )
    if cfg.mm_preprocessing_device == "cuda" and cfg.rl_on_policy_target is not None:
        raise ValueError(
            "--mm-preprocessing-device=cuda conflicts with --rl-on-policy-target, "
            "which preprocesses on CPU to match the trainer."
        )


def validate_metrics_server_port(server_args: Any) -> None:
    """Validate ``--metrics-server-port`` before model loading or dummy short-circuit."""
    cfg = resolving_view(server_args)
    if cfg.metrics_server_port is None:
        return

    if not (1 <= cfg.metrics_server_port <= 65535):
        raise ValueError(
            f"--metrics-server-port ({cfg.metrics_server_port}) must be between 1 and 65535"
        )
    if not cfg.enable_metrics:
        raise ValueError("--metrics-server-port requires --enable-metrics")
    if cfg.metrics_server_port == cfg.port:
        raise ValueError(
            f"--metrics-server-port ({cfg.metrics_server_port}) must differ from --port ({cfg.port})"
        )
    effective_grpc_port = (
        cfg.grpc_port if cfg.grpc_port is not None else envs.SGLANG_GRPC_PORT.get()
    )
    if (
        effective_grpc_port is not None
        and cfg.metrics_server_port == effective_grpc_port
    ):
        raise ValueError(
            f"--metrics-server-port ({cfg.metrics_server_port}) must differ from --grpc-port ({effective_grpc_port})"
        )
    if (
        cfg.disaggregation_mode != "null"
        and cfg.metrics_server_port == cfg.disaggregation_bootstrap_port
    ):
        raise ValueError(
            f"--metrics-server-port ({cfg.metrics_server_port}) must differ from "
            f"--disaggregation-bootstrap-port ({cfg.disaggregation_bootstrap_port})"
        )
    if cfg.nccl_port is not None and cfg.metrics_server_port == cfg.nccl_port:
        raise ValueError(
            f"--metrics-server-port ({cfg.metrics_server_port}) must differ from --nccl-port ({cfg.nccl_port})"
        )
    if cfg.dist_init_addr and not envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.get():
        from sglang.srt.utils.network import NetworkAddress

        dist_init_port = NetworkAddress.parse(cfg.dist_init_addr).port
        if cfg.metrics_server_port == dist_init_port:
            raise ValueError(
                f"--metrics-server-port ({cfg.metrics_server_port}) must differ from "
                f"--dist-init-addr port ({dist_init_port})"
            )
    if cfg.encoder_only:
        raise ValueError("--metrics-server-port is not supported with --encoder-only")
    if cfg.grpc_mode:
        raise ValueError("--metrics-server-port is not supported with --grpc-mode")
    if cfg.use_ray:
        raise ValueError("--metrics-server-port is not supported with --use-ray")


def validate_buckets_rule(arg_name: str, buckets_rule: List[str]):
    if not buckets_rule:
        return

    assert len(buckets_rule) > 0, f"{arg_name} cannot be empty list"
    rule = buckets_rule[0]
    assert rule in [
        "tse",
        "default",
        "custom",
    ], (
        f"Unsupported {arg_name} rule type: '{rule}'. Must be one of: 'tse', 'default', 'custom'"
    )

    if rule == "tse":
        assert len(buckets_rule) == 4, (
            f"{arg_name} TSE rule requires exactly 4 parameters: ['tse', middle, base, count], got {len(buckets_rule)}"
        )
        try:
            middle = float(buckets_rule[1])
            base = float(buckets_rule[2])
            count = int(buckets_rule[3])
        except (ValueError, IndexError):
            assert False, (
                f"{arg_name} TSE rule parameters must be: ['tse', <float:middle>, <float:base>, <int:count>]"
            )
        assert base > 1, f"{arg_name} TSE base must be larger than 1, got: {base}"
        assert count > 0, f"{arg_name} TSE count must be positive, got: {count}"
        assert middle > 0, f"{arg_name} TSE middle must be positive, got: {middle}"

    elif rule == "default":
        assert len(buckets_rule) == 1, (
            f"{arg_name} default rule should only have one parameter: ['default'], got {len(buckets_rule)}"
        )

    elif rule == "custom":
        assert len(buckets_rule) >= 2, (
            f"{arg_name} custom rule requires at least one bucket value: ['custom', value1, ...]"
        )
        try:
            bucket_values = [float(x) for x in buckets_rule[1:]]
        except ValueError:
            assert False, f"{arg_name} custom rule bucket values must be numeric"
        assert len(set(bucket_values)) == len(bucket_values), (
            f"{arg_name} custom rule bucket values should not contain duplicates"
        )
        assert all(val >= 0 for val in bucket_values), (
            f"{arg_name} custom rule bucket values should be non-negative"
        )


def check_load_publish_args(server_args: Any):
    """Fail fast at the entrypoint on a --load-publish-endpoint the
    scheduler would decline (no active kv-events publisher to advertise
    through, unbindable, overlapping the KV range, u16 overflow) rather
    than only warning — or silently doing nothing — from a scheduler
    subprocess. Routes through the same resolver the scheduler binds and
    /server_info advertises with."""
    server_cfg = resolving_view(server_args)
    mode = (server_cfg.load_publish_endpoint or "").strip()
    if not mode or mode.lower() == "off":
        return  # disabled; nothing to validate

    from sglang.srt.disaggregation.kv_events import (
        KVEventsConfig,
        resolve_load_pub_range,
    )

    if not server_cfg.kv_events_config:
        raise ValueError(
            "--load-publish-endpoint requires --kv-events-config: routers"
            " discover the load range through /server_info's kv_events"
            " block, absent without a publisher."
        )
    try:
        cfg = KVEventsConfig.from_cli(server_cfg.kv_events_config)
    except Exception as e:
        raise ValueError(f"--kv-events-config is not parseable: {e}")
    if cfg.publisher == "null" or not cfg.endpoint:
        raise ValueError(
            "--load-publish-endpoint needs an active --kv-events-config"
            " publisher; got publisher='null' or an empty endpoint."
        )
    _, reason = resolve_load_pub_range(
        kv_endpoint=cfg.endpoint,
        replay_endpoint=cfg.replay_endpoint,
        dp_size=num_dp_ranks_of(server_cfg),
        load_publish_endpoint=mode,
    )
    if reason:
        raise ValueError(reason)


def warn_multi_node_kv_events(server_args: Any) -> None:
    """Warn when /server_info's kv_events block cannot reach every
    publishing rank: it advertises one host and one port base, while rank
    ``r`` binds ``base + r`` on the node it runs on. Not an error, since
    serving is unaffected; a subscriber just misses the remote ranks."""
    descriptor = describe_kv_events_publisher(server_args)
    if descriptor is None or descriptor["dp_size"] < 2:
        return
    cfg = resolving_view(server_args)
    # Publishers are pp_rank 0 schedulers. PP stages take whole nodes first
    # (`_calculate_rank_ranges` in engine.py), so pp_rank 0's TP group, and
    # its attention-DP publishers with it, spans nnodes // pp_size nodes.
    # Only the head node serves /server_info, so only its launcher warns.
    if cfg.node_rank != 0 or cfg.nnodes // cfg.pp_size < 2:
        return
    from sglang.srt.disaggregation.kv_events import (
        KVEventsConfig,
        parse_bindable_tcp,
    )

    kv_config = KVEventsConfig.from_cli(cfg.kv_events_config)
    # The publisher's own default: bind a wildcard host, connect to a
    # concrete one. A connecting rank dials that host from any node.
    kv_binds = kv_config.bind
    if kv_binds is None:
        kv_binds = parse_bindable_tcp(kv_config.endpoint) is not None
    published = [
        name
        for name, binds in (
            ("KV events", kv_binds),
            # The load range always binds a wildcard host.
            (
                "load reports (--load-publish-endpoint)",
                "load_endpoint_port_base" in descriptor,
            ),
        )
        if binds
    ]
    if not published:
        return
    logger.warning(
        f"{' and '.join(published)} are published per DP rank, and the "
        f"{descriptor['dp_size']} publishing ranks span several of the "
        f"{cfg.nnodes} nodes, but /server_info advertises one host and one "
        f"port base for all of them. Only the ranks on the head node are "
        f"reachable at the advertised address, so a router subscribing "
        f"through /server_info (e.g. sgl-router's cache_aware policy) sees "
        f"only part of the KV cache. Serving is unaffected."
    )


def validate_device_sampling_backend(
    sampling_backend: Optional[str], device: str
) -> None:
    # sampler.py binds the intel_xpu kernels only under is_xpu(), so on another
    # device the backend either aliases to flashinfer's names or NameErrors on
    # the first non-greedy decode.
    if sampling_backend == "intel_xpu" and device != "xpu":
        raise ValueError(
            f"--sampling-backend intel_xpu requires --device xpu, got --device {device}"
        )


def validate_device_lora_backend(lora_backend: str, device: str) -> None:
    # The intel_xpu LoRA kernels ship only in sgl-kernel-xpu; on another device the
    # backend import fails late, inside LoRAManager init.
    if lora_backend == "intel_xpu" and device != "xpu":
        raise ValueError(
            f"--lora-backend intel_xpu requires --device xpu, got --device {device}"
        )


def validate_ib_devices(device_str: Optional[str]) -> Optional[str]:
    """
    Validate IB devices before passing to mooncake.

    Args:
        device_str: Comma-separated IB device names, a per-GPU JSON mapping,
            or a path to a JSON file containing that mapping.

    Returns:
        A normalized comma-separated string or per-GPU JSON mapping string, or None if input is None.
    """
    if device_str is None:
        logger.warning(
            "No IB devices specified for Mooncake backend, falling back to auto discovery."
        )
        return None

    def _normalize_device_group(raw_value: str, context: str) -> str:
        if not isinstance(raw_value, str):
            raise ValueError(
                f"Invalid IB device format for {context}: expected a string. "
                f"Got {type(raw_value)}"
            )
        devices = [d.strip() for d in raw_value.split(",") if d.strip()]
        if not devices:
            raise ValueError(f"No valid IB devices specified for {context}")
        unique_devices = list(dict.fromkeys(devices))
        if len(unique_devices) != len(devices):
            logger.warning(
                "Duplicate IB devices specified for %s: %s. Deduplicating to: %s",
                context,
                raw_value,
                ",".join(unique_devices),
            )
        invalid_devices = [d for d in unique_devices if d not in available_devices]
        if len(invalid_devices) != 0:
            raise ValueError(
                f"Invalid IB devices specified for {context}: {invalid_devices}. "
                f"Available devices: {sorted(available_devices)}"
            )
        return ",".join(unique_devices)

    normalized_input = device_str.strip()
    if not normalized_input:
        raise ValueError("No valid IB devices specified")

    # Get available IB devices from sysfs
    ib_sysfs_path = "/sys/class/infiniband"
    if not os.path.isdir(ib_sysfs_path):
        raise RuntimeError(
            f"InfiniBand sysfs path not found: {ib_sysfs_path}. "
            "Please ensure InfiniBand drivers are installed."
        )

    available_devices = set(os.listdir(ib_sysfs_path))
    if len(available_devices) == 0:
        raise RuntimeError(f"No IB devices found in {ib_sysfs_path}")

    parsed_config = parse_ib_device_config(normalized_input)
    if isinstance(parsed_config, str):
        return _normalize_device_group(normalized_input, "all GPUs")
    assert parsed_config is not None

    normalized_mapping: Dict[str, str] = {}
    for gpu_key, gpu_devices in parsed_config.items():
        normalized_key = str(gpu_key)
        normalized_mapping[normalized_key] = _normalize_device_group(
            gpu_devices, f"GPU {normalized_key}"
        )

    if not normalized_mapping:
        raise ValueError("No valid GPU mappings found in IB device JSON")

    return json.dumps(normalized_mapping, separators=(",", ":"))


def validate_experimental_sgl_marlin(server_args: Any):
    view = resolved_view(server_args)
    if view.moe_runner_backend != "experimental_sgl_marlin":
        return

    # ===== TO BE REFACTORED ====
    from sglang.srt.lora.marlin_lora_temp.policy import (
        validate_experimental_sgl_marlin_server_args,
    )

    validate_experimental_sgl_marlin_server_args(server_args, view)


# Multimodal architectures whose processor, encoder and decoder run on MPS.
_MPS_MULTIMODAL_ARCHITECTURES = frozenset({"UnlimitedOCRV2ForCausalLM"})
# Model-specific attention backends with an MPS implementation, by architecture.
_MPS_MODEL_ATTENTION_BACKENDS = {"unlimited_ocr_v2": "UnlimitedOCRV2ForCausalLM"}


def _model_architectures(model_config: Any) -> tuple:
    return tuple(model_config.hf_config.architectures or ())


def validate_mps_model_config(
    model_config: Any,
    *,
    lora_enabled: bool = False,
    attention_backend: Optional[str] = None,
    prefill_attention_backend: Optional[str] = None,
    decode_attention_backend: Optional[str] = None,
) -> None:
    """Validate checkpoint-derived MPS constraints."""
    quantization = getattr(model_config, "quantization", None)
    if quantization not in (None, "unquant"):
        raise ValueError(
            "Torch MPS currently supports only unquantized model weights; "
            "the resolved model configuration detected "
            f"quantization={quantization!r}"
        )
    for backend in (
        attention_backend,
        prefill_attention_backend,
        decode_attention_backend,
    ):
        if backend in _MPS_MODEL_ATTENTION_BACKENDS:
            required = _MPS_MODEL_ATTENTION_BACKENDS[backend]
            if required not in _model_architectures(model_config):
                raise ValueError(
                    f"The {backend} attention backend on Torch MPS serves "
                    f"only {required}"
                )
    if bool(getattr(model_config, "is_multimodal", False)) and not (
        _MPS_MULTIMODAL_ARCHITECTURES.intersection(_model_architectures(model_config))
    ):
        raise ValueError(
            "Torch MPS multimodal serving does not yet have a model-specific "
            "end-to-end contract; use a text-only model until its encoder, "
            "processor, and decoder paths are validated on MPS"
        )
    if lora_enabled:
        for config in (
            getattr(model_config, "hf_text_config", None),
            getattr(model_config, "hf_config", None),
        ):
            if config is None:
                continue
            for field_name in (
                "num_experts",
                "num_local_experts",
                "n_routed_experts",
            ):
                value = getattr(config, field_name, None)
                if value is not None and int(value) > 0:
                    raise ValueError(
                        "Torch MPS LoRA currently supports dense models only; "
                        f"the model config declares {field_name}={value!r}"
                    )


def validate_standard_mps_server_args(server_args: Any):
    """Validate execution modes supported by the Torch MPS path."""

    cfg = resolving_view(server_args)
    # Model-specific backends are checked against the architecture in
    # validate_mps_model_config.
    supported_attention_backends = {
        None,
        "torch_native",
        *_MPS_MODEL_ATTENTION_BACKENDS,
    }
    for field in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        value = getattr(cfg, field, None)
        normalized = getattr(value, "value", value)
        normalized = None if normalized is None else str(normalized).lower()
        if normalized not in supported_attention_backends:
            raise ValueError(
                "The standard Torch MPS path currently supports only the "
                f"torch_native attention backend; got {field}={value!r}"
            )

    sampling_backend = getattr(cfg, "sampling_backend", None)
    normalized_sampling = getattr(sampling_backend, "value", sampling_backend)
    normalized_sampling = (
        None if normalized_sampling is None else str(normalized_sampling).lower()
    )
    if normalized_sampling not in {None, "pytorch"}:
        raise ValueError(
            "The standard Torch MPS path currently supports only the "
            f"pytorch sampling backend; got sampling_backend={sampling_backend!r}"
        )

    if (
        getattr(cfg, "tp_size", 1) != 1
        or getattr(cfg, "pp_size", 1) != 1
        or getattr(cfg, "dp_size", 1) != 1
    ):
        raise ValueError(
            "The standard Torch MPS path requires tp_size=1, pp_size=1, and dp_size=1"
        )


def validate_prefill_decode_interval(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.prefill_decode_interval is not None and cfg.prefill_decode_interval < 0:
        raise ValueError("--prefill-decode-interval must be non-negative.")
    if cfg.prefill_decode_interval_min_bs < 0:
        raise ValueError("--prefill-decode-interval-min-bs must be non-negative.")


def default_unset_prefill_decode_interval(server_args: Any):
    """Leave Qwen3-VL Hopper free to pick 22; everyone else stays disabled."""
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    if cfg.prefill_decode_interval is None:
        declare_resolution(
            server_args,
            "prefill_decode_interval_default",
            prefill_decode_interval=0,
        )


def validate_removed_options(server_args: Any):
    """Stop on a removed choice value or environment variable, naming what to use.

    The CLI rejects a removed value while parsing; this covers the Python API.
    """
    cfg = resolving_view(server_args)
    if cfg.num_continuous_decode_steps is not None:
        logger.warning("num_continuous_decode_steps is deprecated and has no effect.")
        declare_resolution(
            server_args, "validate_removed_options", num_continuous_decode_steps=None
        )
    for field in REMOVED_CHOICES:
        message = removed_choice_message(field, getattr(cfg, field))
        if message is not None:
            raise ValueError(f"--{field.replace('_', '-')}: {message}.")
    for name in os.environ:
        if name in REMOVED_ENVS:
            raise ValueError(
                f"Environment variable {name} was removed in SGLang 1.0; "
                f"{REMOVED_ENVS[name]}."
            )
        if name.startswith("SGL_") and hasattr(envs, "SGLANG_" + name[4:]):
            raise ValueError(
                f"Environment variable {name} was removed in SGLang 1.0; use "
                f"SGLANG_{name[4:]}."
            )


def validate_sampling_mask_max_tokens(server_args: Any):
    cfg = resolving_view(server_args)
    if cfg.sampling_mask_max_tokens <= 0:
        raise ValueError(
            "--sampling-mask-max-tokens must be positive "
            f"(got {cfg.sampling_mask_max_tokens})."
        )


_AUX_HIDDEN_STATE_CAPTURE_METHODS = ("EAGLE3", "DFLASH", "DSPARK")


def handle_aux_hidden_state_capture(server_args: Any):
    """--enable-return-aux-hidden-states: aux capture on a target without a draft.

    Must run before anything reads speculative_algorithm: with the flag, that
    argument only names the capture convention and is reset to None here, so
    the speculative stack stays off.
    """
    cfg = resolving_view(server_args)
    if not cfg.enable_return_aux_hidden_states:
        if cfg.return_aux_hidden_state_layer_ids is not None:
            raise ValueError(
                "--return-aux-hidden-state-layer-ids requires "
                "--enable-return-aux-hidden-states."
            )
        return
    method = (cfg.speculative_algorithm or "").upper()
    if method not in _AUX_HIDDEN_STATE_CAPTURE_METHODS:
        raise ValueError(
            "--enable-return-aux-hidden-states needs --speculative-algorithm "
            "EAGLE3, DFLASH or DSPARK to name the capture convention, got "
            f"{cfg.speculative_algorithm!r}."
        )
    if cfg.speculative_draft_model_path is not None:
        raise ValueError(
            "--enable-return-aux-hidden-states captures without a draft; drop "
            "--speculative-draft-model-path."
        )
    if cfg.pp_size != 1:
        raise ValueError(
            "--enable-return-aux-hidden-states only supports pp_size == 1: the "
            "capture hooks only see the layers on the last pipeline rank."
        )
    layer_ids = cfg.return_aux_hidden_state_layer_ids
    if method != "EAGLE3" and not layer_ids:
        raise ValueError(
            f"--enable-return-aux-hidden-states with {method} requires "
            "--return-aux-hidden-state-layer-ids."
        )
    if layer_ids is not None:
        if len(layer_ids) == 0:
            raise ValueError("--return-aux-hidden-state-layer-ids must not be empty.")
        if any(layer_id < 0 for layer_id in layer_ids):
            raise ValueError(
                "--return-aux-hidden-state-layer-ids must be non-negative, got "
                f"{list(layer_ids)}."
            )
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(
                "--return-aux-hidden-state-layer-ids must not repeat a layer, got "
                f"{list(layer_ids)}."
            )
    declare_resolution(
        server_args,
        "_handle_aux_hidden_state_capture",
        speculative_algorithm=None,
        aux_hidden_state_capture=method.lower(),
    )


def check_two_batch_overlap(server_args: Any):
    # With no EP a2a backend, two-batch-overlap is only valid on the non-EP
    # DP TP-MoE path (overlapping the DP all_gatherv / reduce_scatterv with
    # the other ubatch's compute), which requires DP attention. Enabling it
    # there needs no extra opt-in env flag.
    cfg = resolving_view(server_args)

    if (
        cfg.enable_two_batch_overlap
        and cfg.moe_a2a_backend == "none"
        and not attn_dp_enabled_of(cfg)
    ):
        raise ValueError(
            "When enabling two batch overlap without an EP a2a backend "
            "(moe_a2a_backend='none'), attention DP (--attn-dp-size) is required "
            "(DeepSeek-V4 non-EP DP TBO path)."
        )
