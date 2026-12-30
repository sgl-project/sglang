from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramPoolConfig,
    EngramReplication,
    cols_per_rank,
)
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    reject_dp_size_under_context_parallel,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    _deepseek_v4_kv_cache_dtype,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    derive_attn_tp_size,
    get_platform,
)
from sglang.srt.utils.device import is_gfx95_supported, is_gfx1250_supported, is_npu

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _is_npu_arch35() -> bool:
    if not get_platform().is_npu:
        return False
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return is_npu_arch35()


def _attention_is_tensor_parallel(cfg) -> bool:
    # validate_deepseek_v4_cp sets attn_cp_size to the whole TP group after this runs.
    if cfg.enable_prefill_cp:
        return False
    attn_tp_size = derive_attn_tp_size(
        tp_size=cfg.tp_size,
        attn_cp_size=cfg.attn_cp_size,
        attn_dp_size=cfg.attn_dp_size,
    )
    return attn_tp_size > 1


def _default_dsv4_attention_backend(server_args: ServerArgs) -> str:
    from sglang.srt.utils.device import is_sm100_supported

    cfg = resolving_view(server_args)
    layout = envs.SGLANG_DSV4_KV_LAYOUT
    if (
        model_config_of(server_args).hf_config.model_type != "deepseek_v41"
        or cfg.device != "cuda"
        or not is_sm100_supported()
        or cfg.kv_cache_dtype != "fp8_e4m3"
        # MegaAttention pads each rank to a 64-head tile under attention TP.
        or (cfg.disaggregation_mode == "null" and _attention_is_tensor_parallel(cfg))
        or (layout.is_set() and layout.get().lower() not in ("auto", "v41", "v41_new"))
    ):
        return "flashmla"
    return "flashmla_mega"


def _resolve_engram_config(server_args: ServerArgs) -> None:
    """Validate --engram-config and declare it. A `lookup` of `auto` stays as is:
    the layers resolve it at model construction (`resolve_engram_config`), once the
    parallel layout and the GPUs are known."""
    cfg = resolving_view(server_args)
    raw = cfg.engram_config
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        if raw is not None:
            raise ValueError("--engram-config applies to DeepSeek-V4.1 only.")
        return
    config = EngramConfig() if raw is None else EngramConfig.from_dict(raw)
    if config.host_uva and (
        cfg.load_format == "remote_instance"
        or cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
    ):
        raise ValueError("Engram host_uva cannot use --load-format remote_instance.")
    if config.pool is not None and not is_npu():
        raise ValueError("--engram-config: pool requires an NPU server")
    if config.replication == EngramReplication.PER_NODE and is_npu():
        config = dataclasses.replace(config, pool=config.pool or EngramPoolConfig())
    if config.lookup == EngramLookup.PEER_READ and not get_platform().is_cuda:
        raise ValueError("--engram-config: lookup 'peer_read' needs CUDA.")
    if config.lookup == EngramLookup.ALL_GATHER and (
        not (get_platform().is_hip and is_gfx95_supported())
        or cfg.tp_size == 1
        or cfg.attn_dp_size > 1
    ):
        raise ValueError(
            "--engram-config: lookup 'all_gather' needs ROCm on gfx950, "
            "--tp-size above 1 and no DP attention."
        )
    cp_all_to_all = (
        config.lookup == EngramLookup.ALL_TO_ALL
        and cfg.enable_prefill_cp
        and cfg.tp_size > 1
        and cfg.attn_dp_size == 1
        and config.placement == EngramPlacement.CPU
        and config.replication == EngramReplication.NONE
    )
    if config.lookup in (EngramLookup.REDUCE_SCATTER, EngramLookup.ALL_TO_ALL) and (
        (cfg.attn_dp_size <= 1 and not cp_all_to_all) or not get_platform().is_cuda
    ):
        raise ValueError(
            f"--engram-config: lookup {config.lookup!r} needs DP attention on CUDA "
            "or, for all_to_all, TP-sized prefill CP with per-rank CPU tables."
        )
    if config.lookup in (EngramLookup.ALL_TO_ALL, EngramLookup.ALL_GATHER):
        text_config = model_config_of(server_args).hf_text_config
        columns = text_config.engram_n_heads * (text_config.engram_max_ngram_size - 1)
        if cols_per_rank(columns, cfg.tp_size) is None:
            raise ValueError(
                f"--engram-config: lookup {config.lookup!r} needs the {columns} hash "
                f"columns to divide over --tp-size {cfg.tp_size}."
            )
    # CUDA host tables open one mapping through /proc within a TP group.
    # NPU pools instead derive node-local members from the distributed TP ranks.
    if (
        config.replication == EngramReplication.PER_NODE
        and cfg.nnodes > 1
        and not is_npu()
    ):
        raise ValueError(
            "--engram-config: replication 'per_node' needs the TP group on one node."
        )
    if config.replication == EngramReplication.GROUP_SHARDS:
        if config.group_size < cfg.tp_size:
            raise ValueError(
                "--engram-config: replication 'group_shards' needs 'group_size' of "
                "at least --tp-size."
            )
        if cfg.pp_size > 1:
            raise ValueError(
                "--engram-config: replication 'group_shards' does not support "
                "pipeline parallelism."
            )
    declare_resolution(server_args, "_resolve_engram_config", engram_config=config)
    logger.info("DeepSeek-V4.1 Engram tables: %s", config)


def apply_deepseek_v4_defaults(server_args: ServerArgs, model_arch: str) -> None:
    """Apply DeepSeek V4 environment defaults, request limits, and validation."""
    cfg = resolving_view(server_args)

    # The kv-cache dtype default moved to the resolution pipeline
    # (arg_groups/overrides.py: _deepseek_v4_kv_cache_dtype), invoked here at
    # its legacy slot.

    run_post_process_pass(server_args, _deepseek_v4_kv_cache_dtype)
    _resolve_engram_config(server_args)

    # Resolve before constructing the layers: fusion hides wq_a and wkv from
    # LoRA's later module scan, and Mega packs the attention projections.
    attention_lora = False
    hf_config = model_config_of(server_args).hf_config
    if hf_config.model_type == "deepseek_v41" and (
        cfg.enable_lora or (cfg.enable_lora is None and cfg.lora_paths)
    ):
        from sglang.srt.arg_groups.lora_hook import resolve_lora_targets
        from sglang.srt.lora.lora_config import DSV41_ATTN_LORA_NAMES

        targets = resolve_lora_targets(cfg, hf_config)
        attention_lora = "all" in targets or not targets.isdisjoint(
            DSV41_ATTN_LORA_NAMES
        )
        declare_resolution(
            server_args,
            "apply_deepseek_v4_defaults",
            dsv41_lora_can_fuse_wqa_wkv=targets.isdisjoint(
                {"all", "self_attn.wq_a", "self_attn.wkv"}
            ),
        )

    if cfg.dsv4_attn_backend == "auto":
        declare_resolution(
            server_args,
            "apply_deepseek_v4_defaults",
            dsv4_attn_backend="flashmla"
            if attention_lora
            else _default_dsv4_attention_backend(server_args),
        )

    if cfg.dsv4_attn_backend == "flashmla_mega":
        from sglang.srt.utils.device import is_sm100_supported

        assert (
            model_config_of(server_args).hf_config.model_type == "deepseek_v41"
            and cfg.device == "cuda"
            and is_sm100_supported()
        ), "--dsv4-attn-backend flashmla_mega requires DeepSeek-V4.1 on SM100/SM103."

    if cfg.dsv4_attn_backend == "trtllm":
        from sglang.srt.utils.device import is_sm100_supported

        assert cfg.device == "cuda" and is_sm100_supported(), (
            "--dsv4-attn-backend trtllm requires an SM100/SM103 (Blackwell) GPU."
        )
        # The resolution pipeline materializes "auto" as fp8_e4m3 on CUDA.
        assert cfg.kv_cache_dtype in ("auto", "fp8_e4m3"), (
            "--dsv4-attn-backend trtllm requires kv_cache_dtype=fp8_e4m3, "
            f"got {cfg.kv_cache_dtype}."
        )
        assert not cfg.enable_hisparse, (
            "--dsv4-attn-backend trtllm does not support enable_hisparse."
        )
        assert not (
            cfg.attn_cp_size > 1 or cfg.dcp_size > 1 or cfg.enable_prefill_cp
        ), (
            "--dsv4-attn-backend trtllm does not support context parallelism "
            "(prefill CP, attention CP, or decode CP)."
        )
        # The PD handshake rejects peers whose KV layouts differ, but the
        # uniform-FP8 layout has not been run under PD (#37838).
        assert cfg.disaggregation_mode == "null", (
            "--dsv4-attn-backend trtllm does not support PD disaggregation yet "
            "(untested; see https://github.com/sgl-project/sglang/issues/37838)."
        )
        # The trtllm-gen semaphore buffer is sized from the prefill chunk
        # bound; with chunking disabled a single long request has no bound.
        assert cfg.chunked_prefill_size is not None and cfg.chunked_prefill_size > 0, (
            "--dsv4-attn-backend trtllm requires chunked prefill "
            "(--chunked-prefill-size > 0)."
        )
        logger.info(
            "DeepSeek V4 attention: trtllm backend enabled "
            "(uniform-FP8 KV pool, decode + sparse prefill)."
        )

    if cfg.max_running_requests is None:
        declare_resolution(
            server_args,
            "apply_deepseek_v4_defaults",
            max_running_requests=256,
        )
        logger.warning(
            f"Setting max_running_requests to {cfg.max_running_requests} for {model_arch}."
        )

    if cfg.speculative_algorithm is not None:
        assert cfg.speculative_algorithm in (
            "EAGLE",
            "DSPARK",
        ), (
            f"Only EAGLE and DSPARK speculative algorithms are supported for {model_arch}"
        )
        if cfg.speculative_algorithm == "EAGLE":
            assert cfg.speculative_eagle_topk == 1, (
                f"Only EAGLE speculative algorithm with topk == 1 is supported for {model_arch}"
            )


def validate_deepseek_v4_cp(server_args: ServerArgs) -> None:
    """Validate DeepSeek V4 context-parallel configuration."""
    cfg = resolving_view(server_args)
    if not cfg.enable_prefill_cp:
        return

    if cfg.cp_strategy not in ("interleave", "zigzag"):
        raise ValueError(
            f"DeepSeekV4 only supports interleave/zigzag CP strategy, got {cfg.cp_strategy}"
        )

    if cfg.cp_strategy == "zigzag" and not is_npu():
        raise ValueError(
            "DeepSeekV4 zigzag CP requires the NPU backend; CUDA/HIP backends "
            "reindex with interleave order."
        )
    if get_platform().is_hip:
        prefill_backend, decode_backend = attention_backends_of(
            resolved_view(server_args)
        )
        if (prefill_backend, decode_backend) != ("dsv4", "dsv4"):
            raise ValueError(
                "DeepSeekV4 prefill CP on HIP requires the dsv4 attention "
                f"backend for both phases, got prefill={prefill_backend!r}, "
                f"decode={decode_backend!r}."
            )
        unsupported = (
            ("multiple nodes", cfg.nnodes > 1),
            (
                "DeepSeek-V4.1",
                model_config_of(server_args).hf_config.model_type == "deepseek_v41",
            ),
            (
                "decoder SWA bounded replay",
                cfg.enable_decoder_swa_bounded_replay,
            ),
            ("--enable-two-batch-overlap", cfg.enable_two_batch_overlap),
        )
        for feature, enabled in unsupported:
            if enabled:
                raise ValueError(
                    f"DeepSeekV4 prefill CP on HIP does not support {feature} yet."
                )

    reject_dp_size_under_context_parallel(cfg, "DeepSeek-V4 context parallelism")
    declare_resolution(
        server_args,
        "validate_deepseek_v4_cp",
        moe_dense_tp_size=1,
        attn_cp_size=cfg.tp_size // cfg.attn_dp_size,
    )
    if not is_npu():
        assert cfg.attn_dp_size == 1, (
            "For round-robin split mode, dp attention is not supported."
        )
        assert cfg.tp_size <= 8, (
            "Context parallel only supports single machine (tp_size <= 8). Cross-machine CP has precision issues."
        )
    supported_a2a_backends = ("none", "deepep", "megamoe", "mori", "ascend_ops")
    if cfg.moe_a2a_backend not in supported_a2a_backends:
        raise ValueError(
            f"DeepSeekV4 CP supports moe_a2a_backend in {supported_a2a_backends}, "
            f"got {cfg.moe_a2a_backend!r}."
        )
    logger.warning(
        f"Enable Context Parallel for DeepSeekV4, "
        f"strategy={cfg.cp_strategy}, "
        f"attn_dp_size={cfg.attn_dp_size}, moe_dense_tp_size={cfg.moe_dense_tp_size}, "
        f"attn_cp_size={cfg.attn_cp_size}, ep_size={cfg.ep_size}, tp_size={cfg.tp_size}"
    )


def validate_deepseek_v4_swa_recompute(server_args: ServerArgs) -> None:
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_triton,
    )

    cfg = resolving_view(server_args)
    if not cfg.enable_swa_recompute:
        return
    if model_config_of(server_args).hf_config.model_type == "deepseek_v41":
        raise ValueError(
            "--enable-swa-recompute does not support DeepSeek-V4.1; use "
            "--enable-encoder-swa-bounded-replay"
        )
    incompatible = (
        ("hardware other than CUDA", not get_platform().is_cuda),
        ("SM120", get_platform().is_sm120),
        (
            "speculative decoding other than DSpark",
            cfg.speculative_algorithm is not None
            and str(cfg.speculative_algorithm).upper() != "DSPARK",
        ),
        ("DP attention", attn_dp_enabled_of(cfg)),
        # --enable-prefill-cp sets attn_cp_size only after this check.
        ("context parallelism", cfg.attn_cp_size > 1 or cfg.enable_prefill_cp),
        ("decode context parallelism", cfg.dcp_size > 1),
        ("pipeline parallelism", cfg.pp_size > 1),
        ("PD disaggregation", cfg.disaggregation_mode != "null"),
        ("the TRT-LLM attention backend", cfg.dsv4_attn_backend == "trtllm"),
        ("the unified KV layout", is_unified_kv_triton()),
        ("unified memory", cfg.enable_unified_memory),
        ("online C128 compression", envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()),
        ("two-batch overlap", cfg.enable_two_batch_overlap),
        ("mixed prefill/decode", cfg.enable_mixed_chunk),
        ("HiSparse", cfg.enable_hisparse),
        # --lora-paths turns on enable_lora only after this check.
        (
            "LoRA",
            bool(cfg.enable_lora) or (cfg.enable_lora is None and bool(cfg.lora_paths)),
        ),
        ("radix sessions", cfg.enable_session_radix_cache),
        ("external cache linker", cfg.enable_unified_cache_external_linker),
        ("HiCache", cfg.enable_hierarchical_cache),
        ("HiCache storage backends", cfg.hicache_storage_backend is not None),
        ("returning routed experts", cfg.enable_return_routed_experts),
        ("returning indexer top-k", cfg.enable_return_indexer_topk),
        # The replay forward has no sampling info for the oracle to stamp.
        ("the KV canary token oracle", envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get()),
    )
    for feature, enabled in incompatible:
        if enabled:
            raise ValueError(f"--enable-swa-recompute does not support {feature} yet")


def validate_deepseek_v41_encoder_replay_budget(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if not cfg.enable_encoder_swa_bounded_replay:
        return
    # A hit's first chunk also runs up to 128 replay rows and floors its extend to
    # whole pages, so a smaller chunk leaves the hit no page and it never admits.
    min_chunk = 128 + (cfg.page_size or 1)
    if (
        cfg.max_running_requests is None
        or cfg.max_running_requests <= 0
        or not cfg.chunked_prefill_size
        or cfg.chunked_prefill_size < min_chunk
    ):
        raise ValueError(
            "encoder SWA replay requires --max-running-requests > 0 and at least "
            f"{min_chunk} chunked prefill tokens per attention DP rank (128 replay "
            "tokens plus one page)"
        )


def validate_deepseek_v41_features(server_args: ServerArgs) -> None:
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
        is_unified_kv_triton,
    )

    cfg = resolving_view(server_args)
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        if cfg.enable_encoder_swa_bounded_replay:
            raise ValueError(
                "--enable-encoder-swa-bounded-replay requires DeepSeek-V4.1"
            )
        return
    # Engram gathers IDs over CP before reducing embeddings over the full TP group.
    if is_npu() and cfg.enable_prefill_cp and cfg.attn_dp_size != 1:
        raise ValueError(
            "DeepSeek-V4.1 prefill CP on NPU requires --attn-dp-size 1 "
            f"(got {cfg.attn_dp_size}). Disable --enable-prefill-cp "
            "to use multiple attention DP replicas."
        )
    if (
        cfg.dsv4_attn_backend == "trtllm"
        and cfg.cuda_graph_config.prefill.backend
        not in (Backend.DISABLED, Backend.BREAKABLE)
    ):
        raise ValueError(
            "DeepSeek-V4.1 TRT-LLM requires --cuda-graph-backend-prefill "
            "disabled or breakable"
        )
    # This hook runs before check_lora_server_args enables LoRA for --lora-paths.
    lora = cfg.enable_lora or (cfg.enable_lora is None and bool(cfg.lora_paths))
    if cfg.enable_encoder_swa_bounded_replay:
        incompatible = (
            (
                "hardware other than CUDA, gfx950, or Ascend 950",
                not (
                    get_platform().is_cuda
                    or (get_platform().is_hip and is_gfx95_supported())
                    or _is_npu_arch35()
                ),
            ),
            (
                "prefill CUDA graphs other than breakable",
                cfg.cuda_graph_config.prefill.backend
                not in (Backend.DISABLED, Backend.BREAKABLE),
            ),
            # ROCm replays hits in a forward of their own, outside the graph.
            (
                "the prefill CUDA graph on ROCm",
                cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
                and get_platform().is_hip,
            ),
            ("context parallelism", cfg.attn_cp_size > 1),
            # ROCm replays hits in a forward of their own, which only the hitting
            # attention-DP ranks would enter; CUDA folds them into the extend.
            ("DP attention on ROCm", get_platform().is_hip and attn_dp_enabled_of(cfg)),
            ("unified memory", cfg.enable_unified_memory),
            # Decode receives the last SWA window from prefill and never replays.
            ("PD decode", cfg.disaggregation_mode == "decode"),
            # On ROCm the draft keeps paged SWA, so it cannot share the window's pages.
            (
                "PD prefill on ROCm",
                cfg.disaggregation_mode == "prefill" and get_platform().is_hip,
            ),
            ("mixed prefill/decode", cfg.enable_mixed_chunk),
            ("LoRA", lora),
            ("radix sessions", cfg.enable_session_radix_cache),
        )
        for feature, enabled in incompatible:
            if enabled:
                raise ValueError(
                    f"--enable-encoder-swa-bounded-replay does not support {feature} yet"
                )

    unsupported = (
        (
            "speculative decoding other than DSpark",
            cfg.speculative_algorithm is not None
            and str(cfg.speculative_algorithm).upper() != "DSPARK",
        ),
        ("HiSparse", cfg.enable_hisparse),
        ("the unified KV layout", is_unified_kv_triton()),
        (
            "TRT-LLM with encoder SWA bounded replay",
            cfg.dsv4_attn_backend == "trtllm" and cfg.enable_encoder_swa_bounded_replay,
        ),
        ("two-batch overlap", cfg.enable_two_batch_overlap),
        ("pipeline parallelism", cfg.pp_size > 1),
    )
    for feature, enabled in unsupported:
        if enabled:
            raise ValueError(
                f"DeepSeek-V4.1 does not support {feature} yet; disable it to "
                "serve this model."
            )

    if cfg.disaggregation_mode != "null" and cfg.speculative_algorithm is not None:
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        # CP size may still be implicit here; validate_deepseek_v4_cp resolves it.
        supported_prefill_cp = (
            cfg.disaggregation_mode == "prefill"
            and cfg.enable_prefill_cp
            and cfg.cp_strategy == "interleave"
        )
        if (
            read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
            or cfg.disaggregation_transfer_backend
            not in ("mooncake", "nixl", "mori", "ascend")
            or (
                (cfg.enable_prefill_cp or cfg.attn_cp_size != 1)
                and not supported_prefill_cp
            )
            or cfg.dcp_size != 1
        ):
            raise ValueError(
                "DeepSeek-V4.1 DSpark PD requires static verify, Mooncake, NIXL, "
                "MoRI, or Ascend, DCP=1, and CP=1 "
                "on decode. Prefill CP requires "
                "--enable-prefill-cp with the interleave strategy. "
                "DP attention is supported when "
                "both servers use the same block size and target/draft KV layout."
            )

    if cfg.enable_decoder_swa_bounded_replay and is_npu() and not _is_npu_arch35():
        if (
            cfg.cuda_graph_config.prefill.backend != Backend.DISABLED
            or cfg.enable_prefill_cp
            or cfg.attn_cp_size != 1
            or cfg.dcp_size != 1
            or cfg.enable_mixed_chunk
            or lora
            or cfg.disaggregation_mode == "decode"
        ):
            raise ValueError(
                "Ascend decoder SWA bounded replay requires eager prefill without "
                "CP, mixed chunks or LoRA. Enable it on the prefill server only."
            )
        if attn_dp_enabled_of(cfg) and cfg.moe_a2a_backend not in (
            "none",
            "ascend_ops",
        ):
            raise ValueError(
                "Ascend decoder SWA replay with DP requires none or ascend_ops"
            )
        return

    incompatible = (
        (
            "LoRA without --lora-backend triton_v2",
            lora and cfg.lora_backend != "triton_v2",
        ),
        (
            "LoRA with prefill CP",
            lora and (cfg.enable_prefill_cp or cfg.attn_cp_size != 1),
        ),
        (
            "prefill CP with the prefill CUDA graph",
            (cfg.enable_prefill_cp or cfg.attn_cp_size != 1)
            and cfg.cuda_graph_config.prefill.backend != Backend.DISABLED,
        ),
        (
            "the prefill CUDA graph",
            cfg.cuda_graph_config.prefill.backend
            not in (Backend.DISABLED, Backend.BREAKABLE),
        ),
        (
            "DP attention other than attention TP 1 with supported MoE backends",
            attn_dp_enabled_of(cfg)
            and not (
                cfg.attn_dp_size == cfg.tp_size
                and cfg.attn_cp_size == 1
                and (
                    get_platform().is_cuda or get_platform().is_hip or _is_npu_arch35()
                )
                and (
                    cfg.moe_a2a_backend == "none"
                    or (
                        get_platform().is_cuda
                        # Both MegaMoE backends route each rank's own tail rows.
                        and cfg.moe_a2a_backend in ("megamoe", "flashinfer_megamoe")
                    )
                    # On ROCm aiter MegaMoEv2 gathers every DP count; MegaMoEGfx1250
                    # does not.
                    or (
                        get_platform().is_hip
                        and cfg.moe_a2a_backend == "megamoe"
                        and not is_gfx1250_supported()
                    )
                    or (
                        _is_npu_arch35()
                        and cfg.moe_a2a_backend in ("deepep", "ascend_ops")
                    )
                )
            ),
        ),
    )
    if cfg.enable_decoder_swa_bounded_replay:
        for feature, unsupported in incompatible:
            if unsupported:
                raise ValueError(
                    "--enable-decoder-swa-bounded-replay cannot be combined with "
                    f"{feature} yet; disable one of them."
                )
        return

    if cfg.enable_decoder_swa_bounded_replay is False:
        return

    enabled = (
        (get_platform().is_cuda or get_platform().is_hip)
        # Both PD roles run it on CUDA; ROCm PD decode has not been validated with it.
        and (cfg.disaggregation_mode != "decode" or get_platform().is_cuda)
        and not (cfg.enable_prefill_cp or cfg.attn_cp_size != 1 or cfg.dcp_size != 1)
        # Returning every hidden state runs every prompt row: nothing to trim.
        and not cfg.enable_return_hidden_states
        and not any(enabled for _, enabled in incompatible)
    )
    declare_resolution(
        server_args,
        "validate_deepseek_v41_features",
        enable_decoder_swa_bounded_replay=enabled,
    )
    logger.info("DeepSeek-V4.1 decoder SWA bounded replay resolved to %s", enabled)
