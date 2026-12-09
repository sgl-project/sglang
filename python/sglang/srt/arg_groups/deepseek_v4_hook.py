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
from sglang.srt.utils.device import (
    get_device_memory_capacity,
    is_gfx95_supported,
    is_npu,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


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
    if raw is None:
        gpu_mem = (
            get_device_memory_capacity(cfg.device)
            if cfg.device == "cuda" and not get_platform().is_hip
            else None
        )
        world_gpus = max(1, int(cfg.tp_size or 1)) * max(1, int(cfg.pp_size or 1))
        if (
            get_platform().is_sm90
            and gpu_mem is not None
            and gpu_mem * world_gpus < 680 * 1024
        ):
            config = EngramConfig(placement=EngramPlacement.CPU)
            logger.info(
                "Auto-offloading DeepSeek-V4.1 Engram tables to host CPU DRAM on SM90 "
                "(total GPU memory %.1f GiB across %d GPUs cannot co-host weights, "
                "Engram tables, and 1M-context sparse indexer/KV pools; override via "
                "--engram-config).",
                (gpu_mem * world_gpus) / 1024.0,
                world_gpus,
            )
        else:
            config = EngramConfig()
    else:
        config = EngramConfig.from_dict(raw)
    if config.pool is not None and not is_npu():
        raise ValueError("--engram-config: pool requires an NPU server")
    if config.placement == EngramPlacement.CPU and is_npu():
        config = dataclasses.replace(config, pool=config.pool or EngramPoolConfig())
    if config.lookup == EngramLookup.PEER_READ and not get_platform().is_cuda:
        raise ValueError("--engram-config: lookup 'peer_read' needs CUDA.")
    if config.lookup in (EngramLookup.REDUCE_SCATTER, EngramLookup.ALL_TO_ALL) and (
        cfg.attn_dp_size <= 1 or not get_platform().is_cuda
    ):
        raise ValueError(
            f"--engram-config: lookup {config.lookup!r} applies to DP attention on CUDA."
        )
    if config.lookup == EngramLookup.ALL_TO_ALL:
        text_config = model_config_of(server_args).hf_text_config
        columns = text_config.engram_n_heads * (text_config.engram_max_ngram_size - 1)
        if cols_per_rank(columns, cfg.tp_size) is None:
            raise ValueError(
                f"--engram-config: lookup 'all_to_all' needs the {columns} hash "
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

    # FlashMLA sparse prefill (SGLANG_OPT_FLASHMLA_SPARSE_PREFILL, default on)
    # currently returns incorrect output for DeepSeek-V4-Flash on ROCm/HIP
    # (MI355X), which breaks the disaggregation nightly. Keep the previous
    # (dense prefill) behavior on ROCm until the sparse kernel is validated
    # there;
    if get_platform().is_hip and not envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.is_set():
        logger.warning(
            "Disabling SGLANG_OPT_FLASHMLA_SPARSE_PREFILL by default on ROCm/HIP "
            f"for {model_arch}; set it explicitly to override."
        )
        envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.set(False)

    # The kv-cache dtype default moved to the resolution pipeline
    # (arg_groups/overrides.py: _deepseek_v4_kv_cache_dtype), invoked here at
    # its legacy slot.

    run_post_process_pass(server_args, _deepseek_v4_kv_cache_dtype)
    _resolve_engram_config(server_args)

    if cfg.dsv4_attn_backend == "auto":
        declare_resolution(
            server_args,
            "apply_deepseek_v4_defaults",
            dsv4_attn_backend=_default_dsv4_attention_backend(server_args),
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

    raw_input = getattr(server_args, "_raw_input", None) or {}
    if (
        model_config_of(server_args).hf_config.model_type == "deepseek_v41"
        and cfg.device == "cuda"
        and not get_platform().is_hip
        and get_platform().is_sm90
    ):
        dp_size = int(cfg.attn_dp_size or 1)
        if not envs.SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE.is_set():
            envs.SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE.set(True)
        if not envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.is_set():
            envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.set(True)
        if not envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.is_set():
            envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.set(False)
        if dp_size > 1 and not envs.SGLANG_SHARED_EXPERT_TP1.is_set():
            envs.SGLANG_SHARED_EXPERT_TP1.set(True)

        if (
            raw_input.get("tokenizer_worker_num") is None
            and cfg.tokenizer_worker_num == 1
            and not cfg.skip_tokenizer_init
            and cfg.disaggregation_mode == "null"
        ):
            declare_resolution(
                server_args,
                "apply_deepseek_v4_defaults",
                tokenizer_worker_num=4,
            )

        if dp_size > 1:
            if (
                raw_input.get("chunked_prefill_size") is None
                and cfg.chunked_prefill_size == 8192
            ):
                scaled_chunk = 8192 * dp_size
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    chunked_prefill_size=scaled_chunk,
                )
                logger.info(
                    "Scaling DeepSeek-V4.1 global chunked_prefill_size to %d on SM90 "
                    "(8192 tokens per attention-DP rank across attn_dp_size=%d).",
                    scaled_chunk,
                    dp_size,
                )
            if raw_input.get(
                "max_prefill_tokens"
            ) is None and cfg.max_prefill_tokens in (None, 16384):
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    max_prefill_tokens=8192 * dp_size,
                )
            if (
                raw_input.get("load_balance_method") is None
                and cfg.load_balance_method in ("auto", "round_robin")
                and cfg.disaggregation_mode == "null"
            ):
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    load_balance_method="total_requests",
                )
        else:
            if (
                raw_input.get("max_prefill_tokens") is None
                and cfg.max_prefill_tokens in (None, 16384)
                and cfg.chunked_prefill_size is not None
                and cfg.chunked_prefill_size <= 8192
            ):
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    max_prefill_tokens=int(cfg.chunked_prefill_size),
                )
            if (
                raw_input.get("schedule_policy") is None
                and cfg.schedule_policy == "fcfs"
                and cfg.disaggregation_mode == "null"
            ):
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    schedule_policy="uniboost",
                )

        gpu_mem = get_device_memory_capacity(cfg.device)
        if (
            cfg.disaggregation_mode == "null"
            and isinstance(cfg.engram_config, EngramConfig)
            and cfg.engram_config.placement == EngramPlacement.CPU
            and gpu_mem is not None
            and gpu_mem >= 130 * 1024
        ):
            if raw_input.get("mem_fraction_static") is None:
                target_mem_frac = 0.89 if dp_size > 1 else 0.90
                declare_resolution(
                    server_args,
                    "apply_deepseek_v4_defaults",
                    mem_fraction_static=target_mem_frac,
                )
                logger.info(
                    "Setting mem_fraction_static=%.2f for DeepSeek-V4.1 on >=130 GiB SM90 "
                    "with CPU-offloaded Engram tables.",
                    target_mem_frac,
                )
            if not cfg.disable_radix_cache:
                if dp_size > 1:
                    if (
                        raw_input.get("swa_full_tokens_ratio") is None
                        and cfg.swa_full_tokens_ratio is None
                    ):
                        declare_resolution(
                            server_args,
                            "apply_deepseek_v4_defaults",
                            swa_full_tokens_ratio=0.09,
                            _swa_full_tokens_ratio_explicitly_set=True,
                        )
                    if (
                        raw_input.get("swa_prefix_tails") is None
                        and cfg.swa_prefix_tails is None
                    ):
                        declare_resolution(
                            server_args,
                            "apply_deepseek_v4_defaults",
                            swa_prefix_tails=1024,
                        )
                elif (
                    raw_input.get("swa_prefix_tails") is None
                    and cfg.swa_prefix_tails is None
                ):
                    declare_resolution(
                        server_args,
                        "apply_deepseek_v4_defaults",
                        swa_prefix_tails=1536,
                    )

    if cfg.max_running_requests is None and cfg.speculative_algorithm is None:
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
    if model_config_of(server_args).hf_config.model_type != "deepseek_v41":
        # The CP-aware sparse prefill chunk cache is validated on V4.1 only.
        logger.warning(
            "Disabling SGLANG_OPT_FLASHMLA_SPARSE_PREFILL because DeepSeekV4 "
            "context parallelism is enabled."
        )
        envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.set(False)
    logger.warning(
        f"Enable Context Parallel for DeepSeekV4, "
        f"strategy={cfg.cp_strategy}, "
        f"attn_dp_size={cfg.attn_dp_size}, moe_dense_tp_size={cfg.moe_dense_tp_size}, "
        f"attn_cp_size={cfg.attn_cp_size}, ep_size={cfg.ep_size}, tp_size={cfg.tp_size}"
    )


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
    if (
        cfg.dsv4_attn_backend == "trtllm"
        and cfg.cuda_graph_config.prefill.backend
        not in (Backend.DISABLED, Backend.BREAKABLE)
    ):
        raise ValueError(
            "DeepSeek-V4.1 TRT-LLM requires --cuda-graph-backend-prefill "
            "disabled or breakable"
        )
    if cfg.enable_encoder_swa_bounded_replay:
        incompatible = (
            (
                "hardware other than CUDA or gfx950",
                not (
                    get_platform().is_cuda
                    or (get_platform().is_hip and is_gfx95_supported())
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
            ("LoRA", cfg.enable_lora),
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

    incompatible = (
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
                    (get_platform().is_hip and cfg.moe_a2a_backend == "none")
                    or (
                        get_platform().is_cuda
                        and cfg.moe_a2a_backend in ("none", "megamoe")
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
