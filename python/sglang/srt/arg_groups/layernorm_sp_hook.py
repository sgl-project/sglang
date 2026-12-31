from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

from sglang.kernels.arch import current_arch
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform

logger = logging.getLogger(__name__)


def handle_layernorm_sp(server_args: ServerArgs) -> None:
    """Validate --enable-layernorm-sp against the resolved parallelism config.

    Runs in the resolution pipeline rather than in the layers so a model that
    does not use layer boundaries rejects the flag instead of ignoring it.
    """
    cfg = resolving_view(server_args)
    use_megamoe = getattr(cfg, "enable_megamoe_for_layernorm_sp", False)
    if not cfg.enable_layernorm_sp:
        if use_megamoe:
            raise ValueError(
                "--enable-megamoe-for-layernorm-sp requires --enable-layernorm-sp."
            )
        if cfg.layernorm_sp_min_tokens:
            raise ValueError(
                "--layernorm-sp-min-tokens requires --enable-layernorm-sp."
            )
        if cfg.layernorm_sp_overlap_min_tokens > 0:
            raise ValueError(
                "--layernorm-sp-overlap-min-tokens requires --enable-layernorm-sp."
            )
        return
    architectures = model_config_of(server_args).hf_config.architectures
    architecture = architectures[0] if architectures else None
    validate_layernorm_sp(
        architecture=architecture,
        tp_size=cfg.tp_size,
        ep_size=cfg.ep_size,
        pp_size=cfg.pp_size,
        attn_cp_size=cfg.attn_cp_size,
        quantization=cfg.quantization,
        moe_a2a_backend=cfg.moe_a2a_backend,
        moe_runner_backend=cfg.moe_runner_backend,
        attn_dp_enabled=attn_dp_enabled_of(cfg),
        speculative_algorithm=cfg.speculative_algorithm,
        enable_megamoe_for_layernorm_sp=use_megamoe,
        enable_attn_tp_input_scattered=cfg.enable_attn_tp_input_scattered,
    )
    _handle_layernorm_sp_overlap(server_args, architecture)
    if architectures and architectures[0] in ("MuseSparkForConditionalGeneration",):
        if use_megamoe:
            if cfg.enable_mixed_chunk:
                raise ValueError(
                    "--enable-megamoe-for-layernorm-sp is incompatible with "
                    "--enable-mixed-chunk: mixed batches bypass SP prefill."
                )
            from sglang.srt.arg_groups.overrides import declare_resolution
            from sglang.srt.model_executor.cuda_graph_config import (
                Backend,
                Phase,
                with_phase,
            )

            validate_muse_megamoe_token_budget(
                tp_size=cfg.tp_size,
                chunked_prefill_size=cfg.chunked_prefill_size,
                max_prefill_tokens=cfg.max_prefill_tokens,
                capacity=envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
            )
            if cfg.pp_size != 1:
                raise ValueError(
                    "Muse MegaMoE LayerNorm SP requires pipeline parallel size 1."
                )
            # Breakable capture warms every bucket before capturing, so SP
            # workspaces, MegaMoE symmetric buffers and JIT kernels are ready.
            # Preserve the CUDA default as well as explicit breakable selection.
            # Other backends still use eager prefill; decode is unchanged.
            prefill_backend = Backend.DISABLED
            if cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:
                if cfg.chunked_prefill_size <= 0:
                    raise ValueError(
                        "Muse MegaMoE breakable prefill requires a positive "
                        "--chunked-prefill-size to bound SP workspace growth."
                    )
                capture_bs = cfg.cuda_graph_config.prefill.bs
                if not capture_bs or max(capture_bs) < cfg.chunked_prefill_size:
                    raise ValueError(
                        "Muse MegaMoE breakable prefill requires the largest "
                        "prefill capture bucket to cover --chunked-prefill-size; "
                        "a larger eager prefill could replace captured SP workspaces."
                    )
                prefill_backend = Backend.BREAKABLE
            validate_layernorm_sp_min_tokens(
                min_tokens=cfg.layernorm_sp_min_tokens,
                prefill_backend=prefill_backend,
                prefill_bs=cfg.cuda_graph_config.prefill.bs,
            )
            declare_resolution(
                server_args,
                "handle_layernorm_sp",
                cuda_graph_config=with_phase(
                    cfg.cuda_graph_config, Phase.PREFILL, backend=prefill_backend
                ),
            )
            logger.info(
                "Muse LayerNorm SP uses MegaMoE for prefill (CUDA graph: %s) "
                "and TRT-LLM with all-reduce for decode; sharing expert weights.",
                prefill_backend,
            )
            return

        if envs.SGLANG_MOE_NVFP4_DISPATCH.get():
            raise ValueError(
                "Muse Spark --enable-layernorm-sp requires "
                "SGLANG_MOE_NVFP4_DISPATCH=0 so FlashInfer A2A transports "
                "BF16 activations and sizes its workspace for the BF16 payload."
            )
    validate_layernorm_sp_min_tokens(
        min_tokens=cfg.layernorm_sp_min_tokens,
        prefill_backend=cfg.cuda_graph_config.prefill.backend,
        prefill_bs=cfg.cuda_graph_config.prefill.bs,
    )


def _handle_layernorm_sp_overlap(
    server_args: ServerArgs, architecture: Optional[str]
) -> None:
    """Validate --layernorm-sp-overlap-min-tokens (layers/layernorm_sp_overlap.py) and
    set the NCCL and HIP variables that an overlapped pass needs."""
    from sglang.srt.arg_groups.overrides import mamba_cache_chunk_size
    from sglang.srt.layers.layernorm_sp import SP_OVERLAP_ARCHITECTURES
    from sglang.srt.model_executor.cuda_graph_config import Backend

    cfg = resolving_view(server_args)
    min_tokens = cfg.layernorm_sp_overlap_min_tokens
    if min_tokens <= 0:
        return
    if architecture not in SP_OVERLAP_ARCHITECTURES:
        raise ValueError(
            "--layernorm-sp-overlap-min-tokens is only supported for "
            f"{sorted(SP_OVERLAP_ARCHITECTURES)}; got {architecture}."
        )
    is_hip = get_platform().is_hip
    # Measured on gfx950 only. Without AITER's mHC kernels (gfx1250, SGLANG_USE_AITER=0) the
    # side stream would run GEMMs beside the forward's, which can deadlock hipBLASLt
    # (sgl-project/sglang#52479).
    if is_hip and not (
        current_arch().hip.gcn_arch == "gfx950" and envs.SGLANG_USE_AITER.get()
    ):
        raise ValueError(
            "--layernorm-sp-overlap-min-tokens on ROCm requires gfx950 (MI350X / "
            "MI355X) and SGLANG_USE_AITER=1."
        )
    unsupported = {
        # The windows of the collectives hold one chunk.
        "--chunked-prefill-size -1": cfg.chunked_prefill_size <= 0,
        # RCCL uses the copy engines only within a node.
        "--nnodes > 1": cfg.nnodes > 1,
        # Workers of a running Ray cluster do not get the variables that are set below.
        "--use-ray": cfg.use_ray,
        # A decode server runs no prefill, unless it becomes a prefill server later.
        "--disaggregation-mode decode": (
            cfg.disaggregation_mode == "decode" and not cfg.enable_pd_role_switch
        ),
        # These are kept by row of the pass, and each block counts its rows from 0.
        "LoRA": cfg.enable_lora or cfg.lora_paths,
        "--enable-return-routed-experts": cfg.enable_return_routed_experts,
        "--enable-return-indexer-topk": cfg.enable_return_indexer_topk,
        "--expert-distribution-recorder-mode per_token": (
            cfg.expert_distribution_recorder_mode == "per_token"
        ),
        # The pass runs the stages of a decoder layer without the layer's forward.
        "--enable-return-aux-hidden-states": cfg.enable_return_aux_hidden_states,
        "--cpu-offload-gb": cfg.cpu_offload_gb > 0,
        "--offload-group-size": cfg.offload_group_size > 0,
        "--forward-hooks": cfg.forward_hooks,
        # A dump keeps one output per module: the second block's would replace the first's.
        "--debug-tensor-dump-output-folder": (
            cfg.debug_tensor_dump_output_folder is not None
        ),
        # The pass holds translated slot ids, which a block would translate again.
        "--enable-unified-memory": cfg.enable_unified_memory,
        # Where a request is cut depends on the other requests of the pass.
        "--enable-deterministic-inference": cfg.enable_deterministic_inference,
    }
    used = [name for name, is_used in unsupported.items() if is_used]
    if used:
        raise ValueError(
            f"--layernorm-sp-overlap-min-tokens does not support {', '.join(used)}."
        )

    prefill = cfg.cuda_graph_config.prefill
    captured = 0
    if prefill.backend != Backend.DISABLED:
        captured = max(prefill.bs or (0,))
    # The cut lies within a chunk of the middle.
    least_block = cfg.layernorm_sp_min_tokens + mamba_cache_chunk_size(server_args)
    least = max(captured + 1, 2 * least_block)
    if min_tokens < least:
        raise ValueError(
            f"--layernorm-sp-overlap-min-tokens must be at least {least}, got "
            f"{min_tokens}: a pass that replays a prefill CUDA graph (up to {captured} "
            "tokens) is not cut, and each of the two token blocks must itself run SP "
            "(--layernorm-sp-min-tokens)."
        )
    if min_tokens > cfg.chunked_prefill_size:
        raise ValueError(
            f"--layernorm-sp-overlap-min-tokens is {min_tokens}, but no prefill pass "
            f"has more tokens than --chunked-prefill-size {cfg.chunked_prefill_size}."
        )
    if not os.environ.get("NCCL_CUMEM_ENABLE"):  # empty: RCCL's default, which is off
        os.environ["NCCL_CUMEM_ENABLE"] = "1"
    require_copy_engines()
    if is_hip:
        _keep_hip_hardware_queues(uses_hicache=cfg.enable_hierarchical_cache)


def require_copy_engines() -> None:
    """Raise if a variable of this process keeps NCCL from the copy engines. The workers
    call it too: RCCL also returns windows that its copy engines do not serve."""
    # NCCL uses the copy engines for symmetric windows (cuMem, NCCL_WIN_ENABLE) under the
    # zero CTA policy. Otherwise its kernels run, on the one channel of CopyEngineCollectives:
    # far slower, and the all-to-all of RCCL 2.30.4 can hang.
    policy = os.environ.get("NCCL_CTA_POLICY") or "ZERO"
    has_zero = policy == "2" or "ZERO" in policy.upper().split("|")
    for name, needed, is_set in (
        ("NCCL_CUMEM_ENABLE", "1", os.environ.get("NCCL_CUMEM_ENABLE") == "1"),
        ("NCCL_WIN_ENABLE", "1", os.environ.get("NCCL_WIN_ENABLE") in (None, "", "1")),
        ("NCCL_CTA_POLICY", "ZERO", has_zero),
    ):
        if not is_set:
            raise ValueError(
                f"--layernorm-sp-overlap-min-tokens needs {name}={needed}, got "
                f"{os.environ.get(name)} (from the environment, or from an earlier server "
                "in this process): NCCL would not use the copy engines."
            )


def _keep_hip_hardware_queues(*, uses_hicache: bool) -> None:
    # By default an idle HIP stream gives its hardware queue back; with more streams than
    # queues, as with HiCache, the side stream can then return on the forward's, and the two
    # run in turn. The workers are spawned later and inherit the variable.
    if "DEBUG_HIP_DYNAMIC_QUEUES" not in os.environ:
        os.environ["DEBUG_HIP_DYNAMIC_QUEUES"] = "0"
        logger.info(
            "Set DEBUG_HIP_DYNAMIC_QUEUES=0 for --layernorm-sp-overlap-min-tokens."
        )
    elif os.environ["DEBUG_HIP_DYNAMIC_QUEUES"] != "0" and uses_hicache:
        logger.warning(
            "DEBUG_HIP_DYNAMIC_QUEUES=%s was set explicitly; with "
            "--enable-hierarchical-cache, --layernorm-sp-overlap-min-tokens can then "
            "lose its overlap for minutes at a time. Unset it or set it to 0.",
            os.environ["DEBUG_HIP_DYNAMIC_QUEUES"],
        )


def validate_layernorm_sp_min_tokens(
    *, min_tokens: int, prefill_backend, prefill_bs
) -> None:
    """--layernorm-sp-min-tokens against the prefill CUDA graphs it will run under.

    A captured prefill graph took the SP or the replicated path for its bucket
    size, and replays a pass of fewer tokens padded up to that bucket, while the
    exit gather outside the graph decides on the real count. With the threshold
    a captured bucket, or at or above the largest one, a pass and its bucket
    fall on the same side of it.
    """
    from sglang.srt.model_executor.cuda_graph_config import Backend

    if min_tokens < 0:
        raise ValueError(f"--layernorm-sp-min-tokens must be >= 0; got {min_tokens}.")
    if min_tokens == 0 or prefill_backend == Backend.DISABLED:
        return
    buckets = sorted(int(b) for b in prefill_bs or ())
    if buckets and min_tokens < buckets[-1] and min_tokens not in buckets:
        raise ValueError(
            f"--layernorm-sp-min-tokens {min_tokens} must be one of the captured "
            f"prefill CUDA graph buckets {buckets}, or at or above the largest: a "
            "replayed graph would otherwise take a path its exit gather does not."
        )


def validate_layernorm_sp(
    *,
    architecture: Optional[str],
    tp_size: int,
    attn_dp_enabled: bool,
    speculative_algorithm: Optional[str],
    pp_size: int = 1,
    ep_size: int = 1,
    attn_cp_size: int = 1,
    quantization: Optional[str] = None,
    moe_a2a_backend: str = "none",
    moe_runner_backend: str = "auto",
    enable_megamoe_for_layernorm_sp: bool = False,
    enable_attn_tp_input_scattered: bool = False,
) -> None:
    """Fail loud for unsupported / incompatible configs. Callers gate on the flag."""
    from sglang.srt.layers.layernorm_sp import (
        KIMI_K3_SP_ARCHITECTURES,
        SP_SUPPORTED_ARCHITECTURES,
        is_muse_spark_architecture,
    )

    if enable_megamoe_for_layernorm_sp and not is_muse_spark_architecture(architecture):
        raise ValueError("--enable-megamoe-for-layernorm-sp supports only Muse Spark.")
    if architecture not in SP_SUPPORTED_ARCHITECTURES:
        raise ValueError(
            "--enable-layernorm-sp is only supported for "
            f"{sorted(SP_SUPPORTED_ARCHITECTURES)}; got {architecture}."
        )
    if tp_size <= 1:
        raise ValueError(
            "--enable-layernorm-sp requires tp_size > 1: there is no sequence to "
            "shard across a single TP rank."
        )
    if architecture and architecture.startswith("Qwen4Exp"):
        if ep_size != tp_size:
            raise ValueError(
                "--enable-layernorm-sp requires ep_size == tp_size for Qwen4Exp; "
                f"got ep_size={ep_size}, tp_size={tp_size}."
            )
        if attn_cp_size != 1:
            raise ValueError(
                "--enable-layernorm-sp requires attn_cp_size == 1 for Qwen4Exp; "
                f"got attn_cp_size={attn_cp_size}."
            )
    if architecture in KIMI_K3_SP_ARCHITECTURES and attn_cp_size != 1:
        raise ValueError(
            "--enable-layernorm-sp requires attn_cp_size == 1 for Kimi-K3; "
            f"got attn_cp_size={attn_cp_size}."
        )
    if architecture == "Glm5NextForConditionalGeneration":
        _validate_glm5_next_layernorm_sp(
            attn_cp_size=attn_cp_size,
            moe_a2a_backend=moe_a2a_backend,
            enable_attn_tp_input_scattered=enable_attn_tp_input_scattered,
        )
    if is_muse_spark_architecture(architecture):
        if (tp_size, ep_size) not in ((4, 4), (8, 8)):
            raise ValueError(
                "Muse Spark --enable-layernorm-sp requires TP4/EP4 or TP8/EP8; "
                f"got TP{tp_size}/EP{ep_size}."
            )
        # MegaMoE shares TRT-LLM expert weights for both BF16 and NVFP4.
        # The standalone FlashInfer A2A path remains restricted to NVFP4.
        if quantization != "modelopt_fp4" and not (
            quantization is None and enable_megamoe_for_layernorm_sp
        ):
            raise ValueError(
                "Muse Spark --enable-layernorm-sp requires serialized NVFP4 "
                "weights with --quantization modelopt_fp4, or BF16 weights with "
                "--enable-megamoe-for-layernorm-sp."
            )
        if enable_megamoe_for_layernorm_sp:
            if moe_a2a_backend not in ("none", "flashinfer_nvlink_one_sided"):
                raise ValueError(
                    "Muse MegaMoE prefill requires --moe-a2a-backend none or flashinfer_nvlink_one_sided; "
                    "MegaMoE performs its own dispatch/combine and decode uses all-reduce."
                )
        elif moe_a2a_backend != "flashinfer_nvlink_one_sided":
            raise ValueError(
                "Muse Spark --enable-layernorm-sp requires "
                "--moe-a2a-backend flashinfer_nvlink_one_sided."
            )
        if moe_runner_backend != "flashinfer_trtllm":
            raise ValueError(
                "Muse Spark --enable-layernorm-sp requires "
                "--moe-runner-backend flashinfer_trtllm."
            )
    if attn_dp_enabled:
        raise ValueError(
            "--enable-layernorm-sp is not compatible with attention DP: "
            "SP shards the sequence across the full TP group, which under DP "
            "attention spans data-parallel groups holding different sequences."
        )
    gathers_aux_hidden_states = (
        is_muse_spark_architecture(architecture) and speculative_algorithm == "DFLASH"
    ) or (
        architecture in KIMI_K3_SP_ARCHITECTURES
        and speculative_algorithm in ("DFLASH", "DSPARK")
    )
    # MTP reads no auxiliary states, only the final ones the exit gather returns.
    is_glm5_next_mtp = (
        architecture == "Glm5NextForConditionalGeneration"
        and speculative_algorithm == "EAGLE"
    )
    if speculative_algorithm is not None and not (
        gathers_aux_hidden_states or is_glm5_next_mtp
    ):
        raise ValueError(
            "--enable-layernorm-sp supports speculative decoding only with "
            "GLM-5.3-Flash MTP, Muse Spark DFLASH and Kimi-K3 DFLASH / DSPARK: other "
            "models/algorithms do not gather the sequence-sharded auxiliary "
            "hidden states."
        )
    if pp_size > 1:
        raise ValueError(
            "--enable-layernorm-sp is not compatible with pipeline parallelism: "
            "only the first rank's stack starts the sequence-sharded region, so "
            "the next rank would receive a stream it does not expect."
        )


def _validate_glm5_next_layernorm_sp(
    *,
    attn_cp_size: int,
    moe_a2a_backend: str,
    enable_attn_tp_input_scattered: bool,
) -> None:
    # GLM's SP layer runs attention and the FFN on gathered rows over the TP
    # group; these modes move or split those rows themselves.
    if attn_cp_size != 1:
        raise ValueError(
            "--enable-layernorm-sp requires attn_cp_size == 1 for GLM-5.3-Flash; "
            f"got attn_cp_size={attn_cp_size}."
        )
    if moe_a2a_backend != "none":
        raise ValueError(
            "--enable-layernorm-sp requires --moe-a2a-backend none for "
            f"GLM-5.3-Flash; got {moe_a2a_backend}."
        )
    if enable_attn_tp_input_scattered:
        raise ValueError(
            "--enable-layernorm-sp and --enable-attn-tp-input-scattered both "
            "shard GLM-5.3-Flash's token rows; enable one of them."
        )


def validate_muse_megamoe_token_budget(
    *, tp_size: int, chunked_prefill_size: int, max_prefill_tokens: int, capacity: int
) -> None:
    """Size the shared MegaMoE buffer for the largest SP prefill shard."""
    budget = chunked_prefill_size if chunked_prefill_size > 0 else max_prefill_tokens
    if capacity <= 0 or budget <= 0:
        raise ValueError(
            "Muse MegaMoE requires positive prefill and per-rank token budgets."
        )
    per_rank = (budget + tp_size - 1) // tp_size
    if per_rank > capacity:
        raise ValueError(
            f"Muse MegaMoE needs {per_rank} tokens per rank, exceeding capacity {capacity}; "
            "increase SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK "
            "or reduce --chunked-prefill-size."
        )
