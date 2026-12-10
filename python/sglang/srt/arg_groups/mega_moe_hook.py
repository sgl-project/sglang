from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    attn_tp_size_of,
    get_platform,
    num_dp_ranks_of,
)
from sglang.srt.utils.common import ceil_align, ceil_div, parse_connector_type

logger = logging.getLogger(__name__)


def handle_mega_moe(server_args: ServerArgs) -> None:
    handle_moe_runner_backend_alias(server_args)
    check_mega_moe_compat(server_args)


def check_mega_moe_compat(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        # The fused kernel has no dispatch_a / combine_a split for TBO / SBO.
        raise ValueError(
            "--moe-a2a-backend megamoe has no two-batch / single-batch overlap "
            "decomposition; disable --enable-two-batch-overlap and "
            "--enable-single-batch-overlap."
        )
    platform = get_platform()
    if not (
        (platform.is_cuda and (platform.is_sm90 or platform.is_sm100))
        or platform.is_hip
    ):
        raise ValueError(
            "--moe-a2a-backend megamoe needs a CUDA SM90 GPU (block-FP8 experts) "
            "or an SM100-class GPU (MXFP4 / NVFP4 experts); it runs DeepGEMM "
            "kernels over CUDA symmetric memory. On ROCm it runs aiter MegaMoEv2 "
            "(MegaMoEGfx1250 on gfx1250)."
        )


# MoE blocks with no fused-MoE fallback under megamoe.
MEGA_MOE_NO_FALLBACK_ARCHS = frozenset(
    {
        "DeepseekV4ForCausalLM",
        ERNIE5_5_MOE_ARCH,
        "KimiK31ForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "MellumForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def mega_moe_needs_token_budget(
    model_arch: str, hf_quant_config: dict, quantization: str | None
) -> bool:
    # NVFP4 experts are repacked into the mega layout at load: no fallback.
    nvfp4_experts = quantization in (
        "modelopt_fp4",
        "minimax_m3_nvfp4",
    ) or "FP4" in str(hf_quant_config.get("quant_algo", ""))
    return model_arch in MEGA_MOE_NO_FALLBACK_ARCHS or nvfp4_experts


def validate_mega_moe_token_budget_for_model(server_args: ServerArgs) -> None:
    # Runs after speculative resolution so the decode / verify bound is final.
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe" or cfg.encoder_only:
        return
    validate_flydsl_decode_capacity(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    model_config = model_config_of(server_args)
    model_arch = model_config.hf_config.architectures[0]
    if mega_moe_needs_token_budget(
        model_arch, model_config.hf_quant_config, cfg.quantization
    ):
        from sglang.srt.configs.hybrid_arch import mambaish_config

        validate_mega_moe_token_budget(
            server_args,
            model_arch,
            has_state_cache=mambaish_config(model_config) is not None,
        )


# An automatically sized request pool holds at most this many requests per
# attention-DP worker (KVCacheConfigurator.resolve_max_num_reqs, and
# kv.sizing._request_estimate under unified memory).
_AUTO_MAX_REQUESTS_PER_WORKER = 4096


def _requests_per_rank(cfg, max_running_requests: int) -> int:
    """Share one attention-DP rank gets of a request cap summed over all
    attention-DP workers, rounded up to a multiple of its attention TP size."""
    return ceil_align(
        max_running_requests // cfg.attn_dp_size,
        cfg.tp_size // cfg.attn_dp_size,
    )


# Hybrid architectures with a Mamba/linear-attention state pool, used as a
# fallback when validate_mega_moe_token_budget is called without a ModelConfig.
_HYBRID_STATE_CACHE_ARCHS = frozenset(
    {
        "InternS2PreviewForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "KimiK3ForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def _has_state_cache(
    server_args: ServerArgs | None, model_label: str, has_state_cache: bool | None
) -> bool:
    if has_state_cache is not None:
        return has_state_cache
    model_config = getattr(server_args, "_model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    if (
        model_config is not None
        and hasattr(model_config, "linear_attn_registry_result")
        and hasattr(hf_config, "get_text_config")
    ):
        from sglang.srt.configs.hybrid_arch import mambaish_config

        if mambaish_config(model_config) is not None:
            return True
    return model_label in _HYBRID_STATE_CACHE_ARCHS


def _mamba_slots_per_request(cfg) -> int:
    """Mirror unified StateSlotStrategy or static KVCacheConfigurator._calculate_mamba_ratio."""
    from sglang.srt.arg_groups.model_override_base import (
        decode_state_free_radix_of,
        launches_before_result_of,
        mamba_extra_buffer_of,
    )
    from sglang.srt.arg_groups.overrides import mamba_extra_buffer_lazy_of
    from sglang.srt.mem_cache.allocation_sizing import get_mamba_tracking_slots

    extra_buffer = mamba_extra_buffer_of(cfg)
    overlap = launches_before_result_of(cfg)
    lazy = mamba_extra_buffer_lazy_of(cfg)
    skip_decode_lock = envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.get()
    if cfg.enable_unified_memory:
        from sglang.srt.mem_cache.kv.state_policy import StateSlotStrategy

        return StateSlotStrategy(
            radix_cache=not cfg.disable_radix_cache,
            decode_only=cfg.disaggregation_mode == "decode",
            extra_buffer=extra_buffer,
            overlap=overlap,
            lazy=lazy,
            skip_decode_lock=skip_decode_lock,
        ).slots_per_request()

    from sglang.srt.mem_cache.kv_cache_configurator import (
        MAMBA_CACHE_BASE_RATIO_DROP_ON_SKIP,
        MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO,
        MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_BUFFER,
    )

    if cfg.disable_radix_cache or decode_state_free_radix_of(cfg):
        return 1
    if envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.get():
        if not extra_buffer:
            return 1
        return 1 + get_mamba_tracking_slots(
            extra_buffer=True, overlap=overlap, lazy=lazy
        )
    base = MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO - (
        MAMBA_CACHE_BASE_RATIO_DROP_ON_SKIP if skip_decode_lock else 0
    )
    if extra_buffer:
        additional = get_mamba_tracking_slots(
            extra_buffer=True, overlap=overlap, lazy=lazy
        )
    elif skip_decode_lock:
        additional = MAMBA_CACHE_V2_ADDITIONAL_RATIO_NO_BUFFER
    else:
        additional = 0
    return base + additional


def _effective_request_cap(
    cfg,
    request_cap: int | None,
    *,
    has_state_cache: bool = False,
) -> int | None:
    """Clamp a request cap by explicit --max-total-tokens and state-cache limits,
    matching KVCacheConfigurator."""
    attn_dp_size = cfg.attn_dp_size
    max_total_tokens = cfg.max_total_tokens
    if max_total_tokens is not None and max_total_tokens > 0:
        kv_cap = max(1, max_total_tokens // 2) * attn_dp_size
        request_cap = min(request_cap, kv_cap) if request_cap is not None else kv_cap
    if has_state_cache:
        max_mamba_cache_size = cfg.max_mamba_cache_size
        if max_mamba_cache_size is not None and max_mamba_cache_size > 0:
            per_worker_slots = max_mamba_cache_size // attn_dp_size
            ratio = _mamba_slots_per_request(cfg)
            mamba_cap = max(1, per_worker_slots // ratio) * attn_dp_size
            request_cap = (
                min(request_cap, mamba_cap) if request_cap is not None else mamba_cap
            )
    return request_cap


def _max_decode_tokens_per_request(server_args: ServerArgs | None, cfg) -> int:
    """Largest per-request verify/decode width, accounting for adaptive spec."""
    if not cfg.speculative_algorithm:
        return 1
    max_draft_tokens = None
    if server_args is not None:
        from sglang.srt.arg_groups.overrides import max_speculative_num_draft_tokens

        max_draft_tokens = max_speculative_num_draft_tokens(server_args)
    return max(max_draft_tokens or 1, cfg.speculative_num_draft_tokens or 1)


def mega_moe_decode_tokens_per_rank(
    cfg,
    *,
    effective_request_cap: int | None = None,
    tokens_per_request: int | None = None,
) -> int:
    cg_config = cfg.cuda_graph_config
    decode_max_bs = (cg_config.decode.max_bs if cg_config is not None else 0) or 0
    if effective_request_cap is None:
        effective_request_cap = cfg.max_running_requests
    if effective_request_cap is not None:
        per_rank_requests = _requests_per_rank(cfg, effective_request_cap)
        decode_max_bs = min(decode_max_bs, per_rank_requests)
    if tokens_per_request is None:
        tokens_per_request = (
            (cfg.speculative_num_draft_tokens or 1) if cfg.speculative_algorithm else 1
        )
    return decode_max_bs * tokens_per_request


def flydsl_decode_tokens_per_rank(cfg) -> int | None:
    """Rows of the largest decode-step forward on one rank, or None while the
    request cap is still to be sized from memory.

    Eager batches and decode graph buckets are both capped at the per-rank
    request pool; a request runs at most max(draft tokens, top-k) rows
    (verify and draft extend, draft decode).
    """
    if cfg.max_running_requests is None:
        return None
    requests = cfg.max_running_requests
    if attn_dp_enabled_of(cfg):
        requests //= cfg.attn_dp_size
    tokens_per_req = 1
    if cfg.speculative_algorithm:
        tokens_per_req = max(
            cfg.speculative_num_draft_tokens or 1, cfg.speculative_eagle_topk or 1
        )
    return requests * tokens_per_req


def validate_flydsl_decode_capacity(server_args: ServerArgs) -> None:
    if not get_platform().is_hip:
        return
    decode_mtpr = envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get()
    if decode_mtpr <= 0 or decode_mtpr >= envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get():
        # Off, one merged capacity, or rejected when the capacities are built.
        return
    cfg = resolving_view(server_args)
    if cfg.disaggregation_mode == "prefill":
        return
    if cfg.attn_cp_size > 1:
        raise ValueError(
            "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR is not supported with "
            "attention context parallelism (--attn-cp-size > 1); set it to 0."
        )
    decode_tokens = flydsl_decode_tokens_per_rank(cfg)
    if decode_tokens is None:
        raise ValueError(
            "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR needs --max-running-requests "
            "to bound the largest decode / verify forward on one rank."
        )
    if decode_tokens > decode_mtpr:
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR={decode_mtpr} must cover the "
            "largest decode / verify forward on one rank: max running requests "
            f"per DP rank x tokens per request = {decode_tokens}. Raise it to a "
            f"power of two of at least {decode_tokens} or lower "
            "--max-running-requests."
        )


def _gathered_buffer_required_of(cfg) -> bool:
    """dp_attention.require_gathered_buffer under the megamoe backend, read from
    the resolving config."""
    attn_dp = attn_dp_enabled_of(cfg)
    num_dp_ranks = num_dp_ranks_of(cfg)
    mlp_gather = attn_dp and (
        cfg.moe_dense_tp_size is None
        or not cfg.enable_dp_lm_head
        or cfg.moe_dense_tp_size > cfg.tp_size // num_dp_ranks
    )
    attn_gather = not cfg.disable_attn_tp_gather and (
        not attn_dp or num_dp_ranks < cfg.tp_size
    )
    return mlp_gather or attn_gather


def _ernie_moe_rows_per_rank(cfg, rows: int, *, sharded: bool) -> int:
    """Rows one rank's MegaMoE call routes when its DP group runs ``rows`` rows
    (Ernie5_5DecoderLayer._forward_ffn)."""
    attn_tp_size = attn_tp_size_of(cfg)
    if attn_tp_size == 1:
        return rows
    if sharded:
        # _forward_moe_attn_tp_shard routes this rank's rows / attn_tp_size slice.
        return -(-rows // attn_tp_size)
    if attn_dp_enabled_of(cfg):
        # Unsharded split heads gather every DP group's rows before the MoE.
        return rows * cfg.attn_dp_size
    return rows


def _eagle_draft_extend_graph_rows(
    cfg, *, tokens_per_request: int | None = None
) -> int:
    """Rows of the largest EAGLE draft-extend graph, 0 when none is captured
    (EAGLEWorkerV2 init_cuda_graphs, get_batch_sizes_to_capture)."""
    decode = cfg.cuda_graph_config.decode if cfg.cuda_graph_config else None
    if (
        decode is None
        or decode.backend == "disabled"
        or not decode.bs
        or envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
    ):
        return 0
    # get_cuda_graph_batch_size_alignment's filter; megamoe rules out two-batch
    # overlap, the factor it also counts.
    mul_base = attn_tp_size_of(cfg) if _gathered_buffer_required_of(cfg) else 1
    if mul_base % cfg.attn_cp_size != 0:
        mul_base *= cfg.attn_cp_size
    largest_bs = max((bs for bs in decode.bs if bs % mul_base == 0), default=0)
    if cfg.max_running_requests is not None:
        max_requests = _requests_per_rank(cfg, cfg.max_running_requests)
        if max(decode.bs) > max_requests:
            # The runner captures the request cap in place of the larger buckets.
            largest_bs = max_requests
    if tokens_per_request is None:
        tokens_per_request = cfg.speculative_num_draft_tokens or 1
    return largest_bs * tokens_per_request


def _ernie_moe_decode_rows_per_rank(
    cfg, decode_tokens: int, *, tokens_per_request: int | None = None
) -> int:
    rows = _ernie_moe_rows_per_rank(
        cfg, decode_tokens, sharded=_gathered_buffer_required_of(cfg)
    )
    draft_a2a_backend = cfg.speculative_moe_a2a_backend or cfg.moe_a2a_backend
    if (
        cfg.speculative_algorithm in ("EAGLE", "NEXTN")
        and draft_a2a_backend == "megamoe"
    ):
        # The draft-extend graph leaves its batch unsharded; eager draft extend shards.
        draft_extend_rows = _ernie_moe_rows_per_rank(
            cfg,
            _eagle_draft_extend_graph_rows(cfg, tokens_per_request=tokens_per_request),
            sharded=False,
        )
        rows = max(rows, draft_extend_rows)
    return rows


def _prefill_graph_max_tokens(cfg) -> int:
    """Largest token bucket the prefill CUDA graph runner will capture."""
    graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config is not None else None
    if graph is None or graph.backend == "disabled":
        return 0
    return max(graph.bs) if graph.bs else (graph.max_bs or 0)


def _sparse_ffn_shards_over_attn_tp(cfg) -> bool:
    """Whether a layer_boundary sparse FFN slices rows over attention TP.

    Matches ``layer_boundary.layout.batches_are_unpadded``: attention DP always
    pads and slices over attention TP (even with --disable-attn-tp-gather),
    while attn_dp_size == 1 leaves rows whole when --disable-attn-tp-gather.
    """
    attn_cp_size = cfg.attn_cp_size
    attn_tp_size = max(cfg.tp_size // cfg.attn_dp_size // attn_cp_size, 1)
    if attn_cp_size != 1 or attn_tp_size <= 1:
        return False
    return cfg.attn_dp_size > 1 or not cfg.disable_attn_tp_gather


_MINIMAX_M3_ARCHS = frozenset(
    {
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    }
)


def _decode_bypasses_mega_moe(cfg, model_label: str) -> bool:
    """True when non-speculative decode returns through another MoE runner
    instead of calling MegaMoE (MiniMaxM3MoE.trtllm_decode_with_mega_moe)."""
    return (
        model_label in _MINIMAX_M3_ARCHS
        and cfg.moe_runner_backend == "flashinfer_trtllm_routed"
        and not cfg.speculative_algorithm
    )


def validate_mega_moe_token_budget(
    server_args: ServerArgs,
    model_label: str,
    *,
    has_state_cache: bool | None = None,
) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return
    if get_platform().is_hip:
        return

    max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    if cfg.disaggregation_mode != "prefill" and not _decode_bypasses_mega_moe(
        cfg, model_label
    ):
        state_cache = _has_state_cache(server_args, model_label, has_state_cache)
        request_cap = cfg.max_running_requests
        if request_cap is None:
            request_cap = _AUTO_MAX_REQUESTS_PER_WORKER * cfg.attn_dp_size
        request_cap = _effective_request_cap(
            cfg, request_cap, has_state_cache=state_cache
        )
        tokens_per_request = _max_decode_tokens_per_request(server_args, cfg)
        decode_tokens = mega_moe_decode_tokens_per_rank(
            cfg,
            effective_request_cap=request_cap,
            tokens_per_request=tokens_per_request,
        )
        eager_requests = _requests_per_rank(cfg, request_cap)
        decode_tokens = max(decode_tokens, eager_requests * tokens_per_request)
        if model_label == ERNIE5_5_MOE_ARCH:
            decode_tokens = _ernie_moe_decode_rows_per_rank(
                cfg, decode_tokens, tokens_per_request=tokens_per_request
            )
        elif _sparse_ffn_shards_over_attn_tp(cfg):
            attn_tp_size = cfg.tp_size // cfg.attn_dp_size
            decode_tokens = ceil_div(decode_tokens, attn_tp_size)
        if max_tokens_per_rank < decode_tokens:
            cap_note = ""
            if request_cap is not None:
                cap_note = f", request cap = {request_cap}"
                if cfg.max_running_requests is None:
                    cap_note += " (automatic)"
            raise ValueError(
                f"{model_label} with MegaMoE requires "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to cover the "
                "largest decode / verify forward on one rank. Current values: "
                f"largest decode / verify rows on one rank = {decode_tokens}, "
                f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
                f"{max_tokens_per_rank}{cap_note}. Raise the env var to at least "
                f"{decode_tokens} or lower --cuda-graph-max-bs / "
                "--max-running-requests / --speculative-num-draft-tokens."
            )
    if cfg.disaggregation_mode == "decode":
        # Decode nodes ignore --chunked-prefill-size, but an explicitly enabled
        # prefill CUDA graph still captures EXTEND buckets through MegaMoE.
        prefill_graph_tokens = _prefill_graph_max_tokens(cfg)
        if prefill_graph_tokens > 0:
            if cfg.enable_prefill_cp:
                prefill_graph_rows = ceil_div(prefill_graph_tokens, cfg.attn_cp_size)
            elif model_label == ERNIE5_5_MOE_ARCH:
                prefill_graph_rows = _ernie_moe_rows_per_rank(
                    cfg,
                    prefill_graph_tokens,
                    sharded=_gathered_buffer_required_of(cfg),
                )
            elif _sparse_ffn_shards_over_attn_tp(cfg):
                prefill_graph_rows = ceil_div(
                    prefill_graph_tokens, cfg.tp_size // cfg.attn_dp_size
                )
            else:
                prefill_graph_rows = prefill_graph_tokens
            if max_tokens_per_rank < prefill_graph_rows:
                raise ValueError(
                    f"{model_label} with MegaMoE requires "
                    "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to "
                    "cover the largest enabled prefill CUDA graph bucket on "
                    f"one rank. Current values: largest prefill graph rows on "
                    f"one rank = {prefill_graph_rows}, "
                    "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
                    f"{max_tokens_per_rank}. Raise the env var to at least "
                    f"{prefill_graph_rows} or lower the prefill CUDA graph "
                    "bucket sizes."
                )
        return

    if cfg.pp_size > 1 and cfg.enable_dynamic_chunking:
        return

    if cfg.chunked_prefill_size is None or cfg.chunked_prefill_size <= 0:
        raise ValueError(
            f"{model_label} with MegaMoE requires chunked prefill to be enabled. "
            "Set --chunked-prefill-size to a positive value; "
            "--chunked-prefill-size=-1 is unsafe because MegaMoE's per-rank "
            "token requirement would not have a strict prefill-forward bound."
        )

    prefill_tokens = cfg.chunked_prefill_size
    from sglang.srt.configs.model_config import KIMI_K3_ARCHS

    kimi = model_label in KIMI_K3_ARCHS
    if kimi:
        prefill_tokens = max(
            prefill_tokens,
            cfg.max_prefill_tokens or 0,
            _prefill_graph_max_tokens(cfg),
        )
        # Kimi repacks its experts at load and has no non-mega fallback, so the
        # whole prefill forward must fit the MegaMoE workspace of the EP group.
        ep_capacity = max_tokens_per_rank * (cfg.ep_size or 1)
        if prefill_tokens > ep_capacity:
            raise ValueError(
                f"{model_label} with MegaMoE has no non-mega MoE fallback, so the "
                f"largest prefill forward ({prefill_tokens} tokens, from "
                "--chunked-prefill-size / --max-prefill-tokens / the prefill "
                "CUDA graph buckets) must not exceed "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK x ep_size = "
                f"{max_tokens_per_rank} x {cfg.ep_size or 1} = {ep_capacity}. "
                "Lower --chunked-prefill-size or raise the env var."
            )

    if cfg.enable_prefill_cp:
        token_partition_size = cfg.attn_cp_size
        token_partition_name = "attn_cp_size"
        token_alignment = token_partition_size if kimi else 1
        local_chunked_prefill_size = (
            prefill_tokens + token_partition_size - 1
        ) // token_partition_size
    elif attn_dp_enabled_of(cfg):
        token_partition_size = cfg.attn_dp_size
        token_partition_name = "attn_dp_size (already applied)"
        token_alignment = max(
            cfg.tp_size // cfg.attn_dp_size // cfg.attn_cp_size,
            1,
        )
        local_chunked_prefill_size = cfg.chunked_prefill_size
        if cfg.attn_cp_size == 1 and token_alignment > 1:
            local_chunked_prefill_size = max(
                local_chunked_prefill_size,
                _prefill_graph_max_tokens(cfg),
            )
            if model_label == ERNIE5_5_MOE_ARCH and not _gathered_buffer_required_of(
                cfg
            ):
                token_alignment = 1
                token_partition_name = "none (unsharded ERNIE FFN)"
                local_chunked_prefill_size = _ernie_moe_rows_per_rank(
                    cfg, local_chunked_prefill_size, sharded=False
                )
            else:
                token_partition_size, token_alignment = token_alignment, 1
                token_partition_name = "attn_tp_size (after attention DP)"
                local_chunked_prefill_size = ceil_div(
                    local_chunked_prefill_size, token_partition_size
                )
    elif kimi and cfg.tp_size // cfg.attn_cp_size > 1:
        token_partition_size = cfg.tp_size // cfg.attn_cp_size
        token_partition_name = "attn_tp_size (SP-MoE rows)"
        token_alignment = 1
        local_chunked_prefill_size = (
            prefill_tokens + token_partition_size - 1
        ) // token_partition_size
    else:
        # Pure TP and PP with static chunking are handled here.
        token_partition_size = 1
        token_partition_name = "none"
        # global_num_tokens will ceil_align to attn_tp_size so the validation needs to do alignment as well
        token_alignment = max(
            cfg.tp_size // token_partition_size // cfg.attn_cp_size,
            1,
        )
        local_chunked_prefill_size = prefill_tokens

    if local_chunked_prefill_size <= 0:
        raise ValueError(
            f"{model_label} with MegaMoE requires a positive effective per-rank "
            "chunked prefill size. "
            f"Current values: chunked_prefill_size="
            f"{cfg.chunked_prefill_size}, "
            f"token_partition={token_partition_name}, "
            f"token_partition_size={token_partition_size}."
        )

    required_tokens_per_rank = (
        (local_chunked_prefill_size + token_alignment - 1)
        // token_alignment
        * token_alignment
    )
    if max_tokens_per_rank < required_tokens_per_rank:
        raise ValueError(
            f"{model_label} with MegaMoE requires "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to "
            "cover each rank's effective prefill token budget. "
            f"Current values: chunked_prefill_size="
            f"{cfg.chunked_prefill_size}, "
            f"token_partition={token_partition_name}, "
            f"token_partition_size={token_partition_size}, "
            f"token_alignment={token_alignment}, "
            f"required_per_rank={required_tokens_per_rank}, "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
            f"{max_tokens_per_rank}. Set "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to at "
            f"least {required_tokens_per_rank}, or lower "
            "--chunked-prefill-size until the effective per-rank budget fits."
        )


def handle_moe_runner_backend_alias(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_runner_backend != "megamoe":
        return

    if cfg.moe_a2a_backend not in (None, "none", "megamoe"):
        logger.warning(
            "--moe-runner-backend megamoe is an alias for "
            "--moe-a2a-backend megamoe; overriding "
            "--moe-a2a-backend %s.",
            cfg.moe_a2a_backend,
        )
    declare_resolution(
        server_args,
        "handle_moe_runner_backend_alias",
        moe_runner_backend="auto",
        moe_a2a_backend="megamoe",
    )
