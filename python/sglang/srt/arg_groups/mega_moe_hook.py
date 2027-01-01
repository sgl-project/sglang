from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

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
from sglang.srt.utils.common import ceil_align, parse_connector_type

logger = logging.getLogger(__name__)


def handle_mega_moe(server_args: ServerArgs) -> None:
    handle_moe_runner_backend_alias(server_args)
    check_mega_moe_compat(server_args)


def check_aiter_mega_moe_tp_compat(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if not cfg.enable_aiter_mega_moe_tp:
        return
    from sglang.srt.layers.moe.aiter_mega_moe_tp import comm_options

    # TP > 8 and the token window are checked by the kernel when it is built.
    unsupported = (
        (not get_platform().is_hip, "a non-ROCm platform"),
        (cfg.tp_size < 2, "--tp-size < 2 (the kernel fuses the TP all-reduce)"),
        (cfg.ep_size > 1 or cfg.moe_dp_size > 1, "expert or MoE data parallelism"),
        (cfg.moe_a2a_backend not in (None, "none"), "an MoE all-to-all backend"),
        (cfg.pp_size > 1, "pipeline parallelism"),
        (cfg.nnodes > 1, "multi-node TP (hipIpc symmetric memory is single-node)"),
        (attn_dp_enabled_of(cfg) or cfg.attn_cp_size > 1, "attention DP or CP"),
        (cfg.enable_attn_tp_input_scattered, "scattered attention TP input"),
        (
            cfg.enable_layernorm_sp,
            "LayerNorm sequence parallelism (each TP rank holds its own token rows)",
        ),
        (cfg.enable_two_batch_overlap, "two-batch overlap"),
        (cfg.enable_single_batch_overlap, "single-batch overlap"),
        (cfg.enable_hierarchical_cache, "HiCache (its copy streams share the GPU)"),
        (cfg.enable_lora, "LoRA (its MoE wrappers would be bypassed)"),
        (cfg.speculative_algorithm is not None, "speculative decoding"),
        (
            cfg.enable_deterministic_inference,
            "deterministic inference (the batch token count selects the MoE kernel)",
        ),
    )
    for failed, reason in unsupported:
        if failed:
            raise ValueError(
                f"--enable-aiter-mega-moe-tp is not supported with {reason}."
            )
    comm_options(envs.SGLANG_AITER_MEGA_MOE_TP_COMM_DTYPE.get())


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
    if platform.is_sail:
        from sglang.srt.hardware_backend.sail.moe.mega_moe import validate_mega_moe

        validate_mega_moe(platform.device_sm)
    elif not (
        (platform.is_cuda and (platform.is_sm90 or platform.is_sm100))
        or platform.is_hip
    ):
        raise ValueError(
            "--moe-a2a-backend megamoe needs a CUDA SM90 GPU (block-FP8 / MXFP4 experts) "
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


def validate_mega_moe_token_budget_for_model(
    server_args: ServerArgs, draft_runner=None
) -> None:
    # Runs after speculative resolution so the decode / verify bound is final.
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe.mega_moe_config import validate_config

        return validate_config(server_args, draft_runner)
    if draft_runner is not None:
        return
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe" or cfg.encoder_only:
        return
    validate_flydsl_decode_capacity(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    model_config = model_config_of(server_args)
    model_arch = model_config.hf_config.architectures[0]
    sm90_mxfp4 = (
        get_platform().is_sm90
        and model_config.is_fp4_experts
        and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
    )
    if sm90_mxfp4 or mega_moe_needs_token_budget(
        model_arch, model_config.hf_quant_config, cfg.quantization
    ):
        validate_mega_moe_token_budget(server_args, model_arch, sm90_mxfp4=sm90_mxfp4)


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


def mega_moe_decode_tokens_per_rank(cfg) -> int:
    cg_config = cfg.cuda_graph_config
    decode_max_bs = (cg_config.decode.max_bs if cg_config is not None else 0) or 0
    if cfg.max_running_requests is not None:
        per_rank_requests = _requests_per_rank(cfg, cfg.max_running_requests)
        decode_max_bs = min(decode_max_bs, per_rank_requests)
    num_tokens_per_req = (
        (cfg.speculative_num_draft_tokens or 1) if cfg.speculative_algorithm else 1
    )
    return decode_max_bs * num_tokens_per_req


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


def _eagle_draft_extend_graph_rows(cfg) -> int:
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
    return largest_bs * (cfg.speculative_num_draft_tokens or 1)


def _max_ernie_per_rank_requests(
    view: Any,
    tokens_per_req: int,
    max_tokens_per_rank: int,
    *,
    sharded: bool,
) -> int:
    attn_tp_size = attn_tp_size_of(view)
    if attn_tp_size > 1:
        if sharded:
            return (max_tokens_per_rank * attn_tp_size) // tokens_per_req
        if attn_dp_enabled_of(view):
            return max_tokens_per_rank // (tokens_per_req * view.attn_dp_size)
    return max_tokens_per_rank // tokens_per_req


def a2a_max_running_requests_for_budget(
    view: Any,
    backend: str,
    tokens_per_req: int,
    max_tokens_per_rank: int,
    *,
    model_arch: str | None,
    draft_a2a_backend: str | None = None,
) -> int:
    """Largest global request cap whose per-rank A2A decode/verify rows fit the budget."""
    attn_dp_size = max(int(view.attn_dp_size or 1), 1)
    attn_tp_size = max(int(view.tp_size or 1) // attn_dp_size, 1)
    unsharded_per_rank = max_tokens_per_rank // tokens_per_req
    if model_arch == ERNIE5_5_MOE_ARCH:
        limits: list[int] = []
        if view.moe_a2a_backend == backend:
            sharded = _gathered_buffer_required_of(view)
            if backend == "megamoe":
                limits.append(
                    _max_ernie_per_rank_requests(
                        view,
                        tokens_per_req,
                        max_tokens_per_rank,
                        sharded=sharded,
                    )
                )
            else:
                # Non-MegaMoE validators (e.g. FlashInfer/DeepEP v2) budget full
                # per-DP-rank decode tokens without dividing by attn_tp_size.
                limits.append(unsharded_per_rank)
                if not sharded:
                    limits.append(
                        _max_ernie_per_rank_requests(
                            view,
                            tokens_per_req,
                            max_tokens_per_rank,
                            sharded=False,
                        )
                    )
        effective_draft = (
            draft_a2a_backend
            if draft_a2a_backend is not None
            else (view.speculative_moe_a2a_backend or view.moe_a2a_backend)
        )
        decode = view.cuda_graph_config.decode if view.cuda_graph_config else None
        draft_extend_graph_active = (
            decode is None or decode.backend != "disabled"
        ) and not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
        if (
            view.speculative_algorithm in ("EAGLE", "EAGLE3", "NEXTN")
            and effective_draft == backend
            and draft_extend_graph_active
        ):
            limits.append(
                _max_ernie_per_rank_requests(
                    view,
                    tokens_per_req,
                    max_tokens_per_rank,
                    sharded=False,
                )
            )
        per_rank = min(limits) if limits else unsharded_per_rank
        return (per_rank // attn_tp_size) * attn_tp_size * attn_dp_size

    per_rank = unsharded_per_rank
    if backend == "megamoe" and not get_platform().is_hip:
        per_rank = (per_rank // attn_tp_size) * attn_tp_size
    return per_rank * attn_dp_size


def _ernie_moe_decode_rows_per_rank(cfg, decode_tokens: int) -> int:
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
            cfg, _eagle_draft_extend_graph_rows(cfg), sharded=False
        )
        rows = max(rows, draft_extend_rows)
    return rows


def validate_mega_moe_token_budget(
    server_args: ServerArgs, model_label: str, *, sm90_mxfp4: bool = False
) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return
    if get_platform().is_hip:
        return

    max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    if cfg.disaggregation_mode != "prefill":
        request_cap = cfg.max_running_requests
        if (sm90_mxfp4 or model_label == ERNIE5_5_MOE_ARCH) and request_cap is None:
            request_cap = _AUTO_MAX_REQUESTS_PER_WORKER * cfg.attn_dp_size
        decode_tokens = mega_moe_decode_tokens_per_rank(cfg)
        if request_cap is not None and (
            sm90_mxfp4
            or model_label in ("KimiK31ForConditionalGeneration", ERNIE5_5_MOE_ARCH)
        ):
            # Repacked experts need the eager batch to fit even past the last graph.
            eager_requests = _requests_per_rank(cfg, request_cap)
            tokens_per_request = (
                (cfg.speculative_num_draft_tokens or 1)
                if cfg.speculative_algorithm
                else 1
            )
            decode_tokens = max(decode_tokens, eager_requests * tokens_per_request)
        if model_label == ERNIE5_5_MOE_ARCH:
            decode_tokens = _ernie_moe_decode_rows_per_rank(cfg, decode_tokens)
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
        # decode node will skip the check because decode bs is not relevant with --chunk-prefill-size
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
        prefill_tokens = max(prefill_tokens, getattr(cfg, "max_prefill_tokens", 0) or 0)
        graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
        if graph is not None and graph.backend != "disabled":
            prefill_tokens = max(
                prefill_tokens, graph.max_bs or 0, max(graph.bs or [0])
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
