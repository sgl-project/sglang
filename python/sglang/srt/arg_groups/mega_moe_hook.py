from __future__ import annotations

import json
import logging
import math
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    max_prefill_buffer_tokens,
)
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


_EXCL = ("exclude_modules", "ignore", "ignored_layers", "modules_to_not_convert")

_KNOWN_NON_FP4_ROUTED_EXPERT_ALGOS = frozenset(
    {
        "FP8",
        "FP8_PB_WO",
        "FP8_BLOCK_SCALES",
        "MXFP8",
        "INT8",
        "INT8_SQ",
        "INT4_AWQ",
        "W4A8_AWQ",
        "Q8_0",
        "IQ2_XXS",
        "BF16",
        "FP16",
        "BFLOAT16",
        "FLOAT16",
        "NONE",
        "UNQUANTIZED",
    }
)

_SM100_MEGA_MOE_FP8_ROUTED_EXPERT_ALGOS = frozenset(
    {
        "FP8_PB_WO",
        "FP8_BLOCK_SCALES",
        "MXFP8",
    }
)


def _iter_excl_patterns(val) -> list[str]:
    if isinstance(val, str):
        return [val] if val else []
    if isinstance(val, (list, tuple, set)):
        return [p for p in val if isinstance(p, str) and p]
    return []


def _merge_quant_configs(
    base: dict, incoming: dict, *, replace_quantized_layers: bool = False
) -> dict:
    """Merge two unwrapped quantization config dicts without losing metadata.

    - Exclusion lists (``_EXCL``) take an order-preserving union of non-empty strings
      (normalizing single-string or malformed scalar values to ``list[str]``) so an
      empty list in an inner layer or sidecar cannot wipe out exclusions.
    - ``quantized_layers`` dicts are replaced by ``incoming`` when
      ``replace_quantized_layers=True`` and ``incoming`` supplies a non-empty dict
      (matching ``weight_utils._get_quant_config`` sidecar precedence for incomplete
      inline configs), and otherwise merged.
    - Meaningful non-empty scalar/mapping values from ``incoming`` win over ``base``,
      while empty/None values do not clobber existing outer/base metadata.
    """
    merged = dict(base)
    for k in _EXCL:
        if k in merged or k in incoming:
            combined: list[str] = []
            seen: set[str] = set()
            for src in (merged.get(k), incoming.get(k)):
                for item in _iter_excl_patterns(src):
                    if item not in seen:
                        seen.add(item)
                        combined.append(item)
            merged[k] = combined
    for k, v in incoming.items():
        if k == "quantization" or k in _EXCL:
            continue
        if k == "quantized_layers":
            if isinstance(v, dict):
                if replace_quantized_layers and v:
                    merged[k] = dict(v)
                elif isinstance(merged.get(k), dict):
                    merged[k] = {**merged[k], **v}
                else:
                    merged[k] = dict(v)
        elif v in (None, "", {}, []):
            if k not in merged or merged[k] in (None, "", {}, []):
                merged[k] = v
        else:
            merged[k] = v
    return merged


def _unwrap_quant_config(quant_config: dict | None) -> dict:
    """Pure-config unwrap of flat/nested ModelOpt quantization configs (no torch).

    Preserves outer metadata across arbitrary ``"quantization"`` nesting, guards
    against cyclic dicts via visited object IDs, and ignores non-dict
    ``"quantization"`` values (e.g. ``None``) rather than discarding sibling keys.
    """
    if not isinstance(quant_config, dict):
        return {}
    merged: dict = {}
    cur: dict | None = quant_config
    seen: set[int] = set()
    while isinstance(cur, dict) and id(cur) not in seen:
        seen.add(id(cur))
        layer = {k: v for k, v in cur.items() if k != "quantization"}
        merged = _merge_quant_configs(merged, layer)
        nxt = cur.get("quantization")
        cur = nxt if isinstance(nxt, dict) else None
    return merged


def _norm_quant(qcfg: dict, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    raw_algo = qcfg.get("quant_algo")
    algo = raw_algo.strip().upper() if isinstance(raw_algo, str) else ""
    if algo == "MIXED_PRECISION":
        return "modelopt_mixed"
    if "FP4" in algo:
        return "modelopt_fp4"
    method = qcfg.get("quant_method")
    return method if isinstance(method, str) and method else None


def _raw_quant_config(hf_cfg, path, rev, fallback, quant) -> dict:
    txt = getattr(hf_cfg, "text_config", None)
    raw = (
        getattr(hf_cfg, "quantization_config", None)
        or getattr(txt, "quantization_config", None)
        or getattr(hf_cfg, "compression_config", None)
    )
    raw_src = (
        raw
        if isinstance(raw, dict)
        else (fallback if isinstance(fallback, dict) else {})
    )
    if not path:
        return _unwrap_quant_config(raw_src)

    # Match weight_utils._get_quant_config: decide inline vs sidecar on the RAW
    # top-level inline dict BEFORE unwrapping nested "quantization" sections.
    unwrapped_inline = _unwrap_quant_config(raw_src) if raw_src else {}
    mixed = _norm_quant(unwrapped_inline, quant) == "modelopt_mixed"
    mixed_incomplete = mixed and (
        "quantized_layers" not in raw_src
        or not raw_src.get("quantized_layers")
        or (
            "kv_cache_quant_algo" not in raw_src
            and "kv_cache_scheme" not in raw_src
        )
    )
    if raw_src and not mixed_incomplete:
        return unwrapped_inline

    fn = "hf_quant_config.json"
    qf = os.path.join(path, fn)
    local_sidecar = os.path.isfile(qf)
    if not local_sidecar and not (
        os.path.exists(path) or os.path.isabs(path) or path[0] == "."
    ):
        try:
            # lazy: huggingface_hub is only needed for remote/cached Hub IDs.
            import huggingface_hub as hub

            offline = hub.constants.HF_HUB_OFFLINE
            qf = hub.hf_hub_download(path, fn, revision=rev, local_files_only=offline)
        except Exception:
            qf = ""
    if qf and os.path.isfile(qf):
        try:
            with open(qf, encoding="utf-8") as f:
                raw_side = json.load(f)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to parse %s (%s); ignoring sidecar.", qf, exc)
            raw_side = None
        side = _unwrap_quant_config(raw_side) if isinstance(raw_side, dict) else {}
        if side:
            # Sidecar is authoritative whenever the raw inline config was
            # incomplete; retain top-level inline exclusions if present.
            top_excl = {k: raw_src[k] for k in _EXCL if k in raw_src}
            return _merge_quant_configs(
                top_excl, side, replace_quantized_layers=True
            )
    return unwrapped_inline


def _has_nvfp4_or_unknown_mixed_routed_experts(
    hf_quant_config: dict | None, quantization: str | None
) -> bool:
    """Pure-config check (zero torch/CUDA imports) for NVFP4 routed experts.

    Covers flat/nested/hf_quant_config.json layouts. Under ``modelopt_mixed`` /
    ``MIXED_PRECISION``, returns True whenever any routed expert entry uses
    NVFP4/FP4, or conservatively True when ``quantized_layers`` is missing,
    empty, only contains ``shared_expert`` entries, or has a routed expert
    entry whose ``quant_algo`` is missing, non-string, blank, or not in the
    confirmed non-FP4 algorithm set.
    """
    qcfg = _unwrap_quant_config(hf_quant_config)
    norm_quant = _norm_quant(qcfg, quantization)
    raw_algo = qcfg.get("quant_algo")
    algo = raw_algo.strip().upper() if isinstance(raw_algo, str) else ""
    raw_moe_algo = qcfg.get("moe_quant_algo")
    moe_algo = raw_moe_algo.strip().upper() if isinstance(raw_moe_algo, str) else ""

    if norm_quant in ("modelopt_fp4", "minimax_m3_nvfp4") or "FP4" in algo:
        return True
    if norm_quant != "modelopt_mixed" and algo != "MIXED_PRECISION":
        return False
    if "FP4" in moe_algo:
        return True

    quantized_layers = qcfg.get("quantized_layers")
    if not isinstance(quantized_layers, dict) or not quantized_layers:
        # Conservative safety: cannot confirm absence of NVFP4 routed experts.
        return True

    routed_entries = [
        info
        for name, info in quantized_layers.items()
        if ".experts" in name and "shared_expert" not in name
    ]
    if not routed_entries:
        # Only shared_expert or non-expert entries: cannot confirm no NVFP4 routed experts.
        return True

    for info in routed_entries:
        if not isinstance(info, dict):
            return True
        entry_algo = info.get("quant_algo")
        if not isinstance(entry_algo, str):
            return True
        layer_algo = entry_algo.strip().upper()
        if (
            not layer_algo
            or "FP4" in layer_algo
            or layer_algo not in _KNOWN_NON_FP4_ROUTED_EXPERT_ALGOS
        ):
            return True
    return False


def _is_sm100_block_fp8_or_mxfp8_experts(
    hf_quant_config: dict | None, quantization: str | None
) -> bool:
    if not get_platform().is_sm100:
        return False
    qcfg = _unwrap_quant_config(hf_quant_config)
    wbs = qcfg.get("weight_block_size")
    if (
        quantization == "mxfp8"
        or _norm_quant(qcfg, quantization) == "mxfp8"
        or (isinstance(wbs, (list, tuple)) and list(wbs) == [128, 128])
    ):
        return True
    raw_algo = qcfg.get("quant_algo")
    algo = raw_algo.strip().upper() if isinstance(raw_algo, str) else ""
    raw_moe_algo = qcfg.get("moe_quant_algo")
    moe_algo = raw_moe_algo.strip().upper() if isinstance(raw_moe_algo, str) else ""
    if (
        algo in _SM100_MEGA_MOE_FP8_ROUTED_EXPERT_ALGOS
        or moe_algo in _SM100_MEGA_MOE_FP8_ROUTED_EXPERT_ALGOS
    ):
        return True
    norm_quant = _norm_quant(qcfg, quantization)
    if norm_quant != "modelopt_mixed" and algo != "MIXED_PRECISION":
        return False
    quantized_layers = qcfg.get("quantized_layers")
    if not isinstance(quantized_layers, dict) or not quantized_layers:
        return False
    for name, info in quantized_layers.items():
        if ".experts" not in name or "shared_expert" in name:
            continue
        if not isinstance(info, dict):
            continue
        entry_algo = info.get("quant_algo")
        if (
            isinstance(entry_algo, str)
            and entry_algo.strip().upper() in _SM100_MEGA_MOE_FP8_ROUTED_EXPERT_ALGOS
        ):
            return True
    return False


def mega_moe_needs_token_budget(
    model_arch: str, hf_quant_config: dict, quantization: str | None
) -> bool:
    # NVFP4 experts are repacked into the mega layout at load: no fallback.
    nvfp4_experts = _has_nvfp4_or_unknown_mixed_routed_experts(
        hf_quant_config, quantization
    )
    # Block-FP8 and MXFP8 experts are rebuilt into the mega layout on SM100: no fallback.
    block_fp8_experts = _is_sm100_block_fp8_or_mxfp8_experts(
        hf_quant_config, quantization
    )
    return (
        model_arch in MEGA_MOE_NO_FALLBACK_ARCHS or nvfp4_experts or block_fp8_experts
    )


def validate_mega_moe_token_budget_for_model(server_args: ServerArgs) -> None:
    # Runs after speculative resolution so the decode / verify bound is final,
    # and again at pipeline end after prefill graphs and token budgets settle.
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe" or cfg.encoder_only:
        return
    validate_flydsl_decode_capacity(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    model_config = model_config_of(server_args)
    model_arch = model_config.hf_config.architectures[0]
    quant = cfg.quantization or getattr(model_config, "quantization", None)
    qcfg = _raw_quant_config(
        model_config.hf_config,
        cfg.model_path,
        getattr(cfg, "revision", None),
        model_config.hf_quant_config,
        quant,
    )
    sm90_mxfp4 = (
        get_platform().is_sm90
        and model_config.is_fp4_experts
        and not envs.SGLANG_DSV4_FP4_DEQUANT.get()
    )
    nvfp4_experts = _has_nvfp4_or_unknown_mixed_routed_experts(qcfg, quant)
    block_fp8_experts = _is_sm100_block_fp8_or_mxfp8_experts(qcfg, quant)
    no_fallback_experts = (
        sm90_mxfp4
        or nvfp4_experts
        or block_fp8_experts
        or model_arch in ("KimiK31ForConditionalGeneration", ERNIE5_5_MOE_ARCH)
    )
    if sm90_mxfp4 or mega_moe_needs_token_budget(model_arch, qcfg, quant):
        validate_mega_moe_token_budget(
            server_args,
            model_arch,
            sm90_mxfp4=sm90_mxfp4,
            no_fallback_experts=no_fallback_experts,
        )


# An automatically sized request pool holds at most this many requests per
# attention-DP worker (KVCacheConfigurator.resolve_max_num_reqs, and
# kv.sizing._request_estimate under unified memory).
_AUTO_MAX_REQUESTS_PER_WORKER = 4096


def _auto_max_running_requests_per_worker(server_args, cfg) -> int:
    """Upper bound on per-DP-worker ``max_running_requests`` when omitted.

    Mirrors ``KVCacheConfigurator.resolve_max_num_reqs`` and
    ``sglang.srt.mem_cache.kv.sizing._request_estimate`` using the known
    startup bounds (``max_total_tokens``, ``context_len``, and post-capture
    auto KV sizing decode graph cap).
    """
    # lazy: kv_cache_configurator imports torch.
    from sglang.srt.mem_cache.kv_cache_configurator import (
        MIN_DEFAULT_MAX_RUNNING_REQUESTS,
    )

    context_len = getattr(cfg, "context_length", None)
    if not (
        isinstance(context_len, int)
        and not isinstance(context_len, bool)
        and context_len > 0
    ):
        context_len = None
        if server_args is not None:
            try:
                mc_ctx = getattr(model_config_of(server_args), "context_len", None)
                if (
                    isinstance(mc_ctx, int)
                    and not isinstance(mc_ctx, bool)
                    and mc_ctx > 0
                ):
                    context_len = mc_ctx
            except Exception:
                context_len = None

    max_total_tokens = getattr(cfg, "max_total_tokens", None)
    if (
        isinstance(max_total_tokens, int)
        and not isinstance(max_total_tokens, bool)
        and max_total_tokens > 0
    ):
        if context_len is not None:
            estimated = int(max_total_tokens / context_len * 512)
            estimated = max(
                min(estimated, _AUTO_MAX_REQUESTS_PER_WORKER),
                MIN_DEFAULT_MAX_RUNNING_REQUESTS,
            )
        else:
            estimated = _AUTO_MAX_REQUESTS_PER_WORKER
        per_worker = max(1, min(estimated, max(1, max_total_tokens // 2)))
    else:
        per_worker = _AUTO_MAX_REQUESTS_PER_WORKER

    decision = getattr(server_args, "_auto_kv_sizing_decision", None)
    if getattr(decision, "active", False) and cfg.disaggregation_mode != "prefill":
        decode_cfg = cfg.cuda_graph_config.decode if cfg.cuda_graph_config else None
        backend = getattr(decode_cfg, "backend", None)
        backend_val = getattr(backend, "value", backend)
        if decode_cfg is not None and backend_val != "disabled" and decode_cfg.max_bs:
            per_worker = min(per_worker, int(decode_cfg.max_bs))
    return per_worker


def _requests_per_rank(cfg, max_running_requests: int) -> int:
    """Share one attention-DP rank gets of a request cap summed over all
    attention-DP workers, rounded up to a multiple of its attention TP size.

    Note: unlike ``chunked_prefill_size`` (which ``parallel_hook.py`` divides by
    ``attn_dp_size`` in ``handle_data_parallelism``), ``max_running_requests``
    stays global across all attention-DP workers in ``resolving_view``.
    """
    return ceil_align(
        max(1, max_running_requests // cfg.attn_dp_size),
        cfg.tp_size // cfg.attn_dp_size,
    )


def _max_speculative_draft_tokens(cfg) -> int:
    if not cfg.speculative_algorithm:
        return 1
    draft_tokens = getattr(cfg, "speculative_num_draft_tokens", None) or 1
    if getattr(cfg, "speculative_adaptive", False):
        # lazy: adaptive_spec_params pulls spec_info (which imports torch).
        from sglang.srt.speculative.adaptive_spec_params import (
            resolve_candidate_steps_from_config,
        )

        candidate_steps = resolve_candidate_steps_from_config(
            cfg_path=getattr(cfg, "speculative_adaptive_config", None),
        )
        draft_tokens = max(draft_tokens, max(candidate_steps) + 1)
    return draft_tokens


def _verify_width(cfg) -> int:
    if not cfg.speculative_algorithm:
        return 1
    return max(
        _max_speculative_draft_tokens(cfg),
        getattr(cfg, "speculative_eagle_topk", None) or 1,
    )


def mega_moe_decode_tokens_per_rank(cfg) -> int:
    cg_config = cfg.cuda_graph_config
    decode_cfg = cg_config.decode if cg_config is not None else None
    if decode_cfg is None or getattr(decode_cfg, "backend", None) == "disabled":
        decode_max_bs = 0
    else:
        decode_max_bs = decode_cfg.max_bs or 0
        decode_bs = getattr(decode_cfg, "bs", None)
        if decode_bs:
            decode_max_bs = max(decode_max_bs, max(decode_bs))
    if cfg.max_running_requests is not None:
        per_rank_requests = _requests_per_rank(cfg, cfg.max_running_requests)
        decode_max_bs = min(decode_max_bs, per_rank_requests)
    return decode_max_bs * _verify_width(cfg)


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
    tokens_per_req = _verify_width(cfg)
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
    return largest_bs * _max_speculative_draft_tokens(cfg)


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
    server_args: ServerArgs,
    model_label: str,
    *,
    sm90_mxfp4: bool = False,
    no_fallback_experts: bool = False,
) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe":
        return
    if get_platform().is_hip:
        return

    is_no_fallback = (
        no_fallback_experts
        or sm90_mxfp4
        or model_label in ("KimiK31ForConditionalGeneration", ERNIE5_5_MOE_ARCH)
        or _has_nvfp4_or_unknown_mixed_routed_experts(
            None, getattr(cfg, "quantization", None)
        )
    )

    max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    if cfg.disaggregation_mode != "prefill":
        request_cap = cfg.max_running_requests
        if is_no_fallback and request_cap is None:
            request_cap = (
                _auto_max_running_requests_per_worker(server_args, cfg)
                * cfg.attn_dp_size
            )
        decode_tokens = mega_moe_decode_tokens_per_rank(cfg)
        if request_cap is not None and is_no_fallback:
            # Repacked experts need the eager batch to fit even past the last graph.
            eager_requests = _requests_per_rank(cfg, request_cap)
            decode_tokens = max(
                decode_tokens, max(1, eager_requests) * _verify_width(cfg)
            )
        if model_label == ERNIE5_5_MOE_ARCH:
            decode_tokens = _ernie_moe_decode_rows_per_rank(cfg, decode_tokens)
        elif getattr(cfg, "attn_dp_size", 1) > 1 or (
            hasattr(cfg, "ep_join_mode") and attn_dp_enabled_of(cfg)
        ):
            cp_size = getattr(cfg, "attn_cp_size", 1) or 1
            attn_tp_size = max(cfg.tp_size // cfg.attn_dp_size // cp_size, 1)
            if attn_tp_size > 1:
                decode_tokens = (decode_tokens + attn_tp_size - 1) // attn_tp_size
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

    if cfg.chunked_prefill_size is None or cfg.chunked_prefill_size <= 0:
        raise ValueError(
            f"{model_label} with MegaMoE requires chunked prefill to be enabled. "
            "Set --chunked-prefill-size to a positive value; "
            "--chunked-prefill-size=-1 is unsafe because MegaMoE's per-rank "
            "token requirement would not have a strict prefill-forward bound."
        )

    prefill_tokens = cfg.chunked_prefill_size
    if server_args is not None and hasattr(cfg, "enable_dynamic_chunking"):
        prefill_tokens = max(prefill_tokens, max_prefill_buffer_tokens(server_args))
    from sglang.srt.configs.model_config import KIMI_K3_ARCHS

    kimi = model_label in KIMI_K3_ARCHS
    if kimi and not attn_dp_enabled_of(cfg):
        prefill_tokens = max(
            prefill_tokens, getattr(cfg, "max_prefill_tokens", 0) or 0
        )
    if kimi or is_no_fallback:
        graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
        if graph is not None and graph.backend != "disabled":
            prefill_tokens = max(
                prefill_tokens, graph.max_bs or 0, max(graph.bs or [0])
            )
    if kimi:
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

    cp_size = getattr(cfg, "attn_cp_size", 1) or 1
    if cfg.enable_prefill_cp and cp_size > 1:
        token_partition_size = cp_size
        token_partition_name = "attn_cp_size"
        cp_strategy = getattr(cfg, "cp_strategy", None)
        # pad_logical_token_to_physical aligns each CP rank's shard to
        # attn_cp_size under interleave / interleave_bcg (global alignment
        # attn_cp_size**2) and to 2 * attn_cp_size under zigzag.
        if cp_strategy == "zigzag":
            cp_align = token_partition_size * 2
        elif cp_strategy == "interleave" or kimi or is_no_fallback:
            cp_align = token_partition_size
        else:
            cp_align = 1
        attn_tp_align = max(cfg.tp_size // cfg.attn_dp_size // cp_size, 1)
        token_alignment = math.lcm(cp_align, attn_tp_align)
        local_chunked_prefill_size = (
            prefill_tokens + token_partition_size - 1
        ) // token_partition_size
    elif attn_dp_enabled_of(cfg):
        attn_tp_size = max(
            cfg.tp_size // cfg.attn_dp_size // cp_size,
            1,
        )
        if attn_tp_size > 1:
            # Each DP group's prefill tokens scatter across its attn_tp_size EP
            # ranks before MoE dispatch.
            token_partition_size = cfg.attn_dp_size * attn_tp_size
            token_partition_name = "attn_dp_size (already applied) x attn_tp_size"
            token_alignment = 1
            local_chunked_prefill_size = (
                prefill_tokens + attn_tp_size - 1
            ) // attn_tp_size
        else:
            token_partition_size = cfg.attn_dp_size
            token_partition_name = "attn_dp_size (already applied)"
            token_alignment = 1
            local_chunked_prefill_size = prefill_tokens
    elif kimi and cfg.tp_size // cp_size > 1:
        token_partition_size = cfg.tp_size // cp_size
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
            cfg.tp_size // token_partition_size // cp_size,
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
    if cfg.enable_prefill_cp and cp_size > 1 and is_no_fallback:
        cp_strategy = getattr(cfg, "cp_strategy", None)
        pp_stage_cp_sizes = getattr(cfg, "pp_stage_cp_sizes", None) or ()
        pp_stage_cp_min_tokens = getattr(cfg, "pp_stage_cp_min_tokens", 0) or 0
        if pp_stage_cp_sizes and min(pp_stage_cp_sizes) <= 1:
            cp_inactive_tokens = prefill_tokens
        elif cp_strategy == "zigzag":
            # Zigzag CP falls back to unsharded prefill whenever any request in
            # the batch is shorter than 2 * cp_size (or on mixed chunks).
            cp_inactive_tokens = prefill_tokens
        elif cp_strategy == "interleave":
            # Interleave CP runs unsharded when total tokens < max(cp_size, min_tokens).
            threshold = max(cp_size, int(pp_stage_cp_min_tokens))
            cp_inactive_tokens = min(prefill_tokens, max(0, threshold - 1))
        else:
            cp_inactive_tokens = 0
        if cp_inactive_tokens > 0:
            unsharded_align = max(cfg.tp_size // cfg.attn_dp_size // cp_size, 1)
            required_tokens_per_rank = max(
                required_tokens_per_rank,
                ceil_align(cp_inactive_tokens, unsharded_align),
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
