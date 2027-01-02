from __future__ import annotations

import json
import logging
import os
from functools import cache
from typing import TYPE_CHECKING, Any, Callable, Optional

from sglang.srt.arg_groups.choices import (
    DFLASH_MLA_ONLY_DRAFT_BACKENDS,
    DRAFT_ATTENTION_BACKEND_CHOICES,
)
from sglang.srt.arg_groups.mega_moe_hook import (
    a2a_max_running_requests_for_budget,
)
from sglang.srt.arg_groups.model_override_base import (
    ResolvingConfig,
    attention_backends_of,
    dspark_dp_a2a_backends,
    intel_xpu_mha_limits,
    local_worker_gpu_ids,
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    _speculative_moe_runner_default,
    declare_resolution,
    flashinfer_a2a_max_dispatch_tokens_per_rank,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
    record_foreign_defaults,
    run_post_process_pass,
)
from sglang.srt.configs.attention_execution import (
    attention_dcp_size,
    resolve_triton_max_kv_splits,
)
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocation_sizing import req_to_token_row_width
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.speculative.draft_worker_common import build_draft_model_config
from sglang.srt.utils.device import (
    get_device_core_count,
    get_device_memory_capacity,
    is_gfx942_supported,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.dspark_components.dspark_config import (
        DSparkDraftConfig,
    )

logger = logging.getLogger(__name__)

_DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS = 48
_LARGE_VRAM_SPECULATIVE_MAX_RUNNING_REQUESTS = 128
_LARGE_VRAM_SPECULATIVE_VERIFY_TOKEN_BUDGET = 512
# matches memory_hook.py's 80 GB+ datacenter GPU tier (H100 reports ~81,559 MiB)
_LARGE_VRAM_THRESHOLD_MB = 60 * 1024
_SPECULATIVE_MAX_RUNNING_REQUESTS_ALIGN = 8
# Measured 5-phase speculative CUDA-graph captures consume ~3.0x the persistent
# static buffer bytes (fixed prefill graphs, capture buckets, and working pools).
# Keeping static buffers within 22% of non-static headroom (1 - mem_fraction_static)
# caps total capture near ~66% of headroom and leaves ~34% for activations and
# allocator slack while keeping 128 where buffer reclamation already suffices.
_SPECULATIVE_GRAPH_HEADROOM_FRACTION = 0.22


_A2A_DISPATCH_TOKEN_ENVS = {
    "deepep": envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
    "deepep_v2": envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
    "pplx": envs.SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
    "mori": envs.SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
    "mooncake": envs.SGLANG_MOONCAKE_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
    "nixl": envs.SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
}


def _draft_uses_own_a2a_backend(view: Any) -> bool:
    """Whether the worker builds its draft with ``--speculative-moe-a2a-backend``.

    Mirrors ``eagle_family_draft_moe_backends`` in ``spec_info.py``: single-layer
    EAGLE/EAGLE3/NEXTN, FROZEN_KV_MTP, and STANDALONE drafts honor the draft flag;
    multi-layer EAGLE, DSpark, DFlash, DFly, and other modes inherit the target.
    """
    algo = (view.speculative_algorithm or "").upper()
    if algo in ("FROZEN_KV_MTP", "STANDALONE"):
        return True
    if algo in ("EAGLE", "EAGLE3", "NEXTN"):
        return not view.enable_multi_layer_eagle
    return False


def _effective_draft_a2a_backend(view: Any) -> Optional[str]:
    """Effective MoE A2A backend the speculative draft worker runs, if any."""
    algo = (view.speculative_algorithm or "").upper()
    if algo in ("", "NONE", "NGRAM"):
        return None
    if _draft_uses_own_a2a_backend(view):
        if view.speculative_moe_a2a_backend is not None:
            return view.speculative_moe_a2a_backend
        if view.moe_a2a_backend == "flashinfer_megamoe":
            return "none"
    return view.moe_a2a_backend


def _active_a2a_backends(view: Any, draft_backend: Optional[str]) -> tuple[str, ...]:
    """Distinct active MoE A2A backends across target and speculative draft models."""
    active: list[str] = []
    for backend in (view.moe_a2a_backend, draft_backend):
        if backend not in (None, "none") and backend not in active:
            active.append(backend)
    return tuple(active)


def _a2a_decode_token_cap_per_rank(
    server_args: ServerArgs, backend: str
) -> Optional[int]:
    """Per-rank verify/decode token cap of an MoE A2A backend, if bounded."""
    env_var = _A2A_DISPATCH_TOKEN_ENVS.get(backend)
    if env_var is not None:
        return env_var.get()
    if backend == "flashinfer_nvlink_one_sided":
        return flashinfer_a2a_max_dispatch_tokens_per_rank(
            max_prefill_buffer_tokens(server_args)
        )
    if backend == "megamoe":
        if get_platform().is_hip:
            decode_mtpr = envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get()
            if 0 < decode_mtpr < envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get():
                return decode_mtpr
            return None
        return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return None


def _a2a_max_running_requests(
    server_args: ServerArgs,
    view: Any,
    tokens_per_req: int,
) -> Optional[int]:
    """Tightest global request cap across active target and draft MoE A2A backends."""
    draft_backend = _effective_draft_a2a_backend(view)
    active_backends = _active_a2a_backends(view, draft_backend)
    if not active_backends:
        return None
    architectures = model_config_of(server_args).hf_config.architectures
    model_arch = architectures[0] if architectures else None
    tightest: Optional[int] = None
    for backend in active_backends:
        a2a_token_cap = _a2a_decode_token_cap_per_rank(server_args, backend)
        if a2a_token_cap is None:
            continue
        backend_cap = a2a_max_running_requests_for_budget(
            view,
            backend,
            tokens_per_req,
            a2a_token_cap,
            model_arch=model_arch,
            draft_a2a_backend=draft_backend,
        )
        tightest = backend_cap if tightest is None else min(tightest, backend_cap)
    return tightest


def _effective_sliding_window(model_config: Any, view: Any, *, is_draft: bool) -> int:
    """Resolve the runner's effective sliding window size from model config and server args."""
    if is_draft and view.speculative_draft_window_size is not None:
        architectures = getattr(model_config.hf_config, "architectures", None) or ()
        if "LlamaForCausalLMEagle3" in architectures:
            return int(view.speculative_draft_window_size)
    return int(
        model_config.sliding_window_size
        or getattr(model_config, "attention_chunk_size", None)
        or 0
    )


def _triton_decode_value_dims(
    model_config: Any, *, sliding_window: int
) -> tuple[int, ...]:
    """Value widths allocated as float32 split-KV partials in TritonAttnBackend."""
    from sglang.srt.configs.model_config import AttentionArch

    if model_config.attention_arch == AttentionArch.MLA:
        return (int(model_config.kv_lora_rank),)
    full_v = int(model_config.v_head_dim)
    swa_v = int(model_config.swa_v_head_dim)
    if sliding_window > 0 and swa_v != full_v:
        return (full_v, swa_v)
    return (full_v,)


def _resolve_speculative_candidate_steps(view: Any) -> tuple[int, ...]:
    if not view.speculative_adaptive:
        return (int(view.speculative_num_steps or 1),)
    from sglang.srt.speculative.adaptive_spec_params import (
        resolve_candidate_steps_from_config,
    )

    return tuple(
        resolve_candidate_steps_from_config(cfg_path=view.speculative_adaptive_config)
    )


def _speculative_graph_buffer_bytes_per_req(
    server_args: ServerArgs,
    view: Any,
    draft_tokens: int,
    attn_dp_size: int,
) -> int:
    """Estimate per-rank static CUDA-graph buffer bytes per request for Triton
    speculative phases and rejection-sampling draft probabilities."""
    prefill_backend, decode_backend = attention_backends_of(view)
    spec_attn_mode = view.speculative_attention_mode
    target_verify_backend = (
        decode_backend if spec_attn_mode == "decode" else prefill_backend
    )
    draft_override = view.speculative_draft_attention_backend
    draft_decode_backend = draft_override or decode_backend
    draft_extend_backend = draft_override or target_verify_backend

    algo = (view.speculative_algorithm or "").upper()
    is_eagle_family = algo in ("EAGLE", "EAGLE3", "NEXTN", "STANDALONE")
    target_uses_triton = decode_backend == "triton" or (
        spec_attn_mode == "prefill" and prefill_backend == "triton"
    )
    draft_decode_uses_triton = (
        is_eagle_family
        and not view.enable_multi_layer_eagle
        and draft_decode_backend == "triton"
    )
    frozen_kv_uses_triton = algo == "FROZEN_KV_MTP" and draft_decode_backend == "triton"
    draft_extend_uses_triton = (
        is_eagle_family
        and not envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
        and draft_extend_backend == "triton"
    )
    dflash_draft_uses_triton = (
        algo in ("DFLASH", "DSPARK") and (draft_override or prefill_backend) == "triton"
    )
    uses_rejection_sampling = bool(
        view.speculative_use_rejection_sampling
    ) and algo in (
        "EAGLE",
        "EAGLE3",
        "NEXTN",
    )

    if not (
        target_uses_triton
        or draft_decode_uses_triton
        or frozen_kv_uses_triton
        or draft_extend_uses_triton
        or dflash_draft_uses_triton
        or uses_rejection_sampling
    ):
        return 0

    from sglang.srt.configs.model_config import AttentionArch

    target_config = model_config_of(server_args)
    context_len = int(view.context_length or target_config.context_len)
    vocab_size = int(target_config.vocab_size)
    topk = max(1, int(view.speculative_eagle_topk or 1))
    dcp_size = max(1, int(view.dcp_size or 1))
    row_width = req_to_token_row_width(
        context_len,
        page_size=max(1, int(view.page_size or 1)),
        attn_dcp_size=dcp_size,
        speculative_algorithm=algo,
        speculative_num_steps=int(view.speculative_num_steps or 1),
        speculative_eagle_topk=topk,
        max_draft_tokens=draft_tokens,
    )
    target_window = _effective_sliding_window(target_config, view, is_draft=False)
    # TboAttnBackend initializes the primary and both children with full max_bs.
    target_graph_copies = 3 if view.enable_two_batch_overlap else 1

    uses_draft_triton = (
        draft_decode_uses_triton or frozen_kv_uses_triton or draft_extend_uses_triton
    )
    if uses_draft_triton:
        draft_path = view.speculative_draft_model_path or view.model_path
        draft_revision = (
            view.speculative_draft_model_revision
            if view.speculative_draft_model_path
            else view.revision
        )
        draft_config = build_draft_model_config(
            server_args,
            target_model_config=target_config,
            draft_model_path=draft_path,
            draft_model_revision=draft_revision,
        )
        draft_window = _effective_sliding_window(draft_config, view, is_draft=True)
    else:
        draft_config = target_config
        draft_window = 0

    decode_partials_per_req = 0
    if draft_decode_uses_triton or frozen_kv_uses_triton:
        platform = get_platform()
        attn_tp_size = max(1, max(1, int(view.tp_size or 1)) // attn_dp_size)
        draft_dcp_size = attention_dcp_size(
            backend="triton",
            model_config=draft_config,
            dcp_size=dcp_size,
            is_draft_worker=True,
            is_dspark=algo == "DSPARK",
            is_hip=platform.is_hip,
        )
        local_heads = max(
            1,
            (draft_config.get_max_num_attention_heads() // attn_tp_size)
            * draft_dcp_size,
        )
        split_tile_size = (
            envs.SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE.get()
            if view.enable_deterministic_inference
            else view.triton_attention_split_tile_size
        )
        draft_use_mla = draft_config.attention_arch == AttentionArch.MLA
        sm_count = 0
        if (
            draft_use_mla
            and not platform.is_xpu
            and not (split_tile_size is not None and split_tile_size > 0)
        ):
            gpu_ids = local_worker_gpu_ids(view) or [int(view.base_gpu_id)]
            sm_count = max(get_device_core_count(gpu_id) for gpu_id in gpu_ids)
        max_kv_splits = resolve_triton_max_kv_splits(
            base_max_kv_splits=int(view.triton_attention_num_kv_splits or 8),
            max_kv_len=row_width,
            split_tile_size=split_tile_size,
            use_mla=draft_use_mla,
            sm_count=sm_count,
            is_xpu=platform.is_xpu,
            is_gfx942=is_gfx942_supported(),
        )
        value_dims = _triton_decode_value_dims(
            draft_config, sliding_window=draft_window
        )
        # float32 attn_logits (sum of value widths) + float32 attn_lse (1)
        decode_partials_per_req = (
            topk * local_heads * max_kv_splits * (sum(value_dims) + 1) * 4
        )

    total_bytes = 0
    for steps in _resolve_speculative_candidate_steps(view):
        verify_width = (steps + 1) if view.speculative_adaptive else draft_tokens

        # target_verify: kv_indices (int64) + window rail + FULL_MASK verify_mask (uint8)
        if target_uses_triton:
            target_bytes = (row_width + target_window) * 8 + verify_width * (
                row_width + verify_width
            )
            total_bytes += target_graph_copies * target_bytes

        # draft_extend: kv_indices (int64) + window rail, once per step in multi-layer EAGLE
        if draft_extend_uses_triton:
            extend_copies = steps if view.enable_multi_layer_eagle else 1
            total_bytes += extend_copies * (row_width + draft_window) * 8

        # DFLASH / DSPARK draft verify: compact table when draft window is set
        if dflash_draft_uses_triton:
            dflash_kv_len = (
                min(row_width, int(view.speculative_draft_window_size))
                if view.speculative_draft_window_size is not None
                else row_width
            )
            total_bytes += dflash_kv_len * 8

        # draft_decode: shared attn_logits + attn_lse + per-step full-width kv_indices
        if (draft_decode_uses_triton and steps > 1) or frozen_kv_uses_triton:
            if draft_decode_uses_triton:
                # TritonMultiStepDraftBackend allocates full req_to_token_pool row
                # width per step regardless of --speculative-draft-window-size.
                total_bytes += steps * topk * row_width * 8
                if draft_window > 0:
                    total_bytes += (
                        steps * topk * draft_window * 8
                        + (steps - 1) * topk * row_width * 8
                    )
            else:
                total_bytes += topk * (row_width + draft_window) * 8
            total_bytes += decode_partials_per_req

        # Rejection sampling draft_probs buffer + per-step outputs in graph pool
        if uses_rejection_sampling and steps > 0:
            total_bytes += steps * vocab_size * 4

    return total_bytes


def _vram_headroom_max_running_requests(
    server_args: ServerArgs,
    view: Any,
    gpu_mem_mb: int,
    draft_tokens: int,
    attn_dp_size: int,
) -> Optional[int]:
    """Bound global default ``max_running_requests`` so static speculative CUDA
    graph buffers fit within non-static VRAM headroom."""
    cg_config = view.cuda_graph_config
    if cg_config is not None and cg_config.decode.backend == Backend.DISABLED:
        return None
    auto_kv = getattr(server_args, "_auto_kv_sizing_decision", None)
    if auto_kv is not None and auto_kv.active:
        return None
    mem_fraction_static = view.mem_fraction_static
    if mem_fraction_static is None or not (0.0 < float(mem_fraction_static) < 1.0):
        return None

    bytes_per_req = _speculative_graph_buffer_bytes_per_req(
        server_args, view, draft_tokens, attn_dp_size
    )
    if bytes_per_req <= 0:
        return None

    non_static_bytes = (1.0 - float(mem_fraction_static)) * gpu_mem_mb * 1024 * 1024
    budget_bytes = non_static_bytes * _SPECULATIVE_GRAPH_HEADROOM_FRACTION
    per_rank_cap = int(budget_bytes // bytes_per_req)
    return (
        (per_rank_cap * attn_dp_size)
        // _SPECULATIVE_MAX_RUNNING_REQUESTS_ALIGN
        * _SPECULATIVE_MAX_RUNNING_REQUESTS_ALIGN
    )


def _default_speculative_max_running_requests(server_args: ServerArgs) -> int:
    """Resolve the default speculative max_running_requests without exceeding GPU or A2A budgets.

    Small-VRAM (<60 GiB), non-CUDA, and unknown-capacity devices keep the legacy 48 cap.
    On >=80 GiB CUDA/ROCm GPUs, scales up to 128 within a 512-token verify budget while
    staying within decode CUDA graph max_bs, MoE A2A dispatch token limits, and
    non-static VRAM headroom for Triton speculative CUDA graph buffers.
    """
    view = resolved_view(server_args)
    if not view.device.startswith("cuda"):
        return _DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS
    gpu_mem = get_device_memory_capacity(view.device)
    if gpu_mem is None or gpu_mem < _LARGE_VRAM_THRESHOLD_MB:
        return _DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS

    # 1. keep total verify tokens bounded so wide drafts (DFLASH 16, NGRAM 12,
    # large tree topk) do not grow logits and scratch allocations past headroom
    draft_tokens = (
        max_speculative_num_draft_tokens(server_args)
        or view.speculative_num_draft_tokens
    )
    if draft_tokens is None or draft_tokens <= 0:
        return _DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS
    tokens_per_req = max(int(draft_tokens), int(view.speculative_eagle_topk or 1))
    budget_reqs = (
        _LARGE_VRAM_SPECULATIVE_VERIFY_TOKEN_BUDGET
        // tokens_per_req
        // _SPECULATIVE_MAX_RUNNING_REQUESTS_ALIGN
        * _SPECULATIVE_MAX_RUNNING_REQUESTS_ALIGN
    )
    cap = min(_LARGE_VRAM_SPECULATIVE_MAX_RUNNING_REQUESTS, budget_reqs)
    if cap <= _DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS:
        return _DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS

    attn_dp_size = max(int(view.attn_dp_size or 1), 1)

    if view.disaggregation_mode != "prefill":
        # 2. stay inside decode CUDA graph max_bs so default batches never spill
        # to eager decode or invalidate auto_kv_sizing's recorded graph coverage
        cg_config = view.cuda_graph_config
        if (
            cg_config is not None
            and cg_config.decode.backend != Backend.DISABLED
            and cg_config.decode.max_bs
        ):
            cap = min(cap, int(cg_config.decode.max_bs) * attn_dp_size)

        # 3. stay inside every active target and draft MoE A2A per-rank token budget
        a2a_cap = _a2a_max_running_requests(server_args, view, tokens_per_req)
        if a2a_cap is not None:
            cap = min(cap, a2a_cap)

        # 4. stay inside non-static VRAM headroom for static Triton graph buffers
        vram_cap = _vram_headroom_max_running_requests(
            server_args, view, gpu_mem, int(draft_tokens), attn_dp_size
        )
        if vram_cap is not None:
            cap = min(cap, vram_cap)

    return max(_DEFAULT_SPECULATIVE_MAX_RUNNING_REQUESTS, cap)


def _declare_speculative_max_running_requests(
    server_args: ServerArgs, source: str
) -> None:
    if resolving_view(server_args).max_running_requests is not None:
        return
    max_running_requests = _default_speculative_max_running_requests(server_args)
    declare_resolution(
        server_args,
        source,
        max_running_requests=max_running_requests,
    )
    logger.warning(
        "Max running requests is reset to %d for speculative decoding. "
        "You can override this by explicitly setting --max-running-requests.",
        max_running_requests,
    )


def _should_auto_enable_hip_rejection_sampling(
    *,
    is_hip: bool,
    use_rejection_sampling: bool,
    algorithm: Optional[str],
    token_map: Optional[str],
    eagle_topk: int,
    accept_threshold_single: float,
    accept_threshold_acc: float,
    enable_deterministic_inference: bool,
    simulate_acc_len: float = -1.0,
) -> bool:
    """Whether HIP may default ``speculative_use_rejection_sampling`` on.

    Rejection sampling can now consume a reduced / hot draft vocab --
    ``eagle_worker_v2`` scatters ``q`` onto the target vocab through the d2t map
    -- but that path is not validated on ROCm, so auto-enabling is still withheld
    for EAGLE3 and for any EAGLE run that already has a token map. Passing the
    flag explicitly works.

    Also skip when ``SGLANG_SIMULATE_ACC_LEN`` is on: AgentX throughput still
    runs the real EAGLE verify then overwrites accept length, so the Triton
    chain sampler is paid for and thrown away.
    """
    return (
        is_hip
        and not use_rejection_sampling
        and algorithm == "EAGLE"
        and token_map is None
        and eagle_topk == 1
        and accept_threshold_single == 1.0
        and accept_threshold_acc == 1.0
        and not enable_deterministic_inference
        and simulate_acc_len <= 0
    )


def _disable_overlap_schedule_for_cpu(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if cfg.device != "cpu" or cfg.disable_overlap_schedule:
        return

    declare_resolution(
        server_args,
        "_disable_overlap_schedule_for_cpu",
        disable_overlap_schedule=True,
    )
    logger.warning(
        "Overlap schedule is not implemented for speculative decoding on CPU."
    )


def _resolve_speculative_algorithm_alias(
    speculative_algorithm: Optional[str],
    speculative_draft_model_path: Optional[str],
    trust_remote_code: bool = False,
    kwargs: Optional[dict] = {},
    target_model_path: Optional[str] = None,
    target_revision: Optional[str] = None,
    model_config_parser: str = "auto",
    speculative_draft_model_revision: Optional[str] = None,
) -> Optional[str]:
    """Resolve CLI speculative algorithm; NEXTN/EAGLE may become FROZEN_KV_MTP for Gemma4 assistant drafts."""

    is_gemma4_draft = False
    if speculative_draft_model_path:
        if speculative_algorithm == "DSPARK" and not kwargs:
            from sglang.srt.speculative.dspark_components.dspark_config import (
                load_dspark_hf_config,
            )

            cfg = load_dspark_hf_config(
                speculative_draft_model_path,
                trust_remote_code=trust_remote_code,
                revision=speculative_draft_model_revision,
                model_override_args={},
                model_config_parser=model_config_parser,
                target_model_path=target_model_path,
                target_revision=target_revision,
            )
        else:
            from sglang.srt.hf_transformers import get_config

            cfg = get_config(
                speculative_draft_model_path,
                trust_remote_code=trust_remote_code,
                allow_legacy_dspine=speculative_algorithm == "DSPINE",
                **{"revision": speculative_draft_model_revision, **kwargs},
            )
        draft_archs = getattr(cfg, "architectures", None) or []
        is_gemma4_draft = any(
            arch in ("Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM")
            for arch in draft_archs
        )

    if speculative_algorithm == "EAGLE3" and is_gemma4_draft:
        raise ValueError(
            "Gemma4AssistantForCausalLM draft requires "
            "--speculative-algorithm NEXTN or EAGLE; EAGLE3 is "
            "not supported for this draft architecture."
        )

    if speculative_draft_model_path:
        from sglang.srt.configs.dspine2 import is_qwen4_dspine2_draft_config

        if is_qwen4_dspine2_draft_config(cfg):
            if speculative_algorithm not in ("DSPINE", "DSPINE2", "DFLASH"):
                raise ValueError("Qwen4 DSpine2 requires --speculative-algorithm DSPINE2.")
            return "DSPINE2"
    if speculative_algorithm == "DSPINE2":
        raise ValueError("DSPINE2 requires a Qwen4DSpine2DraftModel checkpoint.")

    if speculative_algorithm == "DSPINE":
        if not speculative_draft_model_path or "DSpineDraftModel" not in (
            getattr(cfg, "architectures", None) or []
        ):
            raise ValueError("DSPINE requires a DSpineDraftModel checkpoint")
        return "DFLASH"

    if speculative_algorithm == "NEXTN" or speculative_algorithm == "EAGLE":
        if is_gemma4_draft:
            logger.info(
                "Detected Gemma4AssistantForCausalLM draft; "
                f"promoting --speculative-algorithm {speculative_algorithm} to FROZEN_KV_MTP."
            )
            return "FROZEN_KV_MTP"
        return "EAGLE"

    return speculative_algorithm


def handle_speculative_decoding(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if (
        cfg.speculative_draft_model_path is not None
        and cfg.speculative_draft_model_revision is None
    ):
        declare_resolution(
            server_args,
            "handle_speculative_decoding",
            speculative_draft_model_revision="main",
        )

    # Moved to the resolution pipeline (arg_groups/overrides.py:
    # _speculative_moe_runner_default), invoked here at its legacy slot.

    run_post_process_pass(server_args, _speculative_moe_runner_default)
    if cfg._speculative_moe_runner_backend_explicitly_set is None:
        # The record says whether the user passed the draft backend; unset, the
        # draft counts as explicit only when the target's backend was passed and
        # the draft resolved to that same backend.
        if server_args.speculative_moe_runner_backend is not None:
            explicit = server_args.speculative_moe_runner_backend != "auto"
        else:
            explicit = bool(cfg._moe_runner_backend_explicitly_set) and (
                cfg.speculative_moe_runner_backend == cfg.moe_runner_backend
            )
        declare_resolution(
            server_args,
            "handle_speculative_decoding",
            _speculative_moe_runner_backend_explicitly_set=explicit,
        )

    if cfg.speculative_algorithm is not None:
        declare_resolution(
            server_args,
            "handle_speculative_decoding",
            speculative_algorithm=cfg.speculative_algorithm.upper(),
        )

    kwargs = {}
    if cfg.speculative_algorithm == "DSPINE":
        kwargs["revision"] = cfg.speculative_draft_model_revision
        declare_resolution(
            server_args, "handle_speculative_decoding", _allow_legacy_dspine=True
        )

    override_config_file = cfg.decrypted_draft_config_file
    if override_config_file and override_config_file.strip():
        kwargs["_configuration_file"] = override_config_file.strip()

    declare_resolution(
        server_args,
        "handle_speculative_decoding",
        speculative_algorithm=_resolve_speculative_algorithm_alias(
            cfg.speculative_algorithm,
            cfg.speculative_draft_model_path,
            trust_remote_code=cfg.trust_remote_code,
            kwargs=kwargs,
            speculative_draft_model_revision=cfg.speculative_draft_model_revision,
            target_model_path=getattr(cfg, "model_path", None),
            target_revision=getattr(cfg, "revision", None),
            model_config_parser=getattr(cfg, "model_config_parser", "auto"),
        ),
    )

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    # Check the canonical name after alias and draft resolution. Registered
    # algorithms provide their own validation.
    algo = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
    if (
        isinstance(algo, SpeculativeAlgorithm)
        and not algo.is_none()
        and not current_platform.supports_speculative_algorithm(algo.name)
    ):
        raise ValueError(
            f"{algo.name} speculative decoding is not supported by "
            f"{type(current_platform).__name__} on device {cfg.device!r}."
        )

    if (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_enable_radix_cache
        and not algo.is_none()
        and not algo.supports_decode_radix_cache()
    ):
        raise ValueError(
            "--disaggregation-decode-enable-radix-cache is incompatible "
            "with speculative decoding "
            f"(--speculative-algorithm {cfg.speculative_algorithm})"
        )

    if cfg.speculative_use_rejection_sampling and cfg.device == "xpu":
        # Speculative verify on XPU is greedy for every algorithm, so the flag
        # would otherwise be accepted and silently ignored.
        raise ValueError(
            "--speculative-use-rejection-sampling is not supported on XPU; "
            "speculative verify on XPU is greedy."
        )

    if cfg.speculative_use_block_verification:
        if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3", "DFLASH", "DSPARK"):
            raise ValueError(
                "--speculative-use-block-verification only supports EAGLE / EAGLE3 / "
                "NEXTN / DFLASH / DSPARK."
            )
        if cfg.device not in ("cuda", "npu"):
            raise ValueError(
                "--speculative-use-block-verification only supports CUDA, ROCm, or NPU."
            )
        # Block verification needs sampled proposals and their full distributions.
        # The DFLASH family's sampled drafts always carry them.
        if (
            cfg.speculative_algorithm in ("EAGLE", "EAGLE3")
            and not cfg.speculative_use_rejection_sampling
        ):
            declare_resolution(
                server_args,
                "handle_speculative_decoding",
                speculative_use_rejection_sampling=True,
            )

    # Validate --speculative-draft-window-size / --speculative-draft-sink-size once,
    # regardless of algorithm. Consumed by DFLASH (compact draft KV cache), Llama
    # EAGLE-3 (drafter attention SWA), and the built-in MTP/NEXTN + EAGLE draft-decode
    # path on the Triton and FlashInfer draft attention backends (StreamingLLM sink +
    # recent window).
    if cfg.speculative_draft_window_size is not None:
        window_size = int(cfg.speculative_draft_window_size)
        if window_size <= 0:
            raise ValueError(
                f"--speculative-draft-window-size must be positive, got {window_size}."
            )
        declare_resolution(
            server_args,
            "handle_speculative_decoding",
            speculative_draft_window_size=window_size,
        )
        if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3", "DFLASH", "STANDALONE"):
            logger.warning(
                "--speculative-draft-window-size has no effect with "
                "speculative_algorithm=%s (honored by DFLASH, Llama EAGLE-3, and the "
                "EAGLE/MTP/NEXTN/STANDALONE draft-decode path on the Triton/FlashInfer draft backends).",
                cfg.speculative_algorithm,
            )

    if cfg.speculative_draft_sink_size is not None:
        sink_size = int(cfg.speculative_draft_sink_size)
        if sink_size < 0:
            raise ValueError(
                f"--speculative-draft-sink-size must be non-negative, got {sink_size}."
            )
        if cfg.speculative_draft_window_size is None:
            raise ValueError(
                "--speculative-draft-sink-size requires --speculative-draft-window-size."
            )
        declare_resolution(
            server_args,
            "handle_speculative_decoding",
            speculative_draft_sink_size=sink_size,
        )

    if not algo.is_none():
        if cfg.device == "mlu" and isinstance(algo, SpeculativeAlgorithm):
            from sglang.srt.hardware_backend.mlu.speculative.config import (
                validate_speculative_config,
            )

            validate_speculative_config(cfg)

        # TODO: move the per-algorithm validation below into spec module hooks.
        if isinstance(algo, CustomSpecAlgo) and algo.validate_server_args is not None:
            record_foreign_defaults(
                server_args,
                "handle_speculative_decoding.custom_validate",
                algo.validate_server_args,
            )

    if envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
        if (
            cfg.speculative_algorithm not in ("EAGLE", "EAGLE3", "DSPARK")
            or cfg.enable_multi_layer_eagle
        ):
            raise ValueError(
                "DP spec/prefill coordination requires single-layer EAGLE, EAGLE3 or DSPARK"
            )

    if cfg.speculative_adaptive:
        _maybe_disable_adaptive(server_args)
        if cfg.speculative_adaptive:
            _init_adaptive_speculative_params(server_args)

    if not algo.is_none():
        if isinstance(algo, CustomSpecAlgo):
            # A registered algorithm's callback lives outside this tree and
            # assigns fields, so it gets the stand-in and its writes are
            # declared.
            record_foreign_defaults(
                server_args,
                "handle_speculative_decoding.custom_algo",
                algo.handle_server_args,
            )
        else:
            # The in-tree dispatcher, which declares. It needs the record
            # itself: handed the stand-in, its `declare_resolution` calls would
            # stash on that instead.
            algo.handle_server_args(server_args)


def _handle_dspine2(server_args: ServerArgs) -> None:
    from sglang.srt.configs.dspine2 import Qwen4DSpine2Config
    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
    from sglang.srt.runtime_context import attn_dcp_size_of

    cfg = resolving_view(server_args)
    if not cfg.device.startswith("cuda") or not current_platform.is_cuda():
        raise ValueError("DSPINE2 requires an NVIDIA CUDA device.")
    if (
        cfg.tp_size not in (1, 2, 4, 8, 16)
        or cfg.pp_size != 1
        or attn_dp_enabled_of(cfg)
        or cfg.attn_cp_size != 1
        or attn_dcp_size_of(cfg) != 1
        or cfg.disaggregation_mode != "null"
    ):
        raise ValueError("DSPINE2 requires TP-only colocated serving (TP=1/2/4/8/16).")
    if (cfg.enable_lora or cfg.enable_hierarchical_cache or cfg.enable_unified_memory or cfg.enable_layernorm_sp or cfg.enable_kv_cache_sharding):
        raise ValueError("DSPINE2 requires replicated token rows, resident target KV and unmodified target weights.")
    if cfg.speculative_draft_window_size is not None or cfg.speculative_draft_attention_backend is not None:
        raise ValueError("DSPINE2 reads target KV directly and owns its draft attention geometry.")
    draft = Qwen4DSpine2Config.from_hf_config(_load_draft_hf_config(cfg))
    for name, value in (
        ("speculative_num_steps", 1),
        ("speculative_eagle_topk", 1),
        ("speculative_num_draft_tokens", draft.block_size),
        ("speculative_dflash_block_size", draft.block_size),
    ):
        if getattr(cfg, name) not in (None, value):
            raise ValueError(f"DSPINE2 requires {name}={value}.")
        declare_resolution(server_args, "_handle_dspine2", **{name: value})
    # The draft has no private KV; it snapshots target boundary features during
    # eager prefill and uses a fixed-width verify graph during decode.
    resolutions = dict(
        enable_mixed_chunk=False,
        speculative_dflash_draft_kv_ring=False,
    )
    graph_cfg = cfg.cuda_graph_config
    if graph_cfg is not None and graph_cfg.prefill.backend != Backend.DISABLED:
        resolutions["cuda_graph_config"] = with_phase(
            graph_cfg, Phase.PREFILL, backend=Backend.DISABLED
        )
    if cfg.max_running_requests is None:
        resolutions["max_running_requests"] = 32
    declare_resolution(server_args, "_handle_dspine2", **resolutions)


def _handle_dflash(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)

    if attn_dp_enabled_of(cfg) and cfg.device != "npu":
        if not cfg.device.startswith("cuda"):
            raise ValueError("DFLASH with dp attention requires CUDA or NPU.")
        # Both greedy projection and the selector borrow the target head.
        if not cfg.enable_dp_lm_head:
            raise ValueError("DFLASH with dp attention requires --enable-dp-lm-head.")
        if cfg.attn_cp_size != 1:
            raise ValueError(
                "DFLASH with dp attention does not support context parallel."
            )
        if envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            raise ValueError(
                "DFLASH with dp attention requires "
                "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=0."
            )

    if cfg.pp_size != 1 and cfg.disaggregation_mode != "prefill":
        raise ValueError(
            "DFLASH pipeline parallelism requires PD prefill; decode and "
            "non-disaggregated serving require pp_size == 1."
        )

    if cfg.speculative_draft_model_path is None:
        raise ValueError(
            "DFLASH speculative decoding requires setting --speculative-draft-model-path."
        )

    # DFLASH does not use EAGLE-style `num_steps`/`topk`, but those fields still
    # affect generic scheduler/KV-cache accounting (buffer sizing, KV freeing,
    # RoPE reservation). Keep them at 1 to avoid surprising memory behavior.
    #
    # For DFlash, the natural unit is `block_size` (verify window length).
    if cfg.speculative_num_steps is None:
        declare_resolution(
            server_args,
            "_handle_dflash",
            speculative_num_steps=1,
        )
    elif int(cfg.speculative_num_steps) != 1:
        raise ValueError(
            "DFLASH only supports --speculative-num-steps 1, "
            f"got {cfg.speculative_num_steps}."
        )

    if cfg.speculative_eagle_topk is None:
        declare_resolution(
            server_args,
            "_handle_dflash",
            speculative_eagle_topk=1,
        )
    elif int(cfg.speculative_eagle_topk) != 1:
        logger.warning(
            "DFLASH only supports speculative_eagle_topk == 1; overriding speculative_eagle_topk=%s to 1.",
            cfg.speculative_eagle_topk,
        )
        declare_resolution(
            server_args,
            "_handle_dflash",
            speculative_eagle_topk=1,
        )

    if cfg.speculative_dflash_block_size is not None:
        if int(cfg.speculative_dflash_block_size) <= 0:
            raise ValueError(
                "DFLASH requires --speculative-dflash-block-size to be positive, "
                f"got {cfg.speculative_dflash_block_size}."
            )
        from sglang.srt.speculative.dflash_utils import is_dmtp_draft_config

        draft_hf_config = _load_draft_hf_config(cfg)
        is_dmtp = is_dmtp_draft_config(draft_hf_config)
        if (
            not is_dmtp
            and cfg.speculative_num_draft_tokens is not None
            and int(cfg.speculative_num_draft_tokens)
            != int(cfg.speculative_dflash_block_size)
        ):
            raise ValueError(
                "Both --speculative-num-draft-tokens and --speculative-dflash-block-size are set "
                "but they differ. For DFLASH they must match. "
                f"speculative_num_draft_tokens={cfg.speculative_num_draft_tokens}, "
                f"speculative_dflash_block_size={cfg.speculative_dflash_block_size}."
            )
        if cfg.speculative_num_draft_tokens is None:
            # DMTP may score the last draft query too: its target verify width
            # is then one larger than the draft model's input block.
            verify_width = (
                draft_hf_config.dflash_config["total_proposal_token_count"]
                if is_dmtp
                else cfg.speculative_dflash_block_size
            )
            declare_resolution(
                server_args,
                "_handle_dflash",
                speculative_num_draft_tokens=int(verify_width),
            )

    if cfg.speculative_num_draft_tokens is None:
        from sglang.srt.speculative.dflash_utils import (
            is_dmtp_draft_config,
            parse_dflash_draft_config,
        )

        inferred_block_size = None
        try:
            draft_hf_config = _load_draft_hf_config(cfg)
            if is_dmtp_draft_config(draft_hf_config):
                inferred_block_size = int(
                    draft_hf_config.dflash_config["total_proposal_token_count"]
                )
            else:
                inferred_block_size = parse_dflash_draft_config(
                    draft_hf_config=draft_hf_config
                ).resolve_block_size(default=None)
        except Exception as e:
            logger.warning(
                "Failed to infer DFLASH block_size from draft model config; "
                "defaulting speculative_num_draft_tokens to 16. Error: %s",
                e,
            )

        if inferred_block_size is None:
            inferred_block_size = 16
            logger.warning(
                "speculative_num_draft_tokens is not set; defaulting to %d for DFLASH.",
                inferred_block_size,
            )
        declare_resolution(
            server_args,
            "_handle_dflash",
            speculative_num_draft_tokens=inferred_block_size,
        )

    if cfg.speculative_draft_window_size is not None:
        draft_tokens = int(cfg.speculative_num_draft_tokens)
        if cfg.speculative_draft_window_size < draft_tokens:
            raise ValueError(
                "--speculative-draft-window-size must be >= "
                "--speculative-num-draft-tokens (block_size). "
                f"window_size={cfg.speculative_draft_window_size}, block_size={draft_tokens}."
            )

    _resolve_dflash_draft_attention_backend(server_args)
    _resolve_dflash_mla_draft_window(server_args)
    _resolve_dflash_draft_kv_ring(server_args)

    _declare_speculative_max_running_requests(server_args, "_handle_dflash")


DEFAULT_DFLY_BLOCK_SIZE = 6


def _dfly_block_size_from_checkpoint(cfg) -> Optional[int]:
    from sglang.srt.hf_transformers import get_config

    hf_config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.revision,
    )
    block_size = getattr(hf_config, "dfly_block_size", None)
    if block_size is not None:
        return int(block_size)
    spec = getattr(hf_config, "speculative_config", None)
    if isinstance(spec, dict) and spec.get("num_speculative_tokens") is not None:
        return int(spec["num_speculative_tokens"]) + 1
    return None


def _handle_dfly(server_args: ServerArgs) -> None:
    from sglang.srt.speculative.dfly_validation import dfly_targets_hy4_flash

    if dfly_targets_hy4_flash(model_config_of(server_args).hf_config.architectures):
        _handle_flash_dfly(server_args)
    else:
        _handle_hy4_dfly(server_args)
    # Both drafts size the request state and verify buffers before the KV pool.
    _declare_speculative_max_running_requests(server_args, "_handle_dfly")


def _handle_flash_dfly(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if attn_dp_enabled_of(cfg) or cfg.pp_size != 1 or cfg.attn_cp_size != 1:
        raise ValueError("DFLY does not support DP attention, PP or CP.")
    if cfg.disaggregation_mode != "null":
        raise ValueError("DFLY does not support PD disaggregation.")
    if cfg.enable_lora:
        raise ValueError("DFLY does not support LoRA.")
    if cfg.speculative_draft_model_path not in (None, cfg.model_path):
        raise ValueError("DFLY drafts live in the target checkpoint.")
    if cfg.speculative_draft_attention_backend is not None:
        raise ValueError("DFLY drafts run on the target attention backend.")
    for name in ("speculative_num_steps", "speculative_eagle_topk"):
        if getattr(cfg, name) not in (None, 1):
            raise ValueError(f"DFLY requires {name} == 1.")
        declare_resolution(server_args, "_handle_dfly", **{name: 1})
    if cfg.speculative_dfly_block_size is not None:
        block_size = int(cfg.speculative_dfly_block_size)
        if block_size <= 0:
            raise ValueError(
                "DFLY requires --speculative-dfly-block-size to be positive, "
                f"got {block_size}."
            )
        if cfg.speculative_num_draft_tokens not in (None, block_size):
            raise ValueError(
                "--speculative-num-draft-tokens and --speculative-dfly-block-size "
                f"differ ({cfg.speculative_num_draft_tokens} vs {block_size}); "
                "for DFLY they must match."
            )
        declare_resolution(
            server_args, "_handle_dfly", speculative_num_draft_tokens=block_size
        )
    elif cfg.speculative_num_draft_tokens is None:
        block_size = _dfly_block_size_from_checkpoint(cfg)
        if block_size is None:
            block_size = DEFAULT_DFLY_BLOCK_SIZE
            logger.warning(
                "The checkpoint declares no DFly block size; defaulting to %d.",
                block_size,
            )
        declare_resolution(
            server_args, "_handle_dfly", speculative_num_draft_tokens=block_size
        )
    if not 2 <= int(cfg.speculative_num_draft_tokens) <= 17:
        raise ValueError("DFLY requires a block size in [2, 17].")
    if cfg.enable_mixed_chunk:
        declare_resolution(server_args, "_handle_dfly", enable_mixed_chunk=False)
        logger.warning("Mixed chunked prefill is disabled for DFLY.")


def _handle_uno(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)

    if cfg.speculative_draft_model_path is not None:
        raise ValueError(
            "UNO reuses the target model and does not accept "
            "--speculative-draft-model-path."
        )
    if cfg.uno_lora_path is None:
        raise ValueError("UNO requires --uno-lora-path.")
    if cfg.enable_deterministic_inference:
        raise ValueError(
            "UNO does not support --enable-deterministic-inference because its "
            "sampling path does not use per-request seeds."
        )
    if cfg.enable_strict_thinking:
        raise ValueError(
            "UNO does not support --enable-strict-thinking because it requires "
            "grammar decoding."
        )
    if envs.SGLANG_SANITIZE_NAN_LOGITS.get():
        raise ValueError(
            "UNO does not support SGLANG_SANITIZE_NAN_LOGITS because it runs no "
            "sampling stage."
        )

    verify_width = cfg.speculative_num_draft_tokens
    if verify_width is None or int(verify_width) < 1:
        raise ValueError(
            "UNO requires --speculative-num-draft-tokens to be a positive "
            "integer denoting the linear width or tree verify width Q."
        )
    verify_width = int(verify_width)
    declare_resolution(
        server_args,
        "_handle_uno",
        speculative_num_draft_tokens=verify_width,
    )

    candidate_top_k = (
        1 if cfg.speculative_eagle_topk is None else int(cfg.speculative_eagle_topk)
    )
    if candidate_top_k < 1:
        raise ValueError(
            "UNO requires --speculative-eagle-topk to be at least 1, "
            f"got {candidate_top_k}."
        )

    if candidate_top_k > 1:
        if cfg.speculative_num_steps is None:
            raise ValueError(
                "UNO tree mode requires --speculative-num-steps so its draft "
                "width F can be derived as speculative_num_steps + 1."
            )
        speculative_num_steps = int(cfg.speculative_num_steps)
        if speculative_num_steps < 1:
            raise ValueError(
                "UNO tree mode requires --speculative-num-steps to be positive, "
                f"got {speculative_num_steps}."
            )

        draft_width = speculative_num_steps + 1
        if verify_width < draft_width:
            raise ValueError(
                f"UNO tree mode requires Q >= F; got Q={verify_width}, F={draft_width}."
            )
        if verify_width > 128:
            raise ValueError(
                "UNO tree mode currently supports at most Q=128 verify nodes, "
                f"got Q={verify_width}."
            )
        frontier_slots = verify_width * candidate_top_k
        if frontier_slots > 2048:
            raise ValueError(
                "UNO tree mode currently supports Q*K <= 2048; got "
                f"Q*K={verify_width}*{candidate_top_k}={frontier_slots}."
            )

        tree_capacity = 1
        nodes_at_depth = 1
        for _ in range(speculative_num_steps):
            nodes_at_depth *= candidate_top_k
            tree_capacity += nodes_at_depth
            if tree_capacity >= verify_width:
                break
        if verify_width > tree_capacity:
            raise ValueError(
                "UNO tree mode cannot build the requested Q from F and K: "
                f"Q={verify_width} exceeds capacity={tree_capacity} for "
                f"F={draft_width}, K={candidate_top_k}."
            )

        parent_width = candidate_top_k * max(speculative_num_steps - 1, 0) + 1
        if verify_width - 1 > parent_width:
            raise ValueError(
                "UNO tree mode cannot represent the requested Q in EAGLE's "
                "parent-list ABI: "
                f"Q-1={verify_width - 1} exceeds "
                f"K*(F-2)+1={parent_width} for "
                f"F={draft_width}, K={candidate_top_k}."
            )

        if cfg.enable_two_batch_overlap:
            raise ValueError("UNO tree mode does not yet support two-batch overlap.")
        if (
            cfg.speculative_accept_threshold_single != 1.0
            or cfg.speculative_accept_threshold_acc != 1.0
        ):
            raise ValueError(
                "UNO tree mode reuses EAGLE target-only sampling and requires "
                "both speculative accept thresholds to be 1.0."
            )
        declare_resolution(
            server_args,
            "_handle_uno",
            speculative_num_steps=speculative_num_steps,
            speculative_eagle_topk=candidate_top_k,
        )
    else:
        for field in ("speculative_num_steps", "speculative_eagle_topk"):
            old_value = getattr(cfg, field)
            if old_value not in (None, 1):
                logger.warning("UNO uses %s=1; overriding %s.", field, old_value)
        declare_resolution(
            server_args,
            "_handle_uno",
            speculative_num_steps=1,
            speculative_eagle_topk=1,
        )

    if (cfg.tp_size, cfg.pp_size) != (1, 1):
        raise ValueError("UNO requires TP=PP=1.")
    if attn_dp_enabled_of(cfg) or cfg.attn_cp_size != 1:
        raise ValueError("UNO does not support DP attention or context parallelism.")
    if cfg.enable_lora or cfg.lora_paths:
        raise ValueError("UNO does not support public Multi-LoRA serving.")
    declare_resolution(
        server_args,
        "_handle_uno",
        enable_lora_overlap_loading=False,
        lora_strict_loading=True,
    )

    if cfg.speculative_use_rejection_sampling:
        raise ValueError(
            "UNO manages its own stochastic verification and does not use "
            "--speculative-use-rejection-sampling."
        )
    if cfg.enable_mixed_chunk:
        declare_resolution(
            server_args,
            "_handle_uno",
            enable_mixed_chunk=False,
        )
        logger.warning(
            "Mixed chunked prefill is disabled for UNO speculative decoding."
        )

    prefill_backend, decode_backend = attention_backends_of(resolved_view(server_args))
    if (prefill_backend, decode_backend) != ("fa3", "fa3"):
        raise ValueError(
            "UNO requires FA3 for both prefill and decode attention; "
            f"got prefill={prefill_backend!r}, decode={decode_backend!r}."
        )


def _target_checkpoint_bundles_dspark_draft(server_args: ServerArgs) -> bool:
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    return checkpoint_bundles_dspark_draft(model_config_of(server_args).hf_config)


# The hooks that download a --model-path repo ID at --revision before the
# spec handlers run, with the revision of their hub for an unset --revision.
_TARGET_DOWNLOAD_DEFAULT_REVISIONS = {
    "_resolve_hf_gguf_model_path": "main",
    "_handle_modelscope_paths": "master",
}


def _target_download_default_revision(server_args: ServerArgs) -> Optional[str]:
    """These hooks keep a local --model-path as it is, so their declaration
    changes the path only for a repo ID. Later hooks, for example expert_pack,
    can change the path again."""
    model_path = (getattr(server_args, "_raw_input", None) or {}).get(
        "model_path", server_args.model_path
    )
    for source, declared in getattr(server_args, "_resolved_overrides", None) or ():
        if "model_path" not in declared:
            continue
        if (
            source in _TARGET_DOWNLOAD_DEFAULT_REVISIONS
            and declared["model_path"] != model_path
        ):
            return _TARGET_DOWNLOAD_DEFAULT_REVISIONS[source]
        model_path = declared["model_path"]
    return None


def _check_bundled_draft_revision(server_args: ServerArgs) -> None:
    """A hook has downloaded a --model-path repo ID at --revision, and a
    bundled draft loads from that local path."""
    default_revision = _target_download_default_revision(server_args)
    if default_revision is None:
        return
    cfg = resolving_view(server_args)
    revision = cfg.speculative_draft_model_revision
    target_revision = cfg.revision or default_revision
    if revision not in (None, target_revision):
        raise ValueError(
            f"--speculative-draft-model-revision {revision!r} differs from the "
            f"target revision {target_revision!r}. A bundled draft loads from the "
            "local download of --model-path at the target revision. Pass the same "
            "value to --revision, or download the draft revision to a local "
            "directory and pass it with --speculative-draft-model-path."
        )


_DSPARK_DRAFT_SUBFOLDER = "dspark"


def _target_checkpoint_dspark_subfolder(
    model_path: str, revision: Optional[str], cache_dir: Optional[str]
) -> Optional[str]:
    """Local path of a DSpark draft shipped as a `dspark/` subfolder of the
    target checkpoint, with its own config.json and weights; None if absent.

    A Hub repo id fetches only that subfolder here: the draft is loaded by
    path, and the target loader downloads the rest into the same snapshot.
    """
    if os.path.isdir(model_path):
        draft_dir = os.path.join(model_path, _DSPARK_DRAFT_SUBFOLDER)
        if os.path.isfile(os.path.join(draft_dir, "config.json")):
            return draft_dir
        return None

    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        # EntryNotFoundError also covers an offline cache that lacks the file.
        hf_hub_download(
            model_path,
            f"{_DSPARK_DRAFT_SUBFOLDER}/config.json",
            revision=revision,
            cache_dir=cache_dir,
        )
    except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError):
        return None
    snapshot = snapshot_download(
        model_path,
        revision=revision,
        cache_dir=cache_dir,
        allow_patterns=[f"{_DSPARK_DRAFT_SUBFOLDER}/*"],
    )
    return os.path.join(snapshot, _DSPARK_DRAFT_SUBFOLDER)


_DSPARK_LM_HEAD_DTYPE_PLATFORM_PROBES = {"fp8": "is_gfx95", "mxfp8": "is_blackwell"}


def _resolve_dspark_lm_head_dtype(server_args: ServerArgs) -> None:
    dtype = resolving_view(server_args).speculative_dspark_lm_head_dtype
    if dtype is None:
        from sglang.srt.configs.model_config import is_mistral_large_4

        if get_platform().is_sm100 and is_mistral_large_4(
            model_config_of(server_args).hf_config
        ):
            declare_resolution(
                server_args,
                "_resolve_dspark_lm_head_dtype",
                speculative_dspark_lm_head_dtype="mxfp8",
            )
        return
    if dtype == "none":
        declare_resolution(
            server_args,
            "_resolve_dspark_lm_head_dtype",
            speculative_dspark_lm_head_dtype=None,
        )
        return
    probe = _DSPARK_LM_HEAD_DTYPE_PLATFORM_PROBES[dtype]
    if not getattr(get_platform(), probe):
        raise ValueError(
            f"--speculative-dspark-lm-head-dtype {dtype} is not supported on this "
            f"device (requires {probe.removeprefix('is_')})."
        )


def _handle_dspark(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    _is_npu = cfg.device.startswith("npu")
    _resolve_dspark_lm_head_dtype(server_args)

    if cfg.attn_dp_size > 1:
        if not cfg.enable_dp_lm_head:
            raise ValueError("DSpark with dp attention requires --enable-dp-lm-head.")
        architecture = model_config_of(server_args).hf_config.architectures[0]
        allowed_a2a_backends = dspark_dp_a2a_backends(architecture)
        # DeepEP under dp attention is only wired through the SAIL DeepGEMM MoE
        # stack; every other platform keeps the per-model upstream allowlist.
        if get_platform().is_sail and "deepep" not in allowed_a2a_backends:
            allowed_a2a_backends += ("deepep",)
        if not _is_npu and cfg.moe_a2a_backend not in allowed_a2a_backends:
            raise ValueError(
                "DSpark with dp attention supports moe_a2a_backend "
                f"{', '.join(map(repr, allowed_a2a_backends))} for this model, got "
                f"{cfg.moe_a2a_backend!r}."
            )
        cuda_deepep = (
            cfg.device.startswith("cuda")
            and not get_platform().is_sail
            and cfg.moe_a2a_backend == "deepep"
        )
        bailing_deepep = cuda_deepep and architecture in (
            "BailingMoeV3ForCausalLM",
            "BailingMoeV3VLForConditionalGeneration",
        )
        if bailing_deepep and not get_platform().is_sm90:
            raise ValueError(
                "DSpark with dp attention and moe_a2a_backend 'deepep' is only "
                "validated on Hopper (SM90); use 'none', 'megamoe', or 'mori'."
            )
        if not _is_npu and (
            cfg.moe_a2a_backend != "none"
            or envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        ):
            from sglang.srt.speculative.ragged_verify import (
                RaggedVerifyMode,
                read_ragged_verify_mode,
            )

            if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
                raise ValueError(
                    "DSpark DP MoE or prefill coordination requires "
                    "SGLANG_RAGGED_VERIFY_MODE=static."
                )
        if bailing_deepep and envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            raise ValueError(
                "DSpark DP with CUDA DeepEP requires "
                "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION to remain disabled."
            )
        if not _is_npu and cfg.attn_cp_size > 1:
            raise ValueError(
                "DSpark with dp attention does not support context parallel "
                f"(attn_cp_size={cfg.attn_cp_size})."
            )
        if (
            cfg.speculative_moe_a2a_backend is not None
            and cfg.speculative_moe_a2a_backend != cfg.moe_a2a_backend
        ):
            raise ValueError(
                "DSpark ignores --speculative-moe-a2a-backend; with dp attention it "
                f"must match the target moe_a2a_backend={cfg.moe_a2a_backend!r} "
                f"(got {cfg.speculative_moe_a2a_backend!r})."
            )

    if cfg.pp_size != 1:
        if cfg.disaggregation_mode != "prefill":
            raise ValueError(
                "DSpark pipeline parallelism requires PD prefill; "
                "decode and non-disaggregated serving require pp_size == 1."
            )

    if cfg.speculative_draft_model_path is None:
        if _target_checkpoint_bundles_dspark_draft(server_args):
            declare_resolution(
                server_args,
                "_handle_dspark",
                speculative_draft_model_path=cfg.model_path,
            )
            _check_bundled_draft_revision(server_args)
            if cfg.speculative_draft_model_revision is None:
                declare_resolution(
                    server_args,
                    "_handle_dspark",
                    speculative_draft_model_revision=cfg.revision,
                )
            logger.info(
                "DSpark draft weights are bundled in the target checkpoint; "
                "defaulting --speculative-draft-model-path to --model-path (%s).",
                cfg.model_path,
            )
        elif draft_dir := _target_checkpoint_dspark_subfolder(
            cfg.model_path,
            cfg.speculative_draft_model_revision or cfg.revision,
            cfg.download_dir,
        ):
            _check_bundled_draft_revision(server_args)
            declare_resolution(
                server_args,
                "_handle_dspark",
                speculative_draft_model_path=draft_dir,
            )
            logger.info(
                "DSpark draft found in the target checkpoint's %s/ subfolder; "
                "defaulting --speculative-draft-model-path to %s.",
                _DSPARK_DRAFT_SUBFOLDER,
                draft_dir,
            )
        else:
            raise ValueError(
                "DSpark dense speculative decoding requires setting "
                "--speculative-draft-model-path."
            )

    if cfg.speculative_num_steps is None:
        declare_resolution(
            server_args,
            "_handle_dspark",
            speculative_num_steps=1,
        )
    elif int(cfg.speculative_num_steps) != 1:
        raise ValueError(
            "DSpark only supports --speculative-num-steps 1, "
            f"got {cfg.speculative_num_steps}."
        )

    if cfg.speculative_eagle_topk is None:
        declare_resolution(
            server_args,
            "_handle_dspark",
            speculative_eagle_topk=1,
        )
    elif int(cfg.speculative_eagle_topk) != 1:
        logger.warning(
            "DSpark only supports speculative_eagle_topk == 1; overriding speculative_eagle_topk=%s to 1.",
            cfg.speculative_eagle_topk,
        )
        declare_resolution(
            server_args,
            "_handle_dspark",
            speculative_eagle_topk=1,
        )

    from sglang.srt.speculative.dspark_components.dspark_config import (
        DEFAULT_DSPARK_GAMMA,
        read_draft_checkpoint_config,
    )

    draft_config = None
    try:
        draft_config = read_draft_checkpoint_config(server_args=server_args)
    except Exception as e:
        logger.warning(
            "Failed to read DSpark draft config; preserving explicit/default "
            "gamma resolution. Error: %s",
            e,
        )
    if draft_config is not None:
        _publish_dspark_mla_draft_backend(server_args, draft_config)

    gamma: Optional[int] = None
    if cfg.speculative_dspark_block_size is not None:
        if int(cfg.speculative_dspark_block_size) <= 0:
            raise ValueError(
                "DSpark requires --speculative-dspark-block-size to be positive, "
                f"got {cfg.speculative_dspark_block_size}."
            )
        gamma = int(cfg.speculative_dspark_block_size)
    else:
        if draft_config is not None:
            gamma = draft_config.resolve_gamma(default=None)
        if gamma is None and cfg.speculative_num_draft_tokens is None:
            gamma = DEFAULT_DSPARK_GAMMA
            logger.warning(
                "DSpark gamma is not set; defaulting to %d.",
                gamma,
            )

    if gamma is not None:
        verify_window = int(gamma) + 1
        if (
            cfg.speculative_num_draft_tokens is not None
            and int(cfg.speculative_num_draft_tokens) != verify_window
        ):
            raise ValueError(
                "DSpark speculative_num_draft_tokens must equal gamma + 1 "
                f"(= {verify_window} for gamma={gamma}), but got "
                f"speculative_num_draft_tokens={cfg.speculative_num_draft_tokens}."
            )
        declare_resolution(
            server_args,
            "_handle_dspark",
            speculative_num_draft_tokens=verify_window,
        )

    if cfg.speculative_num_draft_tokens is None:
        raise ValueError(
            "DSpark could not resolve speculative_num_draft_tokens; set "
            "--speculative-dspark-block-size (= gamma)."
        )
    if int(cfg.speculative_num_draft_tokens) < 2:
        raise ValueError(
            "DSpark speculative_num_draft_tokens must be >= 2 (= gamma + 1), "
            f"got {cfg.speculative_num_draft_tokens}."
        )

    _declare_speculative_max_running_requests(server_args, "_handle_dspark")

    from sglang.srt.speculative.dspark_components.dspark_draft_ring_hip import (
        resolve_rocm_dspark_draft_kv_ring,
    )

    resolve_rocm_dspark_draft_kv_ring(
        server_args=server_args, load_draft_hf_config=_load_draft_hf_config
    )

    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    ragged_mode = read_ragged_verify_mode()
    if (
        cfg.speculative_dspark_align_verify_tokens_to_graph_tier
        and ragged_mode is not RaggedVerifyMode.COMPACT
    ):
        logger.warning(
            "--speculative-dspark-align-verify-tokens-to-graph-tier only takes "
            "effect with SGLANG_RAGGED_VERIFY_MODE=compact (got %r); it will be "
            "a no-op.",
            ragged_mode.value,
        )
    if cfg.speculative_dspark_sps_table_path and ragged_mode is RaggedVerifyMode.STATIC:
        logger.warning(
            "--speculative-dspark-sps-table-path feeds the ragged-verify budget "
            "scheduler, which is off under SGLANG_RAGGED_VERIFY_MODE=static; it "
            "will be a no-op."
        )

    if not cfg.speculative_dflash_draft_kv_ring:
        _resolve_dspark_draft_kv_ring(server_args)


def _load_draft_hf_config(cfg):
    from sglang.srt.hf_transformers import get_config

    kwargs = {}
    if cfg.decrypted_draft_config_file and cfg.decrypted_draft_config_file.strip():
        kwargs["_configuration_file"] = cfg.decrypted_draft_config_file.strip()
    return get_config(
        cfg.speculative_draft_model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.speculative_draft_model_revision,
        model_override_args=json.loads(cfg.json_model_override_args),
        allow_legacy_dspine=cfg._allow_legacy_dspine,
        **kwargs,
    )


def _keep_mla_draft_off_trtllm_mha(
    draft_backend: Optional[str], *, is_mla: bool
) -> Optional[str]:
    # trtllm_mha serves only MHA/GQA layers and implies CUDA.
    if is_mla and draft_backend == "trtllm_mha":
        logger.warning("MLA drafts cannot use 'trtllm_mha'; using 'flashinfer'.")
        return "flashinfer"
    return draft_backend


def _publish_dspark_mla_draft_backend(
    server_args: ServerArgs, draft_config: DSparkDraftConfig
) -> None:
    cfg = resolving_view(server_args)
    draft_backend = cfg.speculative_draft_attention_backend
    if draft_backend is None:
        draft_backend, _ = attention_backends_of(resolved_view(server_args))
    mla_backend = _keep_mla_draft_off_trtllm_mha(
        draft_backend, is_mla=draft_config.is_mla
    )
    if mla_backend != draft_backend:
        # Declared at launch so the KV planners see the backend the draft runs.
        declare_resolution(
            server_args,
            "_handle_dspark",
            speculative_draft_attention_backend=mla_backend,
        )


def _resolve_dflash_draft_attention_backend(server_args: ServerArgs) -> None:
    """Resolve `speculative_draft_attention_backend` to a final, supported value.

    Consumed by ModelRunner's `is_draft_worker` override (one backend for all
    draft modes).
    """
    from sglang.srt.speculative.dflash_utils import (
        is_dmtp_draft_config,
        parse_dflash_draft_config,
    )

    cfg = resolving_view(server_args)

    @cache
    def draft_hf_config():
        return _load_draft_hf_config(cfg)

    supported_draft_backends = DRAFT_ATTENTION_BACKEND_CHOICES

    def is_supported_backend(backend: str) -> bool:
        if current_platform.is_out_of_tree():
            return current_platform.supports_speculative_draft_attention_backend(
                "DFLASH", backend
            )
        if backend in DFLASH_MLA_ONLY_DRAFT_BACKENDS:
            # trtllm_mla has no bidirectional mask: taken only when named.
            if (
                backend == "trtllm_mla"
                and cfg.speculative_draft_attention_backend is None
            ):
                return False
            draft_hf_config = _load_draft_hf_config(cfg)
            return parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla
        return backend in supported_draft_backends

    def get_fallback_backend() -> str:
        if current_platform.is_out_of_tree():
            try:
                fallback_backend = (
                    current_platform.get_default_speculative_draft_attention_backend(
                        "DFLASH"
                    )
                )
            except NotImplementedError as error:
                raise ValueError(
                    f"{type(current_platform).__name__} must implement "
                    "get_default_speculative_draft_attention_backend() to use DFLASH."
                ) from error
            if not is_supported_backend(fallback_backend):
                raise ValueError(
                    f"{type(current_platform).__name__} returned unsupported DFLASH "
                    f"draft attention backend {fallback_backend!r} from "
                    "get_default_speculative_draft_attention_backend()."
                )
            return fallback_backend
        # FlashInfer is CUDA-only; fall back to triton on XPU and ROCm.
        return (
            "triton"
            if (get_platform().is_xpu or get_platform().is_hip)
            else "flashinfer"
        )

    draft_backend = cfg.speculative_draft_attention_backend
    if (
        draft_backend is None
        and not current_platform.is_out_of_tree()
        and get_platform().is_sm100
        and cfg.page_size in (16, 32, 64)
        and not cfg.enable_page_major_kv_layout
        and is_dmtp_draft_config(draft_hf_config())
        and not parse_dflash_draft_config(draft_hf_config=draft_hf_config()).is_mla
    ):
        draft_backend = "trtllm_mha"
    if draft_backend is None:
        draft_backend, _ = attention_backends_of(resolved_view(server_args))
    if draft_backend is None:
        draft_backend = get_fallback_backend()
    elif not is_supported_backend(draft_backend):
        fallback_backend = get_fallback_backend()
        logger.warning(
            "DFLASH draft worker does not support attention_backend %r on %s. "
            "Falling back to '%s'.",
            draft_backend,
            type(current_platform).__name__,
            fallback_backend,
        )
        draft_backend = fallback_backend
    elif draft_backend == "trtllm_mha":
        from sglang.srt.speculative.dflash_utils import get_dflash_layer_types

        hf_config = draft_hf_config()
        draft_text_config = getattr(hf_config, "text_config", None) or hf_config
        layer_types = get_dflash_layer_types(hf_config)
        num_layers = getattr(draft_text_config, "num_hidden_layers", None)
        all_sliding = (
            layer_types
            and len(layer_types) == num_layers
            and set(layer_types) == {"sliding_attention"}
        )
        all_causal = getattr(draft_text_config, "is_causal", False) is True
        draft_backend = _keep_mla_draft_off_trtllm_mha(
            draft_backend,
            is_mla=parse_dflash_draft_config(draft_hf_config=hf_config).is_mla,
        )
        if draft_backend == "trtllm_mha" and not (
            all_sliding or all_causal or is_dmtp_draft_config(hf_config)
        ):
            fallback_backend = get_fallback_backend()
            # Preserve the CUDA FA4 path without overriding out-of-tree defaults.
            if not current_platform.is_out_of_tree() and get_platform().is_sm100:
                fallback_backend = "fa4"
            logger.warning(
                "DFLASH only enables 'trtllm_mha' when all layers use sliding "
                "attention or the draft is explicitly causal; got "
                "layer_types=%r, is_causal=%r. "
                "Falling back to '%s'.",
                layer_types,
                getattr(draft_text_config, "is_causal", None),
                fallback_backend,
            )
            draft_backend = fallback_backend
    if get_platform().is_gfx95:
        from sglang.srt.layers.attention.triton_draft_hip import check_dcp_mla_draft
        from sglang.srt.speculative.dflash_draft_ring import (
            dflash_draft_reads_rows_by_position,
        )

        if dflash_draft_reads_rows_by_position(draft_backend, cfg.dcp_size):
            check_dcp_mla_draft(_load_draft_hf_config(cfg))
    # FIXME: avoid overriding server args directly; pass the resolved draft
    # backend to the draft worker explicitly instead.
    declare_resolution(
        server_args,
        "_resolve_dflash_draft_attention_backend",
        speculative_draft_attention_backend=draft_backend,
    )


def _resolve_dflash_mla_draft_window(server_args: ServerArgs) -> None:
    """Runs after the draft backend is final, which it reads."""
    from sglang.srt.speculative.dflash_draft_ring import (
        dflash_draft_reads_rows_by_position,
    )
    from sglang.srt.speculative.dflash_utils import (
        parse_dflash_draft_config,
        resolve_mla_draft_compact_window,
    )

    cfg = resolving_view(server_args)
    window_size = cfg.speculative_draft_window_size
    if window_size is None:
        return
    if not dflash_draft_reads_rows_by_position(
        cfg.speculative_draft_attention_backend, cfg.dcp_size
    ):
        return
    draft_hf_config = _load_draft_hf_config(cfg)
    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return
    kept = resolve_mla_draft_compact_window(
        draft_hf_config,
        window_size=window_size,
        dcp_size=cfg.dcp_size,
        page_size=cfg.page_size,
        megakernel=cfg.enable_megakernel and current_platform.is_cuda(),
    )
    if kept is None:
        logger.warning(
            "DFLASH: --speculative-draft-window-size %d is dropped on %s: every "
            "draft layer is sliding_attention and the backend applies that window "
            "itself over the full request table.",
            window_size,
            cfg.speculative_draft_attention_backend,
        )
        declare_resolution(
            server_args,
            "_resolve_dflash_mla_draft_window",
            speculative_draft_window_size=None,
        )


def _resolve_dflash_draft_kv_ring(server_args: ServerArgs) -> None:
    """Runs after the draft backend is final, which it reads."""
    switch = envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING
    if not switch.get():
        logger.info("DFLASH draft KV ring: off, SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0.")
        return
    cfg = resolving_view(server_args)
    reason = _draft_kv_ring_unsupported_reason(
        cfg,
        draft_backend=cfg.speculative_draft_attention_backend,
        load_draft_hf_config=lambda: _load_draft_hf_config(cfg),
    )
    if reason is not None:
        if switch.is_set():
            raise ValueError(f"SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1, but {reason}.")
        logger.info("DFLASH draft KV ring: off, %s.", reason)
        return
    logger.info("DFLASH draft KV ring: on.")
    declare_resolution(
        server_args,
        "_resolve_dflash_draft_kv_ring",
        speculative_dflash_draft_kv_ring=True,
    )


def _resolve_dspark_draft_kv_ring(server_args: ServerArgs) -> None:
    """Mistral Large 4's all-sliding-window DSpark draft keeps its KV in the DFLASH
    ring on SM100 with a trtllm_mha draft; other DSpark drafts never do."""
    from sglang.srt.configs.model_config import is_mistral_large_4
    from sglang.srt.speculative.dspark_components.dspark_config import (
        normalize_dspark_draft_hf_config,
    )

    switch = envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING
    if not switch.get() or not is_mistral_large_4(
        model_config_of(server_args).hf_config
    ):
        return
    cfg = resolving_view(server_args)
    # PD peers resolve the ring on their own flags, so a pair must ask for it on both.
    if not switch.is_set() and cfg.disaggregation_mode != "null":
        logger.info(
            "DSpark draft KV ring: off; SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 asks "
            "for it under disaggregation mode %s.",
            cfg.disaggregation_mode,
        )
        return
    draft_backend = cfg.speculative_draft_attention_backend or "trtllm_mha"
    reason = (
        "the DSpark draft KV ring runs only on SM100 with a trtllm_mha draft"
        if not get_platform().is_sm100 or draft_backend != "trtllm_mha"
        else _draft_kv_ring_unsupported_reason(
            cfg,
            draft_backend=draft_backend,
            load_draft_hf_config=lambda: normalize_dspark_draft_hf_config(
                _load_draft_hf_config(cfg)
            ),
        )
    )
    if reason is not None:
        if switch.is_set():
            raise ValueError(f"SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1, but {reason}.")
        logger.info("DSpark draft KV ring: off, %s.", reason)
        return
    if cfg.speculative_draft_attention_backend is None:
        declare_resolution(
            server_args,
            "_resolve_dspark_draft_kv_ring",
            speculative_draft_attention_backend=draft_backend,
        )
    logger.info("DSpark draft KV ring: on, draft attention backend %s.", draft_backend)
    declare_resolution(
        server_args,
        "_resolve_dspark_draft_kv_ring",
        speculative_dflash_draft_kv_ring=True,
    )


def _draft_kv_ring_unsupported_reason(
    cfg: ResolvingConfig,
    *,
    draft_backend: Optional[str],
    load_draft_hf_config: Callable[[], Any],
) -> Optional[str]:
    from sglang.srt.speculative.dflash_draft_ring import (
        draft_kv_ring_unsupported_reason,
    )

    return draft_kv_ring_unsupported_reason(
        load_draft_hf_config,
        draft_backend=draft_backend,
        page_size=cfg.page_size,
        disaggregation_mode=cfg.disaggregation_mode,
        disaggregation_transfer_backend=cfg.disaggregation_transfer_backend,
        disaggregation_decode_host_receive_threshold=(
            cfg.disaggregation_decode_host_receive_threshold
        ),
        enable_unified_memory=cfg.enable_unified_memory,
        dcp_size=cfg.dcp_size,
        attn_cp_size=cfg.attn_cp_size,
        enable_cp_tp_group_sharing=cfg.enable_cp_tp_group_sharing,
        enable_dp_attention=attn_dp_enabled_of(cfg),
        draft_window_size=cfg.speculative_draft_window_size,
        is_cuda=current_platform.is_cuda(),
    )


def _handle_hy4_dfly(server_args: ServerArgs) -> None:
    from sglang.srt.configs.hy_v4 import HYV4VLConfig
    from sglang.srt.configs.hy_v4_dfly import (
        build_hyv4_dfly_draft_config,
        check_hyv4_dfly_quant_config,
        check_hyv4_dfly_serving,
        has_hyv4_dfly_mxfp4_groups,
        resolve_hyv4_dfly_spec,
    )
    from sglang.srt.model_executor.cuda_graph_config import Phase

    cfg = resolving_view(server_args)
    if cfg.enable_strict_thinking:
        raise ValueError(
            "Hy4 DFLY does not support --enable-strict-thinking because greedy "
            "verification skips grammar decoding."
        )
    if cfg.speculative_draft_model_path not in (None, cfg.model_path):
        raise ValueError(
            "DFLY drafts with the layers bundled in the target checkpoint; "
            "leave --speculative-draft-model-path unset."
        )
    if cfg.speculative_num_steps not in (None, 1):
        raise ValueError(
            "DFLY drafts one block per step; --speculative-num-steps must be 1, "
            f"got {cfg.speculative_num_steps}."
        )
    hf_config = model_config_of(server_args).hf_config
    text_config = (
        hf_config.text_config if isinstance(hf_config, HYV4VLConfig) else hf_config
    )
    num_draft_tokens = cfg.speculative_num_draft_tokens
    if cfg.speculative_dfly_block_size is not None:
        if num_draft_tokens not in (None, cfg.speculative_dfly_block_size):
            raise ValueError(
                "--speculative-num-draft-tokens and --speculative-dfly-block-size "
                f"differ ({num_draft_tokens} vs {cfg.speculative_dfly_block_size}); "
                "for DFLY they must match."
            )
        num_draft_tokens = cfg.speculative_dfly_block_size
    spec = resolve_hyv4_dfly_spec(
        text_config, speculative_num_draft_tokens=num_draft_tokens
    )
    quantization_config = getattr(hf_config, "quantization_config", None)
    check_hyv4_dfly_quant_config(quantization_config)
    if has_hyv4_dfly_mxfp4_groups(quantization_config):
        from sglang.srt.models.hunyuan_v4_dfly import check_hyv4_dfly_mxfp4_placement

        check_hyv4_dfly_mxfp4_placement(
            quantization_config, hf_config=hf_config, spec=spec
        )
    check_hyv4_dfly_serving(
        spec=spec,
        draft_config=build_hyv4_dfly_draft_config(text_config, spec),
        dtype=cfg.dtype,
        tp_size=cfg.tp_size,
        attn_dp_size=cfg.attn_dp_size,
        pp_size=cfg.pp_size,
        attn_cp_size=cfg.attn_cp_size,
        dcp_size=cfg.dcp_size,
        disaggregation_mode=cfg.disaggregation_mode,
        enable_lora=bool(cfg.enable_lora),
        enable_two_batch_overlap=cfg.enable_two_batch_overlap,
        kv_cache_dtype=cfg.kv_cache_dtype,
        draft_kv_cache_dtype=cfg.speculative_draft_kv_cache_dtype,
        draft_quantization=(
            cfg.speculative_draft_model_quantization
            if cfg.speculative_draft_model_quantization not in (None, cfg.quantization)
            else None
        ),
        draft_attention_backend=cfg.speculative_draft_attention_backend,
        speculative_eagle_topk=cfg.speculative_eagle_topk,
        decode_cuda_graph_backend=cfg.cuda_graph_config[Phase.DECODE].backend,
        prefill_cuda_graph_backend=cfg.cuda_graph_config[Phase.PREFILL].backend,
        enable_mixed_chunk=cfg.enable_mixed_chunk,
    )
    # One draft forward and one target verify over the anchor plus N drafts.
    declare_resolution(
        server_args,
        "_handle_dfly",
        speculative_draft_model_path=cfg.model_path,
        speculative_draft_model_revision=cfg.revision,
        speculative_num_draft_tokens=spec.query_width,
        speculative_num_steps=1,
        speculative_eagle_topk=1,
    )


def _handle_frozen_kv_mtp(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    _declare_speculative_max_running_requests(server_args, "_handle_frozen_kv_mtp")

    if cfg.enable_mixed_chunk:
        declare_resolution(
            server_args,
            "_handle_frozen_kv_mtp",
            enable_mixed_chunk=False,
        )
        logger.warning(
            "Mixed chunked prefill is disabled because of using "
            "Frozen-KV MTP speculative decoding."
        )


def _handle_iquest_q1_mtp_draft(server_args: ServerArgs) -> bool:
    from sglang.srt.configs.iquest_q1 import IQuestQ1MTPConfig
    from sglang.srt.hf_transformers import get_config

    target = model_config_of(server_args).hf_config
    if target.architectures[0] != "IQuestQ1ForCausalLM":
        return False
    cfg = resolving_view(server_args)
    if cfg.speculative_draft_model_path in (None, cfg.model_path):
        raise ValueError("IQuest Q1 requires an independent draft model path.")
    draft = get_config(
        cfg.speculative_draft_model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.speculative_draft_model_revision,
    )
    if not isinstance(draft, IQuestQ1MTPConfig):
        raise ValueError("IQuest Q1 requires an independent MTP draft checkpoint.")
    if draft.hidden_size != target.hidden_size or draft.vocab_size != target.vocab_size:
        raise ValueError("MTP draft hidden size and vocabulary must match the target.")
    if draft.num_target_layers != target.num_hidden_layers:
        raise ValueError("MTP draft target layer count must match the target.")
    if cfg.speculative_token_map is not None:
        raise ValueError("MTP uses its own full-vocabulary embedding and head.")
    steps = cfg.speculative_num_steps
    if steps is None:
        steps = draft.num_draft_slots
    if steps < 1:
        raise ValueError("MTP requires positive speculative_num_steps.")
    if steps > draft.num_draft_slots:
        logger.warning(
            "MTP depth %d exceeds the checkpoint's num_draft_slots=%d.",
            steps,
            draft.num_draft_slots,
        )
    if cfg.speculative_eagle_topk not in (None, 1):
        raise ValueError("MTP requires --speculative-eagle-topk 1.")
    if cfg.speculative_num_draft_tokens not in (None, steps + 1):
        raise ValueError("MTP verification width must equal draft steps + 1.")
    declare_resolution(
        server_args,
        "_handle_iquest_q1_mtp_draft",
        speculative_num_steps=steps,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=steps + 1,
    )
    return True


def _fall_back_xpu_draft_attention_for_head_size(server_args: ServerArgs) -> None:
    """Give an EAGLE draft the triton backend when intel_xpu cannot run its head size."""
    cfg = resolving_view(server_args)
    if (
        not get_platform().is_xpu
        or cfg.speculative_draft_attention_backend is not None
        or cfg.speculative_draft_model_path is None
        or attention_backends_of(resolved_view(server_args))[0] != "intel_xpu"
    ):
        return
    from sglang.srt.hf_transformers.common import get_hf_text_config
    from sglang.srt.hf_transformers.config import get_config

    # Composite configs (e.g. Qwen3_5Config) keep the attention dims in a text sub-config.
    draft_hf_config = get_hf_text_config(
        get_config(
            cfg.speculative_draft_model_path,
            trust_remote_code=cfg.trust_remote_code,
            revision=cfg.speculative_draft_model_revision,
        )
    )
    # head_dim is optional in HF configs; without it the head size is hidden / heads.
    head_dim = getattr(draft_hf_config, "head_dim", None) or (
        draft_hf_config.hidden_size // draft_hf_config.num_attention_heads
    )
    limits = intel_xpu_mha_limits()
    if limits is not None and head_dim in limits.paged_head_sizes:
        return
    logger.info(
        "intel_xpu attention does not support the draft model's head size %d; "
        "using --speculative-draft-attention-backend triton for the draft.",
        head_dim,
    )
    declare_resolution(
        server_args,
        "_handle_eagle_family",
        speculative_draft_attention_backend="triton",
    )


def _handle_eagle_family(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm == "STANDALONE" and attn_dp_enabled_of(
        resolved_view(server_args)
    ):
        # TODO: support dp attention for standalone speculative decoding
        raise ValueError(
            "Currently standalone speculative decoding does not support dp attention."
        )

    _disable_overlap_schedule_for_cpu(server_args)

    if resolved_view(server_args).disable_overlap_schedule:
        logger.warning(
            "Non-overlap (synchronous) spec v2 is used for eagle/eagle3/standalone "
            "speculative decoding."
        )

    # Mixed steps degrade running requests to a plain 1-token decode.
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algo = SpeculativeAlgorithm.from_string(cfg.speculative_algorithm)
    if cfg.enable_mixed_chunk and not algo.supports_mixed_chunk():
        declare_resolution(
            server_args,
            "_handle_eagle_family",
            enable_mixed_chunk=False,
        )
        logger.warning(
            "Mixed chunked prefill is disabled: %s speculative decoding does "
            "not support it.",
            cfg.speculative_algorithm,
        )

    from sglang.srt.configs.model_config import is_mistral_large_4

    hf_config = model_config_of(server_args).hf_config
    if cfg.speculative_draft_model_path is None and is_mistral_large_4(hf_config):
        raise ValueError(
            "Mistral Large 4 checkpoints bundle only a DSpark draft head; "
            f"--speculative-algorithm {cfg.speculative_algorithm} requires "
            "--speculative-draft-model-path."
        )
    model_arch = hf_config.architectures[0]
    if model_arch in [
        "DeepseekV32ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV4ForCausalLM",
        "Glm4MoeForCausalLM",
        "Glm4MoeLiteForCausalLM",
        "GlmMoeDsaForCausalLM",
        "GigaChat35ForCausalLM",
        "GigaChat4ForCausalLM",
        "BailingMoeForCausalLM",
        "BailingMoeV2ForCausalLM",
        "BailingMoeV2_5ForCausalLM",
        "BailingMoeV3VLForConditionalGeneration",
        "MistralLarge3ForCausalLM",
        "PixtralForConditionalGeneration",
        "HYV3ForCausalLM",
        "Xing4_0ForCausalLM",
        "HYV4ForCausalLM",
        "HYV4VLForConditionalGeneration",
        # Qwen4-Exp ships its NEXTN draft layer inside the target checkpoint.
        "Qwen4ExpForConditionalGeneration",
        # Jina-OCR ships its FastMTP head inside the target checkpoint.
        "JinaOCRForCausalLM",
    ]:
        if cfg.speculative_draft_model_path is None:
            declare_resolution(
                server_args,
                "_handle_eagle_family",
                speculative_draft_model_path=cfg.model_path,
            )
            _check_bundled_draft_revision(server_args)
            if cfg.speculative_draft_model_revision is None:
                declare_resolution(
                    server_args,
                    "_handle_eagle_family",
                    speculative_draft_model_revision=cfg.revision,
                )
        else:
            if model_arch not in [
                "MistralLarge3ForCausalLM",
                "PixtralForConditionalGeneration",
            ]:
                logger.warning(
                    "DeepSeek MTP does not require setting speculative_draft_model_path."
                )

    _handle_iquest_q1_mtp_draft(server_args)
    _fall_back_xpu_draft_attention_for_head_size(server_args)
    if not cfg.speculative_adaptive and cfg.speculative_num_steps is None:
        if (
            cfg.speculative_eagle_topk is not None
            or cfg.speculative_num_draft_tokens is not None
        ):
            raise ValueError(
                "--speculative-eagle-topk and --speculative-num-draft-tokens "
                "require --speculative-num-steps; set all three, or leave all "
                "three unset to use auto-tuning."
            )

        steps, topk, draft_tokens = _auto_choose_speculative_params(
            server_args, model_arch
        )
        declare_resolution(
            server_args,
            "_handle_eagle_family.auto_params",
            speculative_num_steps=steps,
            speculative_eagle_topk=topk,
            speculative_num_draft_tokens=draft_tokens,
        )

    if cfg.speculative_eagle_topk > 1 and getattr(
        model_config_of(server_args).hf_config, "dsa_draft_attends_to_own_chain", False
    ):
        raise ValueError(
            "DSA draft attention to its own chain requires "
            "--speculative-eagle-topk 1; tree drafting is not supported."
        )

    if "trtllm_mha" in attention_backends_of(resolved_view(server_args)):
        if cfg.speculative_eagle_topk > 1:
            raise ValueError(
                "trtllm_mha backend only supports topk = 1 for speculative decoding."
            )

    # ROCm/HIP has no CUDA/MUSA sampling-verify kernels, so EAGLE verify would
    # otherwise fall back to greedy (argmax) and silently ignore temperature and
    # top_p. Default rejection sampling on -- it routes verify through the Triton
    # chain sampler -- for configs that support it. See
    # _should_auto_enable_hip_rejection_sampling for the cases we must not flip.
    if _should_auto_enable_hip_rejection_sampling(
        is_hip=get_platform().is_hip,
        use_rejection_sampling=cfg.speculative_use_rejection_sampling,
        algorithm=cfg.speculative_algorithm,
        token_map=cfg.speculative_token_map,
        eagle_topk=cfg.speculative_eagle_topk,
        accept_threshold_single=cfg.speculative_accept_threshold_single,
        accept_threshold_acc=cfg.speculative_accept_threshold_acc,
        enable_deterministic_inference=cfg.enable_deterministic_inference,
        simulate_acc_len=float(envs.SGLANG_SIMULATE_ACC_LEN.get()),
    ):
        declare_resolution(
            server_args,
            "_handle_eagle_family",
            speculative_use_rejection_sampling=True,
        )
        logger.info(
            "ROCm needs rejection sampling for EAGLE spec-decode to sample at all; "
            "enabling speculative_use_rejection_sampling by default."
        )

    # resolved_view, not cfg: the block above may have just decided this field,
    # and declare_resolution writes to the stash rather than the dataclass.
    if resolved_view(server_args).speculative_use_rejection_sampling:
        # Resolved alias by now: NEXTN -> EAGLE, Gemma4 draft -> FROZEN_KV_MTP.
        # Only the EAGLE/EAGLE3 draft workers emit a target-vocab proposal that
        # the rejection-sampling kernel consumes; everything else (STANDALONE,
        # FROZEN_KV_MTP, NGRAM, DFLASH) is unsupported.
        if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3"):
            raise NotImplementedError(
                "--speculative-use-rejection-sampling is only supported for "
                "EAGLE / EAGLE3 / NEXTN, not "
                f"speculative_algorithm={cfg.speculative_algorithm}."
            )
        if cfg.speculative_eagle_topk != 1:
            raise ValueError(
                "--speculative-use-rejection-sampling requires --speculative-eagle-topk=1."
            )
        if cfg.enable_deterministic_inference and not cfg.device.startswith("cuda"):
            raise ValueError(
                "Deterministic rejection sampling is currently supported only on "
                "CUDA-compatible devices because draft proposal sampling uses a "
                "Triton hash kernel."
            )
        if (
            cfg.speculative_accept_threshold_single != 1.0
            or cfg.speculative_accept_threshold_acc != 1.0
        ):
            raise ValueError(
                "--speculative-use-rejection-sampling is incompatible with "
                "--speculative-accept-threshold-single / "
                "--speculative-accept-threshold-acc; rejection sampling ignores "
                "the accept thresholds."
            )
        if (
            resolved_view(server_args).enable_multi_layer_eagle
            and cfg.speculative_eagle_topk != 1
        ):
            raise ValueError(
                "--speculative-use-rejection-sampling with multi-layer EAGLE "
                "(--enable-multi-layer-eagle) requires --speculative-eagle-topk 1; "
                "rejection sampling is only implemented for the linear (topk=1) chain."
            )
        logger.info(
            "Rejection sampling is enabled for speculative decoding "
            "(speculative_use_rejection_sampling=True)."
        )

    if (
        cfg.speculative_eagle_topk == 1
        and cfg.speculative_num_draft_tokens != cfg.speculative_num_steps + 1
    ):
        logger.warning(
            "speculative_num_draft_tokens is adjusted to speculative_num_steps + 1 when speculative_eagle_topk == 1"
        )
        declare_resolution(
            server_args,
            "_handle_eagle_family",
            speculative_num_draft_tokens=cfg.speculative_num_steps + 1,
        )

    # topk > 1 + page_size > 1 needs the two-pass cascade draft-decode (shared prefix
    # pass + per-branch expand pass with prefix-tail dup). Only these backends implement
    # it; flashmla / trtllm_mla can't express the per-branch tree, so reject.
    # intel_xpu's expand pass reads branch KV by slot id, so it needs no tail dup.
    _PAGE_TREE_SPEC_BACKENDS = ("flashinfer", "fa3", "triton", "intel_xpu")
    view = resolved_view(server_args)
    if (
        cfg.speculative_eagle_topk > 1
        and view.page_size > 1
        and view.attention_backend not in _PAGE_TREE_SPEC_BACKENDS
    ):
        raise ValueError(
            f"speculative_eagle_topk > 1 with page_size > 1 is only supported on "
            f"{_PAGE_TREE_SPEC_BACKENDS}; got attention_backend="
            f"{view.attention_backend!r}. Use page_size == 1 or one of those backends."
        )

    _declare_speculative_max_running_requests(server_args, "_handle_eagle_family")


def _handle_ngram(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    _disable_overlap_schedule_for_cpu(server_args)

    declare_resolution(
        server_args,
        "_handle_ngram",
        enable_mixed_chunk=False,
    )
    declare_resolution(
        server_args,
        "_handle_ngram",
        speculative_eagle_topk=cfg.speculative_ngram_max_bfs_breadth,
    )
    if cfg.speculative_num_draft_tokens is None:
        declare_resolution(
            server_args,
            "_handle_ngram",
            speculative_num_draft_tokens=12,
        )
        logger.warning(
            "speculative_num_draft_tokens is set to 12 by default for ngram speculative decoding. "
            "You can override this by explicitly setting --speculative-num-draft-tokens."
        )
    if cfg.speculative_num_steps is None:
        declare_resolution(
            server_args,
            "_handle_ngram",
            speculative_num_steps=cfg.speculative_num_draft_tokens
            // cfg.speculative_eagle_topk,
        )
    if cfg.speculative_ngram_external_corpus_path is not None:
        if cfg.speculative_ngram_external_sam_budget <= 0:
            raise ValueError(
                "--speculative-ngram-external-sam-budget must be positive when "
                "--speculative-ngram-external-corpus-path is set."
            )
        if cfg.speculative_ngram_external_corpus_max_tokens <= 0:
            raise ValueError(
                "--speculative-ngram-external-corpus-max-tokens must be positive when "
                "--speculative-ngram-external-corpus-path is set."
            )
        if (
            cfg.speculative_ngram_external_sam_budget
            > cfg.speculative_num_draft_tokens - 1
        ):
            raise ValueError(
                "speculative_ngram_external_sam_budget must be less than or equal to "
                f"speculative_num_draft_tokens - 1 ({cfg.speculative_num_draft_tokens - 1})."
            )
    logger.warning(
        "The mixed chunked prefill are disabled because of "
        "using ngram speculative decoding."
    )

    # intel_xpu's tree verify reads each draft token's KV slot by id, so the
    # page layout of the verify window does not matter to it.
    _NGRAM_PAGE_TREE_BACKENDS = ("flashinfer", "intel_xpu")
    view = resolved_view(server_args)
    if cfg.device == "npu":
        if cfg.pp_size != 1 or cfg.attn_cp_size != 1 or cfg.dcp_size != 1:
            raise ValueError(
                "NGRAM on NPU does not support pipeline or context parallelism."
            )
        if cfg.speculative_use_rejection_sampling:
            raise ValueError("NGRAM on NPU does not support chain rejection sampling.")

        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            with_phase,
        )

        declare_resolution(
            server_args,
            "_handle_ngram",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
            ),
            disable_overlap_schedule=True,
        )
        logger.warning("NGRAM on NPU uses synchronous scheduling.")
    elif (
        cfg.speculative_eagle_topk > 1
        and view.page_size > 1
        and view.attention_backend not in _NGRAM_PAGE_TREE_BACKENDS
    ):
        raise ValueError(
            f"speculative_eagle_topk({cfg.speculative_eagle_topk}) > 1 "
            f"with page_size({view.page_size}) > 1 is unstable "
            "and produces incorrect results for paged attention backends. "
            f"This combination is only supported on {_NGRAM_PAGE_TREE_BACKENDS}."
        )
    if attn_dp_enabled_of(view):
        # TODO: support dp attention for ngram speculative decoding
        raise ValueError(
            "Currently ngram speculative decoding does not support dp attention."
        )

    _declare_speculative_max_running_requests(server_args, "_handle_ngram")


def _maybe_disable_adaptive(server_args: ServerArgs) -> None:
    from sglang.srt.speculative.adaptive_spec_params import (
        adaptive_unsupported_reason,
    )

    reason = adaptive_unsupported_reason(server_args)
    if reason is not None:
        logger.warning(
            f"speculative_adaptive disabled: {reason}. "
            "Falling back to static speculative params."
        )
        declare_resolution(
            server_args,
            "_maybe_disable_adaptive",
            speculative_adaptive=False,
        )


def _init_adaptive_speculative_params(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    from sglang.srt.speculative.adaptive_spec_params import (
        resolve_candidate_steps_from_config,
    )

    candidate_steps = resolve_candidate_steps_from_config(
        cfg_path=cfg.speculative_adaptive_config,
    )

    if cfg.speculative_eagle_topk is None:
        declare_resolution(
            server_args,
            "_init_adaptive_speculative_params",
            speculative_eagle_topk=1,
        )

    if cfg.speculative_num_steps is None:
        declare_resolution(
            server_args,
            "_init_adaptive_speculative_params",
            speculative_num_steps=candidate_steps[len(candidate_steps) // 2],
        )

    if cfg.speculative_num_steps not in candidate_steps:
        raise ValueError(
            f"--speculative-num-steps={cfg.speculative_num_steps} "
            f"is not in the adaptive config candidate_steps {candidate_steps}. "
            "Pass one of those values."
        )

    declare_resolution(
        server_args,
        "_init_adaptive_speculative_params",
        speculative_num_draft_tokens=cfg.speculative_num_steps + 1,
    )


def _auto_choose_speculative_params(server_args: ServerArgs, model_arch: str) -> tuple:
    """
    Automatically choose the parameters for speculative decoding.

    You can tune them on your own models and prompts with scripts/playground/bench_speculative.py
    """
    cfg = resolving_view(server_args)
    if cfg.speculative_algorithm == "STANDALONE":
        return (3, 1, 4)
    if model_arch in ("LlamaForCausalLM", "Grok1ForCausalLM", "Grok1VForCausalLM"):
        return (5, 4, 8)
    elif model_arch == ERNIE5_5_MOE_ARCH:
        # One ECHO step; the cookbook's low-latency recipes pass 2.
        return (1, 1, 2)
    else:
        return (3, 1, 4)
