# SPDX-License-Identifier: Apache-2.0
"""BiSpec dual-fidelity MoE speculative decoding worker on the V2 runtime."""

from __future__ import annotations

import contextlib
import dataclasses
import heapq
import logging
import struct
import time
from typing import Any, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.speculative.bispec_spec_lmhead import (
    SpecFP8LMHead,
    can_use_spec_fp8_lmhead,
)
from sglang.kernels.ops.speculative.bispec_tree_verify_attn import (
    make_bispec_tree_verify_extend_fwd,
    warmup_bispec_tree_verify_attn,
)
from sglang.kernels.ops.speculative.bispec_tree_walk import (
    bispec_filter_tree_walk,
    bispec_filter_tree_walk_stoch,
    bispec_top2_logits_summary,
    compute_prefix_mass,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    distributed_argmax,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.layers.attention.verify_mask import VerifyMask
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.sampling_renorm import (
    min_p_renorm_prob,
    top_k_renorm_prob,
    top_p_renorm_prob,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.decl import declares_lifetime_beside_full
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.graph_memory_usage import measure_graph_capture
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_megakernel
from sglang.srt.speculative.bispec_coalesced_verifier import (
    BiSpecLookaheadRule,
    BiSpecOnlineController,
    CoalescedAuditLayout,
    RequestFilterState,
    _append_tree_child,
    build_coalesced_audit_layout,
    carry_capacity_remaining,
    find_suffix_continuation,
    materialize_qlen_tree_mask,
    resolve_carry_audit_buckets,
    resolve_request_audit_commit,
    select_audit_bucket,
    should_arm_hedge,
    should_terminate_filtering,
    splice_suffix_branches_into_tree,
    zero_draft_prefer_lookahead_per_request,
)
from sglang.srt.speculative.bispec_config import (
    BISPEC_AUDIT_BUCKETS,
    bispec_max_verify_width_from_values,
)
from sglang.srt.speculative.bispec_moe_runtime import (
    BiSpecFilterContext,
    validate_and_log_bispec_moe_packing,
)
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.eagle_draft_extend import (
    DraftExtendHost,
    capture_draft_extend_cuda_graph,
    draft_extend_for_decode,
    select_spec_graph_runner_cls,
)
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_utils import (
    _apply_top_k,
    _apply_top_p,
    default_tree_mask_mode,
    eagle_prepare_for_verify,
    per_step_draft_out_cache_loc,
)
from sglang.srt.speculative.eagle_worker_common import (
    _compact_accept_to_front,
    bind_eagle_runtime_hooks,
    build_eagle_verify_input,
    init_eagle_post_verify_graphs,
    prepare_for_draft,
    run_eagle_worker_verify,
)
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.spec_utils import (
    draft_scope,
    move_accept_tokens_to_target_kvcache,
    record_stream_each,
    record_stream_for_v2_verify,
    renorm_draft_probs,
    sample_draft_proposal,
    select_top_k_tokens,
    spec_stage_span,
)
from sglang.srt.utils import get_available_gpu_memory
from sglang.srt.utils.async_probe import (
    maybe_detect_inf,
    maybe_detect_nan,
    maybe_detect_oob,
)
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.device import is_cuda, is_hip, is_mlu
from sglang.srt.utils.log_utils import log_info_on_rank0

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_mlu = is_mlu()

logger = logging.getLogger(__name__)


def _compute_target_sampling_probs(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    rows_per_request: int,
) -> torch.Tensor:
    """Construct exact target/proposal distributions matching EAGLE V2 sampling rules."""
    temps = sampling_info.temperatures
    if temps is not None:
        temps = torch.where(temps > 0.0, temps, torch.ones_like(temps))
    probs = sampling_softmax(
        logits,
        temperatures=temps,
        rows_per_request=rows_per_request,
    )
    probs = _apply_top_p(
        probs,
        sampling_info,
        rows_per_request,
        top_p_renorm_prob,
    )
    probs = _apply_top_k(
        probs,
        sampling_info,
        rows_per_request,
        top_k_renorm_prob,
    )
    if sampling_info.facts.need_min_p:
        probs = min_p_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.min_ps, rows_per_request, dim=0),
        )
    return probs


def _validate_target_verify_attn_backend(
    attn_backend: Any,
    *,
    target_runner: Any = None,
) -> None:
    """Validate that the concrete target verify attention backend supports BiSpec."""
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

    if target_runner is not None and getattr(
        target_runner, "sliding_window_size", None
    ) not in (None, -1, 0):
        raise ValueError(
            "BiSpec does not support target models with active sliding-window attention."
        )

    concrete = attn_backend
    if isinstance(concrete, HybridAttnBackend):
        concrete = concrete.resolve(ForwardMode.TARGET_VERIFY)

    parallel = get_parallel()
    if (
        getattr(parallel, "attn_cp_size", 1) > 1
        or getattr(parallel, "attn_dcp_size", 1) > 1
    ):
        raise ValueError("BiSpec does not support context-parallel attention (CP/DCP).")

    cls_name = type(concrete).__name__
    if cls_name == "FlashAttentionBackend":
        fa_ver = int(getattr(concrete, "fa_impl_ver", 3))
        if fa_ver != 3:
            raise ValueError(
                f"BiSpec supports FlashAttention-3 (fa_impl_ver=3), got fa_impl_ver={fa_ver}."
            )
        if getattr(concrete, "has_swa", False):
            raise ValueError(
                "BiSpec does not support sliding-window attention on FlashAttentionBackend."
            )
        return

    if cls_name == "TritonAttnBackend":
        if getattr(concrete, "use_mla", False):
            raise ValueError(
                "BiSpec does not currently support MLA models on TritonAttnBackend."
            )
        return

    if cls_name == "FlashInferAttnBackend":
        if getattr(concrete, "has_swa", False):
            raise ValueError(
                "BiSpec does not support sliding-window attention on FlashInferAttnBackend."
            )
        return

    raise ValueError(
        "BiSpec requires FlashAttentionBackend (FA3), TritonAttnBackend (CUDA), "
        f"or FlashInferAttnBackend, got {cls_name}."
    )


class BiSpecVerifyInput(EagleVerifyInput):
    """EagleVerifyInput carrying dynamic coalesced chain-tree-hedge geometry."""

    bispec_max_accept_chain: int = 1
    bispec_tree_topk: int = -1
    bispec_mask_mode: Optional[TreeMaskMode] = None

    @property
    def max_tree_depth(self) -> int:
        return max(1, self.bispec_max_accept_chain)

    @property
    def tree_topk(self) -> int:
        return self.bispec_tree_topk


class AuditGraphEntry(msgspec.Struct, frozen=True):
    """Captured target-verify CUDA graph paired with topology, depth, and mask bounds."""

    attn_backend: Any
    graph_runner: Any
    allows_branching: bool
    max_tree_depth_cap: int
    expected_mask_mode: Optional[TreeMaskMode] = None
    reads_custom_mask: bool = True


class _StepTelemetryEvent(msgspec.Struct):
    """Asynchronous CUDA-event telemetry record for one committed BiSpec cycle."""

    step_kind: str
    batch_size: int
    width: int
    raw_pred: float = 0.0
    carry_lens: list[int] = []
    non_terminal_flags: list[bool] = []
    direct_pred_hits: list[tuple[Any, float]] = []
    observe_rule_latency: bool = True
    observe_direct_chain_tau: bool = False
    mean_seq_len: float = 0.0
    filter_rounds_run: int = 0
    cruise_trial_width: int = 0
    carry_segments: list[list[tuple[int, int]]] = []
    ev_start: Optional[Any] = None
    ev_draft_end: Optional[Any] = None
    ev_verify_end: Optional[Any] = None
    ev_end: Optional[Any] = None


class _FreshMaskAttnProxy:
    """Preserve backend verify_mask metadata while forcing a fresh mask allocation."""

    __slots__ = ("verify_mask",)

    def __init__(self, verify_mask: VerifyMask) -> None:
        self.verify_mask = VerifyMask(
            buffer=verify_mask.buffer,
            mode=verify_mask.mode,
            max_bs=0,
            is_read=verify_mask.is_read,
        )


def _verify_mask_buffer_has_capacity(
    attn_backend: Any,
    *,
    bs: int,
    width: int,
    seq_lens_sum: int,
    has_matched_bucket: bool,
    base_draft_width: int,
) -> bool:
    """Return True iff ``attn_backend.verify_mask`` can safely be reused (or won't be)."""
    concrete = (
        attn_backend.resolve(ForwardMode.TARGET_VERIFY)
        if isinstance(attn_backend, HybridAttnBackend)
        else attn_backend
    )
    vm = getattr(concrete, "verify_mask", None)
    if vm is None or not vm.fits(bs):
        return True
    if not has_matched_bucket and int(width) != int(base_draft_width):
        return False
    buf_numel = int(vm.buffer.numel())
    w_i = int(width)
    if vm.mode == TreeMaskMode.QLEN_ONLY:
        return buf_numel >= int(bs) * w_i * w_i
    if vm.mode == TreeMaskMode.FULL_MASK:
        return buf_numel >= int(seq_lens_sum) * w_i + int(bs) * w_i * w_i
    return True


def _resolve_build_verify_attn_backend(
    attn_backend: Any,
    *,
    bs: int,
    width: int,
    seq_lens_sum: int,
    has_matched_bucket: bool,
    base_draft_width: int,
) -> Any:
    """Return ``attn_backend`` if its preallocated mask fits, else a fresh-alloc proxy."""
    if _verify_mask_buffer_has_capacity(
        attn_backend,
        bs=bs,
        width=width,
        seq_lens_sum=seq_lens_sum,
        has_matched_bucket=has_matched_bucket,
        base_draft_width=base_draft_width,
    ):
        return attn_backend
    concrete = (
        attn_backend.resolve(ForwardMode.TARGET_VERIFY)
        if isinstance(attn_backend, HybridAttnBackend)
        else attn_backend
    )
    vm = getattr(concrete, "verify_mask", None)
    if vm is None:
        return attn_backend
    return _FreshMaskAttnProxy(vm)


def _run_spec_fp8_verify_lm_head(
    active_head: Optional[Any],
    hidden_states: torch.Tensor,
    *,
    mode: str,
) -> Optional[torch.Tensor]:
    """Dispatch cruise-only SpecFP8LMHead without ever growing captured scratch buffers."""
    if active_head is None or not mode:
        return None
    if int(hidden_states.shape[0]) > int(active_head.max_rows):
        return None
    if mode == "greedy":
        return active_head.pack_top2_summary(hidden_states, out_dtype=torch.float32)
    if mode == "stochastic":
        return active_head.sample_gumbel_lse_summary(
            hidden_states, save_hidden=True, out_dtype=torch.float32
        )
    return None


def _step_max_walk_for_width(spec_steps: int, active_flt_w: int) -> int:
    """Maximum filter walk length bounded by both draft horizon and active cruise width."""
    return max(1, min(int(spec_steps) + 1, int(active_flt_w)))


def _greedy_quorum_reached(
    carry_lens: Sequence[int],
    min_margins: Sequence[float],
    *,
    bs: int,
    margin_threshold: float,
    quorum_ratio: float,
) -> bool:
    """Exact fraction early-audit quorum check over non-empty greedy carries."""
    if margin_threshold <= 0.0 or bs <= 0:
        return False
    num_risky = sum(
        1
        for c_len, m_val in zip(carry_lens, min_margins)
        if c_len > 0 and m_val < margin_threshold
    )
    if num_risky <= 0:
        return False
    return (float(num_risky) / float(bs)) >= float(quorum_ratio)


def _attribute_carry_survival(
    carry_lens: Sequence[int],
    non_terminal_flags: Sequence[bool],
    num_correct_drafts_per_req: Sequence[int],
    *,
    carry_segments: Optional[Sequence[Sequence[tuple[int, int]]]] = None,
    fallback_width: int = 0,
    audit_width: int = 0,
) -> tuple[dict[int, tuple[int, int]], int, int, int]:
    """Attribute accepted carry tokens and first observed rejection to originating widths.

    Censors untested carry positions beyond ``audit_width - 1`` (so partial bucket
    capture cannot fabricate rejections) and credits genuine mismatches inside tested
    positions even when a tentative carry ended on EOS or budget exhaustion (since raw
    ``verify_tree_greedy`` counts are reported prior to host-side stop truncation).
    """
    del non_terminal_flags
    by_width: dict[int, list[int]] = {}
    total_kept = 0
    total_misses = 0
    total_checked = 0
    max_tested = max(0, int(audit_width) - 1) if int(audit_width) > 0 else None
    use_segments = bool(
        carry_segments
        and len(carry_segments) >= len(carry_lens)
        and any(bool(segs) for segs in carry_segments)
    )
    for idx_r, c_len_raw in enumerate(carry_lens):
        c_len = int(c_len_raw)
        if c_len <= 0 or idx_r >= len(num_correct_drafts_per_req):
            continue
        tested_len = c_len if max_tested is None else min(c_len, max_tested)
        if tested_len <= 0:
            continue
        corr = max(0, int(num_correct_drafts_per_req[idx_r]))
        total_checked += tested_len
        if use_segments and carry_segments is not None and carry_segments[idx_r]:
            pos = 0
            for seg_w_raw, seg_len_raw in carry_segments[idx_r]:
                rem_tested = tested_len - pos
                if rem_tested <= 0:
                    break
                seg_len = min(int(seg_len_raw), rem_tested)
                if seg_len <= 0:
                    continue
                seg_w = int(seg_w_raw)
                seg_kept = max(0, min(seg_len, corr - pos))
                seg_miss = 1 if (corr < pos + seg_len) else 0
                acc_pair = by_width.get(seg_w)
                if acc_pair is None:
                    by_width[seg_w] = [seg_kept, seg_miss]
                else:
                    acc_pair[0] += seg_kept
                    acc_pair[1] += seg_miss
                total_kept += seg_kept
                total_misses += seg_miss
                pos += seg_len
                if corr < pos:
                    break
        else:
            req_kept = min(tested_len, corr)
            req_miss = 1 if (corr < tested_len) else 0
            fb_w = int(fallback_width)
            acc_pair = by_width.get(fb_w)
            if acc_pair is None:
                by_width[fb_w] = [req_kept, req_miss]
            else:
                acc_pair[0] += req_kept
                acc_pair[1] += req_miss
            total_kept += req_kept
            total_misses += req_miss

    return (
        {w: (km[0], km[1]) for w, km in by_width.items()},
        total_kept,
        total_misses,
        total_checked,
    )


def _batch_matches_global_eos(
    reqs: Sequence[Any],
    stop_sets: Sequence[set[int]],
    hf_eos_set: set[int],
) -> bool:
    """Return True iff every request honors exactly the global model EOS stop set."""
    if len(reqs) != len(stop_sets):
        return False
    for req, s_set in zip(reqs, stop_sets):
        sp = getattr(req, "sampling_params", None)
        if bool(getattr(sp, "ignore_eos", False)):
            return False
        if s_set != hf_eos_set:
            return False
    return True


def _is_supported_bispec_qlen_only_kv_dtype(
    kv_dtype: Any,
    q_dtype: Any = None,
    *,
    is_sm89_plus: Optional[bool] = None,
    is_hip: Optional[bool] = None,
) -> bool:
    """Return True iff ``kv_dtype`` is natively handled by ``bispec_tree_verify_splitkv_fwd``."""
    if kv_dtype is None or kv_dtype == "auto":
        kv_dtype = q_dtype
    if kv_dtype is None:
        return True
    if not isinstance(kv_dtype, torch.dtype):
        return False
    if kv_dtype in (torch.bfloat16, torch.float16):
        return True
    e4m3fnuz = getattr(torch, "float8_e4m3fnuz", None)
    hip_flag = (torch.version.hip is not None) if is_hip is None else bool(is_hip)
    if e4m3fnuz is not None and kv_dtype == e4m3fnuz and not hip_flag:
        return False
    if kv_dtype == torch.float8_e4m3fn:
        return True
    if kv_dtype == torch.float8_e5m2:
        from sglang.kernels.ops.quantization.fp8_bytes import fp8_loads_from_bytes

        from_bytes = (
            fp8_loads_from_bytes() if is_sm89_plus is None else (not is_sm89_plus)
        )
        return not from_bytes
    return False


def _ensure_walk_out_bufs(
    walk_out_bufs: dict[str, torch.Tensor],
    *,
    bs: int,
    max_walk: int,
    tree_width: int = 0,
) -> dict[str, torch.Tensor]:
    """Reset cached walk output buffers whenever batch size, walk depth, or tree width grows."""
    req_bs = int(bs)
    req_mw = int(max_walk)
    req_evict = req_bs * int(tree_width) if int(tree_width) > 0 else 0
    for key, buf in walk_out_bufs.items():
        if key == "evict_mask":
            if req_evict > 0 and int(buf.numel()) < req_evict:
                walk_out_bufs.clear()
                break
        elif buf.ndim == 1:
            if int(buf.shape[0]) < req_bs:
                walk_out_bufs.clear()
                break
        elif int(buf.shape[0]) < req_bs or int(buf.shape[1]) < req_mw:
            walk_out_bufs.clear()
            break
    return walk_out_bufs


def _should_record_bispec_step_timing(step_ct: int, *, is_probe: bool = False) -> bool:
    """Record CUDA timing on early warmup, periodic cadence, and every controller probe."""
    return bool(is_probe) or int(step_ct) <= 8 or (int(step_ct) % 8 == 0)


def _advance_greedy_tree_timing_counter(
    step_ct_by_bs: dict[int, int],
    bs: int,
    *,
    observe_rule_latency: bool,
) -> int:
    """Advance the per-BS greedy-tree timing counter only on rule-eligible cycles."""
    if not observe_rule_latency:
        return 0
    ct = step_ct_by_bs.get(bs, 0) + 1
    step_ct_by_bs[bs] = ct
    return ct


def _should_record_greedy_tree_round_events(
    *,
    use_cuda_events: bool,
    observe_rule_latency: bool,
    rule_rounds: int,
    rule_verifies: int,
    greedy_tree_ct: int,
    untimed_cruises: int = 0,
) -> bool:
    """Gate greedy-tree CUDA events with decorrelated sampling and adjacent pairs.

    Uses 32-bit avalanche mixing (~50% duty cycle, ~23% consecutive timed pairs for
    steady-state scheduler-gap calibration) plus a bounded untimed-cruise backstop so
    neither periodic alternating budgets nor adversarial phases starve cruise timing.
    """
    if not (use_cuda_events and observe_rule_latency):
        return False
    if rule_rounds < 4 or rule_verifies < 16 or int(untimed_cruises) >= 4:
        return True
    x = int(greedy_tree_ct) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 1) == 0


def _consume_suffix_cooldown(req: Any) -> bool:
    """Return True if suffix lookup is suppressed this cycle, then decrement cooldown."""
    cd = int(getattr(req, "_bispec_suf_cd", 0))
    if cd > 0:
        req._bispec_suf_cd = cd - 1
        return True
    return False


def _select_bispec_capture_bs(
    base_capture_bs: Sequence[int], *, max_bs: int = 32
) -> list[int]:
    """Return unique configured decode batch sizes within BiSpec's hard ``[1, max_bs]`` cap."""
    cap = max(0, int(max_bs))
    return list(dict.fromkeys(int(b) for b in base_capture_bs if 1 <= int(b) <= cap))


def _bispec_calibration_bs_overhead_ms(bs: int) -> float:
    """Piecewise non-verify batch-size overhead (ms) matching measured BS=1..32 draft+extend."""
    eff_bs = max(1, int(bs))
    return 0.10 * float(max(0, min(eff_bs, 8) - 1)) + 0.04 * float(max(0, eff_bs - 8))


def _bispec_warmup_moe_m_buckets(
    *,
    max_cap_bs: int,
    max_cap_w: int,
    flt_w: int,
    draft_w: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(full_m_buckets, narrow_m_buckets, survival_route_m_buckets)`` for load-time warmup.

    Preserves the base ``BS <= 8`` warmup set unchanged and extends to large-``M``
    ``Full8p4`` (``BM=32/64``, ``M % 16 == 0`` & odd) and ``Narrow1B`` (``BM=32/64``)
    buckets only when ``max_cap_bs > 8``.
    """
    full_m: list[int] = [
        4,
        5,
        8,
        12,
        16,
        17,
        20,
        24,
        28,
        32,
        33,
        40,
        48,
        64,
        65,
        128,
        129,
        256,
        257,
        600,
        601,
    ]
    narrow_m: list[int] = [16, 32, 48, 64, 96, 128]
    sr_m: set[int] = {
        16,
        32,
        48,
        64,
        96,
        128,
        flt_w,
        min(128, 2 * flt_w),
        min(128, 4 * flt_w),
        draft_w,
        min(128, 2 * draft_w),
        min(128, 4 * draft_w),
    }
    if int(max_cap_bs) > 8:
        eff_warm_bs = min(int(max_cap_bs), 32)
        raw_full_m = eff_warm_bs * max(2, int(max_cap_w))
        raw_flt_m = eff_warm_bs * max(2, int(flt_w), int(draft_w))
        for m_extra in (384, 512, 640, 768, 1024, 1025, 1536, raw_full_m):
            if m_extra <= raw_full_m and m_extra not in full_m:
                full_m.append(m_extra)
        full_m.sort()
        for m_nar in (256, 512, 768, 1024, raw_flt_m):
            if m_nar <= raw_flt_m and m_nar not in narrow_m:
                narrow_m.append(m_nar)
        narrow_m.sort()
        for m_s in (256, 512, 768, 1024, raw_flt_m):
            if m_s <= raw_flt_m:
                sr_m.add(m_s)
    return tuple(full_m), tuple(narrow_m), tuple(sorted(sr_m))


def _resolve_lookahead_rule_sizes(
    active_audit_buckets: Sequence[int],
    *,
    draft_width: int,
    max_audit_width: int,
    has_captured_buckets: bool,
) -> tuple[int, ...]:
    """Return executable audit bucket widths for BiSpecLookaheadRule.

    In eager mode (no captured bucket graphs), always include the configured draft
    width when <= max_audit_width so nonstandard widths (e.g. W7) remain selectable
    while keeping W4-only capacity guards intact.
    """
    max_w = max(2, int(max_audit_width))
    draft_w = max(2, int(draft_width))
    sizes = tuple(
        sorted({int(b) for b in active_audit_buckets if 2 <= int(b) <= max_w})
    )
    if (
        not sizes
        or draft_w < sizes[0]
        or (not has_captured_buckets and draft_w <= max_w)
    ):
        sizes = tuple(sorted({draft_w, *sizes}))
    return sizes


def _resolve_next_audit_end_ev(
    bs: int,
    ev_step_end: Any,
    *,
    observe_rule_latency: bool,
) -> Optional[tuple[int, Any]]:
    """Retain the audit end event only for timed, rule-eligible greedy-tree audits."""
    if ev_step_end is not None and observe_rule_latency:
        return (int(bs), ev_step_end)
    return None


def _select_bispec_cycle_route(
    *,
    max_filter_steps: int,
    any_stochastic: bool,
    topk: int,
) -> str:
    """Select top-level BiSpec decode route after eligibility and fast-suffix checks."""
    if int(max_filter_steps) <= 0:
        return "forced_direct"
    if (not any_stochastic) and int(topk) > 1:
        return "greedy_tree"
    return "chain_or_stochastic"


def _classify_direct_chain_bypass_step_kind(*, forced_short_direct: bool) -> str:
    """Exclude forced short-budget directs from discretionary chain throughput EMAs."""
    return "forced_direct" if forced_short_direct else "direct"


def _classify_greedy_tree_step_kind(
    *, rounds_run: int, observe_rule_latency: bool
) -> str:
    """Classify greedy-tree telemetry events without colliding with chain bypasses."""
    if rounds_run > 0:
        return "cruise_splice"
    return "direct" if observe_rule_latency else "forced_direct"


def _extract_pure_filter_phase_ms(filter_total_ms: float, total_ext_ms: float) -> float:
    """Subtract all tentative draft extensions from total filter phase wall time."""
    return max(0.0, float(filter_total_ms) - float(total_ext_ms))


def _sanitize_hedge_tokens(
    hedge_tok: int,
    hedge_next_tok: int,
    stop_set: set[int],
) -> tuple[int, int]:
    """Suppress inexecutable hedge tokens that themselves terminate generation."""
    if hedge_tok < 0 or hedge_tok in stop_set:
        return -1, -1
    if hedge_next_tok < 0 or hedge_next_tok in stop_set:
        return hedge_tok, -1
    return hedge_tok, hedge_next_tok


def _record_custom_audit_metrics(
    worker: Any,
    *,
    bs: int,
    rounds_run: int,
    chain_lens: Sequence[int],
    hedge_hits_batch: int,
    audit_width: int,
) -> None:
    """Update BiSpec metrics for custom coalesced audits, including 0-round directs."""
    worker._metric_cycles += bs
    worker._metric_filter_rounds += rounds_run * bs
    worker._metric_carry_proposed += sum(chain_lens)
    worker._metric_hedge_hits += hedge_hits_batch
    if rounds_run == 0:
        worker._metric_direct_steps += bs
        worker._metric_direct_width_sum += audit_width * bs


def _record_direct_chain_bypass_metrics(
    worker: Any,
    *,
    bs: int,
    width: int,
) -> None:
    """Account for direct chain verification bypass in BiSpec metrics counters."""
    worker._metric_cycles += bs
    worker._metric_direct_steps += bs
    worker._metric_direct_width_sum += width * bs
    worker._metric_audit_width_hist[width] = (
        worker._metric_audit_width_hist.get(width, 0) + bs
    )


def _compute_stochastic_prob_margins(q_probs: torch.Tensor) -> torch.Tensor:
    """Return exact post-sampling Top-1 vs Top-2 log-probability gaps.

    Returns ``+inf`` when only a single token has positive probability (``p2 <= 0``)
    and avoids artificial clamping caps so arbitrary finite ``margin_threshold``
    values compare against the true log-probability gap.
    """
    if q_probs.shape[-1] < 2:
        return torch.full(
            q_probs.shape[:-1],
            float("inf"),
            dtype=torch.float64,
            device=q_probs.device,
        )
    top2_q_vals, _ = torch.topk(q_probs, k=2, dim=-1)
    p1 = top2_q_vals[..., 0].to(torch.float64)
    p2 = top2_q_vals[..., 1].to(torch.float64)
    safe_p1 = torch.where(p1 > 0.0, p1, torch.ones_like(p1))
    safe_p2 = torch.where(p2 > 0.0, p2, torch.ones_like(p2))
    raw_gap = torch.log(safe_p1) - torch.log(safe_p2)
    return torch.where(
        p2 > 0.0,
        raw_gap,
        torch.where(
            p1 > 0.0,
            torch.full_like(raw_gap, float("inf")),
            torch.zeros_like(raw_gap),
        ),
    )


def _request_active_stop_token_ids(req: Any) -> Optional[set[int]]:
    """Return active request-local stop token IDs, or None when unavailable."""
    sp = getattr(req, "sampling_params", None)
    if sp is not None and getattr(sp, "ignore_eos", False):
        return set()
    getter = getattr(req, "get_stop_token_ids", None)
    if callable(getter):
        return set(getter())
    return None


def _mine_coalesced_suffix_continuations(
    reqs: Sequence[Any],
    states: Sequence[RequestFilterState],
    initial_rem_budgets: Sequence[int],
    *,
    max_audit_width: int,
    vocab_size: int,
    all_greedy: bool,
    suffix_suppressed: Optional[Sequence[bool]] = None,
    stop_sets: Optional[Sequence[set[int]]] = None,
) -> tuple[list[Optional[list[int]]], list[int]]:
    """Mine strictly per-request suffix continuations independently of request order."""
    bs = len(states)
    suffix_continuations: list[Optional[list[int]]] = [None] * bs
    suffix_match_lens: list[int] = [0] * bs
    if not all_greedy:
        return suffix_continuations, suffix_match_lens
    for i, req in enumerate(reqs):
        if states[i].reached_stop:
            continue
        if suffix_suppressed is not None:
            if i < len(suffix_suppressed) and suffix_suppressed[i]:
                continue
        elif int(getattr(req, "_bispec_suf_cd", 0)) > 0:
            continue
        if (
            getattr(req, "multimodal_inputs", None) is not None
            or getattr(req, "image_inputs", None) is not None
        ):
            continue
        hist = list(req.origin_input_ids) + list(req.output_ids)
        if states[i].carry_preds:
            hist.extend(int(x) for x in states[i].carry_preds)
        rem_after = max(
            0, int(initial_rem_budgets[i]) - len(states[i].carry_tokens) - 1
        )
        max_cont = min(max_audit_width - 1, rem_after)
        if max_cont >= 3 and len(hist) >= 5:
            cont, mlen = find_suffix_continuation(hist, max_cont, min_match=4)
            if cont and mlen >= 4:
                req_stop = (
                    stop_sets[i]
                    if (stop_sets is not None and i < len(stop_sets))
                    else _request_active_stop_token_ids(req)
                )
                clean_cont = sanitize_suffix_continuation(
                    cont, vocab_size, stop_token_ids=req_stop
                )
                if clean_cont:
                    cap_c = min(len(clean_cont), max(10, mlen * 3))
                    suffix_continuations[i] = clean_cont[:cap_c]
                    suffix_match_lens[i] = mlen
    return suffix_continuations, suffix_match_lens


def _should_update_yield_from_walk(
    *,
    reached_stop: bool,
    rem_after: int,
    walk_cap: int,
    step_max_walk: int,
) -> bool:
    """Censor stop-, budget-, and capacity-limited walks before updating request yield."""
    return (
        (not reached_stop)
        and int(step_max_walk) >= 2
        and int(rem_after) > int(step_max_walk)
        and int(walk_cap) >= int(step_max_walk)
    )


def _classify_chain_audit_step_kind(
    *,
    any_stochastic: bool,
    rounds_run: int,
    use_zero_draft_audit: bool,
) -> str:
    """Label legacy/chain audit steps without mixing stochastic or 0-round runs into greedy cruise."""
    if any_stochastic:
        return (
            "stochastic_direct"
            if (rounds_run == 0 and not use_zero_draft_audit)
            else "stochastic_cruise"
        )
    if rounds_run == 0:
        return "suffix" if use_zero_draft_audit else "direct"
    return "cruise"


def _resolve_bispec_tree_verify_warmup_kv_dtype(
    concrete_attn: Any,
    target_runner: Any,
    *,
    is_sm89_plus: Optional[bool] = None,
    is_hip: Optional[bool] = None,
) -> Optional[torch.dtype]:
    """Return supported attention-view KV dtype for tree-verify warmup, or None to skip."""
    if (
        type(concrete_attn).__name__ != "TritonAttnBackend"
        or int(getattr(concrete_attn, "page_size", 1) or 1) != 1
        or bool(getattr(concrete_attn, "use_mla", False))
    ):
        return None
    target_mc = getattr(target_runner, "model_config", None)
    if target_mc is None:
        return None
    q_dtype = getattr(target_mc, "dtype", None)
    if q_dtype not in (torch.bfloat16, torch.float16):
        return None
    raw_kv_dtype = getattr(target_runner, "kv_cache_dtype", None)
    if raw_kv_dtype is None or raw_kv_dtype == "auto":
        kv_pool = getattr(target_runner, "token_to_kv_pool", None)
        raw_kv_dtype = getattr(kv_pool, "dtype", q_dtype)
    if raw_kv_dtype is None or raw_kv_dtype == "auto":
        raw_kv_dtype = q_dtype
    if not _is_supported_bispec_qlen_only_kv_dtype(
        raw_kv_dtype,
        q_dtype,
        is_sm89_plus=is_sm89_plus,
        is_hip=is_hip,
    ):
        return None
    return raw_kv_dtype


def _is_expanded_full_mask_for_fallback(
    custom_mask_arg: torch.Tensor,
    mask_indptr_arg: Optional[torch.Tensor],
    qo_indptr_arg: Optional[torch.Tensor],
    kv_indptr_arg: Optional[torch.Tensor],
    *,
    max_len_extend: Optional[int] = None,
    extend_seq_lens_cpu: Optional[Sequence[int]] = None,
    is_capturing: Optional[bool] = None,
) -> bool:
    """Return True iff ``(custom_mask_arg, mask_indptr_arg)`` is a valid prefix-inclusive FULL_MASK."""
    del max_len_extend
    if (
        mask_indptr_arg is None
        or qo_indptr_arg is None
        or kv_indptr_arg is None
        or custom_mask_arg.dtype != torch.bool
    ):
        return False
    bs_m = int(qo_indptr_arg.shape[0]) - 1
    if (
        bs_m <= 0
        or int(kv_indptr_arg.shape[0]) < bs_m + 1
        or int(mask_indptr_arg.shape[0]) < bs_m + 1
    ):
        return False
    capturing = (
        bool(is_capturing)
        if is_capturing is not None
        else bool(custom_mask_arg.is_cuda and torch.cuda.is_current_stream_capturing())
    )
    if capturing:
        # Cannot verify prefix-inclusive mask_indptr spans on-device without host
        # synchronization during CUDA graph capture; reject unverified fallback.
        return False
    if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) == bs_m:
        q_lens = torch.tensor(
            extend_seq_lens_cpu, device=kv_indptr_arg.device, dtype=torch.int64
        )
    else:
        q_lens = (qo_indptr_arg[1 : bs_m + 1] - qo_indptr_arg[:bs_m]).to(torch.int64)
    prefix_lens = (kv_indptr_arg[1 : bs_m + 1] - kv_indptr_arg[:bs_m]).to(torch.int64)
    expected_spans = (prefix_lens + q_lens) * q_lens
    actual_spans = (mask_indptr_arg[1 : bs_m + 1] - mask_indptr_arg[:bs_m]).to(
        torch.int64
    )
    expected_total = int(expected_spans.sum().item())
    if int(custom_mask_arg.numel()) < expected_total:
        return False
    if int(mask_indptr_arg[0].item()) != 0:
        return False
    return bool(torch.equal(actual_spans, expected_spans))


def _make_guarded_qlen_only_fallback(orig_extend_fwd: Any) -> Any:
    """Wrap stock extend_attention_fwd so unconverted compact masks raise instead of misreading."""

    def _guarded_qlen_only_fallback(*args, **kwargs):
        custom_mask_arg = args[9] if len(args) > 9 else kwargs.get("custom_mask")
        if custom_mask_arg is not None:
            qo_indptr_arg = args[6] if len(args) > 6 else kwargs.get("qo_indptr")
            kv_indptr_arg = args[7] if len(args) > 7 else kwargs.get("kv_indptr")
            mask_indptr_arg = args[11] if len(args) > 11 else kwargs.get("mask_indptr")
            max_len_arg = args[12] if len(args) > 12 else kwargs.get("max_len_extend")
            if not _is_expanded_full_mask_for_fallback(
                custom_mask_arg,
                mask_indptr_arg,
                qo_indptr_arg,
                kv_indptr_arg,
                max_len_extend=max_len_arg,
                extend_seq_lens_cpu=kwargs.get("extend_seq_lens_cpu"),
            ):
                raise RuntimeError(
                    "BiSpec QLEN_ONLY attention cannot fall back to stock "
                    "extend_attention_fwd with an unconverted compact custom_mask."
                )
        return orig_extend_fwd(*args, **kwargs)

    return _guarded_qlen_only_fallback


def _can_use_bispec_qlen_only_triton(
    concrete: Any,
    target_worker: Any,
    *,
    width: int,
    is_sm89_plus: Optional[bool] = None,
    is_hip: Optional[bool] = None,
) -> bool:
    """Return True iff an isolated Triton TARGET_VERIFY backend is 100% covered by
    ``bispec_tree_verify_splitkv_fwd`` under compact ``TreeMaskMode.QLEN_ONLY``."""
    if (
        type(concrete).__name__ != "TritonAttnBackend"
        or width <= 0
        or bool(getattr(concrete, "is_draft_runner", False))
        or bool(getattr(concrete, "skip_prefill", False))
        or int(getattr(concrete, "page_size", 1) or 1) != 1
        or bool(getattr(concrete, "use_mla", False))
        or bool(getattr(concrete, "enable_deterministic", False))
        or bool(getattr(concrete, "verify_reads_window_kv_only", False))
        or bool(getattr(concrete, "window_lengths", None))
        or bool(getattr(concrete, "use_verify_splitkv", False))
        or getattr(concrete, "dllm_attention", None) is not None
        or bool(getattr(concrete, "extra_v_head_dims", ()))
    ):
        return False
    target_runner = getattr(target_worker, "model_runner", None)
    if target_runner is None:
        return False
    target_mc = getattr(target_runner, "model_config", None)
    if target_mc is None:
        return False
    if getattr(target_mc, "attn_logit_softcapping", None) not in (None, 0, 0.0):
        return False
    if getattr(target_runner, "sliding_window_size", None) not in (None, -1, 0):
        return False
    q_dtype = getattr(target_mc, "dtype", None)
    raw_kv_dtype = getattr(target_runner, "kv_cache_dtype", None)
    if raw_kv_dtype is None:
        kv_pool = getattr(target_runner, "token_to_kv_pool", None)
        raw_kv_dtype = getattr(kv_pool, "dtype", None)
    if not _is_supported_bispec_qlen_only_kv_dtype(
        raw_kv_dtype,
        q_dtype,
        is_sm89_plus=is_sm89_plus,
        is_hip=is_hip,
    ):
        return False
    tp_size = int(getattr(target_runner, "tp_size", 1) or 1)
    h_q = int(target_mc.get_num_attention_heads(tp_size))
    h_kv = int(target_mc.get_num_kv_heads(tp_size))
    head_dim = int(
        getattr(target_mc, "head_dim", 0)
        or (target_mc.hidden_size // max(1, target_mc.num_attention_heads))
    )
    v_head_dim = int(getattr(target_mc, "v_head_dim", head_dim) or head_dim)
    if not (
        h_kv > 0
        and h_q > 0
        and h_q % h_kv == 0
        and 0 < head_dim <= 256
        and v_head_dim == head_dim
    ):
        return False

    # Verify every target attention layer is compatible with bispec_tree_verify_splitkv_fwd
    # so compact QLEN_ONLY masks can never fall back to stock FULL_MASK extend attention.
    model = getattr(target_runner, "model", None)
    if model is None or not hasattr(model, "modules"):
        return False
    found_attn_layer = False
    for mod in model.modules():
        if (
            getattr(mod, "score_mod", None) is not None
            or getattr(mod, "rel_bias", None) is not None
            or getattr(mod, "gate_sink", None) is not None
        ):
            return False
        is_attn_layer = (
            type(mod).__name__ == "RadixAttention"
            or hasattr(mod, "logit_cap")
            or hasattr(mod, "xai_temperature_len")
            or hasattr(mod, "qk_head_dim")
        )
        if not is_attn_layer:
            continue
        found_attn_layer = True
        if getattr(mod, "logit_cap", None) not in (None, 0, 0.0):
            return False
        l_xai = getattr(mod, "xai_temperature_len", None)
        if l_xai is not None and int(l_xai) > 0:
            return False
        if getattr(mod, "sliding_window_size", None) not in (None, -1, 0):
            return False
        l_qk = getattr(mod, "qk_head_dim", None)
        l_v = getattr(mod, "v_head_dim", None)
        if l_qk is not None and (int(l_qk) <= 0 or int(l_qk) > 256):
            return False
        if l_qk is not None and l_v is not None and int(l_qk) != int(l_v):
            return False
        l_hq = getattr(mod, "tp_q_head_num", None)
        l_hk = getattr(mod, "tp_k_head_num", None)
        l_hv = getattr(mod, "tp_v_head_num", None)
        if l_hq is not None and l_hk is not None:
            if int(l_hk) <= 0 or int(l_hq) <= 0 or int(l_hq) % int(l_hk) != 0:
                return False
        if l_hk is not None and l_hv is not None and int(l_hk) != int(l_hv):
            return False
        sinks = getattr(mod, "sinks", None)
        if sinks is not None:
            if getattr(sinks, "ndim", 0) != 1:
                return False
            if l_hq is not None and int(sinks.shape[0]) != int(l_hq):
                return False
    return found_attn_layer


def _lookup_carry_suffix_fast(
    req: Any,
    carry_row: Sequence[int],
    max_cont: int,
    *,
    vocab_size: int,
    min_match: int = 4,
    min_cont: int = 3,
    stop_token_ids: Optional[set[int]] = None,
) -> tuple[list[int], int]:
    """O(1) 3-gram pre-filtered suffix continuation at a tentative carry tip."""
    if max_cont < min_cont or not carry_row:
        return [], 0
    st_entry = getattr(req, "_bispec_suffix_state", None)
    orig_ids = req.origin_input_ids
    out_ids = req.output_ids
    n_orig = len(orig_ids)
    n_out = len(out_ids)
    c_len = len(carry_row)
    orig_list = orig_ids if type(orig_ids) is list else [int(x) for x in orig_ids]
    out_list = out_ids if type(out_ids) is list else [int(x) for x in out_ids]
    cache_matches_len = (
        st_entry is not None
        and st_entry[0] == n_orig
        and st_entry[1] == n_out
        and st_entry[2] == 3
    )
    cache_valid = (
        cache_matches_len
        and min_match >= 3
        and len(st_entry[3]) == (n_orig + n_out)
        and st_entry[3][:n_orig] == orig_list
        and (n_out == 0 or st_entry[3][n_orig : n_orig + n_out] == out_list)
    )
    if cache_valid:
        hist_base = st_entry[3]
        table = st_entry[4]
        if c_len >= 3:
            tail3 = (int(carry_row[-3]), int(carry_row[-2]), int(carry_row[-1]))
        elif len(hist_base) + c_len >= 3:
            need_base = 3 - c_len
            tail3 = tuple(
                int(x) for x in hist_base[len(hist_base) - need_base :]
            ) + tuple(int(x) for x in carry_row)
        else:
            return [], 0
        last_c = int(carry_row[-1])
        has_intra_repeat = c_len >= 2 and any(
            int(carry_row[j]) == last_c for j in range(c_len - 1)
        )
        # The incremental 3-gram index excludes the terminal 3-gram ending at the
        # committed history boundary (end_p == total_n); once carry tokens are
        # appended, that boundary becomes a valid earlier match target.
        matches_hist_tail = len(hist_base) >= 3 and tail3 == (
            int(hist_base[-3]),
            int(hist_base[-2]),
            int(hist_base[-1]),
        )
        if tail3 not in table and not has_intra_repeat and not matches_hist_tail:
            return [], 0
        hist_s = hist_base + [int(x) for x in carry_row]
    else:
        if cache_matches_len and min_match >= 3:
            # Invalidate stale cache on equal-length prompt/output replacement.
            req._bispec_suffix_state = None
        hist_s = (
            [int(x) for x in orig_list]
            + [int(x) for x in out_list]
            + [int(x) for x in carry_row]
        )
    raw_s, mlen_s = find_suffix_continuation(hist_s, max_cont, min_match=min_match)
    if mlen_s < min_match:
        return [], 0
    eff_stop = (
        stop_token_ids
        if stop_token_ids is not None
        else _request_active_stop_token_ids(req)
    )
    clean_s = sanitize_suffix_continuation(raw_s, vocab_size, stop_token_ids=eff_stop)
    if len(clean_s) < min_cont:
        return [], 0
    return clean_s, mlen_s


def _materialized_eagle_verify_mask_mode(
    target_attn: Any,
    fallback_mode: TreeMaskMode,
) -> TreeMaskMode:
    """Return the exact mask layout build_eagle_verify_input materializes for target_attn."""
    concrete = (
        target_attn.resolve(ForwardMode.TARGET_VERIFY)
        if isinstance(target_attn, HybridAttnBackend)
        else target_attn
    )
    vm = getattr(concrete, "verify_mask", None)
    return vm.mode if vm is not None else fallback_mode


def _make_audit_graph_entry(
    attn_backend: Any,
    graph_runner: Any,
    *,
    allows_branching: bool,
    max_tree_depth_cap: int,
) -> AuditGraphEntry:
    concrete = attn_backend
    if isinstance(concrete, HybridAttnBackend):
        concrete = concrete.resolve(ForwardMode.TARGET_VERIFY)
    vm = getattr(concrete, "verify_mask", None)
    # Causal topk=1 Triton Split-KV verify ignores custom_mask entirely; keep
    # allows_branching=False so non-chain verify inputs can never replay it.
    uses_splitkv_chain = (not allows_branching) and bool(
        getattr(concrete, "use_verify_splitkv", False)
    )
    return AuditGraphEntry(
        attn_backend=attn_backend,
        graph_runner=graph_runner,
        allows_branching=allows_branching,
        max_tree_depth_cap=max_tree_depth_cap,
        expected_mask_mode=(
            None if uses_splitkv_chain else (vm.mode if vm is not None else None)
        ),
        reads_custom_mask=(
            False
            if uses_splitkv_chain
            else (bool(vm.is_read) if vm is not None else bool(allows_branching))
        ),
    )


def can_replay_audit_graph_entry(
    entry: Optional[AuditGraphEntry],
    verify_input: EagleVerifyInput,
    *,
    producer_mask_mode: Optional[TreeMaskMode] = None,
) -> bool:
    """Return True only when the captured graph matches topology, depth, and mask layout."""
    if entry is None or entry.graph_runner is None:
        return False
    if not entry.allows_branching and int(verify_input.tree_topk) != 1:
        return False
    if int(verify_input.max_tree_depth) > int(entry.max_tree_depth_cap):
        return False
    if entry.reads_custom_mask:
        if verify_input.custom_mask is None:
            return False
        if entry.expected_mask_mode is not None:
            actual_mode = getattr(verify_input, "bispec_mask_mode", None)
            if actual_mode is None:
                actual_mode = producer_mask_mode
            if actual_mode is not None and actual_mode != entry.expected_mask_mode:
                return False
            if entry.expected_mask_mode == TreeMaskMode.FULL_MASK:
                w = int(verify_input.draft_token_num)
                if (
                    verify_input.seq_lens_cpu is not None
                    and verify_input.seq_lens_sum is not None
                ):
                    bs = int(len(verify_input.seq_lens_cpu))
                    min_cells = int(verify_input.seq_lens_sum) * w + bs * w * w
                else:
                    bs = (
                        int(verify_input.retrieve_index.shape[0])
                        if verify_input.retrieve_index is not None
                        else 1
                    )
                    min_cells = int(
                        getattr(
                            verify_input,
                            "bispec_min_full_mask_cells",
                            bs * w * (w + 1),
                        )
                    )
                if int(verify_input.custom_mask.numel()) < min_cells:
                    return False
    return True


def select_audit_verify_dispatch(
    verify_input: EagleVerifyInput,
    *,
    width: int,
    base_draft_width: int,
    layout_is_none: bool,
    is_pure_chain_audit: bool,
    producer_mask_mode: Optional[TreeMaskMode],
    bucket_entry: Optional[AuditGraphEntry],
    base_entry: Optional[AuditGraphEntry],
    base_attn_backend: Any,
) -> tuple[Optional[AuditGraphEntry], Any]:
    """Bind audit graph replay and attention backend strictly to materialized mask layout."""
    if layout_is_none:
        if width == base_draft_width and can_replay_audit_graph_entry(
            base_entry, verify_input, producer_mask_mode=producer_mask_mode
        ):
            return base_entry, base_attn_backend
        return None, base_attn_backend

    if can_replay_audit_graph_entry(
        bucket_entry, verify_input, producer_mask_mode=producer_mask_mode
    ):
        assert bucket_entry is not None
        return bucket_entry, bucket_entry.attn_backend
    if (
        width == base_draft_width
        and is_pure_chain_audit
        and can_replay_audit_graph_entry(
            base_entry, verify_input, producer_mask_mode=producer_mask_mode
        )
    ):
        return base_entry, base_attn_backend
    fallback_attn = (
        bucket_entry.attn_backend if bucket_entry is not None else base_attn_backend
    )
    return None, fallback_attn


def resolve_audit_mask_mode_and_buffer(
    active_attn: Optional[Any],
    *,
    bs: int,
    width: int,
    base_draft_width: int,
    is_irregular_tree: bool,
    can_use_bucket_graph: bool,
    fallback_tree_mask_mode: TreeMaskMode,
) -> tuple[TreeMaskMode, Optional[torch.Tensor]]:
    """Derive verify mask layout from actual topology before considering buffer reuse."""
    attn_verify_mask = active_attn.verify_mask if active_attn is not None else None
    if is_irregular_tree or can_use_bucket_graph:
        mask_mode = (
            attn_verify_mask.mode
            if (attn_verify_mask is not None and attn_verify_mask.is_read)
            else default_tree_mask_mode()
        )
    elif attn_verify_mask is not None:
        mask_mode = attn_verify_mask.mode
    else:
        mask_mode = fallback_tree_mask_mode

    reuse_buf = (
        attn_verify_mask.buffer
        if (
            attn_verify_mask is not None
            and attn_verify_mask.mode == mask_mode
            and (not is_irregular_tree or attn_verify_mask.is_read)
            and (can_use_bucket_graph or width == base_draft_width)
            and attn_verify_mask.fits(bs)
        )
        else None
    )
    return mask_mode, reuse_buf


def sanitize_suffix_continuation(
    cont: Sequence[int],
    vocab_size: int,
    *,
    stop_token_ids: Optional[set[int]] = None,
) -> list[int]:
    """Truncate suffix proposals before any out-of-vocab ID or active stop token."""
    out: list[int] = []
    for tok_raw in cont:
        tok = int(tok_raw)
        if vocab_size > 0 and (tok < 0 or tok >= vocab_size):
            break
        if stop_token_ids and tok in stop_token_ids:
            break
        out.append(tok)
    return out


def lookup_request_bound_suffix(
    req: Any,
    max_cont: int,
    *,
    vocab_size: int,
    min_match: int = 10,
    min_cont: int = 8,
    max_ngram: int = 32,
    stop_token_ids: Optional[set[int]] = None,
) -> tuple[list[int], int]:
    """Incrementally maintained per-request 3-gram suffix lookup with O(L) prefix validation."""
    if max_cont < min_cont:
        return [], 0
    if (
        getattr(req, "multimodal_inputs", None) is not None
        or getattr(req, "image_inputs", None) is not None
    ):
        return [], 0
    orig_ids = req.origin_input_ids
    out_ids = req.output_ids
    n_orig = len(orig_ids)
    n_out = len(out_ids)
    total_n = n_orig + n_out
    if total_n < max(12, min_match + 2):
        return [], 0

    gram_k = min(3, max(2, int(min_match)))
    entry = getattr(req, "_bispec_suffix_state", None)
    orig_list = orig_ids if type(orig_ids) is list else [int(x) for x in orig_ids]
    need_rebuild = (
        entry is None
        or entry[0] != n_orig
        or n_out < entry[1]
        or entry[2] != gram_k
        or len(entry[3]) != (n_orig + entry[1])
        or entry[3][:n_orig] != orig_list
    )
    if not need_rebuild and entry is not None:
        prev_n_out_chk: int = entry[1]
        if prev_n_out_chk > 0:
            out_pref = (
                out_ids[:prev_n_out_chk]
                if type(out_ids) is list
                else [int(x) for x in out_ids[:prev_n_out_chk]]
            )
            if entry[3][n_orig : n_orig + prev_n_out_chk] != out_pref:
                need_rebuild = True
    if need_rebuild:
        hist = [int(x) for x in orig_list] + [int(x) for x in out_ids]
        table: dict[tuple[int, ...], list[int]] = {}
        start_end = max(gram_k, total_n - 3072)
        for end_p in range(start_end, total_n):
            key_p = tuple(hist[end_p - gram_k : end_p])
            lst = table.get(key_p)
            if lst is None:
                table[key_p] = [end_p]
            elif len(lst) < 8:
                lst.append(end_p)
            else:
                lst.pop(0)
                lst.append(end_p)
        req._bispec_suffix_state = [n_orig, n_out, gram_k, hist, table, start_end]
        req._bispec_bad_keys = set()
        req._bispec_suf_cd = 0
    else:
        prev_n_out: int = entry[1]
        hist = entry[3]
        table = entry[4]
        win_start: int = (
            entry[5] if len(entry) > 5 else max(gram_k, n_orig + prev_n_out - 3072)
        )
        if n_out > prev_n_out:
            prev_total = n_orig + prev_n_out
            hist.extend(int(x) for x in out_ids[prev_n_out:n_out])
            new_start = max(gram_k, total_n - 3072)
            # Expire positions outside the 3,072-token rolling window (O(1) amortized)
            # and prune empty 3-gram keys so incremental state matches a fresh rebuild.
            if new_start > win_start:
                if new_start >= prev_total:
                    table.clear()
                else:
                    for old_p in range(win_start, new_start):
                        old_key = tuple(hist[old_p - gram_k : old_p])
                        old_lst = table.get(old_key)
                        if old_lst is not None:
                            while old_lst and old_lst[0] < new_start:
                                old_lst.pop(0)
                            if not old_lst:
                                del table[old_key]
                win_start = new_start
            add_lo = max(gram_k, prev_total, new_start)
            for end_p in range(add_lo, total_n):
                key_p = tuple(hist[end_p - gram_k : end_p])
                lst = table.get(key_p)
                if lst is None:
                    table[key_p] = [end_p]
                elif len(lst) < 8:
                    lst.append(end_p)
                else:
                    lst.pop(0)
                    lst.append(end_p)
            entry[1] = n_out
            if len(entry) > 5:
                entry[5] = win_start
            else:
                entry.append(win_start)

    tail_key = tuple(hist[total_n - gram_k : total_n])
    cand_ends = table.get(tail_key)
    if not cand_ends:
        return [], 0

    best_m = 0
    best_end = 0
    for cand_end in reversed(cand_ends):
        if cand_end >= total_n:
            continue
        m = gram_k
        limit = min(cand_end, max_ngram)
        while m < limit and hist[cand_end - 1 - m] == hist[total_n - 1 - m]:
            m += 1
        if m > best_m:
            best_m = m
            best_end = cand_end
            if best_m >= max_ngram:
                break
    if best_m < min_match:
        return [], 0
    bad_keys = getattr(req, "_bispec_bad_keys", None)
    if bad_keys and total_n >= 4 and best_m < 8:
        if tuple(hist[total_n - 4 : total_n]) in bad_keys:
            return [], 0
    end_idx = min(total_n, best_end + max_cont)
    raw_cont = hist[best_end:end_idx]
    eff_stop = (
        stop_token_ids
        if stop_token_ids is not None
        else _request_active_stop_token_ids(req)
    )
    clean_cont = sanitize_suffix_continuation(
        raw_cont, vocab_size, stop_token_ids=eff_stop
    )
    if len(clean_cont) < min_cont:
        return [], 0
    return clean_cont, best_m


class BiSpecWorkerV2(EAGLEWorkerV2):
    """Dual-fidelity speculative decoding worker with narrow-view filtering and exact audit."""

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        target_mc = target_worker.model_runner.model_config
        if mambaish_config(target_mc) is not None:
            raise ValueError(
                "BiSpec supports standard Transformer MoE target models only and "
                "cannot be enabled on hybrid linear-attention / Mamba / GDN models."
            )
        if declares_lifetime_beside_full(target_mc):
            raise ValueError(
                "BiSpec does not support sliding-window or multi-pool KV target models."
            )

        super().__init__(server_args, gpu_id, nccl_port, target_worker)

        if (
            self.draft_runner is not None
            and mambaish_config(self.draft_runner.model_config) is not None
        ):
            raise ValueError(
                "BiSpec does not support stateful Mamba / linear-attention draft models."
            )

        spec = get_spec()
        self.max_filter_steps = int(spec.speculative_bispec_max_filter_steps)
        self.max_chain_tokens = int(spec.speculative_bispec_max_chain_tokens)
        self.margin_threshold = float(spec.speculative_bispec_margin_threshold)
        self.quorum_ratio = float(spec.speculative_bispec_quorum_ratio)
        self.expert_budget_ratio = float(spec.speculative_bispec_expert_budget_ratio)
        self.enable_hedge = bool(spec.speculative_bispec_enable_hedge)
        self.max_audit_width = bispec_max_verify_width_from_values(
            base_draft_tokens=self.speculative_num_draft_tokens,
            max_chain_tokens=self.max_chain_tokens,
            enable_hedge=self.enable_hedge,
        )
        # Dual-width 1-byte narrow filtering: wide W=32 preserves max carry depth on
        # short-context broad trees while compact W=16 cuts Narrow1B + Triton Q-tile
        # KV scan latency in half for focused/long-context trees; Bellman-priced online.
        self.filter_draft_width: int = self.speculative_num_draft_tokens
        self.alt_filter_draft_width: int = (
            min(16, self.filter_draft_width)
            if (self.topk > 1 and self.filter_draft_width > 16)
            else 0
        )

        eos_ids = [int(x) for x in sorted(target_mc.hf_eos_token_id or ())]
        self._hf_eos_set = set(eos_ids)
        self._num_eos = len(eos_ids)
        padded_len = max(8, 1 << (max(1, len(eos_ids)) - 1).bit_length())
        padded_eos = eos_ids + [-2] * (padded_len - len(eos_ids))
        self._eos_tokens_gpu = torch.tensor(
            padded_eos, dtype=torch.int32, device=self.device
        )

        max_reqs = max(256, int(get_schedule().max_running_requests or 64))
        max_filter_rows = max_reqs * max(64, self.max_audit_width)
        t_hf = getattr(target_mc.hf_config, "text_config", target_mc.hf_config)
        raw_num_experts = int(
            getattr(t_hf, "num_experts", 0)
            or getattr(t_hf, "n_routed_experts", 0)
            or getattr(t_hf, "num_local_experts", 0)
            or 256
        )
        raw_topk_experts = int(getattr(t_hf, "num_experts_per_tok", 0) or 8)
        max_experts = max(512, raw_num_experts)
        self._filter_node_weights = torch.ones(
            (max_filter_rows,), dtype=torch.float32, device=self.device
        )
        self._filter_exact_mask = torch.zeros(
            (max_filter_rows,), dtype=torch.int32, device=self.device
        )
        self._filter_core_mask = torch.zeros(
            (max_experts,), dtype=torch.int32, device=self.device
        )
        self._filter_pool_mask = torch.zeros(
            (max_experts,), dtype=torch.int32, device=self.device
        )
        self._filter_demand_i64 = torch.zeros(
            (max_experts,), dtype=torch.int64, device=self.device
        )
        self._filter_c_orig = torch.zeros(
            (max_filter_rows,), dtype=torch.float32, device=self.device
        )
        self._filter_route_weights = torch.empty(
            (max_filter_rows, raw_topk_experts), dtype=torch.float32, device=self.device
        )
        self._filter_route_ids = torch.empty(
            (max_filter_rows, raw_topk_experts), dtype=torch.int32, device=self.device
        )
        self._filter_context = BiSpecFilterContext(
            node_weights=self._filter_node_weights,
            exact_mask=self._filter_exact_mask,
            expert_budget_ratio=self.expert_budget_ratio,
            filter_active_topk=0,
            num_target_moe_layers=int(getattr(target_mc, "num_hidden_layers", 0) or 0),
            filter_tree_width=max(1, int(self.filter_draft_width)),
            core_mask_buf=self._filter_core_mask,
            pool_mask_buf=self._filter_pool_mask,
            demand_buf=self._filter_demand_i64,
            c_orig_buf=self._filter_c_orig,
            out_weights_buf=self._filter_route_weights,
            out_ids_buf=self._filter_route_ids,
        )
        self._gpu_rng = torch.Generator(device=self.device)
        self._gpu_rng.manual_seed(int(self.target_worker.random_seed) ^ 0xB15EC001)

        self.audit_target_attn_backend: Optional[Any] = None
        self.audit_target_graph_runner: Optional[Any] = None
        self.base_audit_graph_entry: Optional[AuditGraphEntry] = None
        self.audit_bucket_runners: dict[int, AuditGraphEntry] = {}
        self.active_audit_buckets: tuple[int, ...] = BISPEC_AUDIT_BUCKETS
        self.wide_audit_draft_extend_attn_backend: Optional[Any] = None
        self.wide_audit_draft_extend_runner: Optional[Any] = None
        self.compact_audit_draft_extend_width: int = min(
            16, self.speculative_num_draft_tokens
        )
        self.compact_audit_draft_extend_attn_backend: Optional[Any] = None
        self.compact_audit_draft_extend_runner: Optional[Any] = None
        self.compact8_audit_draft_extend_width: int = min(
            8, self.speculative_num_draft_tokens
        )
        self.compact8_audit_draft_extend_attn_backend: Optional[Any] = None
        self.compact8_audit_draft_extend_runner: Optional[Any] = None
        self.filter_alt_entry: Optional[AuditGraphEntry] = None
        self._ema_recent_acc_len: float = 3.0
        self._telemetry_step_ct: int = 0
        self._telemetry_step_ct_by_bs: dict[int, int] = {}
        self._greedy_tree_step_ct_by_bs: dict[int, int] = {}
        self._untimed_greedy_cruises_by_bs: dict[int, int] = {}
        self._chain_action_step_ct_by_bs: dict[tuple[int, str], int] = {}
        self._pending_suffix_reqs_queue: list[
            list[tuple[Any, Optional[tuple[int, ...]], int, bool]]
        ] = []
        self._repack_toks_buf: Optional[torch.Tensor] = None
        self._repack_hidden_buf: Optional[torch.Tensor] = None
        self.filter_target_attn_backend: Optional[Any] = None
        self.filter_target_graph_runner: Optional[Any] = None
        self._spec_fp8_lmhead: Optional[SpecFP8LMHead] = None
        self._spec_lmhead_attached: bool = False
        self._lookahead_rules_by_bs: dict[int, BiSpecLookaheadRule] = {}
        self._calibrated_base_audit_ms: dict[int, dict[int, float]] = {}
        self._calibrated_base_trial_ms: dict[int, float] = {}
        self._calibrated_base_alt_trial_ms: dict[int, float] = {}
        self._pending_cruise_events: list[
            tuple[int, float, int, Any, Any, Any, Any]
        ] = []
        self._pending_sched_gap_events: list[tuple[int, Any, Any]] = []
        self._last_audit_end_ev: Optional[tuple[int, Any]] = None
        self._sched_step_oh_by_bs: dict[int, float] = {}
        self._metric_cruise_cg_hit: int = 0
        self._metric_cruise_cg_miss: int = 0
        self._metric_cruise_w_counts: dict[int, int] = {}
        self._metric_cr_d_ms: float = 0.0
        self._metric_cr_v_ms: float = 0.0
        self._metric_cr_e_ms: float = 0.0
        self._metric_cr_n: int = 0
        self._metric_au_d_ms: float = 0.0
        self._metric_au_v_ms: float = 0.0
        self._metric_au_e_ms: float = 0.0
        self._metric_au_n: int = 0
        self._walk_out_bufs_by_mw: dict[int, dict[str, torch.Tensor]] = {}
        self._walk_caps_gpu: Optional[torch.Tensor] = None
        self._walk_caps_pin: Optional[torch.Tensor] = None
        self._walk_pkt_pin: Optional[torch.Tensor] = None
        self._mass_pin: Optional[torch.Tensor] = None
        self._ev_mass: Optional[Any] = None
        self._ev_walk_d2h: Optional[Any] = None
        self._carry_lens_pin: Optional[torch.Tensor] = None
        self._carry_toks_pin: Optional[torch.Tensor] = None
        self._col_ar_gpu: Optional[torch.Tensor] = None
        self._ones_col_f32: Optional[torch.Tensor] = None
        self._ar_walk_gpu: Optional[torch.Tensor] = None
        self._base_off_by_w: dict[int, torch.Tensor] = {}
        self._filter_compacted_predict_by_w: dict[int, torch.Tensor] = {}
        self._filter_compacted_predict_compact: Optional[torch.Tensor] = None
        self._repack_hidden_compact_buf: Optional[torch.Tensor] = None
        self._online_controller = BiSpecOnlineController(
            draft_width=self.speculative_num_draft_tokens,
            max_audit_width=self.max_audit_width,
            draft_steps=self.speculative_num_steps,
            num_experts=raw_num_experts,
            num_experts_per_tok=raw_topk_experts,
        )

        self._metric_cycles: int = 0
        self._metric_filter_rounds: int = 0
        self._metric_carry_proposed: int = 0
        self._metric_hedge_hits: int = 0
        self._metric_direct_steps: int = 0
        self._metric_direct_width_sum: int = 0
        self._metric_suffix_fast_hits: int = 0
        self._metric_suffix_piggyback_hits: int = 0
        self._metric_suffix_spliced: int = 0
        self._metric_audit_width_hist: dict[int, int] = {}
        self._draft_opt_by_cap_bs: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        self._eager_draft_opt: Optional[tuple[torch.Tensor, ...]] = None
        self._pending_step_events: list[_StepTelemetryEvent] = []
        self._ready_step_telemetry: list[
            tuple[
                _StepTelemetryEvent,
                int,
                float,
                int,
                int,
                int,
                dict[int, tuple[int, int]],
            ]
        ] = []

    def _get_calibrated_base_for_bs(
        self, eff_bs: int
    ) -> tuple[Optional[dict[int, float]], float, float]:
        """Return exact or linearly interpolated hardware-calibrated base latencies for ``eff_bs``."""
        if eff_bs in self._calibrated_base_audit_ms:
            return (
                self._calibrated_base_audit_ms[eff_bs],
                self._calibrated_base_trial_ms.get(eff_bs, 0.0),
                self._calibrated_base_alt_trial_ms.get(eff_bs, 0.0),
            )
        keys = sorted(self._calibrated_base_audit_ms.keys())
        if len(keys) < 2 or eff_bs <= keys[0] or eff_bs >= keys[-1]:
            return None, 0.0, 0.0
        lo = keys[0]
        hi = keys[-1]
        for k in keys:
            if k <= eff_bs:
                lo = k
            if k >= eff_bs:
                hi = k
                break
        if lo == hi:
            return (
                self._calibrated_base_audit_ms[lo],
                self._calibrated_base_trial_ms.get(lo, 0.0),
                self._calibrated_base_alt_trial_ms.get(lo, 0.0),
            )
        frac = float(eff_bs - lo) / float(hi - lo)
        lo_a = self._calibrated_base_audit_ms[lo]
        hi_a = self._calibrated_base_audit_ms[hi]
        common_w = sorted(set(lo_a.keys()) & set(hi_a.keys()))
        if len(common_w) < 2:
            return None, 0.0, 0.0
        interp_a = {w: (1.0 - frac) * lo_a[w] + frac * hi_a[w] for w in common_w}
        lo_t = self._calibrated_base_trial_ms.get(lo, 0.0)
        hi_t = self._calibrated_base_trial_ms.get(hi, 0.0)
        interp_t = (
            (1.0 - frac) * lo_t + frac * hi_t if (lo_t > 0.0 and hi_t > 0.0) else 0.0
        )
        lo_at = self._calibrated_base_alt_trial_ms.get(lo, 0.0)
        hi_at = self._calibrated_base_alt_trial_ms.get(hi, 0.0)
        interp_at = (
            (1.0 - frac) * lo_at + frac * hi_at
            if (lo_at > 0.0 and hi_at > 0.0)
            else 0.0
        )
        return interp_a, interp_t, interp_at

    def _get_lookahead_rule(self, bs: int) -> BiSpecLookaheadRule:
        eff_bs = max(1, int(bs))
        rule = self._lookahead_rules_by_bs.get(eff_bs)
        if rule is None:
            sizes = _resolve_lookahead_rule_sizes(
                self.active_audit_buckets,
                draft_width=self.speculative_num_draft_tokens,
                max_audit_width=self.max_audit_width,
                has_captured_buckets=bool(self.audit_bucket_runners),
            )
            base_audit, base_trial, base_alt_trial = self._get_calibrated_base_for_bs(
                eff_bs
            )
            rule = BiSpecLookaheadRule(
                sizes=sizes,
                fresh=max(2, self.topk),
                proposal=self.filter_draft_width,
                base_audit_ms=base_audit,
                base_trial_ms=base_trial,
                alt_proposal=(
                    self.alt_filter_draft_width
                    if (self.filter_alt_entry is not None and base_alt_trial > 0.0)
                    else 0
                ),
                base_alt_trial_ms=base_alt_trial,
                base_kv_slope=0.0,
                cruise_margin=1.02,
                draft_steps=self.speculative_num_steps,
            )
            self._lookahead_rules_by_bs[eff_bs] = rule
        return rule

    def _get_sched_step_oh_ms(self, bs: int) -> float:
        eff_bs = max(1, int(bs))
        val = self._sched_step_oh_by_bs.get(eff_bs)
        if val is not None:
            return val
        return 1.8 if eff_bs == 1 else (1.2 if eff_bs == 2 else 0.8)

    def _drain_ready_step_telemetry(self, *, sync_bootstrap: bool = False) -> None:
        while self._pending_sched_gap_events:
            gap_bs, ev_prev_end, ev_next_start = self._pending_sched_gap_events[0]
            try:
                if not ev_next_start.query():
                    break
            except RuntimeError:
                self._pending_sched_gap_events.pop(0)
                continue
            self._pending_sched_gap_events.pop(0)
            try:
                gap_ms = float(ev_prev_end.elapsed_time(ev_next_start))
            except RuntimeError:
                continue
            if 0.3 <= gap_ms <= 4.5:
                prev_oh = self._get_sched_step_oh_ms(gap_bs)
                self._sched_step_oh_by_bs[gap_bs] = 0.85 * prev_oh + 0.15 * gap_ms

        while self._pending_cruise_events:
            c_bs, c_seq, c_tw, ev_c0, ev_cd, ev_cv, ev_c1 = self._pending_cruise_events[
                0
            ]
            rule_c = self._get_lookahead_rule(c_bs)
            try:
                if not ev_c1.query():
                    if sync_bootstrap and rule_c.rounds <= 1:
                        ev_c1.synchronize()
                    else:
                        break
            except RuntimeError:
                self._pending_cruise_events.pop(0)
                continue
            self._pending_cruise_events.pop(0)
            try:
                c_ms = float(ev_c0.elapsed_time(ev_c1))
                if ev_cd is not None and ev_cv is not None:
                    self._metric_cr_d_ms += float(ev_c0.elapsed_time(ev_cd))
                    self._metric_cr_v_ms += float(ev_cd.elapsed_time(ev_cv))
                    self._metric_cr_e_ms += float(ev_cv.elapsed_time(ev_c1))
                    self._metric_cr_n += 1
            except RuntimeError:
                continue
            rule_c.observe(0, c_ms, seq_len=c_seq, trial_width=c_tw)

        while self._ready_step_telemetry:
            ev_rec, num_accept, mean_correct, kept, misses, checked, surv_by_w = (
                self._ready_step_telemetry[0]
            )
            ev_end = ev_rec.ev_end
            ev_start = ev_rec.ev_start
            if ev_start is None or ev_end is None:
                self._ready_step_telemetry.pop(0)
                continue
            rule = self._get_lookahead_rule(ev_rec.batch_size)
            try:
                if not ev_end.query():
                    if rule.verifies < 2 and ev_rec.observe_rule_latency:
                        ev_end.synchronize()
                    else:
                        break
            except RuntimeError:
                self._ready_step_telemetry.pop(0)
                continue
            self._ready_step_telemetry.pop(0)
            try:
                elapsed_ms = float(ev_start.elapsed_time(ev_end))
                draft_ms = (
                    float(ev_start.elapsed_time(ev_rec.ev_draft_end))
                    if ev_rec.ev_draft_end is not None
                    else 0.0
                )
                verify_ms = (
                    float(ev_rec.ev_draft_end.elapsed_time(ev_rec.ev_verify_end))
                    if (
                        ev_rec.ev_draft_end is not None
                        and ev_rec.ev_verify_end is not None
                    )
                    else 0.0
                )
                ext_ms = (
                    float(ev_rec.ev_verify_end.elapsed_time(ev_end))
                    if ev_rec.ev_verify_end is not None
                    else 0.0
                )
            except RuntimeError:
                continue
            eff_bs = ev_rec.batch_size
            width = ev_rec.width
            step_kind = ev_rec.step_kind
            if width > 0 and ev_rec.observe_rule_latency:
                rule.observe(
                    width,
                    elapsed_ms + self._get_sched_step_oh_ms(eff_bs),
                    committed=num_accept,
                    checked=checked,
                    kept=kept,
                    misses=misses,
                    seq_len=ev_rec.mean_seq_len,
                    trial_width=ev_rec.cruise_trial_width,
                    survival_by_width=surv_by_w if surv_by_w else None,
                )
            elif surv_by_w:
                for tw_k, (k_w, m_w) in surv_by_w.items():
                    rule.observe_survival(k_w, m_w, trial_width=tw_k)
            elif checked > 0:
                rule.observe_survival(
                    kept, misses, trial_width=ev_rec.cruise_trial_width
                )
            ctrl_kind = (
                "suffix"
                if step_kind == "fast_suffix"
                else (
                    "cruise"
                    if step_kind in ("cruise_splice", "cruise_chain", "cruise_suffix")
                    else step_kind
                )
            )
            if ctrl_kind in ("direct", "cruise"):
                self._online_controller.observe_realized_step(
                    step_kind=ctrl_kind,
                    batch_size=eff_bs,
                    elapsed_gpu_ms=elapsed_ms,
                    num_accept_tokens=num_accept,
                )
            if width > 0 and verify_ms > 0.0:
                self._metric_au_d_ms += draft_ms
                self._metric_au_v_ms += verify_ms
                self._metric_au_e_ms += ext_ms
                self._metric_au_n += 1
                self._online_controller.observe_verify_bucket_gpu_ms(
                    batch_size=eff_bs,
                    audit_width=width,
                    verify_gpu_ms=verify_ms,
                    draft_gpu_ms=draft_ms if step_kind == "direct" else 0.0,
                    ext_gpu_ms=ext_ms,
                )
            if ev_rec.raw_pred > 0.0:
                self._online_controller.observe_draft_score_calibration(
                    ev_rec.raw_pred, mean_correct
                )

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        super().on_verify_complete_cpu(
            num_correct_drafts_per_req, batch_size=batch_size
        )
        mean_acc = 1.0
        if num_correct_drafts_per_req:
            mean_acc = 1.0 + sum(int(c) for c in num_correct_drafts_per_req) / len(
                num_correct_drafts_per_req
            )
            self._ema_recent_acc_len = 0.65 * self._ema_recent_acc_len + 0.35 * mean_acc
        if self._pending_step_events:
            ev_rec = self._pending_step_events.pop(0)
            eff_bs = int(
                batch_size or ev_rec.batch_size or len(num_correct_drafts_per_req) or 1
            )
            ev_rec.batch_size = eff_bs
            num_accept = sum(int(c) + 1 for c in num_correct_drafts_per_req)
            mean_correct = sum(int(c) for c in num_correct_drafts_per_req) / max(
                1, len(num_correct_drafts_per_req)
            )
            if ev_rec.step_kind == "fast_suffix":
                suf_meta = (
                    self._pending_suffix_reqs_queue.pop(0)
                    if self._pending_suffix_reqs_queue
                    else []
                )
                for (s_req, s_key4, s_prop, is_prim), corr_raw in zip(
                    suf_meta, num_correct_drafts_per_req
                ):
                    if s_prop <= 0:
                        continue
                    corr = int(corr_raw)
                    if is_prim:
                        if corr <= 1:
                            s_req._bispec_suf_cd = 4
                            if s_key4 is not None:
                                bad_set = getattr(s_req, "_bispec_bad_keys", None)
                                if bad_set is None:
                                    bad_set = set()
                                    s_req._bispec_bad_keys = bad_set
                                if len(bad_set) < 256:
                                    bad_set.add(s_key4)
                        elif corr == 2:
                            s_req._bispec_suf_cd = 1
                        else:
                            s_req._bispec_suf_cd = 0
                    elif corr == 0:
                        s_req._bispec_suf_cd = 2

            if ev_rec.direct_pred_hits and num_correct_drafts_per_req:
                for (d_req, pred_h), corr_raw in zip(
                    ev_rec.direct_pred_hits, num_correct_drafts_per_req
                ):
                    if d_req is None or pred_h <= 0.0:
                        continue
                    corr_f = float(max(0, int(corr_raw)))
                    obs_y = max(0.20, min(1.15, (corr_f + 0.25) / (pred_h + 0.25)))
                    if not getattr(d_req, "_bispec_yield_init", False):
                        d_req._bispec_yield_ema = 0.35 + 0.65 * obs_y
                        d_req._bispec_yield_init = True
                    else:
                        prev_y = float(getattr(d_req, "_bispec_yield_ema", 1.0))
                        d_req._bispec_yield_ema = 0.65 * prev_y + 0.35 * obs_y

            surv_by_w: dict[int, tuple[int, int]] = {}
            kept = 0
            misses = 0
            checked = 0
            if ev_rec.carry_lens and num_correct_drafts_per_req:
                surv_by_w, kept, misses, checked = _attribute_carry_survival(
                    ev_rec.carry_lens,
                    ev_rec.non_terminal_flags,
                    num_correct_drafts_per_req,
                    carry_segments=ev_rec.carry_segments,
                    fallback_width=ev_rec.cruise_trial_width,
                    audit_width=ev_rec.width,
                )

            if (
                ev_rec.observe_direct_chain_tau
                and ev_rec.step_kind == "direct"
                and ev_rec.width > 0
                and num_correct_drafts_per_req
            ):
                self._online_controller.observe_direct_chain_accept_lens(
                    audit_width=ev_rec.width,
                    accept_lens=[int(c) + 1 for c in num_correct_drafts_per_req],
                    buckets=self.active_audit_buckets,
                )

            if ev_rec.ev_start is not None and ev_rec.ev_end is not None:
                self._ready_step_telemetry.append(
                    (ev_rec, num_accept, mean_correct, kept, misses, checked, surv_by_w)
                )
            else:
                rule = self._get_lookahead_rule(eff_bs)
                if surv_by_w:
                    for tw_k, (k_w, m_w) in surv_by_w.items():
                        rule.observe_survival(k_w, m_w, trial_width=tw_k)
                elif checked > 0:
                    rule.observe_survival(
                        kept, misses, trial_width=ev_rec.cruise_trial_width
                    )
                elif ev_rec.step_kind == "direct" and ev_rec.observe_rule_latency:
                    # Decouple direct-audit survival recovery from CUDA event recording
                    # so untimed direct verifies still relax depressed posteriors.
                    rule.relax_survival_on_direct_verify()
                if ev_rec.raw_pred > 0.0:
                    self._online_controller.observe_draft_score_calibration(
                        ev_rec.raw_pred, mean_correct
                    )
        self._drain_ready_step_telemetry()

    def spec_metrics_log_suffix(self) -> str:
        if self._metric_cycles <= 0:
            return ""
        avg_rounds = self._metric_filter_rounds / self._metric_cycles
        avg_carry = self._metric_carry_proposed / self._metric_cycles
        hedge_hits = self._metric_hedge_hits
        direct_steps = self._metric_direct_steps
        suffix_hits = self._metric_suffix_fast_hits
        piggy_hits = self._metric_suffix_piggyback_hits
        spliced_hits = self._metric_suffix_spliced
        mean_direct_w = (
            self._metric_direct_width_sum / direct_steps if direct_steps > 0 else 0.0
        )
        width_hist = dict(sorted(self._metric_audit_width_hist.items()))
        rule_diag = ""
        if self._lookahead_rules_by_bs:
            parts = []
            for r_bs, r_obj in sorted(self._lookahead_rules_by_bs.items()):
                alt_s = (
                    f"/q{r_obj.alt_proposal}={r_obj.alt_survival_prob:.2f},t={r_obj.alt_trial_time:.1f}"
                    if r_obj.alt_proposal > 0
                    else ""
                )
                parts.append(
                    f"bs{r_bs}(q={r_obj.survival_prob:.2f},t0={r_obj.trial_time:.1f}ms{alt_s},b={r_obj.beta:.2f})"
                )
            rule_diag = f", bispec rule: {' '.join(parts)}"
        stage_diag = ""
        if self._metric_cr_n > 0 or self._metric_au_n > 0:
            cr_n = max(1, self._metric_cr_n)
            au_n = max(1, self._metric_au_n)
            cw_s = (
                f" cw={dict(sorted(self._metric_cruise_w_counts.items()))}"
                if self._metric_cruise_w_counts
                else ""
            )
            stage_diag = (
                f", bispec ms cr(d/v/e)="
                f"{self._metric_cr_d_ms / cr_n:.1f}/{self._metric_cr_v_ms / cr_n:.1f}/{self._metric_cr_e_ms / cr_n:.1f}"
                f" cg={self._metric_cruise_cg_hit}/{self._metric_cruise_cg_miss}{cw_s}"
                f" au(d/v/e)="
                f"{self._metric_au_d_ms / au_n:.1f}/{self._metric_au_v_ms / au_n:.1f}/{self._metric_au_e_ms / au_n:.1f}"
            )
        self._metric_cruise_w_counts.clear()
        self._metric_cycles = 0
        self._metric_filter_rounds = 0
        self._metric_carry_proposed = 0
        self._metric_hedge_hits = 0
        self._metric_direct_steps = 0
        self._metric_direct_width_sum = 0
        self._metric_suffix_fast_hits = 0
        self._metric_suffix_piggyback_hits = 0
        self._metric_suffix_spliced = 0
        self._metric_cruise_cg_hit = 0
        self._metric_cruise_cg_miss = 0
        self._metric_cr_d_ms = 0.0
        self._metric_cr_v_ms = 0.0
        self._metric_cr_e_ms = 0.0
        self._metric_cr_n = 0
        self._metric_au_d_ms = 0.0
        self._metric_au_v_ms = 0.0
        self._metric_au_e_ms = 0.0
        self._metric_au_n = 0
        self._metric_audit_width_hist.clear()
        return (
            f"bispec filter rounds: {avg_rounds:.2f}, "
            f"bispec carry len: {avg_carry:.2f}, "
            f"bispec hedge hits: {hedge_hits}, "
            f"bispec direct/suffix(fast/piggy/splice): "
            f"{direct_steps}/{suffix_hits}/{piggy_hits}/{spliced_hits}, "
            f"bispec mean direct W*: {mean_direct_w:.2f}, "
            f"bispec width hist: {width_hist}{rule_diag}{stage_diag}"
        )

    def init_attention_backends(self) -> None:
        target_runner = self.target_worker.model_runner
        packing_summary = validate_and_log_bispec_moe_packing(target_runner.model)
        if packing_summary.num_total_target_moe_layers > 0:
            self._filter_context.num_target_moe_layers = (
                packing_summary.num_packed_layers
                or packing_summary.num_total_target_moe_layers
            )
        _validate_target_verify_attn_backend(
            target_runner.attn_backend,
            target_runner=target_runner,
        )

        if self.draft_runner is not None:
            with draft_scope(self.draft_parallel_layout, isolate_pp=True):
                self.draft_runner.init_attention_backends()
                self.init_attention_backend()
            self.draft_runtime = eagle_megakernel.init_eagle_draft_runtime(worker=self)
        # Keep dense target verify logits so narrow-view Top-2 margin and audit work uniformly.
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker,
            supports_sharded_verify=False,
        )
        if (
            self.draft_runner is not None
            and _is_cuda
            and envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get()
        ):
            self._post_verify_graphs, self._simulated_acc_len_rng = (
                init_eagle_post_verify_graphs(
                    self.target_worker,
                    topk=1,
                    speculative_runtime_hooks=self._speculative_runtime_hooks,
                )
            )
        else:
            self._post_verify_graphs = None
            self._simulated_acc_len_rng = None

    @contextlib.contextmanager
    def _pruned_decode_bs_override(self, capture_bs: list[int]):
        cg_cfg = get_exec().graph.cuda_graph_config
        if cg_cfg is None or not capture_bs:
            yield
            return
        pruned_cfg = dataclasses.replace(
            cg_cfg,
            decode=dataclasses.replace(
                cg_cfg.decode,
                bs=list(capture_bs),
                max_bs=max(capture_bs),
            ),
        )
        with get_exec().graph.override(
            cuda_graph_config=pruned_cfg,
            cuda_graph_bs_decode=list(capture_bs),
        ):
            yield

    def _maybe_init_spec_fp8_lmhead(self, filter_capture_bs: Sequence[int]) -> None:
        """Attach cruise-only SpecFP8LMHead to LogitsProcessor.verify_lm_head when eligible."""
        if (
            self._spec_lmhead_attached
            or self.max_filter_steps <= 0
            or not str(self.device).startswith("cuda")
            or is_dp_attention_enabled()
        ):
            return
        target_runner = self.target_worker.model_runner
        tp_size = int(getattr(target_runner, "tp_size", 1) or 1)
        if tp_size != 1:
            return
        target_model = getattr(target_runner, "model", None)
        lm_head = getattr(target_model, "lm_head", None)
        logits_proc = getattr(target_model, "logits_processor", None)
        if (
            lm_head is None
            or logits_proc is None
            or getattr(logits_proc, "verify_lm_head", None) is not None
            or bool(getattr(logits_proc, "use_fp32_lm_head", False))
        ):
            return
        if not can_use_spec_fp8_lmhead(
            lm_head,
            tp_size=tp_size,
            logit_scale=getattr(logits_proc, "logit_scale", None),
            final_logit_softcapping=getattr(
                logits_proc, "final_logit_softcapping", None
            ),
        ):
            return
        valid_vocab = (
            int(getattr(target_runner.model_config, "vocab_size", 0) or 0) or None
        )
        if valid_vocab is not None and valid_vocab >= (1 << 24):
            return

        draft_w = max(2, int(self.speculative_num_draft_tokens))
        flt_w = max(2, int(self.filter_draft_width))
        max_bs = max(
            (int(b) for b in filter_capture_bs if 1 <= int(b) <= 32), default=16
        )
        max_rows = max(256, max_bs * max(draft_w, flt_w))
        try:
            head = SpecFP8LMHead.from_lm_head(
                lm_head,
                max_rows=max_rows,
                valid_vocab_size=valid_vocab,
                out_dtype=torch.float32,
            )
        except Exception as exc:
            logger.warning(
                "BiSpec SpecFP8LMHead init skipped (falling back to exact BF16 lm_head): %s",
                exc,
            )
            return

        self._spec_fp8_lmhead = head

        def _bispec_verify_lm_head(
            hidden_states: torch.Tensor,
        ) -> Optional[torch.Tensor]:
            fwd = get_forward()
            if not fwd.bispec_filter_pass:
                return None
            fctx = fwd.bispec_filter_context
            if fctx is None:
                return None
            return _run_spec_fp8_verify_lm_head(
                self._spec_fp8_lmhead,
                hidden_states,
                mode=fctx.spec_lmhead_mode,
            )

        logits_proc.verify_lm_head = _bispec_verify_lm_head
        self._spec_lmhead_attached = True
        log_info_on_rank0(
            logger,
            f"BiSpec attached cruise-only SpecFP8LMHead "
            f"(V={head.V}, K={head.K}, tma={head.use_tma}, "
            f"weights={head.nbytes_weights() / (1024.0**2):.1f} MiB).",
        )

    def _prewarm_bispec_jit_kernels(
        self,
        filter_capture_bs: Sequence[int] = (1, 2, 4, 8),
        *,
        include_tree_verify_attn: bool = True,
    ) -> None:
        if not str(self.device).startswith("cuda"):
            return
        vocab_size = int(self.target_worker.model_runner.model_config.vocab_size)
        draft_w = max(2, int(self.speculative_num_draft_tokens))
        flt_w = max(2, int(self.filter_draft_width))
        if self._spec_fp8_lmhead is not None:
            alt_w = max(2, int(self.alt_filter_draft_width or flt_w))
            row_counts = sorted(
                {
                    int(b) * w_c
                    for b in filter_capture_bs
                    for w_c in (alt_w, flt_w, draft_w)
                    if 0 < int(b) * w_c <= self._spec_fp8_lmhead.max_rows
                }
                | {min(32, self._spec_fp8_lmhead.max_rows)}
            )
            self._spec_fp8_lmhead.warmup(row_counts=row_counts, include_stochastic=True)
            dummy_sum = torch.zeros(
                (draft_w, 4), dtype=torch.float32, device=self.device
            )
        else:
            dummy_logits = torch.zeros(
                (draft_w, vocab_size), dtype=torch.bfloat16, device=self.device
            )
            dummy_sum = bispec_top2_logits_summary(
                dummy_logits, out_dtype=torch.float32
            )

        for w_warm in sorted(
            {max(2, int(self.alt_filter_draft_width or flt_w)), flt_w, draft_w}
        ):
            mw_warm = min(self.speculative_num_steps + 1, w_warm)
            dummy_toks = torch.zeros((w_warm,), dtype=torch.int64, device=self.device)
            dummy_rnt = torch.full(
                (1, w_warm), -1, dtype=torch.int64, device=self.device
            )
            dummy_rns = torch.full(
                (1, w_warm), -1, dtype=torch.int64, device=self.device
            )
            dummy_caps = torch.ones((1,), dtype=torch.int32, device=self.device)
            bispec_filter_tree_walk(
                dummy_sum[:w_warm],
                dummy_toks,
                dummy_rnt,
                dummy_rns,
                dummy_caps,
                self._eos_tokens_gpu,
                num_eos=self._num_eos,
                tree_width=w_warm,
                max_walk=mw_warm,
                return_hedge_next=True,
            )
            bispec_filter_tree_walk_stoch(
                dummy_sum[:w_warm],
                dummy_toks,
                dummy_rnt,
                dummy_rns,
                dummy_caps,
                self._eos_tokens_gpu,
                num_eos=self._num_eos,
                tree_width=w_warm,
                max_walk=mw_warm,
            )
            dummy_mass = torch.ones(
                (1, w_warm), dtype=torch.float32, device=self.device
            )
            dummy_seq = torch.tensor([16], dtype=torch.int64, device=self.device)
            compute_prefix_mass(
                torch.ones((1, w_warm, w_warm), dtype=torch.bool, device=self.device),
                dummy_seq,
                dummy_mass,
                tree_mask_mode=TreeMaskMode.QLEN_ONLY,
            )
            compute_prefix_mass(
                torch.ones(
                    (w_warm * (16 + w_warm),), dtype=torch.bool, device=self.device
                ),
                dummy_seq,
                dummy_mass,
                tree_mask_mode=TreeMaskMode.FULL_MASK,
            )
        # Prewarm Triton 8+4+COO full-view & narrow-view MoE kernels + survival router +
        # all moe_align CTA tiers across even & odd M so serving never hits JIT stalls.
        from sglang.kernels.ops.moe.bispec_dual_fidelity import (
            warmup_bispec_moe_kernels,
        )
        from sglang.kernels.ops.moe.bispec_survival_router import bispec_survival_route

        max_cap_bs = max((int(b) for b in filter_capture_bs), default=1)
        max_cap_w = min(64, self.max_audit_width)
        full_m_buckets, narrow_m_buckets, sr_m_buckets = _bispec_warmup_moe_m_buckets(
            max_cap_bs=max_cap_bs,
            max_cap_w=max_cap_w,
            flt_w=flt_w,
            draft_w=draft_w,
        )
        warm_moe_reps: dict[tuple[int, int], tuple[Any, Any, int]] = {}
        for mod in self.target_worker.model_runner.model.modules():
            packed_pair = getattr(mod, "_bispec_dual_plane_weights", None)
            if packed_pair is None:
                continue
            w13_c, w2_c = packed_pair
            top_k_m = int(getattr(mod, "top_k", 8) or 8)
            if max_cap_bs <= 8:
                warm_moe_reps[(0, 0)] = (w13_c, w2_c, top_k_m)
                break
            exc_key = (
                min(4, max(1, int(w13_c.max_row_tile_exc))),
                min(4, max(1, int(w2_c.max_row_tile_exc))),
            )
            warm_moe_reps.setdefault(exc_key, (w13_c, w2_c, top_k_m))

        if warm_moe_reps:
            coo_mode = int(get_spec().speculative_bispec_coo_mode)
            sr_warmed = False
            for w13_coo, w2_coo, top_k in warm_moe_reps.values():
                num_e = int(w13_coo.plane_a.shape[0])
                warmup_bispec_moe_kernels(
                    w13_coo,
                    w2_coo,
                    top_k=top_k,
                    coo_mode=coo_mode,
                    full_m_buckets=full_m_buckets,
                    narrow_m_buckets=narrow_m_buckets,
                    include_narrow=True,
                )
                if not sr_warmed:
                    for m_sr in sr_m_buckets:
                        if m_sr <= self._filter_node_weights.shape[0]:
                            dummy_rl = torch.zeros(
                                (m_sr, num_e), dtype=torch.bfloat16, device=self.device
                            )
                            bispec_survival_route(
                                dummy_rl,
                                node_weights=self._filter_node_weights[:m_sr],
                                exact_mask=self._filter_exact_mask[:m_sr],
                                pool_mask_buf=self._filter_pool_mask[:num_e],
                                demand_buf=self._filter_demand_i64[:num_e],
                                c_orig_buf=self._filter_c_orig[:m_sr],
                                target_budget=min(num_e, max(top_k, 32)),
                                top_k=top_k,
                                k_active=self._filter_context.filter_active_topk,
                                core_mask_buf=self._filter_core_mask[:num_e],
                                reset_buffers=True,
                                out_weights=(
                                    self._filter_route_weights[:m_sr]
                                    if self._filter_route_weights.shape[1] == top_k
                                    else None
                                ),
                                out_ids=(
                                    self._filter_route_ids[:m_sr]
                                    if self._filter_route_ids.shape[1] == top_k
                                    else None
                                ),
                            )
                    self._filter_core_mask.zero_()
                    self._filter_demand_i64.zero_()
                    sr_warmed = True
        concrete_t = self.target_worker.model_runner.attn_backend
        if isinstance(concrete_t, HybridAttnBackend):
            concrete_t = concrete_t.resolve(ForwardMode.TARGET_VERIFY)
        target_runner = self.target_worker.model_runner
        warm_kv_dtype = (
            _resolve_bispec_tree_verify_warmup_kv_dtype(concrete_t, target_runner)
            if include_tree_verify_attn
            else None
        )
        if warm_kv_dtype is not None:
            target_mc = target_runner.model_config
            tp_size = int(getattr(target_runner, "tp_size", 1) or 1)
            h_q = int(target_mc.get_num_attention_heads(tp_size))
            h_kv = int(target_mc.get_num_kv_heads(tp_size))
            head_dim = int(
                getattr(target_mc, "head_dim", 0)
                or (target_mc.hidden_size // max(1, target_mc.num_attention_heads))
            )
            q_dtype = target_mc.dtype
            max_cap_w = min(64, self.max_audit_width)
            warm_widths = sorted(
                {b for b in BISPEC_AUDIT_BUCKETS if 2 <= b <= max_cap_w}
                | {draft_w, flt_w, max(2, int(self.alt_filter_draft_width or flt_w))}
            )
            warm_bs = sorted({int(b) for b in filter_capture_bs if int(b) > 0}) or [1]
            vm = getattr(concrete_t, "verify_mask", None)
            warm_modes = tuple(
                dict.fromkeys(
                    (
                        TreeMaskMode.QLEN_ONLY,
                        vm.mode if vm is not None else self.tree_mask_mode,
                        self.tree_mask_mode,
                        None,
                    )
                )
            )
            has_sinks = any(
                getattr(m, "sinks", None) is not None
                for m in target_runner.model.modules()
            )
            warmup_bispec_tree_verify_attn(
                h_q,
                h_kv,
                head_dim,
                widths=warm_widths,
                batch_sizes=warm_bs,
                max_bs=min(max(warm_bs), 64),
                kv_dtype=warm_kv_dtype,
                q_dtype=q_dtype,
                mask_modes=warm_modes,
                include_sinks=has_sinks,
                device=self.device,
            )
        torch.cuda.synchronize()

    def _bind_bispec_tree_verify_attn(
        self,
        attn_backend: Any,
        *,
        max_bs: Optional[int] = None,
        width: int = 0,
    ) -> None:
        """Bind BiSpec's GQA split-KV tree-verify attention onto an isolated Triton backend."""
        concrete = (
            attn_backend.resolve(ForwardMode.TARGET_VERIFY)
            if isinstance(attn_backend, HybridAttnBackend)
            else attn_backend
        )
        if (
            type(concrete).__name__ != "TritonAttnBackend"
            or not hasattr(concrete, "extend_attention_fwd")
            or getattr(concrete, "_bispec_tree_verify_attn_bound", False)
        ):
            return
        eff_w = int(width or getattr(concrete, "num_draft_tokens", 0) or 0)
        use_qlen_only = _can_use_bispec_qlen_only_triton(
            concrete,
            getattr(self, "target_worker", None),
            width=eff_w,
        )
        if use_qlen_only and hasattr(concrete, "init_cuda_graph_state"):
            orig_init_cg = concrete.init_cuda_graph_state

            def _init_cg_qlen_only(
                cg_max_bs: int, max_num_tokens: int, *args, **kwargs
            ):
                orig_init_cg(cg_max_bs, max_num_tokens, *args, **kwargs)
                if getattr(concrete, "_verify_mask", None) is not None:
                    fill_fn = getattr(
                        concrete, "get_cuda_graph_seq_len_fill_value", None
                    )
                    fill_v = max(1, int(fill_fn())) if callable(fill_fn) else 1
                    # Match DecodeCudaGraphRunner's capture custom_mask size
                    # ((max_bs * fill_v + max_bs * w) * w) while staying ~1000x
                    # smaller than FULL_MASK's max_bs * w * (max_kv_len + w).
                    qlen_elems = cg_max_bs * (fill_v + eff_w) * eff_w
                    concrete._verify_mask = VerifyMask(
                        buffer=torch.zeros(
                            qlen_elems,
                            dtype=concrete._verify_mask.buffer.dtype,
                            device=concrete.device,
                        ),
                        mode=TreeMaskMode.QLEN_ONLY,
                        max_bs=cg_max_bs,
                        is_read=True,
                    )

            concrete.init_cuda_graph_state = _init_cg_qlen_only
            mask_mode = TreeMaskMode.QLEN_ONLY
        else:
            vm = getattr(concrete, "verify_mask", None)
            mask_mode = vm.mode if vm is not None else self.tree_mask_mode
        orig_extend_fwd = concrete.extend_attention_fwd
        fallback_extend_fwd = (
            _make_guarded_qlen_only_fallback(orig_extend_fwd)
            if use_qlen_only
            else orig_extend_fwd
        )
        concrete.extend_attention_fwd = make_bispec_tree_verify_extend_fwd(
            fallback_extend_fwd,
            max_bs=max_bs,
            mask_mode=mask_mode,
        )
        concrete._bispec_tree_verify_attn_bound = True

    def init_cuda_graphs(self) -> None:
        super().init_cuda_graphs()
        target_model_runner = self.target_worker.model_runner
        self.audit_target_attn_backend = target_model_runner.attn_backend
        self.audit_target_graph_runner = target_model_runner.decode_cuda_graph_runner

        raw_capture_bs = getattr(self.audit_target_graph_runner, "capture_bs", None)
        base_capture_bs = list(raw_capture_bs) if raw_capture_bs is not None else [1]
        filter_capture_bs = _select_bispec_capture_bs(base_capture_bs, max_bs=32)
        extra_capture_bs = _select_bispec_capture_bs(base_capture_bs, max_bs=32)

        graphs_enabled = not (
            self.draft_runner is None
            or self.audit_target_graph_runner is None
            or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
        )
        self._maybe_init_spec_fp8_lmhead(filter_capture_bs)
        self._prewarm_bispec_jit_kernels(
            filter_capture_bs,
            include_tree_verify_attn=graphs_enabled
            and bool(filter_capture_bs or extra_capture_bs),
        )

        if not graphs_enabled:
            return

        target_graph_runner_cls = select_spec_graph_runner_cls(
            builtin_runner_cls=lambda: DecodeCudaGraphRunner,
            oot_runner_cls=current_platform.get_graph_runner_cls,
        )
        if target_graph_runner_cls is None:
            return

        if self.max_filter_steps > 0 and filter_capture_bs:
            flt_w = max(1, int(self.filter_draft_width))
            self._filter_node_weights.fill_(1.0)
            self._filter_exact_mask.zero_()
            self._filter_exact_mask[::flt_w] = 1
            self._filter_context.filter_tree_width = flt_w
            self._filter_context.spec_lmhead_mode = (
                "greedy" if self._spec_fp8_lmhead is not None else ""
            )
            try:
                with (
                    get_spec().override(speculative_num_draft_tokens=flt_w),
                    self._pruned_decode_bs_override(filter_capture_bs),
                    get_forward().scoped(
                        bispec_filter_pass=True,
                        bispec_filter_context=self._filter_context,
                    ),
                ):
                    backup_init = target_model_runner.init_new_workspace
                    try:
                        self.filter_target_attn_backend = (
                            target_model_runner._get_attention_backend(
                                init_new_workspace=True
                            )
                        )
                    finally:
                        target_model_runner.init_new_workspace = backup_init
                    _validate_target_verify_attn_backend(
                        self.filter_target_attn_backend,
                        target_runner=target_model_runner,
                    )
                    self._bind_bispec_tree_verify_attn(
                        self.filter_target_attn_backend,
                        max_bs=max(filter_capture_bs),
                        width=flt_w,
                    )
                    target_model_runner.attn_backend = self.filter_target_attn_backend
                    with measure_graph_capture(
                        "bispec_filter_verify", self.device, self.gpu_id
                    ) as capture:
                        log_info_on_rank0(
                            logger,
                            f"Capture BiSpec 1-byte narrow-view target CUDA graph begin (w={flt_w}).",
                        )
                        self.filter_target_graph_runner = target_graph_runner_cls(
                            target_model_runner,
                            attn_backend=self.filter_target_attn_backend,
                            speculative_num_steps=self.speculative_num_steps,
                            speculative_num_draft_tokens=flt_w,
                        )
                self.filter_target_graph_runner.capture_usage = capture.usage
                log_info_on_rank0(
                    logger,
                    f"Capture BiSpec 1-byte narrow-view target CUDA graph end "
                    f"(w={flt_w}, bs={filter_capture_bs}, spec_lmhead={self._spec_fp8_lmhead is not None}, "
                    f"elapsed={capture.usage.time_s:.2f}s, "
                    f"mem={capture.usage.memory_gb:.2f}GB).",
                )
            finally:
                self._filter_context.spec_lmhead_mode = ""
                self._filter_exact_mask.zero_()
                target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = (
                    self.audit_target_graph_runner
                )

        concrete_attn = self.audit_target_attn_backend
        if isinstance(concrete_attn, HybridAttnBackend):
            concrete_attn = concrete_attn.resolve(ForwardMode.TARGET_VERIFY)
        is_fa3_audit = type(concrete_attn).__name__ == "FlashAttentionBackend"
        if self.audit_target_graph_runner is not None:
            self.base_audit_graph_entry = _make_audit_graph_entry(
                self.audit_target_attn_backend,
                self.audit_target_graph_runner,
                allows_branching=(self.topk >= 2),
                max_tree_depth_cap=(
                    self.speculative_num_steps + 1
                    if (is_fa3_audit and self.topk >= 2)
                    else self.speculative_num_draft_tokens
                ),
            )
        supports_custom_mask_graph = self.max_filter_steps > 0 and not (
            type(concrete_attn).__name__ == "FlashInferAttnBackend"
            and int(getattr(target_model_runner, "page_size", 1) or 1) > 1
        )
        if supports_custom_mask_graph and extra_capture_bs:
            draft_w = self.speculative_num_draft_tokens
            max_cap_w = min(64, self.max_audit_width)
            cand_widths = {b for b in BISPEC_AUDIT_BUCKETS if 2 <= b <= max_cap_w} | {
                draft_w,
                max_cap_w,
            }
            target_widths = sorted(w for w in cand_widths if 2 <= w <= max_cap_w)
            for bucket_w in target_widths:
                if (
                    bucket_w == draft_w
                    and self.topk >= 2
                    and type(concrete_attn).__name__ != "TritonAttnBackend"
                    and not (is_fa3_audit and draft_w > self.speculative_num_steps + 1)
                ):
                    self.audit_bucket_runners[bucket_w] = _make_audit_graph_entry(
                        self.audit_target_attn_backend,
                        self.audit_target_graph_runner,
                        allows_branching=True,
                        max_tree_depth_cap=bucket_w,
                    )
                    continue
                if get_available_gpu_memory(self.device, self.gpu_id) < 1.5:
                    break
                cap_topk = max(2, self.topk)
                cap_steps = max(1, bucket_w - 1)
                try:
                    with (
                        get_spec().override(
                            speculative_num_draft_tokens=bucket_w,
                            speculative_eagle_topk=cap_topk,
                            speculative_num_steps=cap_steps,
                        ),
                        self._pruned_decode_bs_override(extra_capture_bs),
                    ):
                        backup_init = target_model_runner.init_new_workspace
                        try:
                            bucket_attn = target_model_runner._get_attention_backend(
                                init_new_workspace=True
                            )
                        finally:
                            target_model_runner.init_new_workspace = backup_init
                        self._bind_bispec_tree_verify_attn(
                            bucket_attn, max_bs=max(extra_capture_bs), width=bucket_w
                        )
                        target_model_runner.attn_backend = bucket_attn
                        with measure_graph_capture(
                            f"bispec_audit_verify_w{bucket_w}",
                            self.device,
                            self.gpu_id,
                        ) as capture:
                            bucket_runner = target_graph_runner_cls(
                                target_model_runner,
                                attn_backend=bucket_attn,
                                speculative_num_steps=cap_steps,
                                speculative_num_draft_tokens=bucket_w,
                            )
                        bucket_runner.capture_usage = capture.usage
                        self.audit_bucket_runners[bucket_w] = _make_audit_graph_entry(
                            bucket_attn,
                            bucket_runner,
                            allows_branching=True,
                            max_tree_depth_cap=bucket_w,
                        )
                        log_info_on_rank0(
                            logger,
                            f"Capture BiSpec exact-audit CUDA graph w={bucket_w} end "
                            f"(bs={extra_capture_bs}, elapsed={capture.usage.time_s:.2f}s, "
                            f"mem={capture.usage.memory_gb:.2f}GB).",
                        )
                finally:
                    target_model_runner.attn_backend = self.audit_target_attn_backend
                    target_model_runner.decode_cuda_graph_runner = (
                        self.audit_target_graph_runner
                    )

            if self.audit_bucket_runners:
                self.active_audit_buckets = tuple(
                    sorted(self.audit_bucket_runners.keys())
                )
                self._online_controller._live_telemetry_active = True

        if (
            self.max_filter_steps > 0
            and extra_capture_bs
            and self.max_audit_width > self.speculative_num_draft_tokens
            and self.max_audit_width <= 64
            and self.cuda_graph_runner_for_draft_extend is not None
            and get_available_gpu_memory(self.device, self.gpu_id) >= 1.2
        ):
            (
                self.wide_audit_draft_extend_attn_backend,
                self.wide_audit_draft_extend_runner,
            ) = self._capture_draft_extend_for_width(
                self.max_audit_width, extra_capture_bs
            )

        if (
            self.max_filter_steps > 0
            and extra_capture_bs
            and self.compact_audit_draft_extend_width
            < self.speculative_num_draft_tokens
            and self.cuda_graph_runner_for_draft_extend is not None
            and get_available_gpu_memory(self.device, self.gpu_id) >= 1.1
        ):
            (
                self.compact_audit_draft_extend_attn_backend,
                self.compact_audit_draft_extend_runner,
            ) = self._capture_draft_extend_for_width(
                self.compact_audit_draft_extend_width, extra_capture_bs
            )

        if (
            self.max_filter_steps > 0
            and extra_capture_bs
            and self.compact8_audit_draft_extend_width
            < self.compact_audit_draft_extend_width
            and self.cuda_graph_runner_for_draft_extend is not None
            and get_available_gpu_memory(self.device, self.gpu_id) >= 1.0
        ):
            (
                self.compact8_audit_draft_extend_attn_backend,
                self.compact8_audit_draft_extend_runner,
            ) = self._capture_draft_extend_for_width(
                self.compact8_audit_draft_extend_width, extra_capture_bs
            )

        if (
            self.max_filter_steps > 0
            and filter_capture_bs
            and self.alt_filter_draft_width > 0
            and self.alt_filter_draft_width < self.filter_draft_width
            and get_available_gpu_memory(self.device, self.gpu_id) >= 0.8
        ):
            alt_w = int(self.alt_filter_draft_width)
            self._filter_node_weights.fill_(1.0)
            self._filter_exact_mask.zero_()
            self._filter_exact_mask[::alt_w] = 1
            self._filter_context.filter_tree_width = alt_w
            self._filter_context.spec_lmhead_mode = (
                "greedy" if self._spec_fp8_lmhead is not None else ""
            )
            try:
                with (
                    get_spec().override(speculative_num_draft_tokens=alt_w),
                    self._pruned_decode_bs_override(filter_capture_bs),
                    get_forward().scoped(
                        bispec_filter_pass=True,
                        bispec_filter_context=self._filter_context,
                    ),
                ):
                    backup_init = target_model_runner.init_new_workspace
                    try:
                        alt_flt_attn = target_model_runner._get_attention_backend(
                            init_new_workspace=True
                        )
                    finally:
                        target_model_runner.init_new_workspace = backup_init
                    _validate_target_verify_attn_backend(
                        alt_flt_attn,
                        target_runner=target_model_runner,
                    )
                    self._bind_bispec_tree_verify_attn(
                        alt_flt_attn, max_bs=max(filter_capture_bs), width=alt_w
                    )
                    target_model_runner.attn_backend = alt_flt_attn
                    with measure_graph_capture(
                        f"bispec_filter_verify_w{alt_w}", self.device, self.gpu_id
                    ) as alt_cap:
                        alt_flt_runner = target_graph_runner_cls(
                            target_model_runner,
                            attn_backend=alt_flt_attn,
                            speculative_num_steps=self.speculative_num_steps,
                            speculative_num_draft_tokens=alt_w,
                        )
                    alt_flt_runner.capture_usage = alt_cap.usage
                    self.filter_alt_entry = _make_audit_graph_entry(
                        alt_flt_attn,
                        alt_flt_runner,
                        allows_branching=True,
                        max_tree_depth_cap=alt_w,
                    )
                    log_info_on_rank0(
                        logger,
                        f"Capture BiSpec compact 1-byte narrow-view CUDA graph end "
                        f"(w={alt_w}, bs={filter_capture_bs}, spec_lmhead={self._spec_fp8_lmhead is not None}, "
                        f"elapsed={alt_cap.usage.time_s:.2f}s, "
                        f"mem={alt_cap.usage.memory_gb:.2f}GB).",
                    )
            finally:
                self._filter_context.spec_lmhead_mode = ""
                self._filter_context.filter_tree_width = max(
                    1, int(self.filter_draft_width)
                )
                self._filter_exact_mask.zero_()
                target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = (
                    self.audit_target_graph_runner
                )

        self._calibrate_captured_graph_latencies(extra_capture_bs)

    def _benchmark_captured_graph_runner(
        self,
        runner: Any,
        *,
        bs: int,
        width: int,
        vocab_size: int,
        is_filter: bool = False,
    ) -> Optional[float]:
        """Time a captured target-verify CUDA graph with diverse token IDs for exact MoE U(M)."""
        backend = getattr(runner, "backend", None)
        graphs = getattr(backend, "_graphs", None)
        buffers = getattr(runner, "buffers", None)
        if not isinstance(graphs, dict) or buffers is None:
            return None
        graph = None
        for sk, g in graphs.items():
            if getattr(sk, "size", None) == bs and getattr(
                sk, "variant_label", None
            ) in (None, ""):
                graph = g
                break
        if graph is None:
            return None
        num_tokens = bs * width
        if (
            buffers.input_ids.numel() < num_tokens
            or buffers.positions.numel() < num_tokens
        ):
            return None
        saved_ids = buffers.input_ids[:num_tokens].clone()
        saved_pos = buffers.positions[:num_tokens].clone()
        try:
            diverse_ids = (
                torch.arange(num_tokens, device=self.device, dtype=torch.int64) * 97
                + 1000
            ) % max(2, vocab_size)
            diverse_pos = torch.arange(
                width, device=self.device, dtype=torch.int64
            ).repeat(bs)
            buffers.input_ids[:num_tokens].copy_(
                diverse_ids.to(buffers.input_ids.dtype)
            )
            buffers.positions[:num_tokens].copy_(
                diverse_pos.to(buffers.positions.dtype)
            )
            if is_filter:
                self._filter_node_weights[:num_tokens].fill_(1.0)
                self._filter_exact_mask[:num_tokens].zero_()
                self._filter_exact_mask[:num_tokens:width].fill_(1)
                self._filter_core_mask.zero_()
                self._filter_demand_i64.zero_()
            graph.replay()
            graph.replay()
            torch.cuda.synchronize()
            times_ms: list[float] = []
            for _ in range(5):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                graph.replay()
                ev1.record()
                ev1.synchronize()
                times_ms.append(float(ev0.elapsed_time(ev1)))
            times_ms.sort()
            return times_ms[2]
        except Exception as exc:
            logger.warning(
                "BiSpec startup graph latency calibration replay failed "
                "(bs=%d, width=%d, is_filter=%s); skipping bucket calibration: %s",
                bs,
                width,
                is_filter,
                exc,
            )
            return None
        finally:
            buffers.input_ids[:num_tokens].copy_(saved_ids)
            buffers.positions[:num_tokens].copy_(saved_pos)
            if is_filter:
                self._filter_exact_mask[:num_tokens].zero_()
                self._filter_core_mask.zero_()
                self._filter_demand_i64.zero_()

    def _calibrate_captured_graph_latencies(self, capture_bs: Sequence[int]) -> None:
        """Measure hardware base (bs, W) latencies on captured graphs to eliminate cold-start RLS drift."""
        target_runner = self.target_worker.model_runner
        tp_size = int(getattr(target_runner, "tp_size", 1) or 1)
        if (
            tp_size != 1
            or not str(self.device).startswith("cuda")
            or self.filter_target_graph_runner is None
            or not self.audit_bucket_runners
        ):
            return
        vocab_size = int(getattr(target_runner.model_config, "vocab_size", 0) or 32000)
        flt_w = max(1, int(self.filter_draft_width))
        cal_bs_list = sorted({int(b) for b in capture_bs if 1 <= int(b) <= 32})
        summary_parts: list[str] = []
        for bs_c in cal_bs_list:
            # Include full-step non-verify overhead (draft + draft_extend + GPU walk/pack)
            # plus inter-step scheduler bubble on exact audits (cruise rounds stay inside
            # the same scheduler step and pay zero extra scheduler overhead).
            draft_est_ms = 0.30 * float(max(1, self.speculative_num_steps - 1)) + 0.35
            bs_oh_ms = _bispec_calibration_bs_overhead_ms(bs_c)
            draft_ext_audit_ms = (
                draft_est_ms + 0.45 + self._get_sched_step_oh_ms(bs_c) + bs_oh_ms
            )
            draft_ext_trial_ms = draft_est_ms + 0.60 + bs_oh_ms
            t_flt = self._benchmark_captured_graph_runner(
                self.filter_target_graph_runner,
                bs=bs_c,
                width=flt_w,
                vocab_size=vocab_size,
                is_filter=True,
            )
            if t_flt is None:
                continue
            audit_map: dict[int, float] = {}
            for w_b, entry in sorted(self.audit_bucket_runners.items()):
                t_aud = self._benchmark_captured_graph_runner(
                    entry.graph_runner,
                    bs=bs_c,
                    width=int(w_b),
                    vocab_size=vocab_size,
                    is_filter=False,
                )
                if t_aud is not None:
                    audit_map[int(w_b)] = t_aud + draft_ext_audit_ms
            if len(audit_map) >= 2:
                # Enforce monotonic non-decreasing base latencies across W.
                prev_t = 0.0
                for w_k in sorted(audit_map.keys()):
                    if audit_map[w_k] < prev_t:
                        audit_map[w_k] = prev_t
                    prev_t = audit_map[w_k]
                self._calibrated_base_trial_ms[bs_c] = t_flt + draft_ext_trial_ms
                self._calibrated_base_audit_ms[bs_c] = audit_map
                alt_str = ""
                if (
                    self.filter_alt_entry is not None
                    and self.alt_filter_draft_width > 0
                ):
                    alt_w = int(self.alt_filter_draft_width)
                    saved_ftw_c = self._filter_context.filter_tree_width
                    saved_lm_c = self._filter_context.spec_lmhead_mode
                    try:
                        self._filter_context.filter_tree_width = alt_w
                        self._filter_context.spec_lmhead_mode = (
                            "greedy" if self._spec_fp8_lmhead is not None else ""
                        )
                        t_alt = self._benchmark_captured_graph_runner(
                            self.filter_alt_entry.graph_runner,
                            bs=bs_c,
                            width=alt_w,
                            vocab_size=vocab_size,
                            is_filter=True,
                        )
                    finally:
                        self._filter_context.filter_tree_width = saved_ftw_c
                        self._filter_context.spec_lmhead_mode = saved_lm_c
                    if t_alt is not None:
                        self._calibrated_base_alt_trial_ms[bs_c] = (
                            t_alt + draft_ext_trial_ms
                        )
                        alt_str = f" cr{alt_w}={self._calibrated_base_alt_trial_ms[bs_c]:.1f}ms"
                w_keys = sorted(audit_map.keys())
                sample_str = " ".join(
                    f"w{w}={audit_map[w]:.1f}"
                    for w in w_keys
                    if w in (w_keys[0], 8, 12, 16, 24, 32, w_keys[-1])
                )
                summary_parts.append(
                    f"bs{bs_c}(cr={self._calibrated_base_trial_ms[bs_c]:.1f}ms{alt_str} {sample_str})"
                )
        if summary_parts:
            log_info_on_rank0(
                logger,
                f"BiSpec hardware-calibrated (bs, W) base table: {', '.join(summary_parts)}.",
            )

    def _capture_draft_extend_for_width(
        self,
        width: int,
        capture_bs: list[int],
    ) -> tuple[Optional[Any], Optional[Any]]:
        """Capture a draft_extend CUDA graph for an exact verify width keeping configured topk."""
        saved_draft_attn = self.draft_runner.attn_backend
        try:
            with (
                draft_scope(self.draft_parallel_layout, isolate_pp=True),
                get_spec().override(speculative_num_draft_tokens=width),
                self._pruned_decode_bs_override(capture_bs),
            ):
                factory = DraftBackendFactory(
                    self.draft_runner,
                    self.topk,
                    self.speculative_num_steps,
                    seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
                    qsa_profile=parse_qsa_profile(
                        self.draft_runner.model_config.hf_config
                    ),
                )
                ext_attn = factory.create_draft_extend_backend()
                if ext_attn is None:
                    return None, None
                self.draft_runner.attn_backend = ext_attn
                host = DraftExtendHost(
                    draft_runner=self.draft_runner,
                    draft_extend_attn_backend=ext_attn,
                    speculative_algorithm=self.speculative_algorithm,
                    topk=self.topk,
                    hot_token_id=self.hot_token_id,
                    draft_runtime=self.draft_runtime,
                    seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
                    dsa_seed_topk_width=self.dsa_seed_topk_width,
                    vocab_shard_draft=self.vocab_shard_draft,
                )
                ext_runner = capture_draft_extend_cuda_graph(
                    host,
                    target_device=self.target_worker.device,
                    device=self.device,
                    gpu_id=self.gpu_id,
                    draft_attn_backend=self.draft_attn_backend,
                    speculative_num_draft_tokens=width,
                    capture_bs=capture_bs,
                )
                if ext_runner is None:
                    return None, None
                return ext_attn, ext_runner
        finally:
            self.draft_runner.attn_backend = saved_draft_attn

    def _prepend_carry_tree_fast(
        self,
        parents: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_tokens: torch.Tensor,
        pool_rank: torch.Tensor,
        carry_preds: Sequence[Sequence[int]],
        carry_lens: Sequence[int],
        *,
        audit_width: int,
        max_carry: int,
        use_cuda_events: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bit-exact fast path for ``prepend_pending_tree`` reusing pre-sorted ``pool_rank``
        and pinned H2D staging buffers to eliminate per-step pageable H2D syncs."""
        bs = int(pool_ids.shape[0])
        num_fresh = int(pool_ids.shape[1])
        k_out = int(audit_width) - 1
        dev = pool_ids.device

        if max_carry == 0:
            if k_out <= num_fresh:
                keep_idx = pool_rank[:, :k_out].sort(dim=1).values
            else:
                pad_cols = torch.full(
                    (bs, k_out - num_fresh),
                    num_fresh,
                    device=dev,
                    dtype=pool_rank.dtype,
                )
                keep_idx = (
                    torch.cat((pool_rank, pad_cols), dim=1)
                    .sort(dim=1)
                    .values.clamp_max(max(0, num_fresh - 1))
                )
            return (
                parents,
                pool_ids.gather(1, keep_idx),
                pool_tokens.gather(1, keep_idx),
            )

        beam_i = int(self.topk)
        p_len = int(parents.shape[1])
        # Depth-1 EAGLE trees arrive with parents.shape == (bs, 0); reserve slot 0
        # as the root sentinel (-1) when prepending a non-empty carry stem.
        base_p = max(1, p_len)
        padded_p_len = base_p + max_carry * beam_i
        need_ar = max(k_out, max_carry, max(1, p_len - 1))
        if self._col_ar_gpu is None or self._col_ar_gpu.shape[0] < need_ar:
            self._col_ar_gpu = torch.arange(
                max(64, need_ar), device=dev, dtype=torch.int64
            )
        col = self._col_ar_gpu[:k_out]

        if self._carry_lens_pin is None or self._carry_lens_pin.shape[0] < bs:
            self._carry_lens_pin = torch.empty(
                (max(16, bs),), dtype=torch.int64, pin_memory=use_cuda_events
            )
        for i in range(bs):
            self._carry_lens_pin[i] = min(k_out, max(0, int(carry_lens[i])))
        lens_t = self._carry_lens_pin[:bs].to(device=dev, non_blocking=use_cuda_events)

        keep_counts = k_out - lens_t
        if k_out <= num_fresh:
            cand = pool_rank[:, :k_out]
        else:
            pad_cols = torch.full(
                (bs, k_out - num_fresh),
                num_fresh,
                device=dev,
                dtype=pool_rank.dtype,
            )
            cand = torch.cat((pool_rank, pad_cols), dim=1)
        take_fresh = col[None, :] < keep_counts[:, None]
        sorted_keep = torch.where(take_fresh, cand, num_fresh).sort(dim=1).values

        out_parents = torch.full(
            (bs, padded_p_len), -1, device=parents.device, dtype=parents.dtype
        )
        if p_len > 0:
            out_parents[:, 0] = parents[:, 0]
        stem_cols = self._col_ar_gpu[:max_carry]
        lens_p = lens_t if parents.device == dev else lens_t.to(parents.device)
        stem_cols_p = (
            stem_cols if parents.device == dev else stem_cols.to(parents.device)
        )
        stem_mask = stem_cols_p[None, :] < lens_p[:, None]
        stem_vals = (
            (stem_cols_p * beam_i).to(parents.dtype)[None, :].expand(bs, max_carry)
        )
        out_parents[:, 1 : 1 + max_carry] = torch.where(
            stem_mask, stem_vals, out_parents[:, 1 : 1 + max_carry]
        )
        if p_len > 1:
            tail = parents[:, 1:]
            shift_p = (lens_p * beam_i).to(parents.dtype)[:, None]
            shifted_tail = torch.where(tail >= 0, tail + shift_p, tail)
            tail_ar = self._col_ar_gpu[: p_len - 1]
            if tail_ar.device != parents.device:
                tail_ar = tail_ar.to(parents.device)
            dst_cols = 1 + lens_p[:, None] + tail_ar[None, :]
            out_parents.scatter_(1, dst_cols, shifted_tail)

        is_stem = col[None, :] < lens_t[:, None]
        fresh_pos = (col[None, :] - lens_t[:, None]).clamp_min(0)
        gather_idx = sorted_keep.gather(1, fresh_pos).clamp_max(max(0, num_fresh - 1))
        shift_j = (lens_t * beam_i).to(pool_ids.dtype)[:, None]
        fresh_ids = pool_ids.gather(1, gather_idx) + shift_j
        fresh_toks = pool_tokens.gather(1, gather_idx)

        stem_ids = (col * beam_i).to(pool_ids.dtype)[None, :].expand(bs, k_out)
        if (
            self._carry_toks_pin is None
            or self._carry_toks_pin.shape[0] < bs
            or self._carry_toks_pin.shape[1] < k_out
            or self._carry_toks_pin.dtype != pool_tokens.dtype
        ):
            self._carry_toks_pin = torch.zeros(
                (max(16, bs), max(64, k_out)),
                dtype=pool_tokens.dtype,
                pin_memory=use_cuda_events,
            )
        tok_pin_view = self._carry_toks_pin[:bs, :k_out]
        tok_pin_view.zero_()
        for row_i, chain in enumerate(carry_preds):
            n_ch = min(len(chain), k_out)
            for j_ch in range(n_ch):
                tok_pin_view[row_i, j_ch] = int(chain[j_ch])
        stem_toks = tok_pin_view.to(
            device=pool_tokens.device, non_blocking=use_cuda_events
        )
        out_ids = torch.where(is_stem, stem_ids, fresh_ids)
        out_tokens = torch.where(is_stem, stem_toks, fresh_toks)
        return out_parents, out_ids, out_tokens

    def _run_gpu_verify_for_width(
        self,
        batch: ScheduleBatch,
        verify_input: EagleVerifyInput,
        *,
        width: int,
        proposed_per_req: list[int],
        on_publish=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        ev_step_start: Optional[Any] = None,
        ev_draft_end: Optional[Any] = None,
        ev_step_end: Optional[Any] = None,
        raw_pred: float = 0.0,
        step_kind: str = "direct",
        graph_entry_override: Optional[AuditGraphEntry] = None,
        carry_lens: Optional[list[int]] = None,
        non_terminal_flags: Optional[list[bool]] = None,
        direct_pred_hits: Optional[list[tuple[Any, float]]] = None,
        observe_rule_latency: bool = True,
        mean_seq_len: float = 0.0,
        filter_rounds_run: int = 0,
        cruise_trial_width: int = 0,
        carry_segments: Optional[list[list[tuple[int, int]]]] = None,
    ) -> GenerationBatchResult:
        """Execute zero-bubble GPU-native verify + draft_extend for an exact width bucket."""
        bs = len(batch.reqs)
        self._metric_audit_width_hist[int(width)] = (
            self._metric_audit_width_hist.get(int(width), 0) + bs
        )
        target_model_runner = self.target_worker.model_runner
        cand_entry = (
            graph_entry_override
            if graph_entry_override is not None
            else self.audit_bucket_runners.get(width)
        )
        saved_attn = target_model_runner.attn_backend
        saved_graph = target_model_runner.decode_cuda_graph_runner
        saved_num_draft = self.speculative_num_draft_tokens
        saved_topk = self.topk
        ev_verify_end = (
            torch.cuda.Event(enable_timing=True) if ev_step_end is not None else None
        )

        batch.spec_info = verify_input
        try:
            if can_replay_audit_graph_entry(
                cand_entry, verify_input, producer_mask_mode=self.tree_mask_mode
            ):
                assert cand_entry is not None
                target_model_runner.attn_backend = cand_entry.attn_backend
                target_model_runner.decode_cuda_graph_runner = cand_entry.graph_runner
            elif width == saved_num_draft and can_replay_audit_graph_entry(
                self.base_audit_graph_entry,
                verify_input,
                producer_mask_mode=self.tree_mask_mode,
            ):
                target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = (
                    self.audit_target_graph_runner
                )
            else:
                raw_m = getattr(verify_input, "bispec_mask_mode", None)
                actual_m = self.tree_mask_mode if raw_m is None else raw_m
                if cand_entry is not None and (
                    not cand_entry.reads_custom_mask
                    or cand_entry.expected_mask_mode in (None, actual_m)
                ):
                    target_model_runner.attn_backend = cand_entry.attn_backend
                elif self.audit_target_attn_backend is not None:
                    target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = None
            self.speculative_num_draft_tokens = width
            self.topk = int(verify_input.topk)
            # EaglePostVerifyGraphs keys by (bs, ..., draft_token_num, max_tree_depth,
            # logits.data_ptr()), so all topk=1 causal gears safely share post-verify CGs.
            active_post_verify_graphs = (
                self._post_verify_graphs if int(verify_input.tree_topk) == 1 else None
            )
            with spec_stage_span("verify"):
                batch_output = run_eagle_worker_verify(
                    self,
                    batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                    post_verify_graphs=active_post_verify_graphs,
                    simulated_acc_len_rng=self._simulated_acc_len_rng,
                )
        finally:
            self.speculative_num_draft_tokens = saved_num_draft
            self.topk = saved_topk
            target_model_runner.attn_backend = saved_attn
            target_model_runner.decode_cuda_graph_runner = saved_graph

        if ev_verify_end is not None:
            ev_verify_end.record()

        batch_output.speculative_num_draft_tokens = saved_num_draft
        batch_output.speculative_output_stride = width
        batch_output.num_draft_proposals_per_req = proposed_per_req
        batch_output.num_draft_proposals = sum(proposed_per_req)

        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        with (
            draft_scope(self.draft_parallel_layout),
            spec_stage_span("draft_extend"),
        ):
            self._draft_extend_for_audit_width(
                batch,
                batch_output,
                audit_width=width,
                max_accept_len=min(width, verify_input.max_tree_depth),
                iteration_ids=verify_input.iteration_ids,
            )
        if self._post_verify_graphs is not None:
            self._post_verify_graphs.join()

        self._metric_cycles += bs
        if ev_step_end is not None:
            ev_step_end.record()
        self._last_audit_end_ev = _resolve_next_audit_end_ev(
            bs, ev_step_end, observe_rule_latency=observe_rule_latency
        )
        self._pending_step_events.append(
            _StepTelemetryEvent(
                step_kind=step_kind,
                batch_size=bs,
                width=int(width),
                raw_pred=float(raw_pred),
                carry_lens=list(carry_lens) if carry_lens else [],
                non_terminal_flags=(
                    list(non_terminal_flags) if non_terminal_flags else []
                ),
                direct_pred_hits=list(direct_pred_hits) if direct_pred_hits else [],
                observe_rule_latency=bool(observe_rule_latency),
                mean_seq_len=float(mean_seq_len),
                filter_rounds_run=int(filter_rounds_run),
                cruise_trial_width=int(cruise_trial_width),
                carry_segments=(
                    [list(segs) for segs in carry_segments] if carry_segments else []
                ),
                ev_start=ev_step_start,
                ev_draft_end=ev_draft_end,
                ev_verify_end=ev_verify_end,
                ev_end=ev_step_end,
            )
        )
        return batch_output

    def draft_forward(self, forward_batch: ForwardBatch, *, greedy: bool):
        if self.topk <= 1 or forward_batch.forward_mode.is_idle():
            return super().draft_forward(forward_batch, greedy=greedy)

        spec_info: EagleDraftInput = forward_batch.spec_info
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )
        maybe_detect_nan(topk_p, "draft_forward: NaN in initial topk_p from spec_info")
        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]

        out_cache_loc = per_step_draft_out_cache_loc(
            out_cache_loc,
            forward_batch.batch_size,
            self.topk,
            self.speculative_num_steps,
        )
        score_list: list[torch.Tensor] = []
        token_list: list[torch.Tensor] = []
        parents_list: list[torch.Tensor] = []
        needs_draft_probs = get_spec().speculative_use_rejection_sampling and not greedy
        draft_probs_list: Optional[list[torch.Tensor]] = (
            [spec_info.draft_probs] if needs_draft_probs else None
        )
        captured_fold = forward_batch.draft_step_fold
        forward_batch.draft_step_fold = None

        scores = None
        with IndexTopKShareState.mtp_iteration(
            forward_batch,
            enabled=self.index_share_for_mtp_iteration,
            keep_carry_seed=self.seed_dsa_topk_from_draft_extend,
        ):
            for i in range(self.speculative_num_steps):
                input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                    i, topk_p, topk_index, hidden_states, scores, self.topk
                )
                score_list.append(tree_info[0])
                token_list.append(tree_info[1])
                parents_list.append(tree_info[2])
                if i == self.speculative_num_steps - 1:
                    break

                forward_batch.input_ids = input_ids
                forward_batch.out_cache_loc = out_cache_loc[i]
                spec_info.hidden_states = hidden_states
                canary_index_ctx = (
                    c.with_active_single_forward_manager(i)
                    if (c := self.draft_runner.canary_manager) is not None
                    else contextlib.nullcontext()
                )
                with (
                    forward_context(
                        ForwardContext(
                            attn_backend=self.draft_attn_backend.attn_backends[i]
                        ),
                        forward_batch=forward_batch,
                    ),
                    canary_index_ctx,
                ):
                    logits_output = self.draft_runner.forward(
                        forward_batch
                    ).logits_output
                maybe_detect_nan(
                    logits_output.next_token_logits, f"draft_forward step {i}"
                )
                maybe_detect_inf(
                    logits_output.next_token_logits, f"draft_forward step {i}"
                )
                layout = logits_output.next_token_logits_layout
                if layout is not None:
                    topk_index = distributed_argmax(
                        logits_output.next_token_logits, layout
                    )
                    topk_p = torch.ones_like(topk_index, dtype=torch.float32)
                    forward_batch.positions.add_(1)
                elif needs_draft_probs:
                    probs, topk_p, topk_index = sample_draft_proposal(
                        logits_output.next_token_logits,
                        forward_batch.sampling_info.temperatures,
                        forward_batch.sampling_info.top_ks,
                        sampling_seeds=forward_batch.sampling_info.sampling_seeds,
                        positions=forward_batch.positions + 1,
                        draft_step=i + 1,
                        fused=self.use_fused_draft_sample,
                    )
                    draft_probs_list.append(probs)
                    forward_batch.positions.add_(1)
                else:
                    probs = renorm_draft_probs(
                        logits_output.next_token_logits,
                        forward_batch.sampling_info,
                        needs_draft_probs,
                    )
                    topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
                    forward_batch.positions.add_(1)
                if self.draft_runner.model_config.model_is_mrope:
                    forward_batch.mrope_positions.add_(1)
                vocab_bound = (
                    logits_output.next_token_logits.shape[-1]
                    if layout is None
                    else layout.vocab.vocab_size
                )
                maybe_detect_oob(
                    topk_index,
                    0,
                    vocab_bound,
                    f"draft_forward step {i}: topk_index OOB vs vocab_size={vocab_bound}",
                )
                if self.hot_token_id is not None:
                    topk_index = self.hot_token_id[topk_index]
                hidden_states = logits_output.hidden_states
        forward_batch.draft_step_fold = captured_fold

        scores_cat = torch.cat(score_list, dim=1).flatten(1)
        ss_token_list = torch.cat(token_list, dim=1)
        scores_f32 = scores_cat.float()
        n_cand = scores_f32.shape[1]
        draft_k = self.speculative_num_draft_tokens - 1
        pool_k = min(
            n_cand, max(self.speculative_num_draft_tokens, self.max_audit_width) - 1
        )
        # Stable descending argsort on level-ordered scores guarantees ancestor closure on ties.
        order = scores_f32.argsort(dim=-1, descending=True, stable=True)
        pool_raw = order[:, :pool_k]
        pool_scores_desc = torch.gather(scores_f32, 1, pool_raw)
        pool_mass_desc = torch.cumsum(pool_scores_desc, dim=1)
        pool_ids, topo_to_rank = torch.sort(pool_raw, dim=-1)
        pool_scores_topo = torch.gather(scores_f32, 1, pool_ids)
        pool_tokens = torch.gather(ss_token_list, 1, pool_ids)
        pool_rank = torch.empty_like(topo_to_rank)
        pool_rank.scatter_(
            1,
            topo_to_rank,
            torch.arange(pool_k, device=pool_raw.device, dtype=topo_to_rank.dtype)
            .unsqueeze(0)
            .expand_as(topo_to_rank),
        )

        top_scores_index = torch.sort(order[:, :draft_k], dim=-1).values
        draft_scores_topo = torch.gather(scores_f32, 1, top_scores_index)

        alt_flt_w = (
            self.alt_filter_draft_width
            if self.alt_filter_draft_width > 0
            else self.filter_draft_width
        )
        flt_k = min(draft_k, max(1, alt_flt_w - 1))
        if flt_k < draft_k:
            flt_ids = torch.sort(order[:, :flt_k], dim=-1).values
            flt_tokens = torch.gather(ss_token_list, 1, flt_ids)
            flt_scores_topo = torch.gather(scores_f32, 1, flt_ids)
        else:
            flt_ids = top_scores_index
            flt_tokens = torch.gather(ss_token_list, 1, top_scores_index)
            flt_scores_topo = draft_scores_topo

        cap_bs = int(scores_f32.shape[0])
        is_capturing = (
            torch.cuda.is_available()
            and str(scores_f32.device).startswith("cuda")
            and torch.cuda.is_current_stream_capturing()
        )
        opt_key = (cap_bs, int(self.speculative_num_draft_tokens))
        opt_buf = self._draft_opt_by_cap_bs.get(opt_key)
        opt_cur = (
            pool_mass_desc,
            pool_ids,
            pool_scores_topo,
            pool_tokens,
            draft_scores_topo,
            flt_ids,
            flt_tokens,
            flt_scores_topo,
            pool_rank,
        )
        expected_shapes = tuple(t.shape for t in opt_cur)
        opt_matches = (
            opt_buf is not None
            and len(opt_buf) == len(opt_cur)
            and tuple(t.shape for t in opt_buf) == expected_shapes
        )
        if is_capturing:
            if not opt_matches:
                opt_buf = tuple(torch.empty_like(t) for t in opt_cur)
                self._draft_opt_by_cap_bs[opt_key] = opt_buf
            assert opt_buf is not None
            for dst_t, src_t in zip(opt_buf, opt_cur):
                dst_t.copy_(src_t)
        elif opt_matches:
            assert opt_buf is not None
            for dst_t, src_t in zip(opt_buf, opt_cur):
                dst_t.copy_(src_t)
            self._eager_draft_opt = opt_buf
        else:
            self._eager_draft_opt = opt_cur

        maybe_detect_oob(
            top_scores_index,
            0,
            ss_token_list.shape[1],
            "organize_draft_results: top_scores_index OOB for gather on ss_token_list",
        )
        draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)
        if len(parents_list) > 1:
            parent_list = torch.cat(parents_list[:-1], dim=1)
        else:
            parent_list = torch.empty(
                cap_bs, 0, dtype=torch.long, device=parents_list[0].device
            )
        draft_probs = self._build_verify_draft_probs(draft_probs_list, draft_tokens)
        return parent_list, top_scores_index, draft_tokens, draft_probs

    def _pack_custom_tree_verify_input(
        self,
        *,
        tokens_per_req: Sequence[Sequence[int]],
        parents_per_req: Sequence[Sequence[int]],
        depths_per_req: Sequence[Sequence[int]],
        real_counts_per_req: Sequence[int],
        seq_lens_list: Sequence[int],
        committed_seq_lens_cpu: torch.Tensor,
        seq_lens_sum: int,
        audit_width: int,
    ) -> tuple[BiSpecVerifyInput, list[int]]:
        """Pack prefix-closed per-request trees directly into CUDA-graph-ready tensors."""
        bs = len(tokens_per_req)
        w = int(audit_width)
        flat_toks: list[int] = []
        flat_pos: list[int] = []
        rnt_rows: list[list[int]] = []
        rns_rows: list[list[int]] = []
        qlen_3d_rows: list[torch.Tensor] = []
        proposed_counts: list[int] = []
        max_depth = 1

        for b in range(bs):
            n = min(int(real_counts_per_req[b]), w)
            toks = [int(x) for x in tokens_per_req[b][:n]]
            pars = [int(x) for x in parents_per_req[b][:n]]
            deps = [int(x) for x in depths_per_req[b][:n]]
            if deps:
                max_depth = max(max_depth, max(deps))
            proposed_counts.append(max(0, n - 1))

            first_child = [-1] * w
            next_sib = [-1] * w
            last_child = [-1] * w
            for idx in range(1, n):
                p = pars[idx]
                if first_child[p] == -1:
                    first_child[p] = idx
                else:
                    next_sib[last_child[p]] = idx
                last_child[p] = idx

            anc = torch.zeros((w, w), dtype=torch.bool)
            anc[0, 0] = True
            for idx in range(1, n):
                anc[idx] = anc[pars[idx]]
                anc[idx, idx] = True
            root_tok = toks[0]
            for idx in range(n, w):
                toks.append(root_tok)
                deps.append(0)
                anc[idx, idx] = True

            sl = int(seq_lens_list[b])
            flat_toks.extend(toks)
            flat_pos.extend(sl + d for d in deps)
            rnt_rows.append(first_child)
            rns_rows.append(next_sib)
            qlen_3d_rows.append(anc)

        qlen_3d_gpu = torch.stack(qlen_3d_rows, dim=0).to(device=self.device)
        bucket_entry = self.audit_bucket_runners.get(w)
        can_use_bucket_graph = (
            bucket_entry is not None
            and bucket_entry.allows_branching
            and min(w, max_depth + 1) <= bucket_entry.max_tree_depth_cap
        )
        active_attn = (
            bucket_entry.attn_backend
            if bucket_entry is not None
            else self.audit_target_attn_backend
        )
        mask_mode, reuse_buf = resolve_audit_mask_mode_and_buffer(
            active_attn,
            bs=bs,
            width=w,
            base_draft_width=self.speculative_num_draft_tokens,
            is_irregular_tree=True,
            can_use_bucket_graph=can_use_bucket_graph,
            fallback_tree_mask_mode=self.tree_mask_mode,
        )
        custom_mask, materialized_mask_mode = materialize_qlen_tree_mask(
            qlen_3d_gpu,
            seq_lens_list,
            mask_mode,
            reuse_buf=reuse_buf,
        )

        draft_tokens_gpu = torch.tensor(
            flat_toks, dtype=torch.int64, device=self.device
        )
        positions_gpu = torch.tensor(flat_pos, dtype=torch.int64, device=self.device)
        meta_pair = torch.tensor(
            [rnt_rows, rns_rows], dtype=torch.long, device=self.device
        )
        retrieve_index = torch.arange(
            bs * w, dtype=torch.long, device=self.device
        ).view(bs, w)
        verify_input = BiSpecVerifyInput(
            draft_token=draft_tokens_gpu,
            custom_mask=custom_mask,
            positions=positions_gpu,
            retrieve_index=retrieve_index,
            retrieve_next_token=meta_pair[0],
            retrieve_next_sibling=meta_pair[1],
            retrieve_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=(
                max(2, self.topk)
                if (can_use_bucket_graph and materialized_mask_mode == mask_mode)
                else self.topk
            ),
            draft_token_num=w,
            capture_hidden_mode=None,
            seq_lens_sum=seq_lens_sum,
            seq_lens_cpu=committed_seq_lens_cpu,
        )
        verify_input.bispec_max_accept_chain = min(w, max_depth + 1)
        verify_input.bispec_tree_topk = -1
        verify_input.bispec_mask_mode = materialized_mask_mode
        return verify_input, proposed_counts

    def _lookup_fast_request_suffix(
        self,
        req: Any,
        max_cont: int,
        *,
        min_match: int = 10,
        min_cont: int = 8,
        max_ngram: int = 32,
        stop_token_ids: Optional[set[int]] = None,
    ) -> tuple[list[int], int]:
        """Incrementally maintained per-request 3-gram suffix lookup with O(L) prefix validation."""
        vocab_size = int(self.target_worker.model_runner.model_config.vocab_size)
        return lookup_request_bound_suffix(
            req,
            max_cont,
            vocab_size=vocab_size,
            min_match=min_match,
            min_cont=min_cont,
            max_ngram=max_ngram,
            stop_token_ids=stop_token_ids,
        )

    def _run_zero_draft_suffix_gpu_step(
        self,
        batch: ScheduleBatch,
        suffix_conts: Sequence[Sequence[int]],
        *,
        primary_flags: Optional[Sequence[bool]] = None,
        on_publish=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        ev_step_start: Optional[Any] = None,
        ev_step_end: Optional[Any] = None,
    ) -> GenerationBatchResult:
        """Verify high-confidence per-request prefix-suffix continuations in 1 GPU pass."""
        committed_seq_lens_cpu = (
            batch.seq_lens_cpu
            if batch.seq_lens_cpu is not None
            else batch.seq_lens.to("cpu")
        )
        seq_lens_list = [int(x) for x in committed_seq_lens_cpu.tolist()]
        seq_lens_sum = int(sum(seq_lens_list))

        need_w = max(1 + len(c) for c in suffix_conts)
        audit_width = self.max_audit_width
        for bk in self.active_audit_buckets:
            if bk >= need_w and bk <= self.max_audit_width:
                audit_width = int(bk)
                break

        tokens_per_req: list[list[int]] = []
        parents_per_req: list[list[int]] = []
        depths_per_req: list[list[int]] = []
        real_counts: list[int] = []
        suf_meta: list[tuple[Any, Optional[tuple[int, ...]], int, bool]] = []
        for i, req in enumerate(batch.reqs):
            root_tok = (
                int(req.output_ids[-1])
                if req.output_ids
                else int(req.origin_input_ids[-1])
            )
            cont = [int(x) for x in suffix_conts[i][: audit_width - 1]]
            n_real = 1 + len(cont)
            tokens_per_req.append([root_tok, *cont])
            parents_per_req.append([-1, *range(len(cont))])
            depths_per_req.append(list(range(n_real)))
            real_counts.append(n_real)
            st_entry = getattr(req, "_bispec_suffix_state", None)
            key4 = (
                tuple(st_entry[3][-4:])
                if (len(cont) > 0 and st_entry is not None and len(st_entry[3]) >= 4)
                else None
            )
            is_prim = (
                bool(primary_flags[i]) if primary_flags is not None else bool(cont)
            )
            suf_meta.append((req, key4, len(cont), is_prim))

        verify_input, proposed_counts = self._pack_custom_tree_verify_input(
            tokens_per_req=tokens_per_req,
            parents_per_req=parents_per_req,
            depths_per_req=depths_per_req,
            real_counts_per_req=real_counts,
            seq_lens_list=seq_lens_list,
            committed_seq_lens_cpu=committed_seq_lens_cpu,
            seq_lens_sum=seq_lens_sum,
            audit_width=audit_width,
        )
        self._metric_suffix_fast_hits += sum(1 for c in suffix_conts if len(c) > 0)
        if primary_flags is not None:
            self._metric_suffix_piggyback_hits += sum(
                1
                for i, c in enumerate(suffix_conts)
                if len(c) > 0 and not primary_flags[i]
            )
        self._pending_suffix_reqs_queue.append(suf_meta)
        return self._run_gpu_verify_for_width(
            batch,
            verify_input,
            width=audit_width,
            proposed_per_req=proposed_counts,
            on_publish=on_publish,
            pp_proxy_tensors=pp_proxy_tensors,
            ev_step_start=ev_step_start,
            ev_draft_end=ev_step_start,
            ev_step_end=ev_step_end,
            raw_pred=0.0,
            step_kind="fast_suffix",
            observe_rule_latency=False,
        )

    def _run_draft_pool(
        self,
        batch: ScheduleBatch,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[tuple[torch.Tensor, ...]],
        Optional[Any],
    ]:
        """Run one EAGLE tree draft forward and return sliced tree tensors + candidate pool."""
        bs = len(batch.reqs)
        active_steps = self.speculative_num_steps
        draft_w = self.speculative_num_draft_tokens
        active_draft_runner = self.cuda_graph_runner
        active_draft_attn = self.draft_attn_backend

        with draft_scope(self.draft_parallel_layout), spec_stage_span("draft"):
            draft_input: EagleDraftInput = batch.spec_info
            forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
                draft_input,
                self.req_to_token_pool,
                batch,
                active_draft_runner,
                self.draft_runner,
                self.topk,
                active_steps,
                target_translator=self.target_worker.model_runner.runner_ids,
                num_draft_tokens=draft_w,
            )
            if (
                can_run_decode_cuda_graph
                and not forward_batch.forward_mode.is_idle()
                and self.seed_dsa_topk_from_draft_extend
                and draft_input.dsa_topk_indices is None
                and not get_parallel().attn_dp_enabled
            ):
                can_run_decode_cuda_graph = False
            self.draft_runtime.begin_draft_round(
                runner=active_draft_runner,
                batch=batch,
                draft_input=draft_input,
                active=(
                    can_run_decode_cuda_graph
                    and not forward_batch.forward_mode.is_idle()
                ),
            )
            n_inner = active_steps - 1
            canary_outside_ctx = (
                c.with_ops_outside_graph(
                    single_forward_indices=list(range(n_inner)),
                    maybe_inaccurate_forward_batch=forward_batch,
                )
                if (c := self.draft_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )
            with canary_outside_ctx:
                if can_run_decode_cuda_graph:
                    parent_list, top_scores_index, draft_tokens, draft_probs = (
                        active_draft_runner.execute(forward_batch)
                    )
                    if draft_probs is not None:
                        draft_probs = draft_probs.clone()
                else:
                    if not forward_batch.forward_mode.is_idle() and active_steps > 1:
                        active_draft_attn.init_forward_metadata(forward_batch)
                        forward_batch.mark_forward_metadata_ready()
                    parent_list, top_scores_index, draft_tokens, draft_probs = (
                        self.draft_forward(
                            forward_batch,
                            greedy=forward_batch.sampling_info.facts.all_greedy,
                        )
                    )

            opt_buf = None
            if not batch.forward_mode.is_idle() and self.topk > 1:
                if can_run_decode_cuda_graph and active_draft_runner is not None:
                    cap_bs = next(
                        (b for b in active_draft_runner.capture_bs if b >= bs),
                        bs,
                    )
                    opt_buf = self._draft_opt_by_cap_bs.get((cap_bs, draft_w))
                else:
                    opt_buf = self._eager_draft_opt
                    self._eager_draft_opt = None
            return (
                parent_list[:bs],
                top_scores_index[:bs],
                draft_tokens[:bs],
                draft_probs,
                opt_buf,
                iteration_ids,
            )

    def _run_greedy_lookahead_cycle(
        self,
        batch: ScheduleBatch,
        *,
        initial_rem_budgets: list[int],
        stop_sets: list[set[int]],
        force_direct: bool = False,
        suffix_suppressed: Optional[Sequence[bool]] = None,
        on_publish=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        """Online lookahead 1-byte narrow filtering + GPU tree-spliced exact audit."""
        bs = len(batch.reqs)
        suf_suppressed = (
            [bool(x) for x in suffix_suppressed]
            if (suffix_suppressed is not None and len(suffix_suppressed) == bs)
            else [int(getattr(req, "_bispec_suf_cd", 0)) > 0 for req in batch.reqs]
        )
        draft_w = self.speculative_num_draft_tokens
        flt_w = self.filter_draft_width
        wide_max_step_depth = _step_max_walk_for_width(
            self.speculative_num_steps, flt_w
        )
        target_runner = self.target_worker.model_runner
        vocab_size = int(target_runner.model_config.vocab_size)
        use_cuda_events = str(self.device).startswith("cuda")

        committed_seq_lens = batch.seq_lens.clone()
        committed_seq_lens_cpu = (
            batch.seq_lens_cpu.clone()
            if batch.seq_lens_cpu is not None
            else committed_seq_lens.to("cpu")
        )
        batch.seq_lens_cpu = committed_seq_lens_cpu.clone()
        committed_seq_lens_sum = int(committed_seq_lens_cpu.sum())
        committed_mean_seq_len = float(committed_seq_lens_sum) / max(1, bs)
        batch.seq_lens_sum = committed_seq_lens_sum
        committed_max_seq_len_host = getattr(batch, "max_seq_len_host", None)
        committed_bonus_tokens = batch.spec_info.bonus_tokens.clone()

        carry_preds: list[list[int]] = [[] for _ in range(bs)]
        carry_segments: list[list[tuple[int, int]]] = [[] for _ in range(bs)]
        min_margins: list[float] = [float("inf")] * bs
        reached_stop: list[bool] = [False] * bs
        uniform_hf_eos = _batch_matches_global_eos(
            batch.reqs, stop_sets, self._hf_eos_set
        )
        use_host_stop_check = not uniform_hf_eos
        walk_num_eos = self._num_eos if uniform_hf_eos else 0
        rule = self._get_lookahead_rule(bs)
        observe_rule_latency = not force_direct
        greedy_tree_ct = _advance_greedy_tree_timing_counter(
            self._greedy_tree_step_ct_by_bs,
            bs,
            observe_rule_latency=observe_rule_latency,
        )
        eff_max_audit_w = min(
            self.max_audit_width,
            int(rule.sizes[-1]) if rule.sizes else self.max_audit_width,
        )
        max_rounds = 0 if force_direct else self.max_filter_steps
        rounds_run = 0
        last_cruise_w = 0
        pending_cruise_rec: Optional[tuple[int, float, int, Any, Any, Any, Any]] = None
        for req in batch.reqs:
            if len(req.output_ids) == 0 or not hasattr(req, "_bispec_yield_ema"):
                req._bispec_yield_ema = 1.0
                req._bispec_yield_init = False

        for round_idx in range(max_rounds + 1):
            batch.forward_mode = ForwardMode.DECODE
            batch.input_ids = None
            carry_lens = [len(c) for c in carry_preds]
            max_carry = max(carry_lens)
            min_carry = min(carry_lens)
            rem_after = [
                max(0, initial_rem_budgets[i] - carry_lens[i]) for i in range(bs)
            ]

            # Mid-cycle full-horizon context continuation: when all requests match
            # a full draft horizon at the current tentative tip, skip tip draft and
            # exact-audit [carry | suffix] directly without poisoning EAGLE timing.
            if (
                rounds_run >= 1
                and not any(reached_stop)
                and max_carry + self.speculative_num_steps + 2 <= eff_max_audit_w
                and all(r >= self.speculative_num_steps + 1 for r in rem_after)
            ):
                mid_conts: list[list[int]] = []
                mid_ok = True
                for i, req in enumerate(batch.reqs):
                    if (
                        suf_suppressed[i]
                        or getattr(req, "multimodal_inputs", None) is not None
                        or getattr(req, "image_inputs", None) is not None
                    ):
                        mid_ok = False
                        break
                    max_c = min(eff_max_audit_w - 1 - carry_lens[i], rem_after[i] - 1)
                    clean_i, mlen_i = _lookup_carry_suffix_fast(
                        req,
                        carry_preds[i],
                        max_c,
                        vocab_size=vocab_size,
                        min_match=self.speculative_num_steps,
                        min_cont=self.speculative_num_steps + 1,
                        stop_token_ids=stop_sets[i],
                    )
                    if (
                        mlen_i < self.speculative_num_steps
                        or len(clean_i) <= self.speculative_num_steps
                    ):
                        mid_ok = False
                        break
                    mid_conts.append(carry_preds[i] + clean_i)
                if mid_ok:
                    cap_mid = min(
                        eff_max_audit_w,
                        min(1 + len(c) for c in mid_conts),
                        min(initial_rem_budgets),
                    )
                    mid_w = max(
                        (
                            b
                            for b in self.active_audit_buckets
                            if self.speculative_num_steps + max_carry < b <= cap_mid
                        ),
                        default=0,
                    )
                    if mid_w >= max_carry + 2:
                        batch.seq_lens = committed_seq_lens
                        batch.seq_lens_cpu = committed_seq_lens_cpu
                        batch.seq_lens_sum = committed_seq_lens_sum
                        batch.max_seq_len_host = committed_max_seq_len_host
                        batch.input_ids = None
                        seq_lens_list = [
                            int(x) for x in committed_seq_lens_cpu.tolist()
                        ]
                        roots_cpu = [int(x) for x in committed_bonus_tokens.tolist()]
                        toks_rows = [
                            [roots_cpu[i], *mid_conts[i][: mid_w - 1]]
                            for i in range(bs)
                        ]
                        pars_rows = [[-1, *range(mid_w - 1)] for _ in range(bs)]
                        deps_rows = [list(range(mid_w)) for _ in range(bs)]
                        verify_input, proposed_counts = (
                            self._pack_custom_tree_verify_input(
                                tokens_per_req=toks_rows,
                                parents_per_req=pars_rows,
                                depths_per_req=deps_rows,
                                real_counts_per_req=[mid_w] * bs,
                                seq_lens_list=seq_lens_list,
                                committed_seq_lens_cpu=committed_seq_lens_cpu,
                                seq_lens_sum=committed_seq_lens_sum,
                                audit_width=mid_w,
                            )
                        )
                        if pending_cruise_rec is not None:
                            self._pending_cruise_events.append(pending_cruise_rec)
                            pending_cruise_rec = None
                        self._metric_filter_rounds += rounds_run * bs
                        self._metric_carry_proposed += sum(carry_lens)
                        self._metric_suffix_fast_hits += bs
                        non_terms = [
                            (not reached_stop[i])
                            and (carry_lens[i] < initial_rem_budgets[i])
                            for i in range(bs)
                        ]
                        return self._run_gpu_verify_for_width(
                            batch,
                            verify_input,
                            width=mid_w,
                            proposed_per_req=proposed_counts,
                            on_publish=on_publish,
                            pp_proxy_tensors=pp_proxy_tensors,
                            step_kind="cruise_suffix",
                            carry_lens=carry_lens,
                            non_terminal_flags=non_terms,
                            observe_rule_latency=False,
                            filter_rounds_run=rounds_run,
                            cruise_trial_width=last_cruise_w,
                            carry_segments=carry_segments,
                        )

            record_round_ev = _should_record_greedy_tree_round_events(
                use_cuda_events=use_cuda_events,
                observe_rule_latency=observe_rule_latency,
                rule_rounds=rule.rounds,
                rule_verifies=rule.verifies,
                greedy_tree_ct=greedy_tree_ct,
                untimed_cruises=self._untimed_greedy_cruises_by_bs.get(bs, 0),
            )
            ev_round_start = (
                torch.cuda.Event(enable_timing=True) if record_round_ev else None
            )
            ev_draft_end = (
                torch.cuda.Event(enable_timing=True) if record_round_ev else None
            )
            if ev_round_start is not None:
                ev_round_start.record()
                if round_idx == 0 and self._last_audit_end_ev is not None:
                    prev_bs, prev_ev = self._last_audit_end_ev
                    if prev_bs == bs:
                        self._pending_sched_gap_events.append(
                            (bs, prev_ev, ev_round_start)
                        )
                    self._last_audit_end_ev = None
                if pending_cruise_rec is not None:
                    c_bs, c_seq, c_tw, c_ev0, c_evd, c_evv, _ = pending_cruise_rec
                    # Measure start(r) -> start(r+1) so trial_time captures GPU compute
                    # plus exact inter-round host/sync bubble.
                    self._pending_cruise_events.append(
                        (c_bs, c_seq, c_tw, c_ev0, c_evd, c_evv, ev_round_start)
                    )
                    pending_cruise_rec = None
            elif pending_cruise_rec is not None:
                self._pending_cruise_events.append(pending_cruise_rec)
                pending_cruise_rec = None
            if round_idx == 0 and ev_round_start is None:
                self._last_audit_end_ev = None

            (
                parent_list,
                top_scores_index,
                draft_tokens,
                _draft_probs,
                opt_buf,
                iteration_ids,
            ) = self._run_draft_pool(batch)
            if ev_draft_end is not None:
                ev_draft_end.record()

            precomputed_mass: Optional[list[list[float]]] = None
            pool_rank: Optional[torch.Tensor] = None
            if opt_buf is None or opt_buf[0].shape[0] < bs:
                self._drain_ready_step_telemetry(sync_bootstrap=True)
                action = draft_w
                pool_ids = top_scores_index
                pool_scores_topo = torch.ones_like(
                    top_scores_index, dtype=torch.float32
                )
                pool_tokens = draft_tokens
                draft_scores_topo = pool_scores_topo
                flt_ids = top_scores_index
                flt_tokens = draft_tokens
                flt_scores_topo = draft_scores_topo
            else:
                (
                    pool_mass_desc,
                    pool_ids_full,
                    pool_scores_topo_full,
                    pool_tokens_full,
                    draft_scores_topo_full,
                    flt_ids_full,
                    flt_tokens_full,
                    flt_scores_topo_full,
                    pool_rank_full,
                ) = opt_buf
                pool_ids = pool_ids_full[:bs]
                pool_scores_topo = pool_scores_topo_full[:bs]
                pool_tokens = pool_tokens_full[:bs]
                draft_scores_topo = draft_scores_topo_full[:bs]
                flt_ids = flt_ids_full[:bs]
                flt_tokens = flt_tokens_full[:bs]
                flt_scores_topo = flt_scores_topo_full[:bs]
                pool_rank = pool_rank_full[:bs]
                pool_k = int(pool_ids.shape[1])
                max_allowed_w = min(eff_max_audit_w, 1 + min_carry + pool_k)

                if force_direct and min(initial_rem_budgets, default=1) <= 4:
                    self._drain_ready_step_telemetry(sync_bootstrap=True)
                    min_rem = max(2, min(initial_rem_budgets, default=2))
                    action = next(
                        (
                            int(b)
                            for b in rule.sizes
                            if max_carry < int(b) <= max_allowed_w and int(b) >= min_rem
                        ),
                        next(
                            (
                                int(b)
                                for b in rule.sizes
                                if max_carry < int(b) <= max_allowed_w
                            ),
                            max_allowed_w,
                        ),
                    )
                else:
                    if (
                        self._mass_pin is None
                        or self._mass_pin.shape[0] < bs
                        or self._mass_pin.shape[1] != pool_k
                    ):
                        self._mass_pin = torch.empty(
                            (max(16, bs), pool_k),
                            dtype=torch.float32,
                            pin_memory=use_cuda_events,
                        )
                    # Kick off async D2H of the tiny mass table first so telemetry
                    # draining & Python prep overlap with the in-flight draft graph.
                    self._mass_pin[:bs].copy_(
                        pool_mass_desc[:bs], non_blocking=use_cuda_events
                    )
                    if use_cuda_events:
                        if self._ev_mass is None:
                            self._ev_mass = torch.cuda.Event()
                        self._ev_mass.record()
                    self._drain_ready_step_telemetry(sync_bootstrap=True)
                    quorum_reached = _greedy_quorum_reached(
                        carry_lens,
                        min_margins,
                        bs=bs,
                        margin_threshold=self.margin_threshold,
                        quorum_ratio=self.quorum_ratio,
                    )
                    must_verify = (
                        force_direct
                        or eff_max_audit_w <= 4
                        or round_idx >= max_rounds
                        or any(reached_stop)
                        or any(r <= 1 for r in rem_after)
                        or max_carry >= self.max_chain_tokens
                        or max_carry >= max_allowed_w - 2
                        or quorum_reached
                    )
                    yield_scales = [
                        float(getattr(req, "_bispec_yield_ema", 1.0))
                        for req in batch.reqs
                    ]
                    if use_cuda_events and self._ev_mass is not None:
                        self._ev_mass.synchronize()
                    mass_rows = self._mass_pin[:bs].tolist()
                    precomputed_mass = [[0.0, *row] for row in mass_rows]
                    max_walk_caps = [
                        max(
                            1,
                            min(
                                self.speculative_num_steps + 1,
                                max(1, eff_max_audit_w - 2 - carry_lens[i]),
                                max(1, self.max_chain_tokens - carry_lens[i]),
                                max(1, rem_after[i]),
                            ),
                        )
                        for i in range(bs)
                    ]
                    action = rule.choose(
                        carry_lens,
                        min_margins,
                        must_verify=must_verify,
                        max_width=max_allowed_w,
                        precomputed_mass=precomputed_mass,
                        seq_len=committed_mean_seq_len,
                        yield_scales=yield_scales,
                        carry_segments=carry_segments,
                        max_walk_caps=max_walk_caps,
                        rem_budgets=initial_rem_budgets,
                        reached_stop=reached_stop,
                    )
                    if action == 0 and must_verify:
                        action = next(
                            (
                                int(b)
                                for b in rule.sizes
                                if max_carry < int(b) <= max_allowed_w
                            ),
                            max_allowed_w,
                        )

            if action == 0:
                if round_idx == 0 and observe_rule_latency:
                    if ev_round_start is None:
                        self._untimed_greedy_cruises_by_bs[bs] = (
                            self._untimed_greedy_cruises_by_bs.get(bs, 0) + 1
                        )
                    else:
                        self._untimed_greedy_cruises_by_bs[bs] = 0
                rounds_run += 1
                use_alt_flt = (
                    self.filter_alt_entry is not None
                    and self.alt_filter_draft_width > 0
                    and rule.last_chosen_trial_width == self.alt_filter_draft_width
                    and int(flt_ids.shape[1]) == self.alt_filter_draft_width - 1
                )
                active_flt_w = (
                    int(self.alt_filter_draft_width) if use_alt_flt else int(flt_w)
                )
                step_max_walk = _step_max_walk_for_width(
                    self.speculative_num_steps, active_flt_w
                )
                last_cruise_w = active_flt_w
                self._metric_cruise_w_counts[active_flt_w] = (
                    self._metric_cruise_w_counts.get(active_flt_w, 0) + 1
                )
                cur_flt_ids = flt_ids if use_alt_flt else top_scores_index
                cur_flt_tokens = flt_tokens if use_alt_flt else draft_tokens
                cur_flt_scores = flt_scores_topo if use_alt_flt else draft_scores_topo
                cur_flt_entry = self.filter_alt_entry if use_alt_flt else None
                saved_attn = target_runner.attn_backend
                active_filter_attn = (
                    cur_flt_entry.attn_backend
                    if cur_flt_entry is not None
                    else (
                        self.filter_target_attn_backend
                        if self.filter_target_attn_backend is not None
                        else saved_attn
                    )
                )
                has_matched_filter = (cur_flt_entry is not None) or (
                    self.filter_target_attn_backend is not None
                    and active_flt_w == self.filter_draft_width
                )
                filter_mask_mode = _materialized_eagle_verify_mask_mode(
                    active_filter_attn, self.tree_mask_mode
                )
                try:
                    target_runner.attn_backend = _resolve_build_verify_attn_backend(
                        active_filter_attn,
                        bs=bs,
                        width=active_flt_w,
                        seq_lens_sum=int(batch.seq_lens_sum or 0),
                        has_matched_bucket=has_matched_filter,
                        base_draft_width=draft_w,
                    )
                    filter_verify_input = build_eagle_verify_input(
                        batch,
                        batch.spec_info,
                        parent_list,
                        cur_flt_ids,
                        cur_flt_tokens,
                        None,
                        target_worker=self.target_worker,
                        topk=self.topk,
                        num_steps=self.speculative_num_steps,
                        num_draft_tokens=active_flt_w,
                        tree_mask_mode=self.tree_mask_mode,
                        device=self.device,
                    )
                finally:
                    target_runner.attn_backend = saved_attn

                self._populate_filter_survival_weights(
                    batch,
                    filter_verify_input,
                    draft_scores_topo=cur_flt_scores,
                    mask_mode=filter_mask_mode,
                )
                lmhead_mode = "greedy" if self._spec_fp8_lmhead is not None else ""
                filter_out, _filter_fb, filter_cg_ok = self._run_target_verify_forward(
                    batch,
                    filter_verify_input,
                    is_filter_pass=True,
                    allow_cuda_graph=True,
                    spec_lmhead_mode=lmhead_mode,
                    selected_graph_entry=cur_flt_entry,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                if filter_cg_ok:
                    self._metric_cruise_cg_hit += 1
                else:
                    self._metric_cruise_cg_miss += 1
                ev_filter_end = (
                    torch.cuda.Event(enable_timing=True)
                    if ev_round_start is not None
                    else None
                )
                if ev_filter_end is not None:
                    ev_filter_end.record()

                filter_logits = filter_out.logits_output.next_token_logits[
                    : bs * active_flt_w
                ]
                top2_summary = (
                    filter_logits
                    if filter_logits.shape[-1] == 4
                    else bispec_top2_logits_summary(
                        filter_logits, out_dtype=torch.float32
                    )
                )
                walk_caps_list = [
                    max(
                        1,
                        min(
                            step_max_walk,
                            max(1, eff_max_audit_w - 2 - carry_lens[i]),
                            max(1, self.max_chain_tokens - carry_lens[i]),
                            max(1, rem_after[i]),
                        ),
                    )
                    for i in range(bs)
                ]
                if self._walk_caps_gpu is None or self._walk_caps_gpu.shape[0] < bs:
                    self._walk_caps_gpu = torch.empty(
                        (max(16, bs),), dtype=torch.int32, device=self.device
                    )
                if self._walk_caps_pin is None or self._walk_caps_pin.shape[0] < bs:
                    self._walk_caps_pin = torch.empty(
                        (max(16, bs),), dtype=torch.int32, pin_memory=use_cuda_events
                    )
                for i_c in range(bs):
                    self._walk_caps_pin[i_c] = walk_caps_list[i_c]
                walk_caps_gpu = self._walk_caps_gpu[:bs]
                walk_caps_gpu.copy_(
                    self._walk_caps_pin[:bs], non_blocking=use_cuda_events
                )
                walk_out_bufs = _ensure_walk_out_bufs(
                    self._walk_out_bufs_by_mw.setdefault(step_max_walk, {}),
                    bs=bs,
                    max_walk=step_max_walk,
                    tree_width=active_flt_w,
                )
                (
                    walk_nodes,
                    _walk_tokens,
                    walk_preds,
                    walk_lens,
                    walk_min_margins,
                    _walk_weak_idx,
                    _walk_hedge_toks,
                    walk_hit_eos,
                ) = bispec_filter_tree_walk(
                    top2_summary,
                    filter_verify_input.draft_token,
                    filter_verify_input.retrieve_next_token,
                    filter_verify_input.retrieve_next_sibling,
                    walk_caps_gpu,
                    self._eos_tokens_gpu,
                    num_eos=walk_num_eos,
                    tree_width=active_flt_w,
                    max_walk=step_max_walk,
                    out_bufs=walk_out_bufs,
                )

                walk_pkt_gpu = torch.cat(
                    (
                        walk_preds,
                        walk_lens.unsqueeze(1),
                        walk_hit_eos.unsqueeze(1),
                        walk_min_margins.view(torch.int32).unsqueeze(1),
                    ),
                    dim=1,
                )
                pkt_cols = step_max_walk + 3
                ev_walk_d2h: Optional[Any] = None
                step_lens_cpu: list[int] = []
                truncated_custom = False
                if use_host_stop_check:
                    walk_pkt_cpu = walk_pkt_gpu.cpu().tolist()
                    for i in range(bs):
                        row_pkt = walk_pkt_cpu[i]
                        raw_len = max(
                            1, min(step_max_walk, int(row_pkt[step_max_walk]))
                        )
                        hit_eos_i = bool(row_pkt[step_max_walk + 1])
                        step_margin = struct.unpack(
                            "=f", struct.pack("=i", int(row_pkt[step_max_walk + 2]))
                        )[0]
                        eff_len = raw_len
                        row_truncated = False
                        if stop_sets[i]:
                            for j in range(raw_len):
                                if int(row_pkt[j]) in stop_sets[i]:
                                    eff_len = j + 1
                                    hit_eos_i = True
                                    if eff_len < raw_len:
                                        truncated_custom = True
                                        row_truncated = True
                                    break
                        if row_truncated:
                            kept_n = walk_nodes[i, :eff_len].to(torch.int64)
                            step_margin = float(
                                top2_summary[i * active_flt_w + kept_n, 2].min().item()
                            )
                        carry_preds[i].extend(int(row_pkt[j]) for j in range(eff_len))
                        carry_segments[i].append((active_flt_w, eff_len))
                        if step_margin < min_margins[i]:
                            min_margins[i] = float(step_margin)
                        if hit_eos_i:
                            reached_stop[i] = True
                        step_lens_cpu.append(eff_len)
                    eff_walk_lens = (
                        torch.tensor(
                            step_lens_cpu, dtype=torch.int32, device=self.device
                        )
                        if truncated_custom
                        else walk_lens
                    )
                else:
                    if (
                        self._walk_pkt_pin is None
                        or self._walk_pkt_pin.shape[0] < bs
                        or self._walk_pkt_pin.shape[1] < pkt_cols
                    ):
                        self._walk_pkt_pin = torch.empty(
                            (max(16, bs), max(pkt_cols, wide_max_step_depth + 3)),
                            dtype=torch.int32,
                            pin_memory=use_cuda_events,
                        )
                    self._walk_pkt_pin[:bs, :pkt_cols].copy_(
                        walk_pkt_gpu, non_blocking=use_cuda_events
                    )
                    if use_cuda_events:
                        if self._ev_walk_d2h is None:
                            self._ev_walk_d2h = torch.cuda.Event()
                        self._ev_walk_d2h.record()
                        ev_walk_d2h = self._ev_walk_d2h
                    eff_walk_lens = walk_lens

                if (
                    self._ar_walk_gpu is None
                    or self._ar_walk_gpu.shape[1] < step_max_walk
                ):
                    self._ar_walk_gpu = torch.arange(
                        max(step_max_walk, wide_max_step_depth),
                        device=self.device,
                        dtype=torch.int32,
                    ).unsqueeze(0)
                base_off_all = self._base_off_by_w.get(active_flt_w)
                if base_off_all is None or base_off_all.shape[0] < bs:
                    base_off_all = (
                        torch.arange(max(16, bs), device=self.device, dtype=torch.int32)
                        * active_flt_w
                    ).unsqueeze(1)
                    self._base_off_by_w[active_flt_w] = base_off_all
                valid_m = self._ar_walk_gpu[
                    :, :step_max_walk
                ] < eff_walk_lens.unsqueeze(1)
                base_off = base_off_all[:bs]
                filter_accept_index = torch.where(valid_m, base_off + walk_nodes, -1)
                last_col = (eff_walk_lens - 1).clamp(min=0).to(torch.int64).unsqueeze(1)
                filter_bonus_tokens = walk_preds.gather(1, last_col).squeeze(1)

                use_compact_ext = (
                    self.compact_audit_draft_extend_runner is not None
                    and step_max_walk <= self.compact_audit_draft_extend_width
                    and active_flt_w <= self.compact_audit_draft_extend_width
                    and bs
                    <= max(
                        getattr(
                            self.compact_audit_draft_extend_runner, "capture_bs", (0,)
                        ),
                        default=0,
                    )
                )
                ext_w = (
                    self.compact_audit_draft_extend_width
                    if use_compact_ext
                    else active_flt_w
                )
                if use_compact_ext:
                    if (
                        self._filter_compacted_predict_compact is None
                        or self._filter_compacted_predict_compact.shape[0] < bs
                        or self._filter_compacted_predict_compact.shape[1] != ext_w
                    ):
                        self._filter_compacted_predict_compact = torch.zeros(
                            (max(16, bs), ext_w), dtype=torch.int32, device=self.device
                        )
                    comp_pred_2d = self._filter_compacted_predict_compact[:bs]
                else:
                    buf_w = self._filter_compacted_predict_by_w.get(active_flt_w)
                    if buf_w is None or buf_w.shape[0] < bs:
                        buf_w = torch.zeros(
                            (max(16, bs), active_flt_w),
                            dtype=torch.int32,
                            device=self.device,
                        )
                        self._filter_compacted_predict_by_w[active_flt_w] = buf_w
                    comp_pred_2d = buf_w[:bs]
                comp_pred_2d[:, :step_max_walk].copy_(
                    torch.where(valid_m, walk_preds, 0)
                )
                compacted_predict = comp_pred_2d.reshape(-1)

                move_accept_tokens_to_target_kvcache(
                    batch,
                    filter_accept_index,
                    eff_walk_lens - 1,
                    self.token_to_kv_pool_allocator,
                )
                if filter_out.logits_output.hidden_states is not None:
                    src_h_all = filter_out.logits_output.hidden_states[
                        : bs * active_flt_w
                    ]
                    if use_compact_ext:
                        h_dim = src_h_all.shape[-1]
                        if (
                            self._repack_hidden_compact_buf is None
                            or self._repack_hidden_compact_buf.shape[0] < bs
                            or self._repack_hidden_compact_buf.shape[1] != ext_w
                            or self._repack_hidden_compact_buf.shape[2] != h_dim
                            or self._repack_hidden_compact_buf.dtype != src_h_all.dtype
                        ):
                            self._repack_hidden_compact_buf = torch.zeros(
                                (max(16, bs), ext_w, h_dim),
                                dtype=src_h_all.dtype,
                                device=src_h_all.device,
                            )
                        safe_idx = (
                            filter_accept_index.to(torch.int64).clamp(min=0).reshape(-1)
                        )
                        dst_h_3d = self._repack_hidden_compact_buf[:bs]
                        dst_h_3d[:, :step_max_walk].copy_(
                            src_h_all[safe_idx].view(bs, step_max_walk, h_dim)
                        )
                        filter_out.logits_output.hidden_states = dst_h_3d.reshape(
                            bs * ext_w, h_dim
                        )
                    else:
                        filter_out.logits_output.hidden_states = (
                            _compact_accept_to_front(
                                src_h_all,
                                filter_accept_index,
                                bs,
                                num_draft_tokens=active_flt_w,
                            )
                        )

                tentative_new_seq_lens = batch.seq_lens + eff_walk_lens
                filter_step_result = GenerationBatchResult(
                    logits_output=filter_out.logits_output,
                    next_token_ids=compacted_predict,
                    speculative_num_draft_tokens=ext_w,
                    next_draft_input=EagleDraftInput(bonus_tokens=filter_bonus_tokens),
                    accept_lens=eff_walk_lens,
                    accept_index=filter_accept_index,
                    new_seq_lens=tentative_new_seq_lens,
                )
                with (
                    draft_scope(self.draft_parallel_layout),
                    spec_stage_span("draft_extend"),
                ):
                    if use_compact_ext:
                        saved_ocl_c = batch.out_cache_loc
                        try:
                            if (
                                active_flt_w > ext_w
                                and batch.out_cache_loc is not None
                                and batch.out_cache_loc.numel() >= bs * active_flt_w
                            ):
                                batch.out_cache_loc = (
                                    batch.out_cache_loc[: bs * active_flt_w]
                                    .view(bs, active_flt_w)[:, :ext_w]
                                    .contiguous()
                                    .view(-1)
                                )
                            self._draft_extend_for_audit_width(
                                batch,
                                filter_step_result,
                                audit_width=ext_w,
                                max_accept_len=step_max_walk,
                                iteration_ids=None,
                            )
                        finally:
                            batch.out_cache_loc = saved_ocl_c
                    elif active_flt_w != draft_w:
                        self._draft_extend_for_audit_width(
                            batch,
                            filter_step_result,
                            audit_width=active_flt_w,
                            max_accept_len=step_max_walk,
                            iteration_ids=None,
                        )
                    else:
                        self._draft_extend_for_decode(
                            batch,
                            filter_step_result,
                            iteration_ids=filter_verify_input.iteration_ids,
                        )

                if ev_round_start is not None:
                    ev_round_end = torch.cuda.Event(enable_timing=True)
                    ev_round_end.record()
                else:
                    ev_round_end = None

                if not use_host_stop_check:
                    if ev_walk_d2h is not None:
                        ev_walk_d2h.synchronize()
                    assert self._walk_pkt_pin is not None
                    walk_pkt_cpu = self._walk_pkt_pin[:bs, :pkt_cols].tolist()
                    for i in range(bs):
                        row_pkt = walk_pkt_cpu[i]
                        eff_len = max(
                            1, min(step_max_walk, int(row_pkt[step_max_walk]))
                        )
                        hit_eos_i = bool(row_pkt[step_max_walk + 1])
                        step_margin = struct.unpack(
                            "=f", struct.pack("=i", int(row_pkt[step_max_walk + 2]))
                        )[0]
                        carry_preds[i].extend(int(row_pkt[j]) for j in range(eff_len))
                        carry_segments[i].append((active_flt_w, eff_len))
                        if step_margin < min_margins[i]:
                            min_margins[i] = float(step_margin)
                        if hit_eos_i:
                            reached_stop[i] = True
                        step_lens_cpu.append(eff_len)

                if precomputed_mass is not None:
                    for i, req in enumerate(batch.reqs):
                        if _should_update_yield_from_walk(
                            reached_stop=reached_stop[i],
                            rem_after=rem_after[i],
                            walk_cap=walk_caps_list[i],
                            step_max_walk=step_max_walk,
                        ):
                            m_row = precomputed_mass[i]
                            pred_h = float(m_row[min(active_flt_w - 1, len(m_row) - 1)])
                            real_h = float(max(0, step_lens_cpu[i] - 1))
                            obs_y = (real_h + 0.25) / (pred_h + 0.25)
                            prev_y = float(getattr(req, "_bispec_yield_ema", 1.0))
                            req._bispec_yield_ema = 0.65 * prev_y + 0.35 * max(
                                0.20, min(1.15, obs_y)
                            )
                            req._bispec_yield_init = True

                batch.spec_info = filter_step_result.next_draft_input
                batch.seq_lens = tentative_new_seq_lens
                batch.seq_lens_cpu = batch.seq_lens_cpu + torch.tensor(
                    step_lens_cpu, dtype=batch.seq_lens_cpu.dtype
                )
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                batch.input_ids = None

                if ev_round_start is not None and ev_round_end is not None:
                    pending_cruise_rec = (
                        bs,
                        float(batch.seq_lens_sum) / max(1, bs),
                        active_flt_w,
                        ev_round_start,
                        ev_draft_end,
                        ev_filter_end,
                        ev_round_end,
                    )
                continue

            # Exact audit commit at selected optimal bucket W* = action.
            audit_width = int(action)
            batch.seq_lens = committed_seq_lens
            batch.seq_lens_cpu = committed_seq_lens_cpu
            batch.seq_lens_sum = committed_seq_lens_sum
            batch.max_seq_len_host = committed_max_seq_len_host
            batch.input_ids = None
            audit_draft_input = EagleDraftInput(bonus_tokens=committed_bonus_tokens)

            if max_carry == 0 and audit_width == draft_w:
                aud_parents = parent_list
                aud_ids = top_scores_index
                aud_tokens = draft_tokens
                audit_depth = self.speculative_num_steps
            elif (
                max_carry == 0
                and self.alt_filter_draft_width > 0
                and audit_width == self.alt_filter_draft_width
                and int(flt_ids.shape[1]) == audit_width - 1
            ):
                aud_parents = parent_list
                aud_ids = flt_ids
                aud_tokens = flt_tokens
                audit_depth = self.speculative_num_steps
            else:
                eff_rank = (
                    pool_rank
                    if pool_rank is not None
                    else pool_scores_topo.argsort(dim=1, descending=True, stable=True)
                )
                aud_parents, aud_ids, aud_tokens = self._prepend_carry_tree_fast(
                    parent_list,
                    pool_ids,
                    pool_tokens,
                    eff_rank,
                    carry_preds,
                    carry_lens,
                    audit_width=audit_width,
                    max_carry=max_carry,
                    use_cuda_events=use_cuda_events,
                )
                audit_depth = self.speculative_num_steps + max_carry

            # Tree-spliced partial in-request suffix continuations (never evicting high-mass neural nodes).
            n_spliced = 0
            if audit_width >= 8 and not all(reached_stop):
                tip_suffix_conts: list[list[int]] = []
                any_suf_cand = False
                for i, req in enumerate(batch.reqs):
                    c_len_i = carry_lens[i]
                    n_fresh_i = (audit_width - 1) - c_len_i
                    if (
                        reached_stop[i]
                        or n_fresh_i < 6
                        or rem_after[i] < 4
                        or suf_suppressed[i]
                        or len(req.output_ids) < 2
                        or getattr(req, "multimodal_inputs", None) is not None
                        or getattr(req, "image_inputs", None) is not None
                    ):
                        tip_suffix_conts.append([])
                        continue
                    max_c = min(8, rem_after[i] - 1)
                    if c_len_i == 0:
                        cont_s, mlen_s = self._lookup_fast_request_suffix(
                            req,
                            max_c,
                            min_match=4,
                            min_cont=3,
                            stop_token_ids=stop_sets[i],
                        )
                    else:
                        cont_s, mlen_s = _lookup_carry_suffix_fast(
                            req,
                            carry_preds[i],
                            max_c,
                            vocab_size=vocab_size,
                            min_match=4,
                            min_cont=3,
                            stop_token_ids=stop_sets[i],
                        )
                    if mlen_s >= 4 and len(cont_s) >= 3:
                        tip_suffix_conts.append(cont_s)
                        any_suf_cand = True
                    else:
                        tip_suffix_conts.append([])

                if any_suf_cand:
                    if max_carry == 0 and audit_width == draft_w:
                        aud_scores = draft_scores_topo
                    else:
                        k_out = audit_width - 1
                        num_f = int(pool_scores_topo.shape[1])
                        rank_sc = (
                            pool_rank
                            if pool_rank is not None
                            else pool_scores_topo.argsort(
                                dim=1, descending=True, stable=True
                            )
                        )
                        lens_t = torch.tensor(
                            carry_lens, device=self.device, dtype=torch.int64
                        )
                        col_t = torch.arange(
                            k_out, device=self.device, dtype=torch.int64
                        )
                        keep_c = k_out - lens_t
                        if k_out <= num_f:
                            cand_r = rank_sc[:, :k_out]
                        else:
                            pad_r = torch.full(
                                (bs, k_out - num_f),
                                num_f,
                                device=self.device,
                                dtype=rank_sc.dtype,
                            )
                            cand_r = torch.cat((rank_sc, pad_r), dim=1)
                        take_f = col_t[None, :] < keep_c[:, None]
                        sorted_k = torch.where(take_f, cand_r, num_f).sort(dim=1).values
                        is_stem = col_t[None, :] < lens_t[:, None]
                        f_pos = (col_t[None, :] - lens_t[:, None]).clamp_min(0)
                        g_idx = sorted_k.gather(1, f_pos).clamp_max(max(0, num_f - 1))
                        aud_scores = torch.where(
                            is_stem,
                            torch.ones(
                                (bs, k_out),
                                dtype=pool_scores_topo.dtype,
                                device=self.device,
                            ),
                            pool_scores_topo.gather(1, g_idx),
                        )
                    (
                        aud_parents,
                        aud_ids,
                        aud_tokens,
                        audit_depth,
                        n_spliced,
                    ) = splice_suffix_branches_into_tree(
                        aud_parents,
                        aud_ids,
                        aud_tokens,
                        aud_scores,
                        tip_suffix_conts,
                        carry_lens,
                        beam=self.topk,
                        width=audit_width,
                        base_depth=audit_depth,
                    )
                    if n_spliced > 0:
                        self._metric_suffix_spliced += n_spliced

            bucket_entry = self.audit_bucket_runners.get(audit_width)
            saved_attn = target_runner.attn_backend
            active_verify_attn = (
                bucket_entry.attn_backend if bucket_entry is not None else saved_attn
            )
            materialized_mode = _materialized_eagle_verify_mask_mode(
                active_verify_attn, self.tree_mask_mode
            )
            try:
                target_runner.attn_backend = _resolve_build_verify_attn_backend(
                    active_verify_attn,
                    bs=bs,
                    width=audit_width,
                    seq_lens_sum=committed_seq_lens_sum,
                    has_matched_bucket=(bucket_entry is not None),
                    base_draft_width=draft_w,
                )
                raw_vi = build_eagle_verify_input(
                    batch,
                    audit_draft_input,
                    aud_parents,
                    aud_ids,
                    aud_tokens,
                    None,
                    target_worker=self.target_worker,
                    topk=self.topk,
                    num_steps=audit_depth,
                    num_draft_tokens=audit_width,
                    tree_mask_mode=self.tree_mask_mode,
                    device=self.device,
                    skip_cache_loc=(
                        _is_mlu
                        and iteration_ids is not None
                        and rounds_run == 0
                        and audit_width == draft_w
                        and n_spliced == 0
                    ),
                )
            finally:
                target_runner.attn_backend = saved_attn

            verify_topk = max(2, self.topk) if bucket_entry is not None else self.topk
            verify_input = BiSpecVerifyInput(
                draft_token=raw_vi.draft_token,
                custom_mask=raw_vi.custom_mask,
                positions=raw_vi.positions,
                retrieve_index=raw_vi.retrieve_index,
                retrieve_next_token=raw_vi.retrieve_next_token,
                retrieve_next_sibling=raw_vi.retrieve_next_sibling,
                retrieve_cum_len=raw_vi.retrieve_cum_len,
                spec_steps=audit_depth,
                topk=verify_topk,
                draft_token_num=audit_width,
                capture_hidden_mode=raw_vi.capture_hidden_mode,
                seq_lens_sum=committed_seq_lens_sum,
                seq_lens_cpu=committed_seq_lens_cpu,
                draft_probs=None,
                prepared_mrope_positions=raw_vi.prepared_mrope_positions,
            )
            verify_input.bispec_max_accept_chain = min(audit_width, audit_depth + 1)
            verify_input.bispec_tree_topk = -1
            verify_input.bispec_mask_mode = materialized_mode
            if (
                rounds_run == 0
                and audit_width == draft_w
                and n_spliced == 0
                and iteration_ids is not None
            ):
                verify_input.iteration_ids = iteration_ids
                verify_input.prepared_out_cache_loc = iteration_ids.write_virtual
            else:
                verify_input.prepared_out_cache_loc = raw_vi.prepared_out_cache_loc

            self._metric_filter_rounds += rounds_run * bs
            self._metric_carry_proposed += sum(carry_lens)
            if rounds_run == 0:
                self._metric_direct_steps += bs
                self._metric_direct_width_sum += audit_width * bs

            non_terminal_flags = [
                (not reached_stop[i]) and (carry_lens[i] < initial_rem_budgets[i])
                for i in range(bs)
            ]
            direct_pred_hits: list[tuple[Any, float]] = []
            if precomputed_mass is not None:
                for i, req in enumerate(batch.reqs):
                    if (
                        carry_lens[i] == 0
                        and initial_rem_budgets[i] > wide_max_step_depth
                    ):
                        m_row = precomputed_mass[i]
                        pred_h = float(m_row[min(audit_width - 1, len(m_row) - 1)])
                        direct_pred_hits.append((req, pred_h))
                    else:
                        direct_pred_hits.append((None, 0.0))
            ev_round_end = (
                torch.cuda.Event(enable_timing=True)
                if ev_round_start is not None
                else None
            )
            pool_k_real = int(pool_ids.shape[1])
            proposed_real = [
                min(max(0, audit_width - 1), carry_lens[i] + pool_k_real)
                for i in range(bs)
            ]
            return self._run_gpu_verify_for_width(
                batch,
                verify_input,
                width=audit_width,
                proposed_per_req=proposed_real,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
                ev_step_start=ev_round_start,
                ev_draft_end=ev_draft_end,
                ev_step_end=ev_round_end,
                raw_pred=0.0,
                step_kind=_classify_greedy_tree_step_kind(
                    rounds_run=rounds_run,
                    observe_rule_latency=observe_rule_latency,
                ),
                carry_lens=carry_lens,
                non_terminal_flags=non_terminal_flags,
                direct_pred_hits=direct_pred_hits,
                observe_rule_latency=observe_rule_latency,
                mean_seq_len=committed_mean_seq_len,
                filter_rounds_run=rounds_run,
                cruise_trial_width=last_cruise_w,
                carry_segments=carry_segments,
            )

        raise RuntimeError("BiSpec lookahead cycle exited without committing an audit.")

    def cuda_graph_runners(self) -> list:
        runners = super().cuda_graph_runners()
        target_ids = {
            id(r) for r in self.target_worker.cuda_graph_runners() if r is not None
        }
        seen_ids = {id(r) for r in runners if r is not None} | target_ids
        extra_candidates = [
            self.filter_target_graph_runner,
            self.compact8_audit_draft_extend_runner,
            self.compact_audit_draft_extend_runner,
            self.wide_audit_draft_extend_runner,
            *(entry.graph_runner for entry in self.audit_bucket_runners.values()),
        ]
        if self.filter_alt_entry is not None:
            extra_candidates.append(self.filter_alt_entry.graph_runner)
        for cand in extra_candidates:
            if cand is not None and id(cand) not in seen_ids:
                runners.append(cand)
                seen_ids.add(id(cand))
        return runners

    def _active_tp_group(self):
        parallel = get_parallel()
        return (
            parallel.attn_tp_group if is_dp_attention_enabled() else parallel.tp_group
        )

    def _sync_tp_tensors(self, *tensors: torch.Tensor) -> None:
        tp_group = self._active_tp_group()
        if tp_group.world_size > 1:
            for tensor in tensors:
                tp_group.broadcast(tensor, src=0)

    def _zero_padded_filter_survival_rows(self, valid_rows: int, pad_rows: int) -> None:
        """Clear stale survival weights and exact-root flags in padded CUDA-graph rows."""
        buf_len = int(self._filter_node_weights.shape[0])
        lo = min(max(0, int(valid_rows)), buf_len)
        hi = min(max(lo, int(pad_rows)), buf_len)
        if hi > lo:
            self._filter_node_weights[lo:hi].zero_()
            self._filter_exact_mask[lo:hi].zero_()

    def _populate_filter_survival_weights(
        self,
        batch: ScheduleBatch,
        verify_input: EagleVerifyInput,
        *,
        draft_scores_topo: Optional[torch.Tensor] = None,
        mask_mode: Optional[TreeMaskMode] = None,
        pad_bs: Optional[int] = None,
    ) -> None:
        bs = len(batch.seq_lens)
        width = verify_input.draft_token_num
        num_valid = bs * width
        cap = min(num_valid, self._filter_node_weights.shape[0])
        if (
            draft_scores_topo is not None
            and verify_input.custom_mask is not None
            and draft_scores_topo.shape == (bs, max(0, width - 1))
        ):
            if self._ones_col_f32 is None or self._ones_col_f32.shape[0] < bs:
                self._ones_col_f32 = torch.ones(
                    (max(16, bs), 1), dtype=torch.float32, device=self.device
                )
            scores_f32 = (
                draft_scores_topo
                if (
                    draft_scores_topo.dtype == torch.float32
                    and draft_scores_topo.device == self._ones_col_f32.device
                )
                else draft_scores_topo.to(device=self.device, dtype=torch.float32)
            )
            nw_2d = torch.cat((self._ones_col_f32[:bs], scores_f32), dim=1)
            weights = compute_prefix_mass(
                verify_input.custom_mask,
                batch.seq_lens,
                nw_2d,
                tree_mask_mode=mask_mode,
            ).reshape(-1)
            self._filter_node_weights[:cap].copy_(weights[:cap])
            self._filter_exact_mask[:cap].zero_()
            self._filter_exact_mask[:cap:width].fill_(1)
            if pad_bs is not None and int(pad_bs) > bs:
                self._zero_padded_filter_survival_rows(num_valid, int(pad_bs) * width)
            return

        seq_base = (
            batch.seq_lens.to(torch.int64).unsqueeze(1).expand(bs, width).reshape(-1)
        )
        depths = (verify_input.positions[:num_valid] - seq_base).clamp(min=0)
        weights = torch.pow(0.80, depths.to(torch.float32))
        exact = (depths == 0).to(torch.int32)
        self._filter_node_weights[:cap].copy_(weights[:cap])
        self._filter_exact_mask[:cap].copy_(exact[:cap])
        if pad_bs is not None and int(pad_bs) > bs:
            self._zero_padded_filter_survival_rows(num_valid, int(pad_bs) * width)

    def _run_target_verify_forward(
        self,
        batch: ScheduleBatch,
        verify_input: EagleVerifyInput,
        *,
        is_filter_pass: bool,
        allow_cuda_graph: bool,
        spec_lmhead_mode: str = "",
        selected_graph_entry: Optional[AuditGraphEntry] = None,
        explicit_attn_backend: Optional[Any] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> tuple[GenerationBatchResult, ForwardBatch, bool]:
        target_model_runner = self.target_worker.model_runner
        fwd_stream = torch.get_device_module(self.device).current_stream()
        batch.spec_info = verify_input
        record_stream_for_v2_verify(batch, verify_input, fwd_stream)

        saved_attn = target_model_runner.attn_backend
        saved_graph = target_model_runner.decode_cuda_graph_runner
        width = int(verify_input.draft_token_num)
        if is_filter_pass:
            if selected_graph_entry is not None:
                target_model_runner.attn_backend = selected_graph_entry.attn_backend
                can_replay_filter = (
                    allow_cuda_graph
                    and selected_graph_entry.graph_runner is not None
                    and (self._spec_fp8_lmhead is None or spec_lmhead_mode == "greedy")
                )
                target_model_runner.decode_cuda_graph_runner = (
                    selected_graph_entry.graph_runner if can_replay_filter else None
                )
            else:
                if (
                    self.filter_target_attn_backend is not None
                    and width == self.filter_draft_width
                ):
                    target_model_runner.attn_backend = self.filter_target_attn_backend
                elif self.audit_target_attn_backend is not None:
                    target_model_runner.attn_backend = self.audit_target_attn_backend
                # Never replay a narrow filter pass through an audit CUDA graph, and
                # only replay the SpecFP8LMHead filter graph when width & mode match.
                can_replay_filter = (
                    allow_cuda_graph
                    and self.filter_target_graph_runner is not None
                    and width == self.filter_draft_width
                    and (self._spec_fp8_lmhead is None or spec_lmhead_mode == "greedy")
                )
                target_model_runner.decode_cuda_graph_runner = (
                    self.filter_target_graph_runner if can_replay_filter else None
                )
        elif selected_graph_entry is not None and allow_cuda_graph:
            target_model_runner.attn_backend = selected_graph_entry.attn_backend
            target_model_runner.decode_cuda_graph_runner = (
                selected_graph_entry.graph_runner
            )
        elif explicit_attn_backend is not None:
            target_model_runner.attn_backend = explicit_attn_backend
            target_model_runner.decode_cuda_graph_runner = None
        else:
            bucket_entry = (
                self.audit_bucket_runners.get(width) if allow_cuda_graph else None
            )
            if can_replay_audit_graph_entry(
                bucket_entry, verify_input, producer_mask_mode=self.tree_mask_mode
            ):
                assert bucket_entry is not None
                target_model_runner.attn_backend = bucket_entry.attn_backend
                target_model_runner.decode_cuda_graph_runner = bucket_entry.graph_runner
            elif (
                allow_cuda_graph
                and width == self.speculative_num_draft_tokens
                and can_replay_audit_graph_entry(
                    self.base_audit_graph_entry,
                    verify_input,
                    producer_mask_mode=self.tree_mask_mode,
                )
            ):
                target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = (
                    self.audit_target_graph_runner
                )
            else:
                if self.audit_target_attn_backend is not None:
                    target_model_runner.attn_backend = self.audit_target_attn_backend
                target_model_runner.decode_cuda_graph_runner = None

        saved_lmhead_mode = self._filter_context.spec_lmhead_mode
        saved_ftw = self._filter_context.filter_tree_width
        if is_filter_pass:
            self._filter_context.spec_lmhead_mode = spec_lmhead_mode
            self._filter_context.filter_tree_width = max(1, width)
        filter_ctx = (
            get_forward().scoped(
                bispec_filter_pass=True,
                bispec_filter_context=self._filter_context,
            )
            if is_filter_pass
            else contextlib.nullcontext()
        )
        try:
            with filter_ctx:
                with self.plan_stream_ctx:
                    if self.plan_stream is not None:
                        self.plan_stream.wait_stream(fwd_stream)
                    verify_forward_batch, can_run_cuda_graph = eagle_prepare_for_verify(
                        verify_input,
                        self.req_to_token_pool,
                        batch,
                        self.target_worker,
                    )
                record_stream_each((batch.input_ids, batch.out_cache_loc), fwd_stream)
                if self.plan_stream is not None:
                    fwd_stream.wait_stream(self.plan_stream)
                    target_model_runner.attn_backend.update_verify_buffers_to_fill_after_draft(
                        verify_input,
                        (
                            target_model_runner.decode_cuda_graph_runner.bs
                            if can_run_cuda_graph
                            else None
                        ),
                    )
                if is_filter_pass and can_run_cuda_graph:
                    cap_bs = int(target_model_runner.decode_cuda_graph_runner.bs)
                    valid_bs = len(batch.seq_lens)
                    if cap_bs > valid_bs:
                        self._zero_padded_filter_survival_rows(
                            valid_bs * width, cap_bs * width
                        )
                forward_out = self.target_worker.forward_batch_generation(
                    batch=None,
                    forward_batch=verify_forward_batch,
                    is_verify=True,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
        finally:
            self._filter_context.spec_lmhead_mode = saved_lmhead_mode
            self._filter_context.filter_tree_width = saved_ftw
            target_model_runner.attn_backend = saved_attn
            target_model_runner.decode_cuda_graph_runner = saved_graph

        return forward_out, verify_forward_batch, can_run_cuda_graph

    @staticmethod
    def _extract_connected_lookahead_subtree(
        *,
        full_toks_row: Sequence[int],
        full_rnt_row: Sequence[int],
        full_rns_row: Sequence[int],
        t_new: int,
        t_neural_cap: int,
        seq_tip: int,
        suffix_cont: Optional[Sequence[int]] = None,
    ) -> tuple[
        list[int],
        list[int],
        list[list[bool]],
        list[int],
        list[int],
    ]:
        """Extract connected top-scoring subtree and optionally graft a prefix-suffix branch."""
        full_width = len(full_toks_row)
        rnt_eff = [-1] * t_new
        rns_eff = [-1] * t_new
        toks_list: list[int] = []
        pos_list: list[int] = []
        qmask_rows: list[list[bool]] = []

        heap: list[tuple[int, int, int]] = [(0, -1, 0)]
        visited: set[int] = set()
        while heap and len(toks_list) < t_neural_cap:
            orig_idx, new_parent, depth = heapq.heappop(heap)
            if orig_idx in visited or orig_idx < 0 or orig_idx >= full_width:
                continue
            visited.add(orig_idx)
            new_idx = len(toks_list)
            toks_list.append(int(full_toks_row[orig_idx]))
            pos_list.append(seq_tip + depth)

            row_mask = (
                list(qmask_rows[new_parent]) if new_parent >= 0 else [False] * t_new
            )
            row_mask[new_idx] = True
            qmask_rows.append(row_mask)
            if new_parent >= 0:
                _append_tree_child(rnt_eff, rns_eff, new_parent, new_idx)

            child = int(full_rnt_row[orig_idx])
            steps = 0
            while 0 <= child < full_width and steps < full_width:
                if child not in visited:
                    heapq.heappush(heap, (child, new_idx, depth + 1))
                child = int(full_rns_row[child])
                steps += 1

        if suffix_cont and toks_list and len(toks_list) < t_new:
            cur_node = 0
            cur_depth = 0
            for s_tok_raw in suffix_cont:
                s_tok = int(s_tok_raw)
                found_child = -1
                ch = rnt_eff[cur_node]
                steps = 0
                while 0 <= ch < len(toks_list) and steps < len(toks_list):
                    if toks_list[ch] == s_tok:
                        found_child = ch
                        break
                    ch = rns_eff[ch]
                    steps += 1
                if found_child >= 0:
                    cur_node = found_child
                    cur_depth += 1
                    continue
                if len(toks_list) >= t_new:
                    break
                new_idx = len(toks_list)
                toks_list.append(s_tok)
                pos_list.append(seq_tip + cur_depth + 1)
                row_mask = list(qmask_rows[cur_node])
                row_mask[new_idx] = True
                qmask_rows.append(row_mask)
                _append_tree_child(rnt_eff, rns_eff, cur_node, new_idx)
                cur_node = new_idx
                cur_depth += 1

        # Backfill any reserved suffix slots left unused (e.g. overlapping suffix prefix)
        # with remaining connected neural candidates while deduplicating sibling edges.
        if suffix_cont:
            while heap and len(toks_list) < t_new:
                orig_idx, new_parent, depth = heapq.heappop(heap)
                if orig_idx in visited or orig_idx < 0 or orig_idx >= full_width:
                    continue
                visited.add(orig_idx)
                tok = int(full_toks_row[orig_idx])
                existing_idx = -1
                if new_parent >= 0:
                    ch = rnt_eff[new_parent]
                    steps = 0
                    while 0 <= ch < len(toks_list) and steps < len(toks_list):
                        if toks_list[ch] == tok:
                            existing_idx = ch
                            break
                        ch = rns_eff[ch]
                        steps += 1
                if existing_idx >= 0:
                    target_idx = existing_idx
                else:
                    target_idx = len(toks_list)
                    toks_list.append(tok)
                    pos_list.append(seq_tip + depth)
                    row_mask = (
                        list(qmask_rows[new_parent])
                        if new_parent >= 0
                        else [False] * t_new
                    )
                    row_mask[target_idx] = True
                    qmask_rows.append(row_mask)
                    if new_parent >= 0:
                        _append_tree_child(rnt_eff, rns_eff, new_parent, target_idx)

                child = int(full_rnt_row[orig_idx])
                steps = 0
                while 0 <= child < full_width and steps < full_width:
                    if child not in visited:
                        heapq.heappush(heap, (child, target_idx, depth + 1))
                    child = int(full_rns_row[child])
                    steps += 1

        actual_n = len(toks_list)
        if actual_n < t_new:
            pad_n = t_new - actual_n
            root_tok = toks_list[0] if toks_list else int(full_toks_row[0])
            for p_i in range(pad_n):
                idx_p = actual_n + p_i
                toks_list.append(root_tok)
                pos_list.append(seq_tip)
                row_mask = [False] * t_new
                row_mask[idx_p] = True
                qmask_rows.append(row_mask)

        return (
            toks_list,
            pos_list,
            qmask_rows,
            rnt_eff,
            rns_eff,
        )

    def _build_per_request_lookahead_subtrees(
        self,
        batch: ScheduleBatch,
        states: Sequence[RequestFilterState],
        hedge_flags: Sequence[bool],
        audit_width: int,
        *,
        zero_draft_audit: bool = False,
        suffix_continuations: Optional[Sequence[Optional[list[int]]]] = None,
        zero_draft_roots: Optional[Sequence[int]] = None,
        initial_rem_budgets: Optional[Sequence[int]] = None,
        stop_sets: Optional[Sequence[set[int]]] = None,
    ) -> tuple[
        list[list[int]],
        list[list[int]],
        list[list[list[bool]]],
        list[list[int]],
        list[list[int]],
    ]:
        bs = len(states)
        draft_width = self.speculative_num_draft_tokens

        if zero_draft_audit:
            if zero_draft_roots is not None:
                bonus_list = [int(x) for x in zero_draft_roots]
            else:
                bonus_list = [
                    int(s.carry_preds[-1]) if s.carry_preds else 0 for s in states
                ]
            lookahead_toks_cpu = [[tok] for tok in bonus_list]
            lookahead_rnt_cpu = [[-1] for _ in range(bs)]
            lookahead_rns_cpu = [[-1] for _ in range(bs)]
            pool_cap = 1
        else:
            target_runner = self.target_worker.model_runner
            saved_attn = target_runner.attn_backend
            try:
                if (
                    self.filter_target_attn_backend is not None
                    and self.filter_draft_width == self.speculative_num_draft_tokens
                ):
                    target_runner.attn_backend = self.filter_target_attn_backend
                with draft_scope(self.draft_parallel_layout), spec_stage_span("draft"):
                    lookahead_vi = self.draft(batch)
            finally:
                target_runner.attn_backend = saved_attn

            lookahead_toks_cpu = (
                lookahead_vi.draft_token.view(bs, draft_width).cpu().tolist()
            )
            lookahead_rnt_cpu = lookahead_vi.retrieve_next_token.cpu().tolist()
            lookahead_rns_cpu = lookahead_vi.retrieve_next_sibling.cpu().tolist()
            pool_cap = draft_width

        sub_tokens_list: list[list[int]] = []
        sub_positions_list: list[list[int]] = []
        sub_qmasks_list: list[list[list[bool]]] = []
        sub_rnt_list: list[list[int]] = []
        sub_rns_list: list[list[int]] = []

        for req_i, state in enumerate(states):
            k_f = len(state.carry_tokens)
            use_hedge = bool(hedge_flags[req_i] and state.is_greedy and k_f > 0)
            req_rem_after_weak = (
                int(initial_rem_budgets[req_i]) - (state.weakest_pos + 1)
                if (
                    initial_rem_budgets is not None and req_i < len(initial_rem_budgets)
                )
                else 2
            )
            req_stop = (
                stop_sets[req_i]
                if (stop_sets is not None and req_i < len(stop_sets))
                else ()
            )
            can_use_2tok_hedge = bool(
                use_hedge
                and state.hedge_next_token >= 0
                and req_rem_after_weak >= 2
                and state.hedge_next_token not in req_stop
                and (audit_width - k_f - 2) >= 1
                and (
                    zero_draft_audit
                    or (audit_width - k_f - 1) > pool_cap
                    or (audit_width - k_f - 2) >= 4
                )
            )
            h_slots = 2 if can_use_2tok_hedge else (1 if use_hedge else 0)
            t_new = audit_width - k_f - h_slots
            suf_cont = (
                suffix_continuations[req_i]
                if (suffix_continuations is not None and state.is_greedy)
                else None
            )
            if zero_draft_audit:
                t_neural_cap = 1
            elif suf_cont:
                reserve_suf = min(len(suf_cont), max(2, t_new // 3))
                t_neural_cap = max(1, min(pool_cap, t_new - reserve_suf))
            else:
                t_neural_cap = max(1, min(t_new, pool_cap))
            seq_tip = state.committed_seq_len + k_f

            if self.topk == 1 and not suf_cont and not zero_draft_audit:
                t_eff = max(1, min(t_new, pool_cap))
                toks_full = [int(x) for x in lookahead_toks_cpu[req_i][:t_eff]]
                pos_full = list(range(seq_tip, seq_tip + t_eff))
                qmask_full = [
                    [c <= r for c in range(t_new)]
                    if r < t_eff
                    else [c == r for c in range(t_new)]
                    for r in range(t_new)
                ]
                rnt_full = [j + 1 for j in range(t_eff - 1)] + [-1] * (
                    t_new - t_eff + 1
                )
                rns_full = [-1] * t_new
                if t_new > t_eff:
                    root_tok = toks_full[0]
                    toks_full.extend([root_tok] * (t_new - t_eff))
                    pos_full.extend([seq_tip] * (t_new - t_eff))
            else:
                (
                    toks_full,
                    pos_full,
                    qmask_full,
                    rnt_full,
                    rns_full,
                ) = self._extract_connected_lookahead_subtree(
                    full_toks_row=lookahead_toks_cpu[req_i],
                    full_rnt_row=lookahead_rnt_cpu[req_i],
                    full_rns_row=lookahead_rns_cpu[req_i],
                    t_new=t_new,
                    t_neural_cap=t_neural_cap,
                    seq_tip=seq_tip,
                    suffix_cont=suf_cont,
                )

            sub_tokens_list.append(toks_full)
            sub_positions_list.append(pos_full)
            sub_qmasks_list.append(qmask_full)
            sub_rnt_list.append(rnt_full)
            sub_rns_list.append(rns_full)

        return (
            sub_tokens_list,
            sub_positions_list,
            sub_qmasks_list,
            sub_rnt_list,
            sub_rns_list,
        )

    def _can_use_bispec_cycle(self, batch: ScheduleBatch) -> bool:
        if (
            self.draft_runner is None
            or batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
            or self.speculative_num_steps <= 0
            or len(batch.reqs) == 0
            or is_dp_attention_enabled()
        ):
            return False
        if batch.spec_info is not None and batch.spec_info.is_verify_input():
            return False
        spec = get_spec()
        if (
            spec.speculative_accept_threshold_single != 1.0
            or spec.speculative_accept_threshold_acc != 1.0
        ):
            return False
        facts = batch.sampling_info.facts
        if (
            batch.return_logprob
            or batch.has_grammar
            or getattr(facts, "edits_logits", False)
            or getattr(facts, "seeded", False)
            or facts.custom_logit_processor
            or facts.watermark
            or facts.logit_bias
            or batch.sampling_info.penalties is not None
            or batch.sampling_info.sampling_mask_batch_indices is not None
            or getattr(batch.sampling_info, "sampling_seeds", None) is not None
            or any(
                req.return_logprob
                or req.return_sampling_mask
                or req.grammar is not None
                or req.custom_logit_processor is not None
                or getattr(req.sampling_params, "sampling_seed", None) is not None
                for req in batch.reqs
            )
        ):
            return False
        return True

    def _run_filter_phase(
        self,
        batch: ScheduleBatch,
        states: list[RequestFilterState],
        *,
        initial_rem_budgets: list[int],
        stop_sets: list[set[int]],
        any_stochastic: bool,
        pp_proxy_tensors: Optional[PPProxyTensors],
        suffix_suppressed: Optional[Sequence[bool]] = None,
    ) -> tuple[int, bool, float, float]:
        """Execute narrow-view 1-byte filter iterations and accumulate tentative carries.

        Returns (rounds_run, use_zero_draft_audit, filter_phase_ms, total_draft_extend_ms).
        """
        bs = len(states)
        draft_width = self.speculative_num_draft_tokens
        max_step_depth = min(self.speculative_num_steps + 1, draft_width)
        target_runner = self.target_worker.model_runner
        tp_group = self._active_tp_group()
        is_rank0 = tp_group.rank_in_group == 0 if tp_group.world_size > 1 else True
        uniform_hf_eos = _batch_matches_global_eos(
            batch.reqs, stop_sets, self._hf_eos_set
        )
        use_host_stop_check = not uniform_hf_eos
        walk_num_eos = self._num_eos if uniform_hf_eos else 0

        filter_t0 = time.perf_counter()
        total_ext_ms = 0.0
        rounds_run = 0
        use_zero_draft_audit = False

        for _filter_step in range(self.max_filter_steps):
            rounds_run += 1
            batch.forward_mode = ForwardMode.DECODE
            batch.input_ids = None

            # Bind filter attention workspace around draft tree construction so draft's
            # verify_mask producer never overwrites audit_target_attn_backend.verify_mask.
            saved_attn = target_runner.attn_backend
            try:
                if (
                    self.filter_target_attn_backend is not None
                    and self.filter_draft_width == self.speculative_num_draft_tokens
                ):
                    target_runner.attn_backend = self.filter_target_attn_backend
                with draft_scope(self.draft_parallel_layout), spec_stage_span("draft"):
                    filter_verify_input: EagleVerifyInput = self.draft(batch)
            finally:
                target_runner.attn_backend = saved_attn

            self._populate_filter_survival_weights(batch, filter_verify_input)
            filter_lmhead_mode = (
                "greedy"
                if (not any_stochastic and self._spec_fp8_lmhead is not None)
                else ""
            )
            filter_out, _filter_fb, _ = self._run_target_verify_forward(
                batch,
                filter_verify_input,
                is_filter_pass=True,
                allow_cuda_graph=True,
                spec_lmhead_mode=filter_lmhead_mode,
                pp_proxy_tensors=pp_proxy_tensors,
            )

            filter_logits = filter_out.logits_output.next_token_logits[
                : bs * draft_width
            ]
            top2_summary = (
                filter_logits
                if filter_logits.shape[-1] == 4
                else bispec_top2_logits_summary(filter_logits, out_dtype=torch.float32)
            )
            walk_caps_list = [
                max(
                    1,
                    min(
                        max_step_depth,
                        max(
                            1,
                            carry_capacity_remaining(
                                max_audit_width=self.max_audit_width,
                                current_chain_len=len(states[i].carry_tokens),
                                hedge_slots=(
                                    1
                                    if (self.enable_hedge and states[i].is_greedy)
                                    else 0
                                ),
                            ),
                        ),
                        max(1, self.max_chain_tokens - len(states[i].carry_tokens)),
                        max(1, initial_rem_budgets[i] - len(states[i].carry_tokens)),
                    ),
                )
                for i in range(bs)
            ]

            step_accept_rows: list[list[int]] = []
            step_accept_lens_list: list[int] = []
            step_bonus_list: list[int] = []
            predict_updates_idx: list[int] = []
            predict_updates_val: list[int] = []

            if not any_stochastic:
                walk_caps_gpu = torch.tensor(
                    walk_caps_list, dtype=torch.int32, device=self.device
                )
                (
                    walk_nodes,
                    walk_tokens,
                    walk_preds,
                    walk_lens,
                    walk_min_margins,
                    walk_weak_idx,
                    walk_hedge_toks,
                    _walk_hit_eos,
                    walk_hedge_next,
                ) = bispec_filter_tree_walk(
                    top2_summary,
                    filter_verify_input.draft_token,
                    filter_verify_input.retrieve_next_token,
                    filter_verify_input.retrieve_next_sibling,
                    walk_caps_gpu,
                    self._eos_tokens_gpu,
                    num_eos=walk_num_eos,
                    tree_width=draft_width,
                    max_walk=max_step_depth,
                    return_hedge_next=True,
                )
                # Pack all greedy walk outputs into one single tiny D2H transfer.
                walk_packet_gpu = torch.cat(
                    (
                        walk_nodes,
                        walk_tokens,
                        walk_preds,
                        walk_lens.unsqueeze(1),
                        walk_weak_idx.unsqueeze(1),
                        walk_hedge_toks.unsqueeze(1),
                        walk_hedge_next.unsqueeze(1),
                        walk_min_margins.view(torch.int32).unsqueeze(1),
                    ),
                    dim=1,
                )
                walk_packet_cpu = walk_packet_gpu.cpu().tolist()
                summary_3d_cpu = (
                    top2_summary.view(bs, draft_width, 4).cpu().tolist()
                    if use_host_stop_check
                    else None
                )

                d1 = max_step_depth
                d2 = 2 * max_step_depth
                d3 = 3 * max_step_depth
                for i in range(bs):
                    state = states[i]
                    pkt = walk_packet_cpu[i]
                    raw_walk_len = max(1, int(pkt[d3]))
                    kept_nodes: list[int] = []
                    base_node = i * draft_width
                    chain_base = len(state.carry_tokens)
                    truncated_custom_stop = False

                    for step_j in range(raw_walk_len):
                        local_node = int(pkt[step_j])
                        tok_in = int(pkt[d1 + step_j])
                        pred_out = int(pkt[d2 + step_j])
                        state.carry_tokens.append(tok_in)
                        state.carry_preds.append(pred_out)
                        kept_nodes.append(base_node + local_node)
                        predict_updates_idx.append(base_node + local_node)
                        predict_updates_val.append(pred_out)

                        if summary_3d_cpu is not None:
                            node_margin = float(summary_3d_cpu[i][local_node][2])
                            if node_margin < state.min_margin:
                                state.min_margin = node_margin
                                state.weakest_pos = chain_base + step_j
                                h_tok, h_nxt = _sanitize_hedge_tokens(
                                    int(summary_3d_cpu[i][local_node][1]),
                                    -1,
                                    stop_sets[i],
                                )
                                state.hedge_token = h_tok
                                state.hedge_next_token = h_nxt

                        if pred_out in stop_sets[i]:
                            state.reached_stop = True
                            if step_j < raw_walk_len - 1:
                                truncated_custom_stop = True
                            break

                    if summary_3d_cpu is None and not truncated_custom_stop:
                        step_weak_loc = int(pkt[d3 + 1])
                        step_hedge_tok = int(pkt[d3 + 2])
                        step_hedge_nxt = int(pkt[d3 + 3])
                        step_margin = struct.unpack(
                            "=f", struct.pack("=i", int(pkt[d3 + 4]))
                        )[0]
                        if step_weak_loc >= 0 and step_margin < state.min_margin:
                            state.min_margin = float(step_margin)
                            state.weakest_pos = chain_base + step_weak_loc
                            h_tok, h_nxt = _sanitize_hedge_tokens(
                                step_hedge_tok, step_hedge_nxt, stop_sets[i]
                            )
                            state.hedge_token = h_tok
                            state.hedge_next_token = h_nxt

                    state.filter_rounds += 1
                    step_accept_lens_list.append(len(kept_nodes))
                    step_bonus_list.append(state.carry_preds[-1])
                    padded_row = kept_nodes + [-1] * (max_step_depth - len(kept_nodes))
                    step_accept_rows.append(padded_row)
            else:
                q_probs = _compute_target_sampling_probs(
                    filter_logits, batch.sampling_info, draft_width
                ).view(bs, draft_width, -1)
                draft_grid_cpu = (
                    filter_verify_input.draft_token.view(bs, draft_width).cpu().tolist()
                )
                rnt_cpu = filter_verify_input.retrieve_next_token.cpu().tolist()
                rns_cpu = filter_verify_input.retrieve_next_sibling.cpu().tolist()
                summary_3d_cpu = top2_summary.view(bs, draft_width, 4).cpu().tolist()

                # Sample up to draft_width nodes on GPU on rank 0 in one batched call,
                # then broadcast once across the attention-TP subgroup.
                if is_rank0:
                    flat_q = q_probs.reshape(bs * draft_width, -1)
                    sampled_grid = (
                        torch.multinomial(
                            flat_q, num_samples=1, generator=self._gpu_rng
                        )
                        .squeeze(-1)
                        .to(torch.int32)
                        .view(bs, draft_width)
                    )
                else:
                    sampled_grid = torch.zeros(
                        (bs, draft_width), dtype=torch.int32, device=self.device
                    )
                self._sync_tp_tensors(sampled_grid)
                sampled_grid_cpu = sampled_grid.cpu().tolist()

                prob_margins = _compute_stochastic_prob_margins(q_probs).cpu().tolist()

                for i in range(bs):
                    state = states[i]
                    step_cap = walk_caps_list[i]
                    cur_node = 0
                    kept_nodes = []
                    base_node = i * draft_width
                    while len(kept_nodes) < step_cap:
                        tok_in = int(draft_grid_cpu[i][cur_node])
                        pos_in_chain = len(state.carry_tokens)
                        if state.is_greedy:
                            chosen_tok = int(summary_3d_cpu[i][cur_node][0])
                            m_val = float(summary_3d_cpu[i][cur_node][2])
                            if m_val < state.min_margin:
                                state.min_margin = m_val
                                state.weakest_pos = pos_in_chain
                                h_tok, h_nxt = _sanitize_hedge_tokens(
                                    int(summary_3d_cpu[i][cur_node][1]),
                                    -1,
                                    stop_sets[i],
                                )
                                state.hedge_token = h_tok
                                state.hedge_next_token = h_nxt
                        else:
                            chosen_tok = int(sampled_grid_cpu[i][cur_node])
                            state.carry_proposal_probs.append(
                                q_probs[i, cur_node].detach().clone()
                            )
                            m_val = float(prob_margins[i][cur_node])
                            if m_val < state.min_margin:
                                state.min_margin = m_val
                                state.weakest_pos = pos_in_chain

                        state.carry_tokens.append(tok_in)
                        state.carry_preds.append(chosen_tok)
                        kept_nodes.append(base_node + cur_node)
                        predict_updates_idx.append(base_node + cur_node)
                        predict_updates_val.append(chosen_tok)

                        if chosen_tok in stop_sets[i]:
                            state.reached_stop = True
                            break

                        child = int(rnt_cpu[i][cur_node])
                        nxt = -1
                        sib_steps = 0
                        while 0 <= child < draft_width and sib_steps < draft_width:
                            if int(draft_grid_cpu[i][child]) == chosen_tok:
                                nxt = child
                                break
                            child = int(rns_cpu[i][child])
                            sib_steps += 1
                        if nxt == -1:
                            break
                        cur_node = nxt

                    state.filter_rounds += 1
                    step_accept_lens_list.append(len(kept_nodes))
                    step_bonus_list.append(state.carry_preds[-1])
                    padded_row = kept_nodes + [-1] * (max_step_depth - len(kept_nodes))
                    step_accept_rows.append(padded_row)

            elapsed_ms = (time.perf_counter() - filter_t0) * 1000.0
            rem_after_step = [
                max(0, initial_rem_budgets[i] - len(states[i].carry_tokens))
                for i in range(bs)
            ]
            need_audit, by_quorum = should_terminate_filtering(
                states,
                remaining_token_budgets=rem_after_step,
                max_filter_steps=self.max_filter_steps,
                max_chain_tokens=self.max_chain_tokens,
                margin_threshold=self.margin_threshold,
                quorum_ratio=self.quorum_ratio,
                max_audit_width=self.max_audit_width,
                enable_hedge=self.enable_hedge,
            )
            carry_buckets = resolve_carry_audit_buckets(
                self.active_audit_buckets,
                topk=self.topk,
                draft_width=self.speculative_num_draft_tokens,
                max_audit_width=self.max_audit_width,
            )
            all_have_carry = all(len(s.carry_tokens) > 0 for s in states)
            all_stopped = all(
                states[i].reached_stop or rem_after_step[i] <= 1 for i in range(bs)
            )
            suffix_extra_lens: Optional[list[int]] = None
            if (
                all_have_carry
                and (not all_stopped)
                and all(s.is_greedy for s in states)
            ):
                vocab_size = int(
                    self.target_worker.model_runner.model_config.vocab_size
                )
                suf_conts_chk, _ = _mine_coalesced_suffix_continuations(
                    batch.reqs,
                    states,
                    initial_rem_budgets,
                    max_audit_width=self.max_audit_width,
                    vocab_size=vocab_size,
                    all_greedy=True,
                    suffix_suppressed=suffix_suppressed,
                    stop_sets=stop_sets,
                )
                if any(c is not None for c in suf_conts_chk):
                    suffix_extra_lens = [
                        len(c) if c is not None else 0 for c in suf_conts_chk
                    ]
            next_walk_caps = [
                max(
                    0,
                    min(
                        max_step_depth,
                        carry_capacity_remaining(
                            max_audit_width=self.max_audit_width,
                            current_chain_len=len(states[i].carry_tokens),
                            hedge_slots=(
                                1 if (self.enable_hedge and states[i].is_greedy) else 0
                            ),
                        ),
                        self.max_chain_tokens - len(states[i].carry_tokens),
                        rem_after_step[i],
                    ),
                )
                for i in range(bs)
            ]
            if (
                not need_audit
                and self._online_controller.should_stop_cruising_for_throughput(
                    states,
                    elapsed_filter_ms=elapsed_ms,
                    buckets=carry_buckets,
                    enable_hedge=self.enable_hedge,
                    zero_draft_suffix_lens=suffix_extra_lens,
                    remaining_token_budgets=rem_after_step,
                    next_walk_caps=next_walk_caps,
                    stop_token_sets=stop_sets,
                )
            ):
                need_audit = True

            if need_audit and all_have_carry:
                if all_stopped or self._online_controller.should_use_zero_draft_audit(
                    states,
                    triggered_by_quorum=by_quorum,
                    elapsed_filter_ms=elapsed_ms,
                    buckets=carry_buckets,
                    enable_hedge=self.enable_hedge,
                    zero_draft_suffix_lens=suffix_extra_lens,
                    remaining_token_budgets=rem_after_step,
                    stop_token_sets=stop_sets,
                ):
                    # Zero-Draft Append-Root Audit: skip tentative KV compaction,
                    # last-round draft_extend, and audit draft generation completely.
                    use_zero_draft_audit = True
                    break

            ext_t0 = time.perf_counter()
            step_predict_flat = torch.zeros(
                (bs * draft_width,), dtype=torch.int32, device=self.device
            )
            if predict_updates_idx:
                idx_gpu = torch.tensor(
                    predict_updates_idx, dtype=torch.int64, device=self.device
                )
                val_gpu = torch.tensor(
                    predict_updates_val, dtype=torch.int32, device=self.device
                )
                step_predict_flat.index_copy_(0, idx_gpu, val_gpu)

            filter_accept_index = torch.tensor(
                step_accept_rows, dtype=torch.int32, device=self.device
            )
            filter_accept_lens = torch.tensor(
                step_accept_lens_list, dtype=torch.int32, device=self.device
            )
            filter_bonus_tokens = torch.tensor(
                step_bonus_list, dtype=torch.int32, device=self.device
            )

            # Skip identity KV relocation when filter drafts form a contiguous top-1 chain.
            if self.topk > 1:
                move_accept_tokens_to_target_kvcache(
                    batch,
                    filter_accept_index,
                    filter_accept_lens - 1,
                    self.token_to_kv_pool_allocator,
                )

            compacted_predict = _compact_accept_to_front(
                step_predict_flat,
                filter_accept_index,
                bs,
                num_draft_tokens=draft_width,
            )
            if filter_out.logits_output.hidden_states is not None:
                filter_out.logits_output.hidden_states = _compact_accept_to_front(
                    filter_out.logits_output.hidden_states,
                    filter_accept_index,
                    bs,
                    num_draft_tokens=draft_width,
                )

            tentative_new_seq_lens = batch.seq_lens + filter_accept_lens
            filter_step_result = GenerationBatchResult(
                logits_output=filter_out.logits_output,
                next_token_ids=compacted_predict,
                speculative_num_draft_tokens=draft_width,
                next_draft_input=EagleDraftInput(bonus_tokens=filter_bonus_tokens),
                accept_lens=filter_accept_lens,
                accept_index=filter_accept_index,
                new_seq_lens=tentative_new_seq_lens,
            )
            with (
                draft_scope(self.draft_parallel_layout),
                spec_stage_span("draft_extend"),
            ):
                self._draft_extend_for_decode(
                    batch,
                    filter_step_result,
                    iteration_ids=filter_verify_input.iteration_ids,
                )

            batch.spec_info = filter_step_result.next_draft_input
            batch.seq_lens = tentative_new_seq_lens
            batch.seq_lens_cpu = batch.seq_lens_cpu + torch.tensor(
                step_accept_lens_list, dtype=batch.seq_lens_cpu.dtype
            )
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            batch.input_ids = None
            total_ext_ms += (time.perf_counter() - ext_t0) * 1000.0

            if need_audit:
                break

        filter_total_ms = (time.perf_counter() - filter_t0) * 1000.0
        return rounds_run, use_zero_draft_audit, filter_total_ms, total_ext_ms

    def _build_audit_phase_layout(
        self,
        batch: ScheduleBatch,
        states: Sequence[RequestFilterState],
        *,
        committed_seq_lens: torch.Tensor,
        committed_seq_lens_cpu: torch.Tensor,
        committed_seq_lens_sum: int,
        initial_rem_budgets: Sequence[int],
        stop_sets: Optional[Sequence[set[int]]] = None,
        zero_draft_audit: bool = False,
        suffix_suppressed: Optional[Sequence[bool]] = None,
    ) -> tuple[Optional[CoalescedAuditLayout], EagleVerifyInput, bool, float, bool]:
        """Construct coalesced [carry | lookahead | hedge] layout and rewind batch to S."""
        bs = len(states)
        draft_width = self.speculative_num_draft_tokens
        has_carry = any(len(s.carry_tokens) > 0 for s in states)
        all_greedy = all(s.is_greedy for s in states)

        # Mine per-request online prefix suffix continuations (strictly within each
        # request's own prompt + committed/tentative history; zero cross-request state).
        zero_draft_roots: Optional[list[int]] = None
        vocab_size = int(self.target_worker.model_runner.model_config.vocab_size)
        suffix_continuations, suffix_match_lens = _mine_coalesced_suffix_continuations(
            batch.reqs,
            states,
            initial_rem_budgets,
            max_audit_width=self.max_audit_width,
            vocab_size=vocab_size,
            all_greedy=all_greedy,
            suffix_suppressed=suffix_suppressed,
            stop_sets=stop_sets,
        )

        # Fast Zero-Draft Suffix Audit when all greedy requests share a strong >=7-token match.
        if (
            not has_carry
            and all_greedy
            and all(
                suffix_match_lens[i] >= 7
                and suffix_continuations[i] is not None
                and len(suffix_continuations[i] or ()) >= 6
                and len(batch.reqs[i].output_ids) >= 1
                for i in range(bs)
            )
        ):
            zero_draft_audit = True
            zero_draft_roots = [int(req.output_ids[-1]) for req in batch.reqs]
            need_suf_w = max(1 + len(suffix_continuations[i] or ()) for i in range(bs))
            audit_width = self.max_audit_width
            for bk in self.active_audit_buckets:
                if bk >= need_suf_w and bk <= self.max_audit_width:
                    audit_width = int(bk)
                    break
            hedge_flags = [False] * bs
        elif not has_carry:
            min_rem = min(initial_rem_budgets, default=draft_width)
            audit_width = self._online_controller.select_direct_verify_width(
                batch_size=bs,
                min_rem_budget=min_rem,
                buckets=self.active_audit_buckets,
                allow_explore=all_greedy,
            )
            # Expand one bucket if a strong suffix match fits cleanly without exceeding draft_width.
            best_suf_mlen = max(suffix_match_lens, default=0)
            if best_suf_mlen >= 7:
                best_suf_len = max(
                    (len(c) for c in suffix_continuations if c is not None), default=0
                )
                target_w = min(draft_width, max(audit_width, 1 + best_suf_len + 4))
                for bk in self.active_audit_buckets:
                    if bk >= target_w and bk <= draft_width:
                        audit_width = int(bk)
                        break
            hedge_flags = [False] * bs
        else:
            prelim_hedges = [
                should_arm_hedge(
                    states[i],
                    enable_hedge=self.enable_hedge,
                    audit_capacity=self.max_audit_width,
                    max_new_tokens_remaining=initial_rem_budgets[i],
                    stop_token_ids=(
                        stop_sets[i]
                        if (stop_sets is not None and i < len(stop_sets))
                        else None
                    ),
                )
                for i in range(bs)
            ]
            prefer_la = 2 if zero_draft_audit else 12
            prefer_la_per_req: Optional[list[int]] = None
            if zero_draft_audit:
                suf_lens_layout = [
                    len(c) if c is not None else 0 for c in suffix_continuations
                ]
                _, prefer_la_per_req = zero_draft_prefer_lookahead_per_request(
                    states,
                    suffix_lens=suf_lens_layout,
                )
            audit_buckets_for_carry = resolve_carry_audit_buckets(
                self.active_audit_buckets,
                topk=self.topk,
                draft_width=draft_width,
                max_audit_width=self.max_audit_width,
            )
            audit_width = select_audit_bucket(
                states,
                hedge_flags=prelim_hedges,
                base_draft_tokens=draft_width,
                max_audit_width=self.max_audit_width,
                prefer_lookahead=prefer_la,
                prefer_lookahead_per_req=prefer_la_per_req,
                buckets=audit_buckets_for_carry,
            )
            hedge_flags = [
                should_arm_hedge(
                    states[i],
                    enable_hedge=self.enable_hedge,
                    audit_capacity=audit_width,
                    max_new_tokens_remaining=initial_rem_budgets[i],
                    stop_token_ids=(
                        stop_sets[i]
                        if (stop_sets is not None and i < len(stop_sets))
                        else None
                    ),
                )
                for i in range(bs)
            ]

        # Zero-Rebuild Direct GPU Fast-Path when 0-cruise selects full draft_width with no suffix graft.
        has_any_suffix = any(c is not None for c in suffix_continuations)
        if (
            not has_carry
            and not zero_draft_audit
            and not has_any_suffix
            and audit_width == draft_width
        ):
            draft_t0 = time.perf_counter()
            batch.forward_mode = ForwardMode.DECODE
            batch.input_ids = None
            with draft_scope(self.draft_parallel_layout), spec_stage_span("draft"):
                direct_vi = self.draft(batch)
            direct_vi.bispec_mask_mode = _materialized_eagle_verify_mask_mode(
                self.target_worker.model_runner.attn_backend, self.tree_mask_mode
            )
            audit_draft_ms = (time.perf_counter() - draft_t0) * 1000.0
            batch.seq_lens = committed_seq_lens
            batch.seq_lens_cpu = committed_seq_lens_cpu
            batch.seq_lens_sum = committed_seq_lens_sum
            batch.input_ids = None
            return None, direct_vi, (self.topk == 1), audit_draft_ms, zero_draft_audit

        draft_t0 = time.perf_counter()
        batch.forward_mode = ForwardMode.DECODE
        batch.input_ids = None
        (
            sub_tokens_list,
            sub_positions_list,
            sub_qmasks_list,
            sub_rnt_list,
            sub_rns_list,
        ) = self._build_per_request_lookahead_subtrees(
            batch,
            states,
            hedge_flags,
            audit_width,
            zero_draft_audit=zero_draft_audit,
            suffix_continuations=suffix_continuations if has_any_suffix else None,
            zero_draft_roots=zero_draft_roots,
            initial_rem_budgets=initial_rem_budgets,
            stop_sets=stop_sets,
        )
        audit_draft_ms = (
            0.0 if zero_draft_audit else (time.perf_counter() - draft_t0) * 1000.0
        )

        # Rewind batch prefix metadata back to exact committed S.
        batch.seq_lens = committed_seq_lens
        batch.seq_lens_cpu = committed_seq_lens_cpu
        batch.seq_lens_sum = committed_seq_lens_sum
        batch.input_ids = None

        bucket_entry = self.audit_bucket_runners.get(audit_width)
        has_custom_mask_bucket = (
            bucket_entry is not None and bucket_entry.allows_branching
        )
        active_audit_attn = (
            bucket_entry.attn_backend
            if bucket_entry is not None
            else self.audit_target_attn_backend
        )
        is_pure_chain_audit = (
            self.topk == 1 and not any(hedge_flags) and not has_any_suffix
        )
        mask_mode, reuse_mask_buf = resolve_audit_mask_mode_and_buffer(
            active_audit_attn,
            bs=bs,
            width=audit_width,
            base_draft_width=draft_width,
            is_irregular_tree=not is_pure_chain_audit,
            can_use_bucket_graph=has_custom_mask_bucket,
            fallback_tree_mask_mode=self.tree_mask_mode,
        )

        layout = build_coalesced_audit_layout(
            states,
            hedge_flags=hedge_flags,
            sub_tokens_list=sub_tokens_list,
            sub_positions_list=sub_positions_list,
            sub_qlen_masks_2d=sub_qmasks_list,
            sub_rnt_cpu_list=sub_rnt_list,
            sub_rns_cpu_list=sub_rns_list,
            audit_width=audit_width,
            spec_steps=self.speculative_num_steps,
            tree_mask_mode=mask_mode,
            device=self.device,
            tree_mask_buf=reuse_mask_buf,
        )

        audit_verify_input = BiSpecVerifyInput(
            draft_token=layout.draft_tokens,
            custom_mask=layout.custom_mask,
            positions=layout.positions,
            retrieve_index=layout.retrieve_index,
            retrieve_next_token=layout.retrieve_next_token,
            retrieve_next_sibling=layout.retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=max(2, self.topk) if has_custom_mask_bucket else self.topk,
            draft_token_num=audit_width,
            capture_hidden_mode=None,
            seq_lens_sum=committed_seq_lens_sum,
            seq_lens_cpu=committed_seq_lens_cpu,
        )
        audit_verify_input.bispec_max_accept_chain = layout.max_accept_chain
        audit_verify_input.bispec_tree_topk = (
            1 if (is_pure_chain_audit and not has_custom_mask_bucket) else -1
        )
        audit_verify_input.bispec_mask_mode = mask_mode
        return (
            layout,
            audit_verify_input,
            is_pure_chain_audit,
            audit_draft_ms,
            zero_draft_audit,
        )

    def _repack_batch_result_for_draft_extend(
        self,
        batch_result: GenerationBatchResult,
        *,
        bs: int,
        src_width: int,
        dst_width: int,
    ) -> GenerationBatchResult:
        copy_w = min(src_width, dst_width)
        src_toks = batch_result.next_token_ids[: bs * src_width].view(bs, src_width)
        max_w = max(dst_width, self.max_audit_width, self.speculative_num_draft_tokens)
        if (
            self._repack_toks_buf is None
            or self._repack_toks_buf.shape[0] < bs
            or self._repack_toks_buf.shape[1] < max_w
            or self._repack_toks_buf.dtype != src_toks.dtype
        ):
            self._repack_toks_buf = torch.zeros(
                (max(16, bs), max_w), dtype=src_toks.dtype, device=src_toks.device
            )
        dst_toks = self._repack_toks_buf[:bs, :dst_width]
        dst_toks[:, :copy_w].copy_(src_toks[:, :copy_w])

        src_logits_out = batch_result.logits_output
        if src_logits_out.hidden_states is not None:
            src_h = src_logits_out.hidden_states[: bs * src_width].view(
                bs, src_width, -1
            )
            h_dim = src_h.shape[-1]
            if (
                self._repack_hidden_buf is None
                or self._repack_hidden_buf.shape[0] < bs
                or self._repack_hidden_buf.shape[1] < max_w
                or self._repack_hidden_buf.shape[2] != h_dim
                or self._repack_hidden_buf.dtype != src_h.dtype
            ):
                self._repack_hidden_buf = torch.zeros(
                    (max(16, bs), max_w, h_dim), dtype=src_h.dtype, device=src_h.device
                )
            dst_h = self._repack_hidden_buf[:bs, :dst_width]
            dst_h[:, :copy_w].copy_(src_h[:, :copy_w])
            proxy_logits_out = dataclasses.replace(
                src_logits_out, hidden_states=dst_h.reshape(bs * dst_width, h_dim)
            )
        else:
            proxy_logits_out = src_logits_out

        return GenerationBatchResult(
            logits_output=proxy_logits_out,
            next_token_ids=dst_toks.reshape(-1),
            speculative_num_draft_tokens=dst_width,
            next_draft_input=batch_result.next_draft_input,
            accept_lens=batch_result.accept_lens,
            accept_index=batch_result.accept_index,
            new_seq_lens=batch_result.new_seq_lens,
        )

    def _draft_extend_for_audit_width(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        *,
        audit_width: int,
        max_accept_len: int,
        iteration_ids: Optional[Any] = None,
    ) -> None:
        bs = len(batch.seq_lens)
        draft_w = self.speculative_num_draft_tokens
        comp8_w = self.compact8_audit_draft_extend_width
        comp_w = self.compact_audit_draft_extend_width
        extend_result = batch_result
        extend_width = audit_width
        extend_graph = None
        extend_attn_override = None
        ext_iter_ids = iteration_ids

        if (
            self.compact8_audit_draft_extend_runner is not None
            and max_accept_len <= comp8_w
            and audit_width <= comp8_w
            and bs
            <= max(
                getattr(self.compact8_audit_draft_extend_runner, "capture_bs", (0,)),
                default=0,
            )
        ):
            extend_graph = self.compact8_audit_draft_extend_runner
            extend_attn_override = self.compact8_audit_draft_extend_attn_backend
            extend_width = comp8_w
            if audit_width != comp8_w:
                extend_result = self._repack_batch_result_for_draft_extend(
                    batch_result, bs=bs, src_width=audit_width, dst_width=comp8_w
                )
                ext_iter_ids = None
        elif (
            self.compact_audit_draft_extend_runner is not None
            and max_accept_len <= comp_w
            and audit_width <= comp_w
            and bs
            <= max(
                getattr(self.compact_audit_draft_extend_runner, "capture_bs", (0,)),
                default=0,
            )
        ):
            extend_graph = self.compact_audit_draft_extend_runner
            extend_attn_override = self.compact_audit_draft_extend_attn_backend
            extend_width = comp_w
            if audit_width != comp_w:
                extend_result = self._repack_batch_result_for_draft_extend(
                    batch_result, bs=bs, src_width=audit_width, dst_width=comp_w
                )
                ext_iter_ids = None
        elif (
            self.cuda_graph_runner_for_draft_extend is not None
            and max_accept_len <= draft_w
        ):
            extend_graph = self.cuda_graph_runner_for_draft_extend
            extend_width = draft_w
            if audit_width != draft_w:
                extend_result = self._repack_batch_result_for_draft_extend(
                    batch_result, bs=bs, src_width=audit_width, dst_width=draft_w
                )
                ext_iter_ids = None
        elif (
            self.wide_audit_draft_extend_runner is not None
            and max_accept_len <= self.max_audit_width
            and bs
            <= max(
                getattr(self.wide_audit_draft_extend_runner, "capture_bs", (0,)),
                default=0,
            )
        ):
            extend_graph = self.wide_audit_draft_extend_runner
            extend_attn_override = self.wide_audit_draft_extend_attn_backend
            extend_width = self.max_audit_width
            if audit_width != self.max_audit_width:
                extend_result = self._repack_batch_result_for_draft_extend(
                    batch_result,
                    bs=bs,
                    src_width=audit_width,
                    dst_width=self.max_audit_width,
                )
                ext_iter_ids = None

        saved_draft_attn = self.draft_runner.attn_backend
        saved_out_cache_loc = batch.out_cache_loc
        saved_max_seq_len_host = getattr(batch, "max_seq_len_host", None)
        try:
            if extend_width != audit_width and not batch.forward_mode.is_idle():
                if (
                    extend_width < audit_width
                    and batch.out_cache_loc is not None
                    and batch.out_cache_loc.numel() >= bs * audit_width
                ):
                    batch.out_cache_loc = (
                        batch.out_cache_loc[: bs * audit_width]
                        .view(bs, audit_width)[:, :extend_width]
                        .contiguous()
                        .view(-1)
                    )
                else:
                    from sglang.kernels.ops.speculative.cache_locs import (
                        assign_extend_cache_locs_uniform_func,
                    )

                    batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
                        req_pool_indices=batch.req_pool_indices,
                        req_to_token=self.req_to_token_pool.req_to_token,
                        start_offset=batch.seq_lens,
                        batch_size=bs,
                        draft_token_num=extend_width,
                        device=self.device,
                    )
                batch.max_seq_len_host = (
                    max((req.seqlen for req in batch.reqs), default=0) + extend_width
                )
            if extend_attn_override is not None:
                self.draft_runner.attn_backend = extend_attn_override
            draft_extend_for_decode(
                batch,
                extend_result,
                draft_runner=self.draft_runner,
                cuda_graph_runner_for_draft_extend=extend_graph,
                speculative_num_draft_tokens=extend_width,
                topk=self.topk,
                device=self.device,
                plan_stream=self.plan_stream,
                plan_stream_ctx=self.plan_stream_ctx,
                use_fused_draft_sample=self.use_fused_draft_sample,
                draft_runtime=self.draft_runtime,
                seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
                get_dsa_extend_topk_buf=self._get_dsa_extend_topk_buf,
                vocab_shard_draft=self.vocab_shard_draft,
                iteration_ids=ext_iter_ids,
            )
        finally:
            self.draft_runner.attn_backend = saved_draft_attn
            batch.out_cache_loc = saved_out_cache_loc
            batch.max_seq_len_host = saved_max_seq_len_host

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ):
        if not self._can_use_bispec_cycle(batch):
            self._last_audit_end_ev = None
            is_decode_fb = (
                batch.forward_mode is not None and batch.forward_mode.is_decode()
            )
            fallback_out = super().forward_batch_generation(
                batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors
            )
            if (
                fallback_out.accept_lens is not None
                and fallback_out.has_draft_proposals
                and fallback_out.num_draft_proposals_per_req is None
            ):
                fb_bs = len(batch.reqs)
                fb_width = int(
                    fallback_out.speculative_num_draft_tokens
                    or self.speculative_num_draft_tokens
                )
                fb_prop = max(0, fb_width - fallback_out.num_non_draft_tokens_per_req)
                fallback_out.num_draft_proposals_per_req = [fb_prop] * fb_bs
                if fallback_out.num_draft_proposals is None:
                    fallback_out.num_draft_proposals = fb_prop * fb_bs
            if is_decode_fb and fallback_out.accept_lens is not None:
                self._pending_step_events.append(
                    _StepTelemetryEvent(
                        step_kind="fallback",
                        batch_size=len(batch.reqs),
                        width=0,
                        observe_rule_latency=False,
                    )
                )
            return fallback_out

        self._drain_ready_step_telemetry()
        self._wait_for_fused_hicache_load(batch)
        self.activate_step_by_batch(batch.seq_lens.shape[0])
        if batch.spec_info is None:
            batch.spec_info = self._create_idle_draft_input()

        bs = len(batch.reqs)
        self._telemetry_step_ct += 1
        bs_step_ct = self._telemetry_step_ct_by_bs.get(bs, 0) + 1
        self._telemetry_step_ct_by_bs[bs] = bs_step_ct
        use_cuda_timing = str(self.device).startswith("cuda")
        sample_ev = use_cuda_timing and _should_record_bispec_step_timing(
            bs_step_ct, is_probe=False
        )
        ev_step_start = torch.cuda.Event(enable_timing=True) if sample_ev else None
        ev_step_end = torch.cuda.Event(enable_timing=True) if sample_ev else None
        if ev_step_start is not None:
            ev_step_start.record()

        greedy_flags = [bool(req.sampling_params.top_k == 1) for req in batch.reqs]
        any_stochastic = not all(greedy_flags)
        initial_rem_budgets = [
            max(1, int(req.sampling_params.max_new_tokens) - len(req.output_ids))
            for req in batch.reqs
        ]
        min_rem_budget = min(initial_rem_budgets, default=1)

        # Per-request Zero-Draft Prefix-Suffix Fast-Path with incrementally maintained
        # 3-gram indexing (O(L) prefix validation), per-request failed-4gram blacklisting,
        # tight narrow-bucket capping, and zero-cost piggyback fill on batched steps.
        # Evaluate cooldown eligibility BEFORE decrementing so cooldown N suppresses N cycles.
        stop_sets = [
            set() if req.sampling_params.ignore_eos else set(req.get_stop_token_ids())
            for req in batch.reqs
        ]
        suffix_suppressed = [_consume_suffix_cooldown(req) for req in batch.reqs]
        if self.max_filter_steps > 0 and not any_stochastic and min_rem_budget >= 7:
            sat_bs_suf = (
                self.topk > 1
                and self._online_controller.phi(
                    bs,
                    min(
                        self.speculative_num_steps + 1,
                        self.speculative_num_draft_tokens,
                    ),
                )
                >= 0.60
            )
            req_min_m = 8 if sat_bs_suf else 6
            req_min_c = 8 if sat_bs_suf else 6
            suffix_conts: list[list[int]] = []
            primary_flags: list[bool] = []
            matched_reqs = 0
            best_mlen = 0
            total_suf_toks = 0
            for i, req in enumerate(batch.reqs):
                max_c = min(self.max_audit_width - 1, initial_rem_budgets[i] - 1)
                if (
                    not suffix_suppressed[i]
                    and len(req.output_ids) >= 2
                    and max_c >= req_min_c
                ):
                    cont_chk, mlen_chk = self._lookup_fast_request_suffix(
                        req,
                        max_c,
                        min_match=req_min_m,
                        min_cont=req_min_c,
                        stop_token_ids=stop_sets[i],
                    )
                    if mlen_chk >= req_min_m and len(cont_chk) >= req_min_c:
                        if mlen_chk <= 6:
                            len_cap = 11
                        elif mlen_chk <= 9:
                            len_cap = 19
                        else:
                            len_cap = self.max_audit_width - 1
                        cap_c = min(len(cont_chk), max_c, len_cap)
                        trimmed_c = cont_chk[:cap_c]
                        suffix_conts.append(trimmed_c)
                        primary_flags.append(True)
                        matched_reqs += 1
                        best_mlen = max(best_mlen, mlen_chk)
                        total_suf_toks += len(trimmed_c)
                        continue
                suffix_conts.append([])
                primary_flags.append(False)
            should_run_suffix = (bs == 1 and matched_reqs == 1) or (
                bs >= 2
                and (
                    matched_reqs >= 2
                    or (
                        matched_reqs == 1
                        and best_mlen >= (10 if sat_bs_suf else 6)
                        and total_suf_toks
                        >= (max(14, 3 * bs + 2) if sat_bs_suf else max(8, 2 * bs + 1))
                    )
                )
            )
            if should_run_suffix:
                if bs >= 2 and matched_reqs < bs:
                    piggy_cap = max((len(c) for c in suffix_conts), default=0)
                    if piggy_cap >= 3:
                        for i, req in enumerate(batch.reqs):
                            if (
                                not suffix_conts[i]
                                and not suffix_suppressed[i]
                                and len(req.output_ids) >= 2
                            ):
                                p_max = min(piggy_cap, initial_rem_budgets[i] - 1)
                                if p_max >= 3:
                                    p_cont, p_mlen = self._lookup_fast_request_suffix(
                                        req,
                                        p_max,
                                        min_match=3,
                                        min_cont=3,
                                        stop_token_ids=stop_sets[i],
                                    )
                                    if p_mlen >= 3 and len(p_cont) >= 3:
                                        suffix_conts[i] = p_cont[:p_max]
                return self._run_zero_draft_suffix_gpu_step(
                    batch,
                    suffix_conts,
                    primary_flags=primary_flags,
                    on_publish=on_publish,
                    pp_proxy_tensors=pp_proxy_tensors,
                    ev_step_start=ev_step_start,
                    ev_step_end=ev_step_end,
                )

        # Route zero-filter batches through forced_direct BEFORE greedy-tree selection
        # so --speculative-bispec-max-filter-steps 0 executes configured EAGLE verification
        # directly instead of staying in uncalibrated W8 greedy-tree bootstrap.
        cycle_route = _select_bispec_cycle_route(
            max_filter_steps=self.max_filter_steps,
            any_stochastic=any_stochastic,
            topk=self.topk,
        )
        if cycle_route == "greedy_tree":
            uncal_bs1 = bs == 1 and (
                len(batch.reqs[0].output_ids) == 0
                or not getattr(batch.reqs[0], "_bispec_yield_init", False)
            )
            return self._run_greedy_lookahead_cycle(
                batch,
                initial_rem_budgets=initial_rem_budgets,
                stop_sets=stop_sets,
                force_direct=(min_rem_budget <= 4 or uncal_bs1),
                suffix_suppressed=suffix_suppressed,
                on_publish=on_publish,
                pp_proxy_tensors=pp_proxy_tensors,
            )

        # Non-greedy-tree paths (forced_direct, chain bypass, chain cruise, or stochastic
        # cycles) cannot form an adjacent scheduler-gap pair with a prior greedy-tree audit.
        self._last_audit_end_ev = None

        ctrl_probe_step = False
        forced_short_direct = False
        if cycle_route == "forced_direct":
            bypass_to_direct = True
            forced_short_direct = True
        elif not any_stochastic:
            if min_rem_budget <= 4:
                bypass_to_direct = True
                forced_short_direct = True
            else:
                bypass_to_direct = self._online_controller.should_bypass_filtering(
                    batch_size=bs,
                    min_rem_budget=min_rem_budget,
                    remaining_token_budgets=initial_rem_budgets,
                    buckets=resolve_carry_audit_buckets(
                        self.active_audit_buckets,
                        topk=self.topk,
                        draft_width=self.speculative_num_draft_tokens,
                        max_audit_width=self.max_audit_width,
                    ),
                    max_filter_steps=self.max_filter_steps,
                    max_chain_tokens=self.max_chain_tokens,
                )
                ctrl_probe_step = self._online_controller.last_decision_was_probe
            if not forced_short_direct:
                act_label = "direct" if bypass_to_direct else "cruise"
                act_key = (bs, act_label)
                act_ct = self._chain_action_step_ct_by_bs.get(act_key, 0) + 1
                self._chain_action_step_ct_by_bs[act_key] = act_ct
                if (
                    ev_step_start is None
                    and use_cuda_timing
                    and _should_record_bispec_step_timing(
                        act_ct, is_probe=ctrl_probe_step
                    )
                ):
                    ev_step_start = torch.cuda.Event(enable_timing=True)
                    ev_step_end = torch.cuda.Event(enable_timing=True)
                    ev_step_start.record()
        else:
            bypass_to_direct = False

        if bypass_to_direct:
            direct_out = super().forward_batch_generation(
                batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors
            )
            d_width = int(
                direct_out.speculative_num_draft_tokens
                or self.speculative_num_draft_tokens
            )
            if (
                direct_out.accept_lens is not None
                and direct_out.has_draft_proposals
                and direct_out.num_draft_proposals_per_req is None
            ):
                d_prop = max(0, d_width - direct_out.num_non_draft_tokens_per_req)
                direct_out.num_draft_proposals_per_req = [d_prop] * bs
                if direct_out.num_draft_proposals is None:
                    direct_out.num_draft_proposals = d_prop * bs
            _record_direct_chain_bypass_metrics(self, bs=bs, width=d_width)
            if ev_step_end is not None:
                ev_step_end.record()
            self._pending_step_events.append(
                _StepTelemetryEvent(
                    step_kind=_classify_direct_chain_bypass_step_kind(
                        forced_short_direct=forced_short_direct
                    ),
                    batch_size=bs,
                    width=d_width,
                    observe_rule_latency=False,
                    observe_direct_chain_tau=(not forced_short_direct),
                    ev_start=ev_step_start,
                    ev_end=ev_step_end,
                )
            )
            return direct_out

        committed_seq_lens = batch.seq_lens.clone()
        committed_seq_lens_cpu = (
            batch.seq_lens_cpu.clone()
            if batch.seq_lens_cpu is not None
            else committed_seq_lens.to("cpu")
        )
        # Keep batch.seq_lens_cpu populated across all tentative steps.
        batch.seq_lens_cpu = committed_seq_lens_cpu.clone()
        committed_seq_lens_list = [int(x) for x in committed_seq_lens_cpu.tolist()]
        committed_seq_lens_sum = int(sum(committed_seq_lens_list))
        batch.seq_lens_sum = committed_seq_lens_sum

        states = [
            RequestFilterState(
                committed_seq_len=committed_seq_lens_list[i],
                is_greedy=greedy_flags[i],
            )
            for i in range(bs)
        ]

        need_audit_now, _ = should_terminate_filtering(
            states,
            remaining_token_budgets=initial_rem_budgets,
            max_filter_steps=self.max_filter_steps,
            max_chain_tokens=self.max_chain_tokens,
            margin_threshold=self.margin_threshold,
            quorum_ratio=self.quorum_ratio,
            max_audit_width=self.max_audit_width,
            enable_hedge=self.enable_hedge,
        )
        if need_audit_now:
            rounds_run = 0
            use_zero_draft_audit = False
            filter_phase_ms = 0.0
            total_ext_ms = 0.0
        else:
            (
                rounds_run,
                use_zero_draft_audit,
                filter_phase_ms,
                total_ext_ms,
            ) = self._run_filter_phase(
                batch,
                states,
                initial_rem_budgets=initial_rem_budgets,
                stop_sets=stop_sets,
                any_stochastic=any_stochastic,
                pp_proxy_tensors=pp_proxy_tensors,
                suffix_suppressed=suffix_suppressed,
            )

        (
            layout,
            audit_verify_input,
            is_pure_chain_audit,
            audit_draft_ms,
            use_zero_draft_audit,
        ) = self._build_audit_phase_layout(
            batch,
            states,
            committed_seq_lens=committed_seq_lens,
            committed_seq_lens_cpu=committed_seq_lens_cpu,
            committed_seq_lens_sum=committed_seq_lens_sum,
            initial_rem_budgets=initial_rem_budgets,
            stop_sets=stop_sets,
            zero_draft_audit=use_zero_draft_audit,
            suffix_suppressed=suffix_suppressed,
        )
        audit_width = int(audit_verify_input.draft_token_num)
        self._metric_audit_width_hist[audit_width] = (
            self._metric_audit_width_hist.get(audit_width, 0) + bs
        )

        bucket_entry_audit = self.audit_bucket_runners.get(audit_width)
        selected_audit_entry, explicit_audit_attn = select_audit_verify_dispatch(
            audit_verify_input,
            width=audit_width,
            base_draft_width=self.speculative_num_draft_tokens,
            layout_is_none=(layout is None),
            is_pure_chain_audit=is_pure_chain_audit,
            producer_mask_mode=self.tree_mask_mode,
            bucket_entry=bucket_entry_audit,
            base_entry=self.base_audit_graph_entry,
            base_attn_backend=self.audit_target_attn_backend,
        )
        ev_audit_fwd0 = (
            torch.cuda.Event(enable_timing=True) if use_cuda_timing else None
        )
        ev_audit_fwd1 = (
            torch.cuda.Event(enable_timing=True) if use_cuda_timing else None
        )
        audit_t0 = time.perf_counter()
        if ev_audit_fwd0 is not None:
            ev_audit_fwd0.record()
        audit_out, audit_fb, can_run_audit_graph = self._run_target_verify_forward(
            batch,
            audit_verify_input,
            is_filter_pass=False,
            allow_cuda_graph=(selected_audit_entry is not None),
            selected_graph_entry=selected_audit_entry,
            explicit_attn_backend=explicit_audit_attn,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if ev_audit_fwd1 is not None:
            ev_audit_fwd1.record()

        audit_logits = audit_out.logits_output.next_token_logits[: bs * audit_width]
        greedy_preds_gpu = torch.argmax(audit_logits, dim=-1).view(bs, audit_width)
        target_probs_all = (
            _compute_target_sampling_probs(
                audit_logits, batch.sampling_info, audit_width
            ).view(bs, audit_width, -1)
            if any_stochastic
            else None
        )

        if layout is None:
            # Direct Zero-Rebuild path: combine tree topology + greedy argmax into 1 D2H packet.
            direct_packet_gpu = torch.cat(
                (
                    greedy_preds_gpu,
                    audit_verify_input.draft_token.view(bs, audit_width),
                    audit_verify_input.retrieve_next_token,
                    audit_verify_input.retrieve_next_sibling,
                ),
                dim=1,
            )
            direct_packet_cpu = direct_packet_gpu.cpu().tolist()
            audit_forward_ms = (time.perf_counter() - audit_t0) * 1000.0
            greedy_preds_cpu = [row[:audit_width] for row in direct_packet_cpu]
            draft_rows_cpu = [
                row[audit_width : 2 * audit_width] for row in direct_packet_cpu
            ]
            rnt_rows_cpu = [
                row[2 * audit_width : 3 * audit_width] for row in direct_packet_cpu
            ]
            rns_rows_cpu = [
                row[3 * audit_width : 4 * audit_width] for row in direct_packet_cpu
            ]
            max_accept_width = min(audit_width, self.speculative_num_steps + 1)
            hedge_positions = [-1] * bs
            chain_lens = [0] * bs
            proposed_draft_counts = [max(0, audit_width - 1)] * bs
        else:
            greedy_preds_cpu = greedy_preds_gpu.cpu().tolist()
            audit_forward_ms = (time.perf_counter() - audit_t0) * 1000.0
            draft_rows_cpu = (
                layout.draft_tokens_cpu
                if layout.draft_tokens_cpu
                else layout.draft_tokens.view(bs, audit_width).cpu().tolist()
            )
            rnt_rows_cpu = layout.retrieve_next_token_cpu
            rns_rows_cpu = layout.retrieve_next_sibling_cpu
            max_accept_width = layout.max_accept_chain
            hedge_positions = layout.hedge_positions
            chain_lens = layout.chain_lens
            proposed_draft_counts = layout.proposed_draft_counts

        tp_group = self._active_tp_group()
        is_rank0 = tp_group.rank_in_group == 0 if tp_group.world_size > 1 else True

        accept_index_rows: list[list[int]] = []
        local_accept_indices_rows: list[list[int]] = []
        accept_lens_list: list[int] = []
        carry_hits_list: list[int] = []
        bonus_tokens_list: list[int] = []
        compacted_predict_rows: list[list[int]] = []
        hedge_hit_flags_list: list[bool] = []
        hedge_hits_batch = 0
        need_kv_relocation = False

        for i in range(bs):
            if any_stochastic and not states[i].is_greedy and not is_rank0:
                # Rank > 0 receives rank 0's synchronized stochastic decision below.
                accept_index_rows.append([-1] * max_accept_width)
                local_accept_indices_rows.append([0])
                accept_lens_list.append(1)
                carry_hits_list.append(0)
                bonus_tokens_list.append(0)
                compacted_predict_rows.append([0] * audit_width)
                hedge_hit_flags_list.append(False)
                need_kv_relocation = True
                continue

            decision = resolve_request_audit_commit(
                states[i],
                draft_tokens_row=draft_rows_cpu[i],
                greedy_preds_row=greedy_preds_cpu[i],
                retrieve_next_token_row=rnt_rows_cpu[i],
                retrieve_next_sibling_row=rns_rows_cpu[i],
                hedge_pos=hedge_positions[i],
                max_new_tokens_remaining=initial_rem_budgets[i],
                stop_token_ids=stop_sets[i],
                target_probs_row=(
                    target_probs_all[i]
                    if (target_probs_all is not None and not states[i].is_greedy)
                    else None
                ),
                gpu_rng=self._gpu_rng,
            )
            hedge_hit_flags_list.append(bool(decision.hedge_hit))
            if decision.hedge_hit:
                hedge_hits_batch += 1
            if decision.accept_indices != list(range(len(decision.accept_indices))):
                need_kv_relocation = True
            local_accept_indices_rows.append(decision.accept_indices)
            base_offset = i * audit_width
            global_accept = [base_offset + idx for idx in decision.accept_indices]
            padded_accept = global_accept + [-1] * (
                max_accept_width - len(global_accept)
            )
            accept_index_rows.append(padded_accept)
            accept_lens_list.append(len(decision.accept_tokens))
            carry_hits_list.append(decision.original_carry_hits)
            bonus_tokens_list.append(decision.bonus_token)
            padded_tokens = decision.accept_tokens + [0] * (
                audit_width - len(decision.accept_tokens)
            )
            compacted_predict_rows.append(padded_tokens)

        accept_index = torch.tensor(
            accept_index_rows, dtype=torch.int32, device=self.device
        )
        accept_lens = torch.tensor(
            accept_lens_list, dtype=torch.int32, device=self.device
        )
        carry_hits_gpu = torch.tensor(
            carry_hits_list, dtype=torch.int32, device=self.device
        )
        bonus_tokens = torch.tensor(
            bonus_tokens_list, dtype=torch.int32, device=self.device
        )
        predict = torch.tensor(
            compacted_predict_rows, dtype=torch.int32, device=self.device
        ).reshape(-1)

        if any_stochastic:
            self._sync_tp_tensors(
                accept_index, accept_lens, carry_hits_gpu, bonus_tokens, predict
            )
            need_kv_relocation = not is_pure_chain_audit

        # Skip identity KV relocation when every request accepted a contiguous prefix.
        if need_kv_relocation:
            move_accept_tokens_to_target_kvcache(
                batch,
                accept_index,
                accept_lens - 1,
                self.token_to_kv_pool_allocator,
            )

        if audit_out.logits_output.hidden_states is not None:
            audit_out.logits_output.hidden_states = _compact_accept_to_front(
                audit_out.logits_output.hidden_states[: bs * audit_width],
                accept_index,
                bs,
                num_draft_tokens=audit_width,
            )

        _record_custom_audit_metrics(
            self,
            bs=bs,
            rounds_run=rounds_run,
            chain_lens=chain_lens,
            hedge_hits_batch=hedge_hits_batch,
            audit_width=audit_width,
        )

        new_seq_lens = committed_seq_lens + accept_lens
        batch_output = GenerationBatchResult(
            logits_output=audit_out.logits_output,
            next_token_ids=predict,
            can_run_cuda_graph=can_run_audit_graph,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            speculative_output_stride=audit_width,
            num_draft_proposals=sum(proposed_draft_counts),
            num_draft_proposals_per_req=proposed_draft_counts,
            next_draft_input=EagleDraftInput(bonus_tokens=bonus_tokens),
            accept_lens=accept_lens,
            accept_index=accept_index,
            new_seq_lens=new_seq_lens,
            routed_experts_output=audit_out.routed_experts_output,
            indexer_topk_output=audit_out.indexer_topk_output,
            kv_weight_version_record=audit_out.kv_weight_version_record,
            extra_keep_alive_refs=[audit_fb],
        )

        if on_publish is not None:
            on_publish(new_seq_lens)

        ext_aud_t0 = time.perf_counter()
        max_accept_len = (
            int(accept_lens.max().item())
            if any_stochastic
            else max(accept_lens_list, default=1)
        )
        with (
            draft_scope(self.draft_parallel_layout),
            spec_stage_span("draft_extend"),
        ):
            self._draft_extend_for_audit_width(
                batch,
                batch_output,
                audit_width=audit_width,
                max_accept_len=max_accept_len,
                iteration_ids=audit_verify_input.iteration_ids,
            )
        audit_ext_ms = (time.perf_counter() - ext_aud_t0) * 1000.0
        if rounds_run == 0 and not use_zero_draft_audit and not any_stochastic:
            self._online_controller.observe_direct_accept_indices(
                audit_width=audit_width,
                accept_indices_rows=local_accept_indices_rows,
                buckets=self.active_audit_buckets,
            )
        pure_target_fwd_ms: Optional[float] = None
        if ev_audit_fwd0 is not None and ev_audit_fwd1 is not None:
            try:
                pure_target_fwd_ms = float(ev_audit_fwd0.elapsed_time(ev_audit_fwd1))
            except RuntimeError:
                pure_target_fwd_ms = None
        self._online_controller.update(
            rounds_run=rounds_run,
            filter_phase_ms=_extract_pure_filter_phase_ms(
                filter_phase_ms, total_ext_ms
            ),
            tip_draft_ms=audit_draft_ms,
            audit_width=audit_width,
            audit_ms=audit_forward_ms + audit_ext_ms,
            carry_lens=chain_lens,
            accept_lens=(
                [int(x) for x in accept_lens.cpu().tolist()]
                if any_stochastic and not is_rank0
                else accept_lens_list
            ),
            carry_hits=(
                [int(x) for x in carry_hits_gpu.cpu().tolist()]
                if any_stochastic and not is_rank0
                else carry_hits_list
            ),
            hedge_hit_flags=hedge_hit_flags_list,
            used_zero_draft_audit=use_zero_draft_audit,
            batch_size=bs,
            audit_ext_ms=audit_ext_ms,
            is_stochastic=any_stochastic,
            pure_target_fwd_ms=pure_target_fwd_ms,
        )
        if ev_step_end is not None:
            ev_step_end.record()
        step_tag = _classify_chain_audit_step_kind(
            any_stochastic=any_stochastic,
            rounds_run=rounds_run,
            use_zero_draft_audit=use_zero_draft_audit,
        )
        self._pending_step_events.append(
            _StepTelemetryEvent(
                step_kind=step_tag,
                batch_size=bs,
                width=audit_width,
                observe_rule_latency=False,
                ev_start=ev_step_start,
                ev_end=ev_step_end,
            )
        )
        return batch_output
