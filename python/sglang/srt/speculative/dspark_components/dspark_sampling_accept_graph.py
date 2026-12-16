"""CUDA graphs of the verify-accept region of DSpark decode steps
(SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH / SGLANG_OPT_DSV41_FULL_VERIFY_SAMPLING_GRAPH).

The static verify graph folds only the plain greedy accept (DsparkVerifyEpilogue).
On non-greedy, mixed-greedy, top-k / top-p / min-p, logit-adjusted, grammar-constrained,
cap-accept, or compact steps, this module captures the entire verify-accept + commit
region per local batch bucket and replays it right after the target verify graph with
zero host synchronizations.

Supported modes inside captured CUDA graphs:
- Temperature-only all-sampled or mixed greedy+sampled (``BlockwiseRejection`` /
  ``AcceptSampling`` + ``AcceptGreedy`` + ``SelectMixedAccept``) and adjusted/grammar
  all-greedy (``AcceptGreedy``);
- ``"sparse_topk"`` truncated sampling (``1 <= top_k <= 256``, optional ``top_p``,
  optional mixed greedy) via ``SparseTopKRejection`` with fixed static ``max_top_k = 256``;
- ``"mixed_sparse"`` batches combining temperature-only and bounded top-k rows via
  ``BlockwiseRejection`` + ``SparseTopKRejection`` merged on device;
- ``"chain_renorm"`` general truncated sampling (``top_p`` with ``top_k == -1`` or
  ``top_k > 256``, or ``min_p``) via graph-safe FlashInfer ``top_p_renorm_probs`` /
  ``top_k_renorm_probs`` / ``min_p_renorm_prob`` with pre-warmed chain buffers;
- Constrained decoding (``has_grammar``) via a lazily-allocated persistent static
  ``vocab_mask_buf [max_bs * stride, ceil(vocab_size / 32)]`` masked in-place inside
  the graph;
- Under attention DP, static and cap-accept graphs use a prefix of the
  replayed target's buffers. Compact graphs use the live prefix of shared strided outputs.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Hashable, Sequence
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple, Optional

import msgspec
import torch
import triton

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    MAX_SPARSE_TOPK,
    BlockwiseRejection,
    RejectionNoise,
    SparseTopKRejection,
)
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    SelectMixedAccept,
)
from sglang.kernels.ops.speculative.reject_sampling import _split_scratch
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import _SAMPLING_EPS, TOP_K_ALL
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dflash_utils import (
    _DFLASH_CHAIN_VERIFY_BUFFERS,
    prewarm_chain_verify_buffers,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    _fast_mixed_verify_on,
    _independent_small_k_partition_enabled,
    _renorm_nondeterministic,
    accept_draft_tokens,
    build_block_accept,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.utils import is_hip
from sglang.srt.utils.device import is_pin_memory_available

_is_hip = is_hip()
if _is_hip:
    from sgl_kernel import apply_token_bitmask_inplace_cuda
else:
    from sglang.kernels.ops.grammar.bitmask_ops import (
        apply_token_bitmask_inplace_triton,
    )

logger = logging.getLogger(__name__)

_DEFAULT_LOCAL_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    48,
    64,
    96,
    128,
    256,
)


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """Static-tensor view of SamplingBatchInfo fields read inside the verify-accept graph."""

    temperatures: torch.Tensor
    top_ps: Optional[torch.Tensor] = None
    top_ks: Optional[torch.Tensor] = None
    min_ps: Optional[torch.Tensor] = None
    facts: SamplingFacts = SamplingFacts()
    sampling_seeds: None = None
    graph_safe_no_sync: bool = True


class GraphDraftInput(msgspec.Struct, frozen=True):
    max_top_k: Optional[int] = None
    uniform_top_k_value: Optional[int] = None


class GraphCutoffLayout(msgspec.Struct, frozen=True):
    verify_lens: torch.Tensor


def _apply_grammar_bitmask_inplace(logits: torch.Tensor, bitmask: torch.Tensor) -> None:
    """Apply a packed 32-bit token bitmask in-place without host syncs."""
    if inputs_on_cuda(logits):
        if _is_hip:
            apply_token_bitmask_inplace_cuda(logits, bitmask)
        else:
            apply_token_bitmask_inplace_triton(logits, bitmask)
        return
    rows, vocab_size = logits.shape
    mask_cols = bitmask.shape[1]
    shifts = torch.arange(32, dtype=torch.int32, device=bitmask.device)[None, None, :]
    disallowed = (((bitmask[:rows, :, None] >> shifts) & 1) == 0).reshape(
        rows, mask_cols * 32
    )[:, :vocab_size]
    logits.masked_fill_(disallowed, float("-inf"))


_MIXED_SPARSE_ROW_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
_MIXED_SPARSE_SMALL_K = 64


def _mixed_sparse_accept_graph_enabled() -> bool:
    return envs.SGLANG_OPT_DSV41_MIXED_SPARSE_ACCEPT_GRAPH.get()


def _info_max_top_k(sampling_info) -> Optional[int]:
    if sampling_info is None:
        return None
    facts = getattr(sampling_info, "facts", None)
    if facts is not None:
        return facts.max_top_k
    return getattr(sampling_info, "max_top_k", None)


def _extract_sparse_topk_reqs(reqs) -> tuple[list[int], int]:
    """Return ``(sparse_req_indices, max_sparse_k)`` purely on host (zero sync)."""
    if not reqs:
        return [], 0
    sparse_indices: list[int] = []
    max_k = 0
    for idx, req in enumerate(reqs):
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return [], 0
        k = int(sp.top_k)
        if (
            k in (0, 1)
            or float(sp.temperature) < _SAMPLING_EPS
            or getattr(sp, "is_greedy", False)
            or getattr(req, "is_greedy", False)
        ):
            continue
        finite_k = 1 < k < TOP_K_ALL
        min_p = float(getattr(sp, "min_p", 0.0)) > 0.0
        if finite_k and k <= MAX_SPARSE_TOPK and not min_p:
            sparse_indices.append(idx)
            if k > max_k:
                max_k = k
    return sparse_indices, max_k


def _select_mixed_sparse_cap(num_sparse: int, graph_bs: int) -> int:
    """Bucket ``num_sparse`` into coarse static capacities capped by ``graph_bs``."""
    cap = min(
        (b for b in _MIXED_SPARSE_ROW_BUCKETS if b >= num_sparse),
        default=graph_bs,
    )
    return min(cap, graph_bs)


def _select_mixed_sparse_k_bucket(max_sparse_k: int, vocab_size: int) -> int:
    """Bucket ``max_sparse_k`` into (64, 256) capped by ``vocab_size``."""
    raw = (
        _MIXED_SPARSE_SMALL_K
        if max_sparse_k <= _MIXED_SPARSE_SMALL_K
        else MAX_SPARSE_TOPK
    )
    return max(1, min(raw, vocab_size))


def _build_mixed_sparse_stage_indices(
    sparse_indices: Sequence[int], *, sparse_cap: int, graph_bs: int
) -> tuple[list[int], list[int]]:
    """Build ``(src_indices, dst_indices)`` of length ``sparse_cap``.

    Every ``src`` index lies in ``[0, bs)`` (safe read of live sparse rows).
    Every ``dst`` index is strictly distinct in ``[0, graph_bs + sparse_cap)``,
    with live sparse rows targeting their true slots in ``[0, bs)`` and padded
    slots targeting disjoint scratch slots ``[graph_bs, graph_bs + sparse_cap)``
    that are sliced away after ``index_copy_`` (zero CUDA write races).
    """
    m = len(sparse_indices)
    assert 0 < m <= sparse_cap <= graph_bs
    pad_src = int(sparse_indices[0])
    src = [int(i) for i in sparse_indices] + [pad_src] * (sparse_cap - m)
    dst = [int(i) for i in sparse_indices] + [
        graph_bs + k for k in range(sparse_cap - m)
    ]
    return src, dst


def _host_draft_input_from_reqs(
    reqs, *, vocab_size: int, sampling_info
) -> GraphDraftInput:
    """Derive ``GraphDraftInput(max_top_k, uniform_top_k_value)`` purely on host."""
    raw_ks: list[int] = []
    for req in reqs:
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return GraphDraftInput(max_top_k=_info_max_top_k(sampling_info))
        k = int(sp.top_k)
        is_g = (
            k in (0, 1)
            or float(sp.temperature) < _SAMPLING_EPS
            or getattr(sp, "is_greedy", False)
            or getattr(req, "is_greedy", False)
        )
        if is_g:
            raw_ks.append(1)
        elif k < 0 or k >= TOP_K_ALL:
            raw_ks.append(vocab_size)
        else:
            raw_ks.append(min(k, vocab_size))
    if not raw_ks:
        return GraphDraftInput(max_top_k=_info_max_top_k(sampling_info))
    max_k = max(max(raw_ks), 1)
    uniform_k = raw_ks[0] if raw_ks.count(raw_ks[0]) == len(raw_ks) else None
    return GraphDraftInput(max_top_k=max_k, uniform_top_k_value=uniform_k)


class VerifyTruncClasses(NamedTuple):
    greedy: int
    temp_only: int
    sparse_topk: int
    dense: int
    need_top_k: bool
    need_top_p: bool
    need_min_p: bool


def count_verify_trunc_classes(reqs) -> Optional[VerifyTruncClasses]:
    """Classify live scheduler requests from host sampling parameters only."""
    if not reqs:
        return None
    greedy = temp_only = sparse = dense = 0
    need_k = need_p = need_min = False
    for req in reqs:
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return None
        k = int(sp.top_k)
        if (
            k in (0, 1)
            or float(sp.temperature) < _SAMPLING_EPS
            or getattr(sp, "is_greedy", False)
            or getattr(req, "is_greedy", False)
        ):
            greedy += 1
            continue
        finite_k = 1 < k < TOP_K_ALL
        top_p = 0.0 < float(getattr(sp, "top_p", 1.0)) < 1.0
        min_p = float(getattr(sp, "min_p", 0.0)) > 0.0
        need_k |= finite_k
        need_p |= top_p
        need_min |= min_p
        if not (finite_k or top_p or min_p):
            temp_only += 1
        elif finite_k and k <= MAX_SPARSE_TOPK and not min_p:
            sparse += 1
        else:
            dense += 1
    return VerifyTruncClasses(
        greedy, temp_only, sparse, dense, need_k, need_p, need_min
    )


def should_use_sampling_accept_graph(
    trunc_mode: str,
    reqs,
    *,
    counts: Optional[VerifyTruncClasses] = None,
    eager_partition_ok: bool = True,
) -> bool:
    """Prefer the eager row partition when few live rows require dense renorm."""
    if (
        trunc_mode != "chain_renorm"
        or not eager_partition_ok
        or not reqs
        or not envs.SGLANG_OPT_DSV41_SELECTIVE_CHAIN_RENORM_GRAPH.get()
    ):
        return True
    if counts is None:
        counts = count_verify_trunc_classes(reqs)
    if counts is None:
        return True  # Incomplete host metadata: retain the batch-level route.
    if (
        counts.temp_only
        and counts.sparse_topk >= counts.temp_only
        and not (counts.greedy or counts.dense or counts.need_top_p)
        and not _independent_small_k_partition_enabled()
    ):
        # Eager must keep kth-pivot ties by gathering and renormalizing the
        # bounded-k rows. Reuse the dense graph when they occupy half the batch.
        return True
    threshold = envs.SGLANG_OPT_DSV41_CHAIN_RENORM_MIN_DENSE_FRAC.get()
    dense_rows = counts.dense + (
        0 if envs.SGLANG_OPT_DSV41_SPARSE_TOPK_VERIFY.get() else counts.sparse_topk
    )
    return dense_rows > 0 and dense_rows / len(reqs) >= threshold


def _resolve_non_greedy_trunc_flags(
    sampling_info, reqs=None, *, counts: Optional[VerifyTruncClasses] = None
) -> tuple[bool, bool, bool, bool]:
    """Pure-CPU check (zero device syncs) returning
    ``(ng_need_top_k, ng_need_top_p, ng_need_min_p, ng_all_within_sparse)``
    evaluated strictly over non-greedy requests.

    In SGLang's ``SamplingBatchInfo``, greedy requests carry ``top_k = 1``, which
    sets ``sampling_info.facts.need_top_k = True`` for the whole batch even when
    every non-greedy request is temperature-only (``top_k = -1``). Filtering out
    greedy rows keeps mixed ``greedy + temperature-only`` batches on the fast
    ``BlockwiseRejection + SelectMixedAccept`` path instead of ``chain_renorm``.
    """
    if sampling_info is None:
        return False, False, False, False
    facts = getattr(sampling_info, "facts", None)
    all_greedy = (
        facts.all_greedy
        if facts is not None
        else getattr(sampling_info, "is_all_greedy", False)
    )
    if all_greedy:
        return False, False, False, False

    info_max_k = _info_max_top_k(sampling_info)
    if counts is None:
        counts = count_verify_trunc_classes(
            reqs if reqs is not None else getattr(sampling_info, "reqs", None)
        )
    if counts is not None:
        return (
            counts.need_top_k,
            counts.need_top_p,
            counts.need_min_p,
            counts.sparse_topk > 0 and counts.temp_only == 0 and counts.dense == 0,
        )

    fallback_top_k = (
        bool(facts.need_top_k)
        if facts is not None
        else bool(getattr(sampling_info, "need_top_k_sampling", False))
    )
    fallback_top_p = (
        bool(facts.need_top_p)
        if facts is not None
        else bool(getattr(sampling_info, "need_top_p_sampling", False))
    )
    fallback_min_p = (
        bool(facts.need_min_p)
        if facts is not None
        else bool(getattr(sampling_info, "need_min_p_sampling", False))
    )

    top_ks = getattr(sampling_info, "top_ks", None)
    temps = getattr(sampling_info, "temperatures", None)
    top_ps = getattr(sampling_info, "top_ps", None)
    min_ps = getattr(sampling_info, "min_ps", None)
    if (
        isinstance(top_ks, torch.Tensor)
        and not top_ks.is_cuda
        and (temps is None or (isinstance(temps, torch.Tensor) and not temps.is_cuda))
    ):
        tk_list = top_ks.reshape(-1).tolist()
        t_list = (
            temps.reshape(-1).tolist()
            if isinstance(temps, torch.Tensor)
            else [1.0] * len(tk_list)
        )
        tp_list = (
            top_ps.reshape(-1).tolist()
            if isinstance(top_ps, torch.Tensor) and not top_ps.is_cuda
            else None
        )
        mp_list = (
            min_ps.reshape(-1).tolist()
            if isinstance(min_ps, torch.Tensor) and not min_ps.is_cuda
            else None
        )
        has_non_greedy = False
        ng_need_top_k = False
        ng_need_top_p = fallback_top_p
        ng_need_min_p = fallback_min_p
        if tp_list is not None:
            ng_need_top_p = False
        if mp_list is not None:
            ng_need_min_p = False
        ng_all_within_sparse = True
        for idx, (t_val, k_val) in enumerate(zip(t_list, tk_list)):
            raw_k = int(k_val)
            if float(t_val) <= 0.0 or float(t_val) < _SAMPLING_EPS or raw_k in (0, 1):
                continue
            has_non_greedy = True
            if 1 < raw_k < TOP_K_ALL:
                ng_need_top_k = True
            if not (1 <= raw_k <= MAX_SPARSE_TOPK) or raw_k >= TOP_K_ALL:
                ng_all_within_sparse = False
            if tp_list is not None and 0.0 < float(tp_list[idx]) < 1.0:
                ng_need_top_p = True
            if mp_list is not None and float(mp_list[idx]) > 0.0:
                ng_need_min_p = True
        if isinstance(info_max_k, int) and info_max_k > MAX_SPARSE_TOPK:
            ng_all_within_sparse = False
        return (
            ng_need_top_k,
            ng_need_top_p,
            ng_need_min_p,
            has_non_greedy and ng_all_within_sparse,
        )

    within_sparse = isinstance(info_max_k, int) and 1 <= info_max_k <= MAX_SPARSE_TOPK
    return fallback_top_k, fallback_top_p, fallback_min_p, within_sparse


def _all_non_greedy_within_sparse_topk(sampling_info, reqs) -> bool:
    """Pure-CPU check (zero device syncs) whether every non-greedy request has
    ``1 <= top_k <= MAX_SPARSE_TOPK``."""
    return _resolve_non_greedy_trunc_flags(sampling_info, reqs)[3]


def resolve_verify_trunc_mode(
    sampling_info,
    *,
    reqs=None,
    rejection_noise: Optional[RejectionNoise] = None,
    block_verification: bool = False,
) -> str:
    """Select ``"none"``, ``"sparse_topk"``, or ``"chain_renorm"`` purely on host."""
    return _trunc_mode_from_flags(
        *_resolve_non_greedy_trunc_flags(sampling_info, reqs),
        rejection_noise=rejection_noise,
        block_verification=block_verification,
    )


def _trunc_mode_from_flags(
    ng_need_top_k,
    ng_need_top_p,
    ng_need_min_p,
    ng_within_sparse,
    *,
    rejection_noise,
    block_verification,
) -> str:
    if not (ng_need_top_k or ng_need_top_p or ng_need_min_p):
        return "none"
    if (
        ng_need_top_k
        and not ng_need_min_p
        and rejection_noise is not None
        # The dense block graph retains all tokens tied at the kth pivot.
        # A bounded top-k shortlist cannot represent that support.
        and not block_verification
        and envs.SGLANG_OPT_DSV41_SPARSE_TOPK_VERIFY.get()
        and _renorm_nondeterministic()
        and ng_within_sparse
    ):
        return "sparse_topk"
    return "chain_renorm"


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
    is_all_greedy: bool = False,
    is_any_greedy: bool = False,
    trunc_mode: str = "none",
    need_top_k: bool = False,
    need_top_p: bool = False,
    need_min_p: bool = False,
    has_cutoff: bool = False,
    vocab_mask_buf: Optional[torch.Tensor] = None,
    arange_bs: Optional[torch.Tensor] = None,
    arange_rows: Optional[torch.Tensor] = None,
    mixed_sparse_idx_buf: Optional[torch.Tensor] = None,
    mixed_sparse_cap: int = 0,
    mixed_sparse_max_k: int = 0,
    mixed_sparse_graph_bs: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """The sampling/mixed/grammar accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    if vocab_mask_buf is not None:
        _apply_grammar_bitmask_inplace(io.logits, vocab_mask_buf[: bs * stride])

    params = draft_sampler.params
    t_temps_buf = getattr(params, "target_temperatures", None)
    target_temps = (
        t_temps_buf[:bs] if t_temps_buf is not None else params.temperatures[:bs]
    )
    draft_tokens = io.candidates[:, 1:]
    cutoff_verify_lens = verify_lens if has_cutoff else None

    if trunc_mode == "sparse_topk" and not is_all_greedy:
        vocab_size = int(io.logits.shape[-1])
        static_max_k = min(MAX_SPARSE_TOPK, vocab_size)
        req_idx = (
            arange_bs[:bs]
            if arange_bs is not None
            else torch.arange(bs, dtype=torch.int64, device=io.candidates.device)
        )
        row_idx = (
            arange_rows[: bs * stride]
            if arange_rows is not None
            else torch.arange(
                bs * stride, dtype=torch.int64, device=io.candidates.device
            )
        )
        clamped_top_ks = params.top_ks[:bs].clamp(1, static_max_k)
        sampled = SparseTopKRejection.execute(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_logits=(
                None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
            ),
            target_temperatures=target_temps,
            draft_temperatures=params.temperatures[:bs],
            top_ks=clamped_top_ks,
            top_ps=params.top_ps[:bs] if need_top_p else None,
            req_indices=req_idx,
            target_row_indices=row_idx,
            max_top_k=static_max_k,
            need_top_p=need_top_p,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
            identity_rows=True,
        )
        if is_any_greedy:
            greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(
                candidates=io.candidates,
                target_logits=io.logits,
                verify_num_draft_tokens=stride,
                cutoff_verify_lens=cutoff_verify_lens,
            )
            selected = SelectMixedAccept.execute(
                greedy_mask=params.greedy_mask[:bs],
                greedy_len=greedy_len,
                greedy_bonus=greedy_bonus,
                greedy_trim=greedy_trim,
                sampling_len=sampled[0],
                sampling_bonus=sampled[1],
                sampling_trim=sampled[2],
            )
            correct_len, bonus, cap_trim_lens = (
                selected.correct_len,
                selected.bonus,
                selected.cap_trim_lens,
            )
        else:
            correct_len, bonus, cap_trim_lens = sampled
    elif trunc_mode == "mixed_sparse" and not is_all_greedy:
        assert mixed_sparse_idx_buf is not None and mixed_sparse_cap > 0
        vocab_size = int(io.logits.shape[-1])
        static_max_k = max(1, min(int(mixed_sparse_max_k), MAX_SPARSE_TOPK, vocab_size))
        draft_logits = (
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        )
        safe_target_temps = target_temps.clamp_min(1e-6)
        safe_draft_temps = params.temperatures[:bs].clamp_min(1e-6)
        b_len, b_bonus, b_trim = BlockwiseRejection.execute(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_logits=draft_logits,
            target_temperatures=safe_target_temps,
            draft_temperatures=safe_draft_temps,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
        )
        sparse_src_idx = mixed_sparse_idx_buf[:mixed_sparse_cap]
        sparse_dst_idx = mixed_sparse_idx_buf[mixed_sparse_cap : 2 * mixed_sparse_cap]
        arange_stride = (
            arange_rows[:stride]
            if arange_rows is not None
            else torch.arange(stride, dtype=torch.int64, device=io.candidates.device)
        )
        sparse_row_idx = (sparse_src_idx[:, None] * stride + arange_stride).reshape(-1)
        clamped_top_ks = params.top_ks[:bs].clamp(1, static_max_k)
        s_len, s_bonus, s_trim = SparseTopKRejection.execute(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_logits=draft_logits,
            target_temperatures=safe_target_temps,
            draft_temperatures=safe_draft_temps,
            top_ks=clamped_top_ks,
            top_ps=params.top_ps[:bs] if need_top_p else None,
            req_indices=sparse_src_idx,
            target_row_indices=sparse_row_idx,
            max_top_k=static_max_k,
            need_top_p=need_top_p,
            noise=rejection_noise,
            cutoff_verify_lens=cutoff_verify_lens,
            identity_rows=False,
        )
        buf_rows = bs + mixed_sparse_cap
        assert mixed_sparse_cap <= bs, (
            f"mixed_sparse_cap ({mixed_sparse_cap}) must be <= "
            f"io.candidates.shape[0] ({bs})"
        )
        if mixed_sparse_graph_bs is not None:
            assert bs == mixed_sparse_graph_bs, (
                f"io.candidates.shape[0] ({bs}) != staged mixed_sparse_graph_bs "
                f"({mixed_sparse_graph_bs}); index_copy_ merge bounds would diverge"
            )
        assert sparse_dst_idx.numel() == mixed_sparse_cap
        device = io.candidates.device
        merged_len = torch.empty((buf_rows,), dtype=b_len.dtype, device=device)
        merged_bonus = torch.empty((buf_rows,), dtype=b_bonus.dtype, device=device)
        merged_trim = torch.empty((buf_rows,), dtype=b_trim.dtype, device=device)
        merged_len[:bs].copy_(b_len)
        merged_bonus[:bs].copy_(b_bonus)
        merged_trim[:bs].copy_(b_trim)
        merged_len.index_copy_(0, sparse_dst_idx, s_len.to(merged_len.dtype))
        merged_bonus.index_copy_(0, sparse_dst_idx, s_bonus.to(merged_bonus.dtype))
        merged_trim.index_copy_(0, sparse_dst_idx, s_trim.to(merged_trim.dtype))
        sampled = (merged_len[:bs], merged_bonus[:bs], merged_trim[:bs])
        if is_any_greedy:
            greedy_len, greedy_bonus, greedy_trim = AcceptGreedy.execute(
                candidates=io.candidates,
                target_logits=io.logits,
                verify_num_draft_tokens=stride,
                cutoff_verify_lens=cutoff_verify_lens,
            )
            selected = SelectMixedAccept.execute(
                greedy_mask=params.greedy_mask[:bs],
                greedy_len=greedy_len,
                greedy_bonus=greedy_bonus,
                greedy_trim=greedy_trim,
                sampling_len=sampled[0],
                sampling_bonus=sampled[1],
                sampling_trim=sampled[2],
            )
            correct_len, bonus, cap_trim_lens = (
                selected.correct_len,
                selected.bonus,
                selected.cap_trim_lens,
            )
        else:
            correct_len, bonus, cap_trim_lens = sampled
    else:
        draft_block = DraftBlockResult(
            draft_tokens=draft_tokens,
            corrected_logits=(
                None
                if (draft_sampler.greedy_draft or is_all_greedy)
                else draft_sampler.step_logits[:bs]
            ),
            greedy_mask=params.greedy_mask[:bs],
            temperatures=params.temperatures[:bs],
            greedy_draft=draft_sampler.greedy_draft,
            vocab_shard=(
                draft_sampler.markov_head.vocab_shard
                if getattr(draft_sampler, "sharded_accept", False)
                else None
            ),
            noise=(
                draft_sampler._noise
                if getattr(draft_sampler, "sharded_accept", False)
                else None
            ),
        )
        raw_top_ps = getattr(params, "top_ps", None)
        raw_top_ks = getattr(params, "top_ks", None)
        raw_min_ps = getattr(params, "min_ps", None)
        in_chain_renorm = trunc_mode == "chain_renorm"
        graph_info = GraphSamplingInfo(
            temperatures=target_temps.view(bs, 1),
            top_ps=None if raw_top_ps is None else raw_top_ps[:bs],
            top_ks=None if raw_top_ks is None else raw_top_ks[:bs],
            min_ps=None if raw_min_ps is None else raw_min_ps[:bs],
            facts=SamplingFacts(
                all_greedy=is_all_greedy,
                any_greedy=is_any_greedy,
                need_top_k=need_top_k and in_chain_renorm,
                need_top_p=need_top_p and in_chain_renorm,
                need_min_p=need_min_p and in_chain_renorm,
            ),
            graph_safe_no_sync=True,
        )
        cutoff_layout = (
            GraphCutoffLayout(verify_lens=verify_lens) if has_cutoff else None
        )
        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_block=draft_block,
            sampling_info=graph_info,
            draft_input=GraphDraftInput(),
            gamma=stride - 1,
            verify_num_draft_tokens=stride,
            cutoff_layout=cutoff_layout,
            block_verification=block_verification,
            rejection_noise=rejection_noise,
        )

    bonus_logits = io.logits
    if epilogue.simulated_num_correct_drafts is not None:
        bonus = epilogue.sim_bonus(io.logits, bs).to(bonus.dtype).view_as(bonus)
        bonus_logits = None
    sync_site = (
        SpecTpSyncSite.DSPARK_ACCEPT_GREEDY
        if (is_all_greedy and epilogue.simulated_num_correct_drafts is None)
        else SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
    )
    accept_lens = build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=sync_site,
        simulated_num_correct_drafts=epilogue.simulated_num_correct_drafts,
        target_logits=bonus_logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
        verify_lens=verify_lens,
        packed_out_gpu=getattr(epilogue, "packed_out_gpu", None),
    ).accept_lens
    if not gated:
        return None
    return torch.minimum(accept_lens, verify_lens.to(torch.int32)) * gate


def precomputed_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    correct_len_buf: torch.Tensor,
    bonus_buf: torch.Tensor,
    trim_buf: torch.Tensor,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
) -> Optional[torch.Tensor]:
    """Finalize precomputed ``(correct_len, bonus, cap_trim_lens)`` inside a
    captured post-accept epilogue CUDA graph."""
    bs, stride = io.candidates.shape
    draft_tokens = io.candidates[:, 1:]
    if tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE):
        correct_len = correct_len_buf[:bs].clone()
        bonus = bonus_buf[:bs].clone()
        cap_trim_lens = trim_buf[:bs].clone()
    else:
        correct_len = correct_len_buf[:bs]
        bonus = bonus_buf[:bs]
        cap_trim_lens = trim_buf[:bs]
    accept_lens = build_block_accept(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_num_correct_drafts=None,
        target_logits=None,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
        verify_lens=verify_lens,
        packed_out_gpu=getattr(epilogue, "packed_out_gpu", None),
    ).accept_lens
    if not gated:
        return None
    return torch.minimum(accept_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-(bucket, mode) CUDA graphs of the DSpark verify-accept region."""

    MAX_GRAPHS = 256

    def __init__(
        self,
        *,
        epilogue: DsparkVerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
        capture_bs: Optional[Sequence[int]] = None,
        attn_dp_size: int = 1,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._block_verification = block_verification
        self._rejection_noise = rejection_noise
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        self._arange_bs = torch.arange(
            epilogue.max_bs, dtype=torch.int64, device=device
        )
        self._arange_rows = torch.arange(
            epilogue.max_bs * epilogue.stride, dtype=torch.int64, device=device
        )
        tiers = set(_DEFAULT_LOCAL_BUCKETS)
        if capture_bs:
            tiers.update(int(b) for b in capture_bs if int(b) > 0)
        self._bucket_tiers: tuple[int, ...] = tuple(sorted(tiers))
        self._dp_use_group_bs = (
            attn_dp_size > 1 and envs.SGLANG_OPT_DSV41_DP_ACCEPT_USE_GROUP_BS.get()
        )
        self._chain_renorm_graph_max_bs_raw = os.environ.get(
            "SGLANG_OPT_DSV41_CHAIN_RENORM_GRAPH_MAX_BS"
        )
        self._chain_renorm_graph_max_bs = max(
            0,
            min(
                envs.SGLANG_OPT_DSV41_CHAIN_RENORM_GRAPH_MAX_BS.get(),
                epilogue.max_bs,
            ),
        )
        self._vocab_mask_buf: Optional[torch.Tensor] = None
        self._dirty_grammar_rows = 0
        self._mixed_sparse_idx_buf: Optional[torch.Tensor] = None
        self._staged_mixed_sparse_graph_bs: Optional[int] = None
        self._precomputed_correct_len_buf: Optional[torch.Tensor] = None
        self._precomputed_bonus_buf: Optional[torch.Tensor] = None
        self._precomputed_trim_buf: Optional[torch.Tensor] = None
        self._chain_buffers_prewarmed = False
        self._graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._warmed_up: set[Hashable] = set()
        self._failed_keys: set[Hashable] = set()
        self._warned_graph_cap_saturated = False
        self._pool = None
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self.disabled = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False
        self.last_graph_bs: Optional[int] = None
        self.last_trunc_mode: str = "none"

    def _can_shrink_to_local_bs(self) -> bool:
        """True when DsparkSamplingAcceptGraph executes no cross-rank collective."""
        tp_group = getattr(self._tp_sync, "_tp_group", None)
        if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
            return True
        if self._block_verification and getattr(
            self._resolve_draft_sampler(), "sharded_accept", False
        ):
            # The stats, residual masses and global winner have the same row count on every peer.
            return False
        return not self._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)

    def _select_target_bs(
        self, *, raw_bs: int, cap_bs: int, compact: bool = False
    ) -> int:
        if raw_bs >= cap_bs or not self._can_shrink_to_local_bs():
            return cap_bs
        if self._dp_use_group_bs:
            if compact:
                return raw_bs
            # Nearby ranks reuse the group's accept graph. For a lightly loaded
            # rank, use power-of-two prefixes of that same target's static IO.
            if cap_bs <= 2 * raw_bs:
                return cap_bs
            return 1 << (raw_bs - 1).bit_length()
        floor_bs = max(1, int(raw_bs))
        return min(
            (b for b in self._bucket_tiers if floor_bs <= b <= cap_bs),
            default=cap_bs,
        )

    def _resolve_chain_renorm_graph_max_bs(self) -> int:
        cur_raw = os.environ.get("SGLANG_OPT_DSV41_CHAIN_RENORM_GRAPH_MAX_BS")
        if cur_raw == self._chain_renorm_graph_max_bs_raw:
            return self._chain_renorm_graph_max_bs
        return max(
            0,
            min(
                envs.SGLANG_OPT_DSV41_CHAIN_RENORM_GRAPH_MAX_BS.get(),
                self._epilogue.max_bs,
            ),
        )

    @staticmethod
    def _prepare_dp_padding(io, draft_sampler, *, bs: int, is_all_greedy: bool) -> bool:
        """Initialize inactive rows before replay, outside the captured region.

        verify_lens gates the commits, but rejection can still gather a candidate
        or normalize logits on every row of the group bucket.
        """
        graph_bs, stride = io.candidates.shape
        if io.logits.shape[0] < graph_bs * stride:
            return False
        pad = slice(bs, graph_bs)
        if not is_all_greedy:
            params = draft_sampler.params
            # Draft params and step logits normally have max-bs backing. Fall
            # through to eager if a sampler supplies only its live prefix.
            neutral_params = (
                (params.temperatures, 1.0),
                (params.greedy_mask, False),
                (getattr(params, "target_temperatures", None), 1.0),
                (getattr(params, "top_ks", None), 1),
                (getattr(params, "top_ps", None), 1.0),
                (getattr(params, "min_ps", None), 0.0),
            )
            logits = None if draft_sampler.greedy_draft else draft_sampler.step_logits
            if any(t.shape[0] < graph_bs for t, _ in neutral_params if t is not None):
                return False
            if logits is not None:
                if logits.shape[0] < graph_bs:
                    return False
                logits[pad].zero_()
            for tensor, value in neutral_params:
                if tensor is not None:
                    tensor[pad].fill_(value)
            if graph_bs > bs:
                dev = io.candidates.device
                dev_idx = (
                    torch.cuda.current_device()
                    if (dev.type == "cuda" and dev.index is None)
                    else dev.index
                )
                widths = (stride, stride - 1) if stride > 1 else (stride,)
                for width in widths:
                    cached = _DFLASH_CHAIN_VERIFY_BUFFERS.get((dev_idx, int(width)))
                    if cached is None:
                        continue
                    predicts = cached.get("predicts")
                    if predicts is not None and predicts.shape[0] >= graph_bs * width:
                        predicts[bs * width : graph_bs * width].zero_()
        io.candidates[pad].zero_()
        io.logits[bs * stride : graph_bs * stride].zero_()
        return True

    def _stage_grammar_mask(
        self,
        grammar_vocab_mask: torch.Tensor,
        *,
        live_rows: int,
        graph_rows: int,
        vocab_size: int,
    ) -> Optional[torch.Tensor]:
        full_cols = (vocab_size + 31) // 32
        if (
            grammar_vocab_mask.dtype != torch.int32
            or grammar_vocab_mask.ndim != 2
            or grammar_vocab_mask.shape[0] < live_rows
            or grammar_vocab_mask.shape[1] > full_cols
        ):
            return None
        max_rows = self._epilogue.max_bs * self._epilogue.stride
        if self._vocab_mask_buf is None or self._vocab_mask_buf.shape != (
            max_rows,
            full_cols,
        ):
            self._vocab_mask_buf = torch.full(
                (max_rows, full_cols),
                -1,
                dtype=torch.int32,
                device=self._gate.device,
            )
            self._dirty_grammar_rows = 0
        mask_cols = int(grammar_vocab_mask.shape[1])
        self._vocab_mask_buf[:live_rows, :mask_cols].copy_(
            grammar_vocab_mask[:live_rows], non_blocking=True
        )
        if mask_cols < full_cols:
            self._vocab_mask_buf[:live_rows, mask_cols:].fill_(-1)
        clean_hi = min(max_rows, max(graph_rows, self._dirty_grammar_rows))
        if live_rows < clean_hi:
            self._vocab_mask_buf[live_rows:clean_hi].fill_(-1)
        self._dirty_grammar_rows = live_rows
        return self._vocab_mask_buf

    def _ensure_mixed_sparse_idx_buf(self) -> torch.Tensor:
        if self._mixed_sparse_idx_buf is None:
            self._mixed_sparse_idx_buf = torch.zeros(
                (2 * self._epilogue.max_bs,),
                dtype=torch.int64,
                device=self._gate.device,
            )
        return self._mixed_sparse_idx_buf

    def _stage_mixed_sparse_indices(
        self,
        sparse_indices: Sequence[int],
        *,
        sparse_cap: int,
        graph_bs: int,
    ) -> torch.Tensor:
        buf = self._ensure_mixed_sparse_idx_buf()
        src, dst = _build_mixed_sparse_stage_indices(
            sparse_indices, sparse_cap=sparse_cap, graph_bs=graph_bs
        )
        assert 2 * sparse_cap <= buf.numel()
        packed = src + dst
        dev = buf.device
        if dev.type == "cpu":
            buf[: 2 * sparse_cap].copy_(torch.tensor(packed, dtype=torch.int64))
        else:
            pin = is_pin_memory_available(dev)
            host = torch.tensor(packed, dtype=torch.int64, pin_memory=pin)
            buf[: 2 * sparse_cap].copy_(host, non_blocking=pin)
        self._staged_mixed_sparse_graph_bs = int(graph_bs)
        return buf

    def _ensure_precomputed_accept_bufs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._precomputed_correct_len_buf is None:
            dev = self._gate.device
            max_bs = self._epilogue.max_bs
            self._precomputed_correct_len_buf = torch.zeros(
                (max_bs,), dtype=torch.int32, device=dev
            )
            self._precomputed_bonus_buf = torch.zeros(
                (max_bs,), dtype=torch.int64, device=dev
            )
            self._precomputed_trim_buf = torch.zeros(
                (max_bs,), dtype=torch.int32, device=dev
            )
        return (
            self._precomputed_correct_len_buf,
            self._precomputed_bonus_buf,
            self._precomputed_trim_buf,
        )

    def _run_partitioned_epilogue(
        self,
        *,
        bs: int,
        graph_bs: int,
        replayed_bs: int,
        io: StaticVerifyIO,
        draft_sampler,
        sampling_info,
        reqs,
        counts: Optional[VerifyTruncClasses],
        is_any_greedy: bool,
        need_top_k: bool,
        need_top_p: bool,
        need_min_p: bool,
        grammar_vocab_mask: Optional[torch.Tensor],
        run_compact: bool,
        has_cutoff: bool,
        reuse_projected_kv: bool = False,
    ) -> Optional[BlockAccept]:
        """Run selective eager partitioned rejection on live rows only, then replay
        a captured post-accept epilogue CUDA graph (build_block_accept + packed_out
        + engram + future_relay + KV inject)."""
        tp_group = getattr(self._tp_sync, "_tp_group", None)
        if tp_group is not None and getattr(tp_group, "world_size", 0) > 1:
            return None
        epilogue = self._epilogue
        if (
            epilogue.simulated_num_correct_drafts is not None
            or self._rejection_noise is None
            or self._block_verification
            or reqs is None
            or len(reqs) != bs
            or getattr(draft_sampler, "sharded_accept", False)
        ):
            return None
        params = draft_sampler.params
        t_temps_buf = getattr(params, "target_temperatures", None)
        target_temps = t_temps_buf if t_temps_buf is not None else params.temperatures
        raw_top_ps = getattr(params, "top_ps", None)
        raw_top_ks = getattr(params, "top_ks", None)
        raw_min_ps = getattr(params, "min_ps", None)
        raw_greedy_mask = getattr(params, "greedy_mask", None)
        eager_is_any_greedy = bool(
            is_any_greedy or (counts is not None and counts.greedy > 0)
        )
        if (
            target_temps is None
            or target_temps.shape[0] < bs
            or params.temperatures is None
            or params.temperatures.shape[0] < bs
            or (
                eager_is_any_greedy
                and (raw_greedy_mask is None or raw_greedy_mask.shape[0] < bs)
            )
            or (need_top_k and (raw_top_ks is None or raw_top_ks.shape[0] < bs))
            or (need_top_p and (raw_top_ps is None or raw_top_ps.shape[0] < bs))
            or (need_min_p and (raw_min_ps is None or raw_min_ps.shape[0] < bs))
        ):
            return None

        vocab_size = int(io.logits.shape[-1])
        stride = epilogue.stride
        has_grammar = grammar_vocab_mask is not None
        vocab_mask_buf = None
        if has_grammar:
            vocab_mask_buf = self._stage_grammar_mask(
                grammar_vocab_mask,
                live_rows=bs * stride,
                graph_rows=bs * stride,
                vocab_size=vocab_size,
            )
            if vocab_mask_buf is None:
                return None

        cl_buf, bon_buf, trim_buf = self._ensure_precomputed_accept_bufs()
        engram_active = epilogue.engram_history() is not None
        key = (
            "partitioned_epilogue",
            graph_bs,
            run_compact,
            has_cutoff,
            engram_active,
            io.candidates.data_ptr(),
            io.hidden.data_ptr(),
            io.seq_lens.data_ptr(),
            io.req_pool_indices.data_ptr(),
            io.out_cache_loc.data_ptr(),
            io.positions.data_ptr(),
            cl_buf.data_ptr(),
            bon_buf.data_ptr(),
            trim_buf.data_ptr(),
        )
        if reuse_projected_kv:
            key = key + ("reuse_projected_kv", epilogue.projected_commit_kv_ptrs())
        if key in self._failed_keys:
            return None

        if has_grammar:
            assert vocab_mask_buf is not None
            _apply_grammar_bitmask_inplace(
                io.logits[: bs * stride], vocab_mask_buf[: bs * stride]
            )

        live_cands = io.candidates[:bs]
        live_logits = io.logits[: bs * stride]
        draft_block = DraftBlockResult(
            draft_tokens=live_cands[:, 1:],
            corrected_logits=(
                None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
            ),
            greedy_mask=None if raw_greedy_mask is None else raw_greedy_mask[:bs],
            temperatures=params.temperatures[:bs],
            greedy_draft=draft_sampler.greedy_draft,
        )
        eager_info = SimpleNamespace(
            temperatures=target_temps[:bs].clamp_min(1e-6).view(bs, 1),
            top_ps=None if raw_top_ps is None else raw_top_ps[:bs],
            top_ks=None if raw_top_ks is None else raw_top_ks[:bs],
            min_ps=None if raw_min_ps is None else raw_min_ps[:bs],
            facts=SamplingFacts(
                all_greedy=False,
                any_greedy=eager_is_any_greedy,
                need_top_k=need_top_k,
                need_top_p=need_top_p,
                need_min_p=need_min_p,
                max_top_k=_info_max_top_k(sampling_info),
            ),
            sampling_seeds=None,
            graph_safe_no_sync=False,
        )
        cutoff_layout = (
            GraphCutoffLayout(verify_lens=epilogue.verify_lens_buf[:bs])
            if has_cutoff
            else None
        )
        correct_len, bonus, cap_trim_lens = accept_draft_tokens(
            candidates=live_cands,
            target_logits=live_logits,
            draft_block=draft_block,
            sampling_info=eager_info,
            draft_input=_host_draft_input_from_reqs(
                reqs, vocab_size=vocab_size, sampling_info=sampling_info
            ),
            gamma=stride - 1,
            verify_num_draft_tokens=stride,
            cutoff_layout=cutoff_layout,
            block_verification=False,
            rejection_noise=self._rejection_noise,
            reqs=reqs,
        )
        cl_buf[:bs].copy_(correct_len.to(torch.int32))
        bon_buf[:bs].copy_(bonus.to(torch.int64))
        trim_buf[:bs].copy_(cap_trim_lens.to(torch.int32))
        if graph_bs > bs:
            cl_buf[bs:graph_bs].zero_()
            bon_buf[bs:graph_bs].zero_()
            trim_buf[bs:graph_bs].zero_()
            io.candidates[bs:graph_bs].zero_()

        accept_fn = partial(
            precomputed_accept_commit_lens,
            correct_len_buf=cl_buf,
            bonus_buf=bon_buf,
            trim_buf=trim_buf,
            epilogue=epilogue,
            tp_sync=self._tp_sync,
        )
        reuse_kwargs = {"reuse_projected_kv": True} if reuse_projected_kv else {}
        if run_compact:
            region = partial(
                epilogue.run_compact_region,
                io,
                accept=accept_fn,
                gate=self._gate,
                **reuse_kwargs,
            )
        else:
            region = partial(
                epilogue.run_static,
                io,
                accept=accept_fn,
                gate=self._gate,
                **reuse_kwargs,
            )
        self._run(key, region, vocab_size=vocab_size)
        self.committed_engram = engram_active
        self.last_graph_bs = graph_bs
        self.last_trunc_mode = "partitioned_epilogue"
        if replayed_bs > bs:
            epilogue.accept_lens_buf[bs : min(replayed_bs, epilogue.max_bs)].zero_()
        epilogue.note_packed_result(packed_bs=graph_bs)
        return epilogue.read_accept(bs)

    def run(
        self,
        *,
        bs: int,
        target_logits: torch.Tensor,
        replayed_graph_key=None,
        sampling_info=None,
        reqs=None,
        grammar_vocab_mask: Optional[torch.Tensor] = None,
        run_compact: bool = False,
        has_cutoff: Optional[bool] = None,
        candidates_2d: Optional[torch.Tensor] = None,
        trunc_mode: Optional[str] = None,
    ) -> Optional[BlockAccept]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every participating rank holds identically."""
        if self.disabled or bs <= 0 or target_logits is None:
            return None
        tp_group = getattr(self._tp_sync, "_tp_group", None)
        if (
            tp_group is not None
            and getattr(tp_group, "world_size", 1) > 1
            and self._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE)
        ):
            try:
                if get_parallel().attn_dp_enabled:
                    return None
            except Exception:
                pass
        draft_sampler = self._resolve_draft_sampler()
        facts = getattr(sampling_info, "facts", None)
        is_all_greedy = (
            bool(facts.all_greedy)
            if facts is not None
            else bool(
                sampling_info is not None
                and getattr(sampling_info, "is_all_greedy", False)
            )
        )
        is_any_greedy = bool(
            is_all_greedy
            or (
                bool(facts.any_greedy)
                if facts is not None
                else (
                    sampling_info is not None
                    and getattr(sampling_info, "is_any_greedy", False)
                )
            )
        )
        if draft_sampler is None or (
            not is_all_greedy
            and not draft_sampler.greedy_draft
            and draft_sampler.step_logits is None
        ):
            return None

        epilogue = self._epilogue
        if bs > epilogue.max_bs:
            return None

        matched_b: Optional[int] = None
        compact_captured_bs: Optional[int] = None
        if run_compact:
            verify_ids_buf = getattr(draft_sampler, "verify_ids", None)
            if (
                verify_ids_buf is not None
                and candidates_2d is not None
                and candidates_2d.data_ptr() == verify_ids_buf.data_ptr()
            ):
                cand_buf = verify_ids_buf
            elif candidates_2d is not None:
                cand_buf = epilogue.stage_compact_candidates(candidates_2d)
            elif epilogue.compact_candidates_buf is not None:
                cand_buf = epilogue.compact_candidates_buf
            else:
                return None
            compact_captured_bs = epilogue.compact_bs_by_key.get(replayed_graph_key)
            replayed_bs = int(
                compact_captured_bs
                if compact_captured_bs is not None
                else epilogue.max_bs
            )
            if replayed_bs < bs:
                replayed_bs = max(bs, int(cand_buf.shape[0]))
            graph_bs = self._select_target_bs(
                raw_bs=bs, cap_bs=min(epilogue.max_bs, replayed_bs), compact=True
            )
            io = epilogue.resolve_compact_io(
                target_bs=graph_bs, candidates_buf=cand_buf
            )
            if io is None:
                return None
            # A uniform verify-all layout covers the full block even when compact.
            has_cutoff = True if has_cutoff is None else has_cutoff
        else:
            has_cutoff = bool(has_cutoff)
            static_io_by_key = getattr(epilogue, "static_io_by_key", None)
            if (
                replayed_graph_key is not None
                and static_io_by_key
                and replayed_graph_key in static_io_by_key
            ):
                replayed_io = static_io_by_key[replayed_graph_key]
                replayed_bs = int(replayed_io.candidates.shape[0])
                if not bs <= replayed_bs <= epilogue.max_bs:
                    return None
                graph_bs = self._select_target_bs(raw_bs=bs, cap_bs=replayed_bs)
                io = replayed_io.slice_rows(graph_bs)
            else:
                if self._dp_use_group_bs:
                    # A shared logits prefix alone cannot identify the hidden/KV
                    # inputs of a static target bucket.
                    return None
                matched_b = min(
                    (
                        b
                        for b, cand_io in epilogue.static_io.items()
                        if b >= bs
                        and cand_io.logits.data_ptr() == target_logits.data_ptr()
                    ),
                    default=None,
                )
                if matched_b is None:
                    matched_b = min(
                        (b for b in epilogue.static_io if b >= bs), default=None
                    )
                if matched_b is None:
                    return None
                base_io = epilogue.static_io[matched_b]
                replayed_bs = int(base_io.candidates.shape[0])
                graph_bs = self._select_target_bs(raw_bs=bs, cap_bs=replayed_bs)
                io = base_io.slice_rows(graph_bs)

        # The replayed verify graph must be the one whose buffers were recorded.
        if target_logits.data_ptr() != io.logits.data_ptr():
            return None

        if reqs is None:
            reqs = getattr(sampling_info, "reqs", None)
        counts = None if is_all_greedy else count_verify_trunc_classes(reqs)
        flags = _resolve_non_greedy_trunc_flags(sampling_info, reqs, counts=counts)
        need_top_k, need_top_p, need_min_p, _ = flags
        resolved_trunc_mode = _trunc_mode_from_flags(
            *flags,
            rejection_noise=self._rejection_noise,
            block_verification=self._block_verification,
        )
        if trunc_mode is not None and trunc_mode != resolved_trunc_mode:
            # A forced sparse/mixed mode must never clamp a full-vocabulary live row.
            if trunc_mode in ("sparse_topk", "mixed_sparse", "partitioned_epilogue"):
                return None
            resolved_trunc_mode = trunc_mode
        mixed_sparse_indices: Optional[list[int]] = None
        mixed_sparse_cap = 0
        mixed_sparse_max_k = 0
        vocab_size = int(io.logits.shape[-1])
        # The mixed region clamps the small-k rows to their kth pivot, dropping
        # the ties a deterministic renorm must keep.
        mixed_sparse_opt_in = (
            _mixed_sparse_accept_graph_enabled() and _renorm_nondeterministic()
        )
        tp_group_local_only = not (
            (tp_g := getattr(self._tp_sync, "_tp_group", None)) is not None
            and getattr(tp_g, "world_size", 0) > 1
        )
        if (
            mixed_sparse_opt_in
            and tp_group_local_only
            and trunc_mode is None
            and resolved_trunc_mode == "chain_renorm"
            and not is_all_greedy
            and not getattr(draft_sampler, "sharded_accept", False)
            and self._rejection_noise is not None
            and not self._block_verification
            and envs.SGLANG_OPT_DSV41_SPARSE_TOPK_VERIFY.get()
            and counts is not None
            and reqs is not None
            and len(reqs) == bs
            and counts.dense == 0
            and not counts.need_min_p
            and counts.sparse_topk > 0
            and counts.temp_only > 0
        ):
            params = draft_sampler.params
            raw_top_ks = getattr(params, "top_ks", None)
            raw_top_ps = getattr(params, "top_ps", None)
            raw_greedy_mask = getattr(params, "greedy_mask", None)
            greedy_ok = (counts.greedy == 0 and not is_any_greedy) or (
                is_any_greedy
                and raw_greedy_mask is not None
                and raw_greedy_mask.shape[0] >= graph_bs
            )
            if (
                greedy_ok
                and raw_top_ks is not None
                and raw_top_ks.shape[0] >= graph_bs
                and (
                    not need_top_p
                    or (raw_top_ps is not None and raw_top_ps.shape[0] >= graph_bs)
                )
            ):
                s_idx, s_max_k = _extract_sparse_topk_reqs(reqs)
                if len(s_idx) == counts.sparse_topk and s_max_k > 0:
                    resolved_trunc_mode = "mixed_sparse"
                    mixed_sparse_indices = s_idx
                    mixed_sparse_cap = _select_mixed_sparse_cap(len(s_idx), graph_bs)
                    mixed_sparse_max_k = _select_mixed_sparse_k_bucket(
                        s_max_k, vocab_size
                    )
        if resolved_trunc_mode != "none":
            if getattr(draft_sampler, "sharded_accept", False):
                return None
            params = draft_sampler.params
            if (
                (
                    (
                        need_top_k
                        or resolved_trunc_mode in ("sparse_topk", "mixed_sparse")
                    )
                    and getattr(params, "top_ks", None) is None
                )
                or (need_top_p and getattr(params, "top_ps", None) is None)
                or (need_min_p and getattr(params, "min_ps", None) is None)
            ):
                return None
        if resolved_trunc_mode == "chain_renorm":
            chain_max_bs = self._resolve_chain_renorm_graph_max_bs()
            if (
                self._dp_use_group_bs
                and bs <= chain_max_bs < graph_bs
                and self._can_shrink_to_local_bs()
            ):
                # Only padding exceeds the chain limit. Keep the replayed
                # target's pointers and stage exactly the prefix we will run.
                graph_bs = chain_max_bs
                io = io.slice_rows(graph_bs)
            eager_partition_ok = (
                _fast_mixed_verify_on()
                and self._rejection_noise is not None
                and not self._block_verification
            )
            if graph_bs > chain_max_bs or not should_use_sampling_accept_graph(
                resolved_trunc_mode,
                reqs,
                counts=counts,
                eager_partition_ok=eager_partition_ok,
            ):
                if (
                    mixed_sparse_opt_in or _independent_small_k_partition_enabled()
                ) and trunc_mode is None:
                    reuse_projected_kv = (
                        epilogue.can_reuse_projected_commit_kv(
                            graph_bs=graph_bs,
                            replayed_bs=(
                                int(compact_captured_bs)
                                if run_compact and compact_captured_bs is not None
                                else (0 if run_compact else replayed_bs)
                            ),
                            replayed_graph_key=replayed_graph_key,
                            matched_bs=matched_b,
                        )
                        if hasattr(epilogue, "can_reuse_projected_commit_kv")
                        else False
                    )
                    return self._run_partitioned_epilogue(
                        bs=bs,
                        graph_bs=graph_bs,
                        replayed_bs=replayed_bs,
                        io=io,
                        draft_sampler=draft_sampler,
                        sampling_info=sampling_info,
                        reqs=reqs,
                        counts=counts,
                        is_any_greedy=is_any_greedy,
                        need_top_k=need_top_k,
                        need_top_p=need_top_p,
                        need_min_p=need_min_p,
                        grammar_vocab_mask=grammar_vocab_mask,
                        run_compact=run_compact,
                        has_cutoff=has_cutoff,
                        reuse_projected_kv=reuse_projected_kv,
                    )
                return None
        if not is_all_greedy and not self._chain_buffers_prewarmed:
            prewarm_chain_verify_buffers(
                max_bs=epilogue.max_bs,
                verify_num_draft_tokens=epilogue.stride,
                device=self._gate.device,
            )
            self._chain_buffers_prewarmed = True

        has_grammar = grammar_vocab_mask is not None
        vocab_mask_buf = None
        if has_grammar:
            vocab_mask_buf = self._stage_grammar_mask(
                grammar_vocab_mask,
                live_rows=bs * epilogue.stride,
                graph_rows=graph_bs * epilogue.stride,
                vocab_size=vocab_size,
            )
            if vocab_mask_buf is None:
                return None

        step_logits_ptr = (
            0
            if (is_all_greedy or draft_sampler.step_logits is None)
            else draft_sampler.step_logits.data_ptr()
        )
        engram_active = epilogue.engram_history() is not None
        mixed_sparse_idx_buf = (
            self._ensure_mixed_sparse_idx_buf()
            if resolved_trunc_mode == "mixed_sparse"
            else None
        )
        key = (
            graph_bs,
            run_compact,
            has_cutoff,
            is_all_greedy,
            is_any_greedy,
            resolved_trunc_mode,
            need_top_k,
            need_top_p,
            need_min_p,
            has_grammar,
            engram_active,
            io.candidates.data_ptr(),
            io.logits.data_ptr(),
            io.hidden.data_ptr(),
            io.seq_lens.data_ptr(),
            io.req_pool_indices.data_ptr(),
            io.out_cache_loc.data_ptr(),
            io.positions.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            step_logits_ptr,
            0 if vocab_mask_buf is None else vocab_mask_buf.data_ptr(),
        )
        if resolved_trunc_mode == "mixed_sparse":
            assert mixed_sparse_idx_buf is not None
            key = key + (
                mixed_sparse_cap,
                mixed_sparse_max_k,
                mixed_sparse_idx_buf.data_ptr(),
                draft_sampler.params.top_ks.data_ptr(),
                draft_sampler.params.top_ps.data_ptr() if need_top_p else 0,
            )
        reuse_projected_kv = (
            epilogue.can_reuse_projected_commit_kv(
                graph_bs=graph_bs,
                replayed_bs=(
                    int(compact_captured_bs)
                    if run_compact and compact_captured_bs is not None
                    else (0 if run_compact else replayed_bs)
                ),
                replayed_graph_key=replayed_graph_key,
                matched_bs=matched_b,
            )
            if hasattr(epilogue, "can_reuse_projected_commit_kv")
            else False
        )
        if reuse_projected_kv:
            key = key + ("reuse_projected_kv", epilogue.projected_commit_kv_ptrs())
        if key in self._failed_keys:
            return None
        if graph_bs > bs and not self._prepare_dp_padding(
            io, draft_sampler, bs=bs, is_all_greedy=is_all_greedy
        ):
            return None
        if resolved_trunc_mode == "mixed_sparse":
            assert mixed_sparse_indices is not None
            assert int(io.candidates.shape[0]) == graph_bs, (
                f"io.candidates.shape[0] ({int(io.candidates.shape[0])}) != "
                f"graph_bs ({graph_bs})"
            )
            mixed_sparse_idx_buf = self._stage_mixed_sparse_indices(
                mixed_sparse_indices,
                sparse_cap=mixed_sparse_cap,
                graph_bs=graph_bs,
            )
            assert self._staged_mixed_sparse_graph_bs == int(io.candidates.shape[0])
        accept_fn = partial(
            sampling_accept_commit_lens,
            draft_sampler=draft_sampler,
            epilogue=epilogue,
            tp_sync=self._tp_sync,
            block_verification=self._block_verification,
            rejection_noise=self._rejection_noise,
            is_all_greedy=is_all_greedy,
            is_any_greedy=is_any_greedy,
            trunc_mode=resolved_trunc_mode,
            need_top_k=need_top_k,
            need_top_p=need_top_p,
            need_min_p=need_min_p,
            has_cutoff=has_cutoff,
            vocab_mask_buf=vocab_mask_buf,
            arange_bs=self._arange_bs,
            arange_rows=self._arange_rows,
            mixed_sparse_idx_buf=mixed_sparse_idx_buf,
            mixed_sparse_cap=mixed_sparse_cap,
            mixed_sparse_max_k=mixed_sparse_max_k,
            mixed_sparse_graph_bs=(
                graph_bs if resolved_trunc_mode == "mixed_sparse" else None
            ),
        )
        reuse_kwargs = {"reuse_projected_kv": True} if reuse_projected_kv else {}
        if run_compact:
            region = partial(
                epilogue.run_compact_region,
                io,
                accept=accept_fn,
                gate=self._gate,
                **reuse_kwargs,
            )
        else:
            region = partial(
                epilogue.run_static,
                io,
                accept=accept_fn,
                gate=self._gate,
                **reuse_kwargs,
            )
        self.committed_engram = engram_active
        self.last_graph_bs = graph_bs
        self.last_trunc_mode = resolved_trunc_mode
        self._run(
            key,
            region,
            vocab_size=0 if is_all_greedy else vocab_size,
        )
        if replayed_bs > bs:
            epilogue.accept_lens_buf[bs : min(replayed_bs, epilogue.max_bs)].zero_()
        epilogue.note_packed_result(packed_bs=graph_bs)
        return epilogue.read_accept(bs)

    def _run(
        self, key: Hashable, region: Callable[[], object], *, vocab_size: int = 0
    ) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) >= self.MAX_GRAPHS:
                    if not self._warned_graph_cap_saturated:
                        self._warned_graph_cap_saturated = True
                        logger.warning(
                            "DSpark sampling-accept graph cache saturated "
                            "(MAX_GRAPHS=%d, warmed=%d, captured=%d); running "
                            "unseen key %s eagerly without capture.",
                            self.MAX_GRAPHS,
                            len(self._warmed_up),
                            len(self._graphs),
                            key,
                        )
                    region()
                    return
                self._warmed_up.add(key)
                region()
                return
            if len(self._graphs) >= self.MAX_GRAPHS:
                if not self._warned_graph_cap_saturated:
                    self._warned_graph_cap_saturated = True
                    logger.warning(
                        "DSpark sampling-accept graph cache saturated "
                        "(MAX_GRAPHS=%d, captured=%d); running key %s eagerly "
                        "without capture.",
                        self.MAX_GRAPHS,
                        len(self._graphs),
                        key,
                    )
                region()
                return
            if self._gate.device.type != "cuda" or not torch.cuda.is_available():
                region()
                return
            graph = self._capture(key, region, vocab_size=vocab_size)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _prewarm_stream_scratch(
        self, stream: torch.cuda.Stream, vocab_size: int
    ) -> None:
        if vocab_size <= 0 or self._gate.device.type != "cuda":
            return
        with torch.cuda.stream(stream):
            _split_scratch(self._gate.device, triton.cdiv(vocab_size, 4096))

    def _capture(
        self, key: Hashable, region: Callable[[], object], *, vocab_size: int = 0
    ) -> Optional[torch.cuda.CUDAGraph]:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self._gate.device)
        graph = torch.cuda.CUDAGraph()
        tp_group = getattr(self._tp_sync, "_tp_group", None)
        # Under attention DP with attn_tp_size == 1, _tp_sync's group has world_size 1
        # while the process-wide tp_group spans all DP ranks. Avoid global
        # parallel_state.graph_capture() there because its CustomAllReduce.capture()
        # runs an all_gather_object across tp_group on exit, which would deadlock
        # when DP ranks lazily capture different batch sizes on different steps.
        local_only_capture = (
            tp_group is not None and getattr(tp_group, "world_size", 0) == 1
        )
        try:
            curr_stream = torch.cuda.current_stream(self._gate.device)
            if local_only_capture:
                self._capture_stream.wait_stream(curr_stream)
                try:
                    self._prewarm_stream_scratch(self._capture_stream, vocab_size)
                    with torch.cuda.graph(
                        graph,
                        pool=self._pool,
                        stream=self._capture_stream,
                        capture_error_mode="thread_local",
                    ):
                        region()
                finally:
                    curr_stream.wait_stream(self._capture_stream)
            else:
                # graph_capture() enables pynccl, which the in-graph accept broadcast needs.
                # Reuse self._capture_stream so PyTorch's CUDACachingAllocator shares
                # private graph-pool blocks across captures instead of allocating a
                # distinct stream-tagged slice per captured graph.
                try:
                    with graph_capture(stream=self._capture_stream) as ctx:
                        self._prewarm_stream_scratch(ctx.stream, vocab_size)
                        with torch.cuda.graph(
                            graph,
                            pool=self._pool,
                            stream=ctx.stream,
                            capture_error_mode="thread_local",
                        ):
                            region()
                finally:
                    curr_stream.wait_stream(self._capture_stream)
        except Exception:
            if (
                self._block_verification
                and not local_only_capture
                and getattr(self._resolve_draft_sampler(), "sharded_accept", False)
            ):
                # Peers may already have captured the TP collectives. Retrying them
                # eagerly on this rank alone would desynchronize the process group.
                raise
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; falling back to "
                "eager accept for this key.",
                key,
                exc_info=True,
            )
            self._failed_keys.add(key)
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph
