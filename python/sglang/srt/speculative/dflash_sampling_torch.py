# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Pure-PyTorch vectorized DFlash non-greedy rejection-sampling verification.

Fallback used when ``tree_speculative_sampling_target_only`` has no native
kernel on the active backend (e.g. CPU, non-gfx95 ROCm, XPU, MPS, or
out-of-tree backends). Specializes for DFlash's linear-chain proposals
(``topk == 1``), avoiding full-vocabulary ``draft_probs`` allocation and using
an exact two-stage ``topk`` fast path for ``top_p`` filtering so full-vocabulary
sorting runs only on high-entropy rows whose top-K mass does not exceed ``top_p``.

Every ``[bs * k]`` "flat row" below is one verify position: row ``b * k + i``
holds the target distribution after the request's first ``i`` draft tokens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.sampling_renorm import min_p_renorm_prob
from sglang.srt.platforms import current_platform

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

# Rows whose top-512 mass exceeds top_p skip the full-vocabulary sort; the rest
# still sort, so this size changes speed only, never results. Not tuned.
_FAST_TOP_P_K = 512
_FP32_BELOW_ONE = 1.0 - torch.finfo(torch.float32).eps


class _FilterSpec(msgspec.Struct, frozen=True, kw_only=True):
    """Per flat row sampling filters; a filter is None when no row in the batch uses it."""

    top_ks: Optional[torch.Tensor]
    top_ps: Optional[torch.Tensor]
    min_ps: Optional[torch.Tensor]
    zero_temp: torch.Tensor

    def select(self, rows: torch.Tensor) -> _FilterSpec:
        return _FilterSpec(
            top_ks=_select_optional(self.top_ks, rows),
            top_ps=_select_optional(self.top_ps, rows),
            min_ps=_select_optional(self.min_ps, rows),
            zero_temp=self.zero_temp.index_select(0, rows),
        )


class _VerifyCtx(msgspec.Struct, frozen=True, kw_only=True):
    vocab_size: int
    # [bs, k] acceptance coins.
    coins: torch.Tensor
    # [bs] inverse-CDF coins for the bonus token, or None for Gumbel-max sampling.
    final_coins: Optional[torch.Tensor]
    thresh_single: float
    thresh_acc: float


class _RejectInfo(msgspec.Struct, frozen=True, kw_only=True):
    """The rejected draft per request, whose mass the bonus distribution drops."""

    # [bs] bool, or None when there are no drafts (k == 1).
    mask: Optional[torch.Tensor]
    # [bs, 1] int64 rejected draft tokens.
    tokens: Optional[torch.Tensor]

    def select(self, reqs: torch.Tensor) -> _RejectInfo:
        return _RejectInfo(
            mask=_select_optional(self.mask, reqs),
            tokens=_select_optional(self.tokens, reqs),
        )


class _DenseRows(msgspec.Struct, frozen=True, kw_only=True):
    """Dense probs for a subset of flat rows."""

    rows: torch.Tensor
    # [len(rows), vocab_size]
    probs: torch.Tensor
    # [bs * k] flat row -> index into `probs`, -1 outside `rows`.
    row_to_sub: torch.Tensor


class _SortedRows(msgspec.Struct, frozen=True, kw_only=True):
    """Filtered descending probs and their vocab ids for a subset of flat rows."""

    rows: torch.Tensor
    vals: torch.Tensor
    idx: torch.Tensor
    row_to_sub: torch.Tensor


class _TwoStagePlan(msgspec.Struct, frozen=True, kw_only=True):
    # [bs * k] bool: the filtered top-fast_k prefix holds the row's whole support.
    covered: torch.Tensor
    # [bs * k] bool: no top-k or top-p cutoff, so the row reads dense probs unsorted.
    unfiltered: torch.Tensor
    # [bs * k, fast_k] filtered top-fast_k probs and their vocab ids.
    topk_vals: torch.Tensor
    topk_idx: torch.Tensor


def compute_dflash_sampling_verify_torch(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    sampling_info: Optional[SamplingBatchInfo],
    threshold_single: float,
    threshold_acc: float,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
    use_sparse_topk: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linear-chain (topk == 1) target-only verify on any PyTorch device.

    Coverage: 2D int32/int64 ``candidates`` [bs, k] and 2D float ``next_token_logits``
    [bs * k, V] for every backend where ``tree_speculative_sampling_target_only`` is
    None; returns ``(correct_len [bs] int32, bonus_tokens [bs] int64)``.
    """
    bs, k = candidates.shape
    candidates_i64 = candidates.to(torch.int64)
    if sampling_info is None or sampling_info.facts.all_greedy:
        return _greedy_verify(
            candidates_i64=candidates_i64, next_token_logits=next_token_logits
        )

    ctx = _build_verify_ctx(
        bs=bs,
        k=k,
        next_token_logits=next_token_logits,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
    )
    is_greedy, exp_temps, spec = _extract_filter_spec(
        sampling_info=sampling_info,
        bs=bs,
        k=k,
        vocab_size=ctx.vocab_size,
        device=next_token_logits.device,
    )
    correct_len, bonus_tokens = _verify_filtered(
        candidates_i64=candidates_i64,
        logits_f32=next_token_logits.float(),
        exp_temps=exp_temps,
        spec=spec,
        ctx=ctx,
        max_top_k=max_top_k,
        uniform_top_k_value=uniform_top_k_value,
        use_sparse_topk=use_sparse_topk,
    )

    if sampling_info.facts.any_greedy:
        greedy_len, greedy_bonus_tokens = _greedy_verify(
            candidates_i64=candidates_i64, next_token_logits=next_token_logits
        )
        correct_len = torch.where(is_greedy, greedy_len, correct_len)
        bonus_tokens = torch.where(is_greedy, greedy_bonus_tokens, bonus_tokens)
    return correct_len, bonus_tokens


def _verify_filtered(
    *,
    candidates_i64: torch.Tensor,
    logits_f32: torch.Tensor,
    exp_temps: torch.Tensor,
    spec: _FilterSpec,
    ctx: _VerifyCtx,
    max_top_k: Optional[int],
    uniform_top_k_value: Optional[int],
    use_sparse_topk: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs, k = candidates_i64.shape
    if spec.top_ks is None and spec.top_ps is None:
        argmax_col = logits_f32.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits_f32 / exp_temps, dim=-1)
        del logits_f32
        orig_max = probs.gather(-1, argmax_col)
        probs.masked_fill_(spec.zero_temp.unsqueeze(1), 0.0)
        probs.scatter_(
            -1,
            argmax_col,
            torch.where(
                spec.zero_temp.unsqueeze(1), torch.ones_like(orig_max), orig_max
            ),
        )
        if spec.min_ps is not None:
            probs = min_p_renorm_prob(probs, spec.min_ps)
        return _verify_from_dense_probs(
            candidates_i64=candidates_i64,
            q_dense=probs.view(bs, k, ctx.vocab_size),
            ctx=ctx,
        )

    if (
        use_sparse_topk
        and spec.top_ks is not None
        and max_top_k is not None
        and 0 < int(max_top_k) < ctx.vocab_size
    ):
        probs_vals, probs_idx = _build_sparse_topk_probs(
            logits_f32=logits_f32,
            exp_temps=exp_temps,
            spec=spec,
            max_top_k=int(max_top_k),
            uniform_top_k_value=uniform_top_k_value,
        )
        del logits_f32
        return _verify_from_compact_probs(
            candidates_i64=candidates_i64,
            probs_vals=probs_vals,
            probs_idx=probs_idx,
            ctx=ctx,
        )

    probs = F.softmax(logits_f32 / exp_temps, dim=-1)
    del logits_f32
    if ctx.vocab_size > _FAST_TOP_P_K:
        return _verify_two_stage_top_p(
            candidates_i64=candidates_i64, probs=probs, spec=spec, ctx=ctx
        )
    probs_vals, probs_idx = probs.sort(dim=-1, descending=True)
    del probs
    return _verify_from_compact_probs(
        candidates_i64=candidates_i64,
        probs_vals=_filter_sorted_probs_(probs_vals, spec=spec),
        probs_idx=probs_idx,
        ctx=ctx,
    )


def _verify_two_stage_top_p(
    *,
    candidates_i64: torch.Tensor,
    probs: torch.Tensor,
    spec: _FilterSpec,
    ctx: _VerifyCtx,
    fast_k: int = _FAST_TOP_P_K,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact top-p verify that fully sorts only rows the top-fast_k prefix cannot cover."""
    plan = _plan_two_stage(probs=probs, spec=spec, ctx=ctx, fast_k=fast_k)
    uncovered_rows = torch.nonzero(
        (~plan.covered) & (~plan.unfiltered), as_tuple=False
    ).squeeze(-1)
    unfiltered_rows = torch.nonzero(plan.unfiltered, as_tuple=False).squeeze(-1)
    if uncovered_rows.numel() == 0 and unfiltered_rows.numel() == 0:
        return _verify_from_compact_probs(
            candidates_i64=candidates_i64,
            probs_vals=plan.topk_vals,
            probs_idx=plan.topk_idx,
            ctx=ctx,
        )

    unfiltered = _gather_dense_rows(probs=probs, rows=unfiltered_rows, spec=spec)
    uncovered = _gather_sorted_rows(probs=probs, rows=uncovered_rows, spec=spec)

    bs, k = candidates_i64.shape
    if k == 1:
        correct_len = torch.zeros((bs,), dtype=torch.int32, device=ctx.coins.device)
    else:
        q_draft = _compact_draft_probs(
            candidates_i64=candidates_i64,
            probs_vals=plan.topk_vals,
            probs_idx=plan.topk_idx,
        )
        q_draft = _patch_dense_draft_probs(
            q_draft=q_draft, candidates_i64=candidates_i64, dense=unfiltered
        )
        q_draft = _patch_sorted_draft_probs(
            q_draft=q_draft, candidates_i64=candidates_i64, sorted_rows=uncovered
        )
        correct_len = _compute_correct_len(q_draft=q_draft, ctx=ctx)

    bonus_tokens = _sample_two_stage_bonus_tokens(
        candidates_i64=candidates_i64,
        correct_len=correct_len,
        plan=plan,
        unfiltered=unfiltered,
        uncovered=uncovered,
        ctx=ctx,
    )
    return correct_len, bonus_tokens


def _plan_two_stage(
    *, probs: torch.Tensor, spec: _FilterSpec, ctx: _VerifyCtx, fast_k: int
) -> _TwoStagePlan:
    has_top_k_cutoff = (
        spec.top_ks < ctx.vocab_size
        if spec.top_ks is not None
        else torch.zeros_like(spec.zero_temp)
    )
    has_top_p_cutoff = (
        spec.top_ps < 1.0
        if spec.top_ps is not None
        else torch.zeros_like(spec.zero_temp)
    )
    unfiltered = (~spec.zero_temp) & (~has_top_k_cutoff) & (~has_top_p_cutoff)

    topk_vals, topk_idx = torch.topk(probs, k=fast_k, dim=-1, sorted=True)
    covered = spec.zero_temp.clone()
    if spec.top_ks is not None:
        covered = covered | (spec.top_ks <= fast_k)
    if spec.top_ps is not None:
        # Strict > guarantees every token at rank >= fast_k has cumsum - p > top_p.
        covered = covered | (has_top_p_cutoff & (topk_vals.sum(dim=-1) > spec.top_ps))
    return _TwoStagePlan(
        covered=covered,
        unfiltered=unfiltered,
        topk_vals=_filter_sorted_probs_(topk_vals, spec=spec),
        topk_idx=topk_idx,
    )


def _sample_two_stage_bonus_tokens(
    *,
    candidates_i64: torch.Tensor,
    correct_len: torch.Tensor,
    plan: _TwoStagePlan,
    unfiltered: Optional[_DenseRows],
    uncovered: Optional[_SortedRows],
    ctx: _VerifyCtx,
) -> torch.Tensor:
    bs, k = candidates_i64.shape
    correct_len_i64 = correct_len.to(torch.int64)
    flat_idx = (
        torch.arange(bs, device=correct_len.device, dtype=torch.int64) * k
        + correct_len_i64
    )
    reject = _reject_info(
        candidates_i64=candidates_i64, correct_len_i64=correct_len_i64
    )
    bonus_is_unf = plan.unfiltered.index_select(0, flat_idx)
    bonus_is_cov = plan.covered.index_select(0, flat_idx) & (~bonus_is_unf)
    bonus_tokens = torch.empty((bs,), dtype=torch.int64, device=correct_len.device)

    cov_reqs = torch.nonzero(bonus_is_cov, as_tuple=False).squeeze(-1)
    if cov_reqs.numel() > 0:
        cov_flat = flat_idx.index_select(0, cov_reqs)
        cov_bonus_tokens = _sample_bonus_from_sorted(
            bonus_vals=plan.topk_vals.index_select(0, cov_flat),
            bonus_idx=plan.topk_idx.index_select(0, cov_flat),
            reject=reject.select(cov_reqs),
            vocab_size=ctx.vocab_size,
            final_coins=_select_optional(ctx.final_coins, cov_reqs),
        )
        bonus_tokens.scatter_(0, cov_reqs, cov_bonus_tokens)

    unf_reqs = torch.nonzero(bonus_is_unf, as_tuple=False).squeeze(-1)
    if unfiltered is not None and unf_reqs.numel() > 0:
        unf_sub = unfiltered.row_to_sub.index_select(
            0, flat_idx.index_select(0, unf_reqs)
        )
        unf_bonus_tokens = _sample_bonus_from_dense(
            bonus_probs=unfiltered.probs.index_select(0, unf_sub),
            reject=reject.select(unf_reqs),
            final_coins=_select_optional(ctx.final_coins, unf_reqs),
        )
        bonus_tokens.scatter_(0, unf_reqs, unf_bonus_tokens)

    unc_reqs = torch.nonzero((~bonus_is_cov) & (~bonus_is_unf), as_tuple=False)
    unc_reqs = unc_reqs.squeeze(-1)
    if uncovered is not None and unc_reqs.numel() > 0:
        unc_sub = uncovered.row_to_sub.index_select(
            0, flat_idx.index_select(0, unc_reqs)
        )
        unc_bonus_tokens = _sample_bonus_from_sorted(
            bonus_vals=uncovered.vals.index_select(0, unc_sub),
            bonus_idx=uncovered.idx.index_select(0, unc_sub),
            reject=reject.select(unc_reqs),
            vocab_size=ctx.vocab_size,
            final_coins=_select_optional(ctx.final_coins, unc_reqs),
        )
        bonus_tokens.scatter_(0, unc_reqs, unc_bonus_tokens)
    return bonus_tokens


def _verify_from_dense_probs(
    *, candidates_i64: torch.Tensor, q_dense: torch.Tensor, ctx: _VerifyCtx
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs, k = candidates_i64.shape
    if k == 1:
        correct_len = torch.zeros((bs,), dtype=torch.int32, device=q_dense.device)
    else:
        q_draft = (
            q_dense[:, :-1, :]
            .gather(-1, candidates_i64[:, 1:].unsqueeze(-1))
            .squeeze(-1)
        )
        correct_len = _compute_correct_len(q_draft=q_draft, ctx=ctx)

    correct_len_i64 = correct_len.to(torch.int64)
    flat_idx = (
        torch.arange(bs, device=q_dense.device, dtype=torch.int64) * k + correct_len_i64
    )
    bonus_tokens = _sample_bonus_from_dense(
        bonus_probs=q_dense.reshape(bs * k, ctx.vocab_size).index_select(0, flat_idx),
        reject=_reject_info(
            candidates_i64=candidates_i64, correct_len_i64=correct_len_i64
        ),
        final_coins=ctx.final_coins,
    )
    return correct_len, bonus_tokens


def _verify_from_compact_probs(
    *,
    candidates_i64: torch.Tensor,
    probs_vals: torch.Tensor,
    probs_idx: torch.Tensor,
    ctx: _VerifyCtx,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs, k = candidates_i64.shape
    if k == 1:
        correct_len = torch.zeros((bs,), dtype=torch.int32, device=probs_vals.device)
    else:
        q_draft = _compact_draft_probs(
            candidates_i64=candidates_i64, probs_vals=probs_vals, probs_idx=probs_idx
        )
        correct_len = _compute_correct_len(q_draft=q_draft, ctx=ctx)

    correct_len_i64 = correct_len.to(torch.int64)
    flat_idx = (
        torch.arange(bs, device=probs_vals.device, dtype=torch.int64) * k
        + correct_len_i64
    )
    bonus_tokens = _sample_bonus_from_sorted(
        bonus_vals=probs_vals.index_select(0, flat_idx),
        bonus_idx=probs_idx.index_select(0, flat_idx),
        reject=_reject_info(
            candidates_i64=candidates_i64, correct_len_i64=correct_len_i64
        ),
        vocab_size=ctx.vocab_size,
        final_coins=ctx.final_coins,
    )
    return correct_len, bonus_tokens


def _build_verify_ctx(
    *,
    bs: int,
    k: int,
    next_token_logits: torch.Tensor,
    threshold_single: float,
    threshold_acc: float,
    uniform_samples: Optional[torch.Tensor],
    uniform_samples_for_final_sampling: Optional[torch.Tensor],
) -> _VerifyCtx:
    device = next_token_logits.device
    coins = (
        _sample_uniform_coins(shape=(bs, k), device=device)
        if uniform_samples is None
        else uniform_samples.to(device=device, dtype=torch.float32)
    )
    final_coins = (
        None
        if uniform_samples_for_final_sampling is None
        else uniform_samples_for_final_sampling.to(device=device, dtype=torch.float32)
    )
    return _VerifyCtx(
        vocab_size=int(next_token_logits.shape[-1]),
        coins=coins,
        final_coins=final_coins,
        thresh_single=threshold_single,
        thresh_acc=threshold_acc,
    )


def _extract_filter_spec(
    *,
    sampling_info: SamplingBatchInfo,
    bs: int,
    k: int,
    vocab_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, _FilterSpec]:
    """Returns ([bs] greedy mask, [bs * k, 1] temperatures, filters)."""
    temps_1d = sampling_info.temperatures.to(
        device=device, dtype=torch.float32
    ).reshape(bs)
    is_zero_temp = temps_1d <= 0.0
    safe_temps = torch.where(is_zero_temp, torch.ones_like(temps_1d), temps_1d)
    facts = sampling_info.facts
    top_ks_1d = (
        sampling_info.top_ks.to(device=device, dtype=torch.int64).reshape(bs)
        if facts.need_top_k
        else None
    )
    is_greedy = (
        is_zero_temp | (top_ks_1d <= 1) if top_ks_1d is not None else is_zero_temp
    )

    def expand(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return torch.repeat_interleave(
            values.to(device=device, dtype=dtype).reshape(bs), k, dim=0
        )

    spec = _FilterSpec(
        top_ks=(
            torch.repeat_interleave(top_ks_1d, k, dim=0).clamp(min=1, max=vocab_size)
            if top_ks_1d is not None
            else None
        ),
        top_ps=(
            expand(sampling_info.top_ps, torch.float32) if facts.need_top_p else None
        ),
        min_ps=(
            expand(sampling_info.min_ps, torch.float32) if facts.need_min_p else None
        ),
        zero_temp=torch.repeat_interleave(is_zero_temp, k, dim=0),
    )
    exp_temps = torch.repeat_interleave(safe_temps.unsqueeze(1), k, dim=0)
    return is_greedy, exp_temps, spec


def _build_sparse_topk_probs(
    *,
    logits_f32: torch.Tensor,
    exp_temps: torch.Tensor,
    spec: _FilterSpec,
    max_top_k: int,
    uniform_top_k_value: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert spec.top_ks is not None
    topk_logits, topk_indices = torch.topk(logits_f32, k=max_top_k, dim=-1, sorted=True)
    topk_logits = topk_logits / exp_temps
    eff_ks = torch.where(spec.zero_temp, torch.ones_like(spec.top_ks), spec.top_ks)
    ranks = torch.arange(max_top_k, device=logits_f32.device, dtype=eff_ks.dtype)
    if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:
        topk_logits.masked_fill_(
            ranks.unsqueeze(0) >= eff_ks.unsqueeze(1), float("-inf")
        )
    else:
        topk_logits.masked_fill_(
            spec.zero_temp.unsqueeze(1) & (ranks.unsqueeze(0) >= 1), float("-inf")
        )
    topk_probs = F.softmax(topk_logits, dim=-1)
    needs_renorm = False
    if spec.top_ps is not None:
        topk_mass = torch.exp(
            torch.logsumexp(topk_logits, dim=-1)
            - torch.logsumexp(logits_f32 / exp_temps, dim=-1)
        ).clamp(max=1.0)
        adj_ps = torch.clamp(spec.top_ps / topk_mass, max=1.0)
        probs_sum = torch.cumsum(topk_probs, dim=-1)
        drop = (
            ((probs_sum - topk_probs) > adj_ps.unsqueeze(1))
            & (adj_ps.unsqueeze(1) < 1.0)
            & (spec.top_ps.unsqueeze(1) < 1.0)
        )
        topk_probs.masked_fill_(drop, 0.0)
        needs_renorm = True
    if spec.min_ps is not None:
        topk_probs.masked_fill_(
            topk_probs < topk_probs[:, :1] * spec.min_ps.unsqueeze(1), 0.0
        )
        needs_renorm = True
    if needs_renorm:
        topk_probs.div_(topk_probs.sum(dim=-1, keepdim=True))
    return topk_probs, topk_indices


def _filter_sorted_probs_(
    probs_sort: torch.Tensor, *, spec: _FilterSpec
) -> torch.Tensor:
    """Applies top-p, top-k, and min-p to descending probs in place and renormalizes."""
    if spec.top_ps is not None:
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        drop = ((probs_sum - probs_sort) > spec.top_ps.unsqueeze(1)) & (
            spec.top_ps.unsqueeze(1) < 1.0
        )
        probs_sort.masked_fill_(drop, 0.0)
        del probs_sum, drop
    if spec.top_ks is not None:
        eff_ks = torch.where(spec.zero_temp, torch.ones_like(spec.top_ks), spec.top_ks)
        ranks = torch.arange(
            probs_sort.shape[-1], device=probs_sort.device, dtype=eff_ks.dtype
        )
        probs_sort.masked_fill_(ranks.unsqueeze(0) >= eff_ks.unsqueeze(1), 0.0)
    else:
        probs_sort[:, 1:].masked_fill_(spec.zero_temp.unsqueeze(1), 0.0)
    if spec.min_ps is not None:
        probs_sort.masked_fill_(
            probs_sort < probs_sort[:, :1] * spec.min_ps.unsqueeze(1), 0.0
        )
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    return probs_sort


def _gather_dense_rows(
    *, probs: torch.Tensor, rows: torch.Tensor, spec: _FilterSpec
) -> Optional[_DenseRows]:
    if rows.numel() == 0:
        return None
    sub_probs = probs.index_select(0, rows)
    if spec.min_ps is not None:
        sub_probs = min_p_renorm_prob(sub_probs, spec.min_ps.index_select(0, rows))
    return _DenseRows(
        rows=rows,
        probs=sub_probs,
        row_to_sub=_row_to_sub(rows=rows, num_rows=probs.shape[0]),
    )


def _gather_sorted_rows(
    *, probs: torch.Tensor, rows: torch.Tensor, spec: _FilterSpec
) -> Optional[_SortedRows]:
    if rows.numel() == 0:
        return None
    vals, idx = probs.index_select(0, rows).sort(dim=-1, descending=True)
    return _SortedRows(
        rows=rows,
        vals=_filter_sorted_probs_(vals, spec=spec.select(rows)),
        idx=idx,
        row_to_sub=_row_to_sub(rows=rows, num_rows=probs.shape[0]),
    )


def _compact_draft_probs(
    *, candidates_i64: torch.Tensor, probs_vals: torch.Tensor, probs_idx: torch.Tensor
) -> torch.Tensor:
    """[bs, k - 1] target prob of each draft token, read from compact (vals, idx) rows."""
    bs, k = candidates_i64.shape
    width = probs_vals.shape[-1]
    idx_3d = probs_idx.view(bs, k, width)[:, :-1, :]
    val_3d = probs_vals.view(bs, k, width)[:, :-1, :]
    draft_ids = candidates_i64[:, 1:].to(idx_3d.dtype).unsqueeze(-1)
    return val_3d.masked_fill(idx_3d != draft_ids, 0.0).sum(dim=-1)


def _patch_dense_draft_probs(
    *,
    q_draft: torch.Tensor,
    candidates_i64: torch.Tensor,
    dense: Optional[_DenseRows],
) -> torch.Tensor:
    if dense is None:
        return q_draft
    k = candidates_i64.shape[1]
    draft_sel = torch.nonzero((dense.rows % k) < (k - 1), as_tuple=False).squeeze(-1)
    if draft_sel.numel() == 0:
        return q_draft
    draft_rows = dense.rows.index_select(0, draft_sel)
    draft_ids = candidates_i64.reshape(-1).index_select(0, draft_rows + 1)
    row_q = (
        dense.probs.index_select(0, draft_sel)
        .gather(1, draft_ids.unsqueeze(1))
        .squeeze(1)
    )
    return _scatter_draft_probs(
        q_draft=q_draft, draft_rows=draft_rows, row_q=row_q, k=k
    )


def _patch_sorted_draft_probs(
    *,
    q_draft: torch.Tensor,
    candidates_i64: torch.Tensor,
    sorted_rows: Optional[_SortedRows],
) -> torch.Tensor:
    if sorted_rows is None:
        return q_draft
    k = candidates_i64.shape[1]
    draft_sel = torch.nonzero((sorted_rows.rows % k) < (k - 1), as_tuple=False).squeeze(
        -1
    )
    if draft_sel.numel() == 0:
        return q_draft
    draft_rows = sorted_rows.rows.index_select(0, draft_sel)
    draft_ids = (
        candidates_i64.reshape(-1)
        .index_select(0, draft_rows + 1)
        .to(sorted_rows.idx.dtype)
        .unsqueeze(-1)
    )
    row_q = (
        sorted_rows.vals.index_select(0, draft_sel)
        .masked_fill(sorted_rows.idx.index_select(0, draft_sel) != draft_ids, 0.0)
        .sum(dim=-1)
    )
    return _scatter_draft_probs(
        q_draft=q_draft, draft_rows=draft_rows, row_q=row_q, k=k
    )


def _scatter_draft_probs(
    *, q_draft: torch.Tensor, draft_rows: torch.Tensor, row_q: torch.Tensor, k: int
) -> torch.Tensor:
    """Overwrites q_draft [bs, k - 1] at the given flat draft rows (row % k < k - 1)."""
    q_flat_idx = (draft_rows // k) * (k - 1) + (draft_rows % k)
    return q_draft.reshape(-1).scatter(0, q_flat_idx, row_q).view(q_draft.shape)


def _compute_correct_len(*, q_draft: torch.Tensor, ctx: _VerifyCtx) -> torch.Tensor:
    correct_mask = (q_draft > 0.0) & (
        (ctx.coins[:, :-1] < (q_draft / ctx.thresh_acc))
        | (q_draft >= ctx.thresh_single)
    )
    return _leading_true_count(correct_mask)


def _greedy_verify(
    *, candidates_i64: torch.Tensor, next_token_logits: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs, k = candidates_i64.shape
    target_predicts = torch.argmax(next_token_logits, dim=-1).view(bs, k)
    if k == 1:
        correct_len = torch.zeros(
            (bs,), dtype=torch.int32, device=next_token_logits.device
        )
    else:
        correct_len = _leading_true_count(
            candidates_i64[:, 1:] == target_predicts[:, :-1]
        )
    bonus_tokens = (
        target_predicts.gather(1, correct_len.to(torch.int64).unsqueeze(1))
        .squeeze(1)
        .to(torch.int64)
    )
    return correct_len, bonus_tokens


def _leading_true_count(mask: torch.Tensor) -> torch.Tensor:
    # Float32 cumsum is exact for K << 2^24 and universally supported across backends.
    prefix_ok = (~mask).to(torch.float32).cumsum(dim=-1) == 0.0
    return prefix_ok.to(torch.int32).sum(dim=-1, dtype=torch.int32)


def _reject_info(
    *, candidates_i64: torch.Tensor, correct_len_i64: torch.Tensor
) -> _RejectInfo:
    k = candidates_i64.shape[1]
    if k == 1:
        return _RejectInfo(mask=None, tokens=None)
    reject_pos = (correct_len_i64 + 1).clamp(max=k - 1)
    return _RejectInfo(
        mask=correct_len_i64 < (k - 1),
        tokens=candidates_i64.gather(1, reject_pos.unsqueeze(1)),
    )


def _sample_bonus_from_sorted(
    *,
    bonus_vals: torch.Tensor,
    bonus_idx: torch.Tensor,
    reject: _RejectInfo,
    vocab_size: int,
    final_coins: Optional[torch.Tensor],
) -> torch.Tensor:
    if reject.mask is not None and reject.tokens is not None:
        zero_mask = reject.mask.unsqueeze(1) & (
            bonus_idx == reject.tokens.to(bonus_idx.dtype)
        )
        bonus_vals = bonus_vals.masked_fill(zero_mask, 0.0)
    fallback_tokens = bonus_idx[:, 0].to(torch.int64)
    if final_coins is not None:
        dense = bonus_vals.new_zeros((bonus_vals.shape[0], vocab_size))
        dense.scatter_(1, bonus_idx.to(torch.int64), bonus_vals)
        return _inverse_cdf_sample(
            residual_probs=dense, coins=final_coins, fallback_tokens=fallback_tokens
        )
    sampled_col = _exponential_sample_1d(bonus_vals)
    sampled = bonus_idx.gather(1, sampled_col.unsqueeze(1)).squeeze(1).to(torch.int64)
    return torch.where(bonus_vals.sum(dim=-1) > 0.0, sampled, fallback_tokens)


def _sample_bonus_from_dense(
    *,
    bonus_probs: torch.Tensor,
    reject: _RejectInfo,
    final_coins: Optional[torch.Tensor],
) -> torch.Tensor:
    fallback_tokens = bonus_probs.argmax(dim=-1).to(torch.int64)
    if reject.mask is not None and reject.tokens is not None:
        cur_vals = bonus_probs.gather(1, reject.tokens)
        bonus_probs = bonus_probs.scatter(
            1,
            reject.tokens,
            torch.where(reject.mask.unsqueeze(1), torch.zeros_like(cur_vals), cur_vals),
        )
    if final_coins is not None:
        return _inverse_cdf_sample(
            residual_probs=bonus_probs,
            coins=final_coins,
            fallback_tokens=fallback_tokens,
        )
    sampled = _exponential_sample_1d(bonus_probs).to(torch.int64)
    return torch.where(bonus_probs.sum(dim=-1) > 0.0, sampled, fallback_tokens)


def _inverse_cdf_sample(
    *, residual_probs: torch.Tensor, coins: torch.Tensor, fallback_tokens: torch.Tensor
) -> torch.Tensor:
    vocab_size = residual_probs.shape[-1]
    positive = residual_probs > 0.0
    cdf = torch.cumsum(residual_probs, dim=-1)
    exceeds = (cdf > (coins.unsqueeze(-1) * cdf[:, -1:])) & positive
    sampled = exceeds.to(torch.int32).argmax(dim=-1).to(torch.int64)
    vocab_idx = torch.arange(
        vocab_size, device=residual_probs.device, dtype=torch.int64
    )
    last_pos = torch.where(positive, vocab_idx.unsqueeze(0), -1).amax(dim=-1)
    fallback = torch.where(positive.any(dim=-1), last_pos, fallback_tokens)
    return torch.where(exceeds.any(dim=-1), sampled, fallback)


def _exponential_sample_1d(probs: torch.Tensor) -> torch.Tensor:
    probs_c = probs.contiguous()
    noise = torch.empty_like(probs_c, dtype=torch.float32).exponential_()
    noise.clamp_min_(torch.finfo(torch.float32).tiny)
    return probs_c.div(noise).argmax(dim=-1)


def _sample_uniform_coins(
    *, shape: Tuple[int, ...], device: torch.device
) -> torch.Tensor:
    # Out-of-tree backends that implement exponential_ for Gumbel-max sampling
    # may lack a device-resident uniform_ kernel.
    if current_platform.is_out_of_tree() and device.type != "cpu":
        exp_noise = torch.empty(shape, dtype=torch.float32, device=device)
        return _uniform_from_exponential(exp_noise.exponential_())
    return torch.rand(shape, dtype=torch.float32, device=device)


def _uniform_from_exponential(exp_noise: torch.Tensor) -> torch.Tensor:
    # 1 - exp(-E) ~ Uniform[0, 1) for E ~ Exp(1).
    return (1.0 - torch.exp(-exp_noise)).clamp_(min=0.0, max=_FP32_BELOW_ONE)


def _row_to_sub(*, rows: torch.Tensor, num_rows: int) -> torch.Tensor:
    row_to_sub = torch.full((num_rows,), -1, dtype=torch.int64, device=rows.device)
    return row_to_sub.scatter_(
        0, rows, torch.arange(rows.numel(), dtype=torch.int64, device=rows.device)
    )


def _select_optional(
    tensor: Optional[torch.Tensor], indices: torch.Tensor
) -> Optional[torch.Tensor]:
    return tensor.index_select(0, indices) if tensor is not None else None
