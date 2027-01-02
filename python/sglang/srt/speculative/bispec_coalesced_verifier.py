# SPDX-License-Identifier: Apache-2.0
"""Confidence-driven quorum controller and coalesced audit verifier for BiSpec."""

from __future__ import annotations

import itertools
import math
import random
from typing import Any, Optional, Sequence

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.speculative.bispec_config import BISPEC_AUDIT_BUCKETS


class RequestFilterState(msgspec.Struct):
    """Per-request tentative state accumulated across narrow-view filter passes."""

    committed_seq_len: int
    is_greedy: bool = True
    carry_tokens: list[int] = []
    carry_preds: list[int] = []
    carry_proposal_probs: list[torch.Tensor] = []
    filter_rounds: int = 0
    min_margin: float = float("inf")
    weakest_pos: int = -1
    hedge_token: int = -1
    hedge_next_token: int = -1
    reached_stop: bool = False


class RequestAuditDecision(msgspec.Struct):
    """Exact verification outcome for one request in a coalesced BiSpec audit pass."""

    accept_indices: list[int]
    accept_tokens: list[int]
    bonus_token: int
    num_correct_drafts: int
    hedge_hit: bool
    rolled_back: bool
    original_carry_hits: int = 0


class CoalescedAuditLayout(msgspec.Struct):
    """Packed [tentative chain | lookahead tree | hedge] tensors for one audit batch."""

    draft_tokens: torch.Tensor
    positions: torch.Tensor
    custom_mask: torch.Tensor
    retrieve_index: torch.Tensor
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor
    audit_width: int
    max_accept_chain: int
    chain_lens: list[int]
    lookahead_widths: list[int]
    proposed_draft_counts: list[int]
    hedge_positions: list[int]
    retrieve_next_token_cpu: list[list[int]]
    retrieve_next_sibling_cpu: list[list[int]]
    draft_tokens_cpu: list[list[int]] = []


def find_suffix_continuation(
    history: Sequence[int],
    max_cont: int,
    *,
    min_match: int = 4,
    max_ngram: int = 32,
) -> tuple[list[int], int]:
    """Find the longest earlier occurrence of ``history``'s current suffix (recency wins ties).

    Inspects strictly the current request's own ``history`` (prompt + committed/tentative prefix)
    with zero cross-request state. Every proposed token is verified by the exact target model.
    """
    n = len(history)
    if n < min_match + 1 or max_cont <= 0:
        return [], 0
    hist = history if isinstance(history, list) else list(history)
    last_tok = hist[-1]
    best_len = 0
    best_end = 0
    # Match the rolling 3,072-token index window using the same exclusive
    # match-endpoint convention (end_p in [max(min_match, n - 3072), n - 1]).
    min_end = max(min_match, n - 3072)
    for end_p in range(n - 1, min_end - 1, -1):
        j = end_p - 1
        if hist[j] != last_tok:
            continue
        m = 1
        limit = min(end_p, max_ngram)
        while m < limit and hist[j - m] == hist[n - 1 - m]:
            m += 1
        if m > best_len:
            best_len = m
            best_end = end_p
            if best_len >= max_ngram:
                break
    if best_len < min_match:
        return [], 0
    end_idx = min(n, best_end + max_cont)
    return [int(x) for x in hist[best_end:end_idx]], best_len


class BiSpecLookaheadRule:
    """One-step lookahead stopping & MoE-optimal width pricing rule (DecisionRule / FlowRule).

    Fits ``log(time)`` vs ``log(width)`` online to capture sublinear MoE expert reuse
    across verification widths, tracks decaying per-token narrow-to-exact carry survival
    ``q = hits / (hits + misses)``, and prices both an additional cheap 1-byte filter
    pass and every candidate exact audit bucket against the reference rate of immediate
    verification.
    """

    def __init__(
        self,
        sizes: Sequence[int],
        fresh: int,
        proposal: int = 32,
        *,
        survival_cap: float = 80.0,
        rls_decay: float = 0.985,
        base_audit_ms: Optional[dict[int, float]] = None,
        base_trial_ms: float = 0.0,
        alt_proposal: int = 0,
        base_alt_trial_ms: float = 0.0,
        base_kv_slope: float = 0.0,
        cruise_margin: float = 1.02,
        draft_steps: Optional[int] = None,
    ) -> None:
        self.sizes = tuple(sorted({int(k) for k in sizes if int(k) >= 2}))
        if not self.sizes or fresh < 1:
            raise ValueError(f"Invalid verifier sizes={sizes!r} or fresh={fresh!r}")
        self.fresh = int(fresh)
        self.draft_steps: Optional[int] = (
            max(1, int(draft_steps)) if draft_steps is not None else None
        )
        # Preserve physical filter proposal widths independently of effective audit
        # bucket capacity so W=32 / W=16 calibrations and survival posteriors never
        # conflate under partial audit graph capture; audit capacity bounds projected
        # carry lengths in choose().
        self.proposal = max(2, int(proposal))
        self.alt_proposal = (
            int(alt_proposal)
            if (2 <= int(alt_proposal) < self.proposal and base_alt_trial_ms > 0.0)
            else 0
        )
        self.survival_cap = max(8.0, float(survival_cap))
        self.rls_decay = float(rls_decay)
        self.cruise_margin = max(1.0, float(cruise_margin))

        # Optional hardware-calibrated (bs, W) base latency table (at S ~ 0) from
        # captured CUDA graphs. Enforce monotonic non-decreasing latencies across W
        # so startup timing jitter can never invert width pricing.
        raw_base_audit = (
            {int(k): max(0.5, float(v)) for k, v in base_audit_ms.items() if v > 0.0}
            if base_audit_ms
            else None
        )
        if raw_base_audit:
            mono_audit: dict[int, float] = {}
            prev_t = 0.0
            for k in sorted(raw_base_audit.keys()):
                v = max(prev_t, raw_base_audit[k])
                mono_audit[k] = v
                prev_t = v
            self._base_audit_ms: Optional[dict[int, float]] = mono_audit
        else:
            self._base_audit_ms = None
        self._base_trial_ms: float = (
            max(0.5, float(base_trial_ms)) if base_trial_ms > 0.0 else 0.0
        )
        self._base_alt_trial_ms: float = (
            max(0.5, float(base_alt_trial_ms)) if self.alt_proposal > 0 else 0.0
        )
        init_kv = max(0.0, float(base_kv_slope))
        self._audit_kv_slope: float = init_kv
        self._audit_oh: float = 0.5
        self._has_audit_kv_obs: bool = False
        self._trial_kv_slope: float = init_kv
        self._trial_oh: float = 0.5
        self._has_trial_kv_obs: bool = False
        self._alt_trial_kv_slope: float = init_kv
        self._alt_trial_oh: float = 0.5
        self._has_alt_trial_kv_obs: bool = False
        self._alt_rounds: int = 0

        # With a hardware-calibrated base table, use a damped optimistic Beta prior
        # (q=0.995, weight=20) so a single cold-start miss cannot crash q and
        # deadlock cruising across subsequent prompts, while real rollback bursts
        # still drop q rapidly. Keep (1, 0) for uncalibrated RLS bootstrap mode.
        if self._base_audit_ms is not None:
            self.hits: float = 19.9
            self.misses: float = 0.1
            self.alt_hits: float = 19.9
            self.alt_misses: float = 0.1
        else:
            self.hits = 1.0
            self.misses = 0.0
            self.alt_hits = 1.0
            self.alt_misses = 0.0
        self.rounds: int = 0
        self.verifies: int = 0
        self._direct_since_cruise: int = 0
        self._recovery_probe_interval: int = 32
        self.trial_time: float = self._base_trial_ms
        self.alt_trial_time: float = self._base_alt_trial_ms
        self.last_chosen_trial_width: int = self.proposal
        self.price: float = 0.0

        # Online exponentially weighted stats for (x=log(width), s=seq_len/1000, y=log(ms)).
        self._w_sum: float = 0.0
        self._wx: float = 0.0
        self._ws: float = 0.0
        self._wy: float = 0.0
        self._wxx: float = 0.0
        self._wss: float = 0.0
        self._wxs: float = 0.0
        self._wxy: float = 0.0
        self._wsy: float = 0.0
        self.x: float = 0.0
        self.s: float = 0.0
        self.y: float = 0.0
        self.var: float = 0.0
        self.var_s: float = 0.0
        self.cov_xs: float = 0.0
        self.cov: float = 0.0
        self.cov_sy: float = 0.0
        self._trial_s_ema: float = 0.0

    @property
    def survival_prob(self) -> float:
        denom = self.hits + self.misses
        if denom <= 0.0:
            return 1.0
        return max(0.05, min(1.0, self.hits / denom))

    @property
    def alt_survival_prob(self) -> float:
        denom = self.alt_hits + self.alt_misses
        if denom <= 0.0:
            return 1.0
        return max(0.05, min(1.0, self.alt_hits / denom))

    def _fit_slopes(self) -> tuple[float, float]:
        """Return (beta_width, beta_seqlen_k) deconfounding width from context length."""
        if self.var <= 1e-9:
            return 0.25, 0.0
        if self.var_s <= 1e-6:
            return max(0.0, min(1.0, self.cov / self.var)), 0.0
        # 2x2 centered Ridge-regularized normal equations so prompt-length shifts
        # (e.g. 5-shot GSM8K S=1100 vs MATH-500 S=300) never collapse beta_width to 0.
        lam_w = 0.01
        lam_s = 0.01
        a11 = self.var + lam_w
        a12 = self.cov_xs
        a22 = self.var_s + lam_s
        b1 = self.cov + lam_w * 0.22
        b2 = self.cov_sy
        det = a11 * a22 - a12 * a12
        if det <= 1e-12:
            bw = max(0.05, min(1.0, b1 / max(1e-9, a11)))
            return bw, 0.0
        bw = (a22 * b1 - a12 * b2) / det
        bs = (a11 * b2 - a12 * b1) / det
        return max(0.05, min(1.0, bw)), max(0.0, min(1.5, bs))

    def _base_audit_ms_for(self, width: int) -> float:
        """Return hardware base latency for ``width`` (exact lookup or log-linear interp)."""
        assert self._base_audit_ms is not None
        w = max(2, int(width))
        exact = self._base_audit_ms.get(w)
        if exact is not None:
            return exact
        keys = sorted(self._base_audit_ms.keys())
        if w <= keys[0]:
            return self._base_audit_ms[keys[0]]
        if w >= keys[-1]:
            return self._base_audit_ms[keys[-1]]
        lo = keys[0]
        hi = keys[-1]
        for k in keys:
            if k <= w:
                lo = k
            if k >= w:
                hi = k
                break
        if lo == hi:
            return self._base_audit_ms[lo]
        t = (math.log(w) - math.log(lo)) / max(1e-9, math.log(hi) - math.log(lo))
        return (1.0 - t) * self._base_audit_ms[lo] + t * self._base_audit_ms[hi]

    @property
    def beta(self) -> float:
        if self._base_audit_ms and len(self.sizes) >= 2:
            w_lo = self.sizes[0]
            w_hi = self.sizes[-1]
            t_lo = self.estimate_audit_ms(w_lo)
            t_hi = self.estimate_audit_ms(w_hi)
            if t_lo > 0.0 and t_hi > 0.0 and w_hi > w_lo:
                return max(
                    0.0,
                    min(1.0, math.log(t_hi / t_lo) / math.log(float(w_hi) / w_lo)),
                )
        return self._fit_slopes()[0]

    @property
    def beta_seq(self) -> float:
        if self._base_audit_ms is not None:
            return self._audit_kv_slope
        return self._fit_slopes()[1]

    @staticmethod
    def _kv_attn_scale(width: int) -> float:
        """Triton extend_attention_fwd Q-tile KV-scan multiplier (BLOCK_M=16)."""
        return 0.25 + 0.75 * max(1, (int(width) + 15) // 16)

    @staticmethod
    def _clamped_seq_log_shift(beta_s: float, s_cur: float, s_ref: float) -> float:
        """Bound uncalibrated log-latency context extrapolation to match trial bounds."""
        return max(-0.6, min(0.6, float(beta_s) * (float(s_cur) - float(s_ref))))

    def estimate_audit_ms(self, width: int, *, seq_len: float = 0.0) -> float:
        w = max(2, int(width))
        if self._base_audit_ms is not None:
            s_k = max(0.0, float(seq_len)) / 1000.0 if seq_len > 0.0 else self.s
            return max(
                0.5,
                self._base_audit_ms_for(w)
                + self._audit_oh
                + self._audit_kv_slope * s_k * self._kv_attn_scale(w),
            )
        if self.verifies == 0:
            return 18.0
        if self.var <= 1e-9:
            return math.exp(max(-1.0, min(8.0, self.y)))
        bw, bs_c = self._fit_slopes()
        s_k = max(0.0, float(seq_len)) / 1000.0 if seq_len > 0.0 else self.s
        s_shift = self._clamped_seq_log_shift(bs_c, s_k, self.s)
        log_t = max(-1.0, min(8.0, self.y + bw * (math.log(w) - self.x) + s_shift))
        return max(0.5, math.exp(log_t))

    def estimate_trial_ms(
        self, *, seq_len: float = 0.0, proposal_width: Optional[int] = None
    ) -> float:
        s_k = max(0.0, float(seq_len)) / 1000.0 if seq_len > 0.0 else self._trial_s_ema
        if (
            proposal_width is not None
            and self.alt_proposal > 0
            and int(proposal_width) == self.alt_proposal
            and self._base_alt_trial_ms > 0.0
        ):
            kv_sl = (
                self._alt_trial_kv_slope
                if self._has_alt_trial_kv_obs
                else self._audit_kv_slope
            )
            if self._has_audit_kv_obs:
                kv_sl = min(kv_sl, max(1.8, 1.15 * self._audit_kv_slope + 0.5))
            t_alt = max(
                0.5,
                self._base_alt_trial_ms
                + self._alt_trial_oh
                + kv_sl * s_k * self._kv_attn_scale(self.alt_proposal),
            )
            # Physical monotonicity: compact W_alt < W_primary filter pass cannot
            # exceed the wider proposal's trial latency at the same context length.
            if (
                self._base_trial_ms > 0.0
                and self._base_alt_trial_ms < self._base_trial_ms
            ):
                t_primary = self.estimate_trial_ms(seq_len=seq_len)
                t_alt = min(t_alt, max(0.5, t_primary - 0.5))
            return t_alt
        if self._base_trial_ms > 0.0:
            kv_sl = (
                self._trial_kv_slope if self._has_trial_kv_obs else self._audit_kv_slope
            )
            if self._has_audit_kv_obs:
                kv_sl = min(kv_sl, max(1.8, 1.15 * self._audit_kv_slope + 0.5))
            return max(
                0.5,
                self._base_trial_ms
                + self._trial_oh
                + kv_sl * s_k * self._kv_attn_scale(self.proposal),
            )
        _, beta_s = self._fit_slopes()
        return max(
            0.5,
            self.trial_time
            * math.exp(max(-0.6, min(0.6, beta_s * (s_k - self._trial_s_ema)))),
        )

    def observe_survival(
        self,
        kept: int,
        misses: int,
        *,
        trial_width: int = 0,
    ) -> None:
        """Credit verified carry tokens and first-rejection misses to one cruise width."""
        k_val = max(0, int(kept))
        m_val = max(0, int(misses))
        if k_val <= 0 and m_val <= 0:
            return
        self._direct_since_cruise = 0
        miss_floor = 0.15 if self._base_audit_ms is not None else 0.0
        use_alt = self.alt_proposal > 0 and int(trial_width) == self.alt_proposal
        if use_alt:
            self.alt_hits += float(k_val)
            self.alt_misses += float(m_val)
            tot_a = self.alt_hits + self.alt_misses
            if tot_a > self.survival_cap:
                scale_a = self.survival_cap / tot_a
                self.alt_hits = max(1.0, self.alt_hits * scale_a)
                self.alt_misses = max(miss_floor, self.alt_misses * scale_a)
        else:
            self.hits += float(k_val)
            self.misses += float(m_val)
            tot = self.hits + self.misses
            if tot > self.survival_cap:
                scale = self.survival_cap / tot
                self.hits = max(1.0, self.hits * scale)
                self.misses = max(miss_floor, self.misses * scale)

    def relax_survival_on_direct_verify(self) -> None:
        """Advance direct-verify recovery cadence and gently relax depressed posteriors."""
        self._direct_since_cruise += 1
        if self._base_audit_ms is None:
            return
        if self.survival_prob < 0.995:
            self.hits = 0.95 * self.hits + 0.05 * 19.9
            self.misses = 0.95 * self.misses + 0.05 * 0.1
        if self.alt_proposal > 0 and self.alt_survival_prob < 0.995:
            self.alt_hits = 0.95 * self.alt_hits + 0.05 * 19.9
            self.alt_misses = 0.95 * self.alt_misses + 0.05 * 0.1

    def observe(
        self,
        size: int,
        elapsed: float,
        committed: int = 0,
        checked: int = 0,
        kept: int = 0,
        misses: int = 0,
        *,
        seq_len: float = 0.0,
        trial_width: int = 0,
        survival_by_width: Optional[dict[int, tuple[int, int]]] = None,
    ) -> None:
        del committed, checked
        if elapsed <= 0.05 or elapsed > 500.0 or not math.isfinite(elapsed):
            return
        s_k = max(0.0, float(seq_len)) / 1000.0
        use_alt = (
            self.alt_proposal > 0
            and int(trial_width) == self.alt_proposal
            and self._base_alt_trial_ms > 0.0
        )
        if not size:
            self.rounds += 1
            self._direct_since_cruise = 0
            val = float(elapsed)
            if use_alt:
                self._alt_rounds += 1
                resid = val - self._base_alt_trial_ms
                if self._alt_rounds <= 3 and resid > max(
                    5.5, 0.45 * self._base_alt_trial_ms + 3.5 * s_k
                ):
                    return
                kv_s_tr = s_k * self._kv_attn_scale(self.alt_proposal)
                if s_k >= 0.35:
                    obs_sl = max(0.0, min(4.2, (resid - self._alt_trial_oh) / kv_s_tr))
                    if not self._has_alt_trial_kv_obs:
                        self._alt_trial_kv_slope = (
                            0.35 * self._alt_trial_kv_slope + 0.65 * obs_sl
                            if self._alt_trial_kv_slope > 0.0
                            else obs_sl
                        )
                        self._has_alt_trial_kv_obs = True
                    else:
                        self._alt_trial_kv_slope = (
                            0.75 * self._alt_trial_kv_slope + 0.25 * obs_sl
                        )
                if s_k < 0.45 or not self._has_alt_trial_kv_obs:
                    kv_est = (
                        self._alt_trial_kv_slope
                        if self._has_alt_trial_kv_obs
                        else self._audit_kv_slope
                    )
                    obs_oh = max(-1.5, min(4.0, resid - kv_est * kv_s_tr))
                    self._alt_trial_oh = (
                        obs_oh
                        if self._alt_rounds == 1
                        else (0.75 * self._alt_trial_oh + 0.25 * obs_oh)
                    )
                self._trial_s_ema = s_k
                self.alt_trial_time = self.estimate_trial_ms(
                    seq_len=seq_len, proposal_width=self.alt_proposal
                )
                return
            if self._base_trial_ms > 0.0:
                resid = val - self._base_trial_ms
                # Ignore cold-start JIT/page-fault spikes on early rounds so a single
                # warmup outlier never poisons trial latency and stalls cruising.
                if self.rounds <= 3 and resid > max(
                    5.5, 0.45 * self._base_trial_ms + 3.5 * s_k
                ):
                    return
                kv_s_tr = s_k * self._kv_attn_scale(self.proposal)
                if s_k >= 0.35:
                    obs_sl = max(0.0, min(4.2, (resid - self._trial_oh) / kv_s_tr))
                    if not self._has_trial_kv_obs:
                        self._trial_kv_slope = (
                            0.35 * self._trial_kv_slope + 0.65 * obs_sl
                            if self._trial_kv_slope > 0.0
                            else obs_sl
                        )
                        self._has_trial_kv_obs = True
                    else:
                        self._trial_kv_slope = (
                            0.75 * self._trial_kv_slope + 0.25 * obs_sl
                        )
                if s_k < 0.45 or not self._has_trial_kv_obs:
                    kv_est = (
                        self._trial_kv_slope
                        if self._has_trial_kv_obs
                        else self._audit_kv_slope
                    )
                    obs_oh = max(-1.5, min(4.0, resid - kv_est * kv_s_tr))
                    self._trial_oh = (
                        obs_oh
                        if self.rounds == 1
                        else (0.75 * self._trial_oh + 0.25 * obs_oh)
                    )
                self._trial_s_ema = s_k
                self.trial_time = self.estimate_trial_ms(seq_len=seq_len)
                return
            if self.rounds == 1:
                self.trial_time = val
                self._trial_s_ema = s_k
            elif self.rounds == 2 and val < 0.75 * self.trial_time:
                # Discard first-round cold JIT/page-fault spike.
                self.trial_time = val
                self._trial_s_ema = s_k
            else:
                step_w = max(0.28, 1.0 / float(self.rounds))
                clamped = min(val, self.trial_time * 3.0)
                self.trial_time = (1.0 - step_w) * self.trial_time + step_w * clamped
                self._trial_s_ema = (1.0 - step_w) * self._trial_s_ema + step_w * s_k
            return

        if survival_by_width:
            any_surv = False
            for tw_k, (k_w, m_w) in survival_by_width.items():
                if k_w > 0 or m_w > 0:
                    self.observe_survival(k_w, m_w, trial_width=tw_k)
                    any_surv = True
            if not any_surv:
                self.relax_survival_on_direct_verify()
        elif kept > 0 or misses > 0:
            self.observe_survival(kept, misses, trial_width=trial_width)
        else:
            self.relax_survival_on_direct_verify()

        self.verifies += 1
        if self._base_audit_ms is not None:
            base_w = self._base_audit_ms_for(size)
            resid = float(elapsed) - base_w
            if self.verifies <= 3 and resid > max(7.5, 0.55 * base_w + 4.0 * s_k):
                return
            kv_s = s_k * self._kv_attn_scale(size)
            if s_k >= 0.35:
                obs_sl = max(0.0, min(5.0, (resid - self._audit_oh) / kv_s))
                if not self._has_audit_kv_obs:
                    self._audit_kv_slope = (
                        0.35 * self._audit_kv_slope + 0.65 * obs_sl
                        if self._audit_kv_slope > 0.0
                        else obs_sl
                    )
                    self._has_audit_kv_obs = True
                else:
                    self._audit_kv_slope = 0.75 * self._audit_kv_slope + 0.25 * obs_sl
            if s_k < 0.45 or not self._has_audit_kv_obs:
                obs_oh = max(-1.5, min(4.5, resid - self._audit_kv_slope * kv_s))
                self._audit_oh = (
                    obs_oh
                    if self.verifies == 1
                    else (0.75 * self._audit_oh + 0.25 * obs_oh)
                )
            self.s = s_k
            return
        x = math.log(float(size))
        y = math.log(float(elapsed))
        # Self-heal if the very first cold audit inflated the smaller width above
        # a larger width at comparable context length, keeping the warm sample.
        if (
            self.verifies == 2
            and abs(x - self.x) > 1e-6
            and abs(s_k - self.s) < 0.25
            and (x - self.x) * (y - self.y) < 0.0
        ):
            self.verifies = 1
            self._w_sum = 1.0
            self._wx = x
            self._ws = s_k
            self._wy = y
            self._wxx = x * x
            self._wss = s_k * s_k
            self._wxs = x * s_k
            self._wxy = x * y
            self._wsy = s_k * y
            self.x = x
            self.s = s_k
            self.y = y
            self.var = 0.0
            self.var_s = 0.0
            self.cov_xs = 0.0
            self.cov = 0.0
            self.cov_sy = 0.0
            return

        decay = 1.0 if self.verifies <= 8 else self.rls_decay
        self._w_sum = self._w_sum * decay + 1.0
        self._wx = self._wx * decay + x
        self._ws = self._ws * decay + s_k
        self._wy = self._wy * decay + y
        self._wxx = self._wxx * decay + x * x
        self._wss = self._wss * decay + s_k * s_k
        self._wxs = self._wxs * decay + x * s_k
        self._wxy = self._wxy * decay + x * y
        self._wsy = self._wsy * decay + s_k * y
        self.x = self._wx / self._w_sum
        self.s = self._ws / self._w_sum
        self.y = self._wy / self._w_sum
        self.var = max(0.0, self._wxx / self._w_sum - self.x * self.x)
        self.var_s = max(0.0, self._wss / self._w_sum - self.s * self.s)
        self.cov_xs = self._wxs / self._w_sum - self.x * self.s
        self.cov = self._wxy / self._w_sum - self.x * self.y
        self.cov_sy = self._wsy / self._w_sum - self.s * self.y

    def choose(
        self,
        carry: Sequence[int],
        margins: Sequence[float],
        must_verify: bool = False,
        paths: Optional[Any] = None,
        *,
        max_width: Optional[int] = None,
        precomputed_mass: Optional[Sequence[Sequence[float]]] = None,
        seq_len: float = 0.0,
        yield_scales: Optional[Sequence[float]] = None,
        carry_segments: Optional[Sequence[Sequence[tuple[int, int]]]] = None,
        max_walk_caps: Optional[Sequence[int]] = None,
        rem_budgets: Optional[Sequence[int]] = None,
        reached_stop: Optional[Sequence[bool]] = None,
    ) -> int:
        """Return ``0`` to run another 1-byte narrow filter pass, or audit bucket ``W*``."""
        if not carry or len(carry) != len(margins) or min(carry) < 0:
            raise ValueError(
                f"Invalid pending prefix carry={carry!r}, margins={margins!r}"
            )
        sizes = (
            tuple(k for k in self.sizes if k <= int(max_width))
            if max_width is not None
            else self.sizes
        )
        if not sizes:
            eff_w = max(2, int(max_width)) if max_width is not None else self.sizes[0]
            sizes = (eff_w,)
        longest = max(carry)
        if longest >= sizes[-1]:
            if max_width is None:
                raise ValueError(
                    f"Pending prefix longest={longest} >= max verifier width {sizes[-1]}"
                )
            return sizes[-1]

        # Never initiate cruising when effective audit capacity cannot absorb even
        # a minimal tentative carry plus fresh lookahead beyond the root (e.g. W=4 only),
        # or when any request has already predicted a stop token in its carry chain.
        n_reqs = len(carry)
        stopped_flags: list[bool] = (
            [bool(reached_stop[r_i]) for r_i in range(n_reqs)]
            if (reached_stop is not None and len(reached_stop) == n_reqs)
            else [False] * n_reqs
        )
        effective_must_verify = (
            bool(must_verify)
            or (sizes[-1] <= max(4, longest + 2))
            or any(stopped_flags)
        )
        rem_totals: Optional[list[float]] = (
            [max(0.0, float(int(b))) for b in rem_budgets]
            if (rem_budgets is not None and len(rem_budgets) == n_reqs)
            else None
        )
        rem_caps: Optional[list[float]] = (
            [max(0.0, rt - 1.0) for rt in rem_totals]
            if rem_totals is not None
            else None
        )
        rem_probe_ok = rem_totals is None or min(rem_totals) >= 8.0

        has_hw_table = self._base_audit_ms is not None and self._base_trial_ms > 0.0
        if not has_hw_table:
            if (
                not effective_must_verify
                and rem_probe_ok
                and (
                    self.rounds == 0
                    or (self.rounds == 1 and longest == 0 and self.verifies >= 1)
                    or (
                        self.rounds <= 2
                        and longest == 0
                        and self.verifies > 0
                        and (self.verifies % 24 == 0)
                    )
                )
            ):
                return 0
            if self.var <= 1e-9:
                # Bootstrap from one filter trial and two well-separated verifier widths.
                usable = [
                    k
                    for k in sizes
                    if k > longest
                    and (self.verifies == 0 or abs(math.log(k) - self.x) > 1e-6)
                ]
                if not usable:
                    usable = [k for k in sizes if k > longest] or [sizes[-1]]
                if self.verifies == 1:
                    # Pick a second point far from the first observed width for low-variance slope.
                    return max(usable, key=lambda k: abs(math.log(k) - self.x))
                return next(
                    (k for k in usable if k > longest + self.fresh),
                    usable[-1],
                )

            # If a cold latency outlier collapsed beta to 0, periodically probe a narrow
            # bucket so online RLS recovers the true width-vs-latency slope.
            if (
                longest == 0
                and self.beta <= 0.01
                and self.verifies >= 4
                and (self.verifies % 12 == 0)
            ):
                narrow_probe = next((k for k in sizes if k >= 8), sizes[0])
                if narrow_probe < sizes[-1]:
                    return narrow_probe

        if precomputed_mass is not None:
            mass = precomputed_mass
        elif paths is not None:
            rows = paths.tolist() if hasattr(paths, "tolist") else paths
            mass = [
                list(itertools.accumulate(sorted(row, reverse=True), initial=0.0))
                for row in rows
            ]
        else:
            if all(stopped_flags):
                return next((k for k in sizes if k > longest), sizes[-1])
            required = longest + 1 + self.fresh
            return next((k for k in sizes if k >= required), sizes[-1])

        if has_hw_table:
            time_map = {k: self.estimate_audit_ms(k, seq_len=seq_len) for k in sizes}
            eff_trial_time = self.estimate_trial_ms(seq_len=seq_len)
        else:
            beta_w, beta_s = self._fit_slopes()
            s_cur = max(0.0, float(seq_len)) / 1000.0 if seq_len > 0.0 else self.s
            s_shift = self._clamped_seq_log_shift(beta_s, s_cur, self.s)
            time_map = {
                k: max(
                    0.5,
                    math.exp(
                        max(
                            -1.0,
                            min(
                                8.0, self.y + beta_w * (math.log(k) - self.x) + s_shift
                            ),
                        )
                    ),
                )
                for k in sizes
            }
            eff_trial_time = max(
                0.5,
                self.trial_time
                * math.exp(
                    self._clamped_seq_log_shift(beta_s, s_cur, self._trial_s_ema)
                ),
            )

        gammas = (
            [max(0.15, min(1.25, float(g))) for g in yield_scales]
            if (yield_scales is not None and len(yield_scales) == len(mass))
            else [1.0] * len(mass)
        )

        def _cal_mass_at(req_idx: int, idx: int) -> float:
            s = mass[req_idx]
            if not s or idx <= 0:
                return 0.0
            avail_slots = min(int(idx), max(0, len(s) - 1))
            if avail_slots <= 0:
                return 0.0
            raw = float(s[avail_slots])
            max_depth = (
                min(avail_slots, self.draft_steps)
                if self.draft_steps is not None
                else avail_slots
            )
            return min(float(max_depth), gammas[req_idx] * raw)

        # The bonus token is guaranteed; each candidate node adds its calibrated path mass,
        # bounded by executable depth, available slots, terminal stops, and output budgets.
        rate = max(
            sum(
                (
                    min(
                        rem_totals[r_i],
                        1.0 + (0.0 if stopped_flags[r_i] else _cal_mass_at(r_i, k - 1)),
                    )
                    if rem_totals is not None
                    else (
                        1.0 + (0.0 if stopped_flags[r_i] else _cal_mass_at(r_i, k - 1))
                    )
                )
                for r_i in range(n_reqs)
            )
            / time_map[k]
            for k in sizes
        )
        self.price = rate * eff_trial_time
        q = self.survival_prob
        q_alt = self.alt_survival_prob
        has_segs = carry_segments is not None and len(carry_segments) == n_reqs
        live: list[float] = []
        for r_i, (n, g) in enumerate(zip(carry, margins)):
            if n <= 0:
                live.append(1.0)
                continue
            sig = 1.0 / (1.0 + math.exp(-min(30.0, max(0.0, float(g)))))
            segs_i = carry_segments[r_i] if has_segs and carry_segments else None
            if segs_i and self.alt_proposal > 0:
                prod_q = 1.0
                seg_total = 0
                for seg_w_raw, seg_len_raw in segs_i:
                    seg_l = int(seg_len_raw)
                    if seg_l <= 0:
                        continue
                    q_seg = q_alt if int(seg_w_raw) == self.alt_proposal else q
                    prod_q *= q_seg**seg_l
                    seg_total += seg_l
                if seg_total > 0:
                    if seg_total < n:
                        prod_q *= q ** (n - seg_total)
                    elif seg_total > n:
                        prod_q = prod_q ** (float(n) / float(seg_total))
                    # Exponent (n - 1) / n preserves exact q_w^(n-1) on single-width
                    # carries and weights mixed compact/wide segments symmetrically.
                    carry_surv = prod_q ** (float(n - 1) / float(n)) if n > 1 else 1.0
                    live.append(carry_surv * sig)
                    continue
            live.append((q ** (n - 1)) * sig)

        def _verify(
            prefix: Sequence[int],
            prob: Sequence[float],
            used_excess: Optional[Sequence[float]] = None,
        ) -> tuple[float, int]:
            p_max = max(prefix)
            cands = [k for k in sizes if k > p_max]
            if not cands:
                k_last = sizes[-1]
                return -rate * time_map[k_last], k_last
            best_k = cands[0]
            best_val = -float("inf")
            for k in cands:
                tot_fresh = 0.0
                for r_i in range(n_reqs):
                    if stopped_flags[r_i]:
                        continue
                    fresh_r = _cal_mass_at(r_i, k - prefix[r_i] - 1)
                    if rem_caps is not None:
                        used_r = (
                            float(used_excess[r_i])
                            if used_excess is not None
                            else float(prefix[r_i])
                        )
                        fresh_r = min(fresh_r, max(0.0, rem_caps[r_i] - used_r))
                    tot_fresh += prob[r_i] * fresh_r
                val = tot_fresh - rate * time_map[k]
                if val > best_val:
                    best_val = val
                    best_k = k
            return best_val, best_k

        now, width = _verify(carry, live)
        # Never price cruising off an unmeasured 0.5ms trial placeholder when
        # short-budget requests intentionally skipped uncalibrated exploration.
        has_measured_trial = has_hw_table or (self.rounds > 0 and self.trial_time > 0.0)
        if not effective_must_verify and has_measured_trial:
            has_alt = (
                has_hw_table and self.alt_proposal > 0 and self._base_alt_trial_ms > 0.0
            )
            cand_trials = (
                (self.alt_proposal, self.proposal) if has_alt else (self.proposal,)
            )
            best_net = now
            best_w_c = 0
            best_price = self.price
            best_probe_net = -float("inf")
            best_probe_w = 0
            best_probe_price = self.price
            for w_c in cand_trials:
                q_c = self.alt_survival_prob if w_c == self.alt_proposal else q
                t_c = (
                    self.estimate_trial_ms(seq_len=seq_len, proposal_width=w_c)
                    if has_hw_table
                    else eff_trial_time
                )
                price_c = rate * t_c
                inc_f: list[float] = []
                reward_f: list[float] = []
                for r_i in range(n_reqs):
                    raw_v = 1.0 + _cal_mass_at(r_i, w_c - 1)
                    if max_walk_caps is not None and r_i < len(max_walk_caps):
                        cap_v = float(max(1, min(int(max_walk_caps[r_i]), w_c)))
                        raw_v = min(raw_v, cap_v)
                    inc_f.append(raw_v)
                    if rem_caps is not None:
                        avail_excess = max(0.0, rem_caps[r_i] - float(carry[r_i]))
                        reward_f.append(min(raw_v, avail_excess))
                    else:
                        reward_f.append(raw_v)
                step = [max(1, int(math.ceil(v))) for v in inc_f]
                after = [n + inc for n, inc in zip(carry, step)]
                if max(after) >= sizes[-1]:
                    continue
                after_used = [float(n) + rv for n, rv in zip(carry, reward_f)]
                future, _ = _verify(
                    after,
                    [p * (q_c**v) for p, v in zip(live, inc_f)],
                    used_excess=after_used,
                )
                # Only tentative tokens before the first mismatch advance the verified
                # prefix, and total credited reward cannot exceed remaining output budget.
                extra = sum(
                    p
                    * (
                        rv
                        if q_c >= 1.0 - 1e-9
                        else q_c * (1.0 - (q_c**rv)) / (1.0 - q_c)
                    )
                    for p, rv in zip(live, reward_f)
                )
                net = extra + future - self.cruise_margin * price_c
                if net > best_net:
                    best_net = net
                    best_w_c = w_c
                    best_price = price_c
                if max(reward_f) > 1.0 and net > best_probe_net:
                    best_probe_net = net
                    best_probe_w = w_c
                    best_probe_price = price_c
            if best_w_c > 0:
                self.last_chosen_trial_width = best_w_c
                self.price = best_price
                return 0
            # Bounded periodic recovery probe independent of calibration availability
            # and survival relaxation ceiling so depressed survival never deadlocks.
            if (
                longest == 0
                and best_probe_w > 0
                and rem_probe_ok
                and self._direct_since_cruise >= self._recovery_probe_interval
            ):
                self._direct_since_cruise = 0
                self.last_chosen_trial_width = best_probe_w
                self.price = best_probe_price
                return 0
        return width


def splice_suffix_branches_into_tree(
    parents: torch.Tensor,
    ids: torch.Tensor,
    tokens: torch.Tensor,
    scores: torch.Tensor,
    suffix_conts: Sequence[Sequence[int]],
    carry_lens: Sequence[int],
    *,
    beam: int,
    width: int,
    base_depth: int,
    max_splice_frac: float = 0.25,
    max_evict_score_sum: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Splice per-request in-request suffix branches onto the draft tree tip.

    Replaces only low-mass neural leaf slots (never stem nodes or high-probability
    neural branches) and emits a valid topological ``(parents, ids, tokens, depth)``
    tuple consumed directly by ``build_tree_kernel_efficient`` without CPU mask loops.
    Returns ``(new_parents, new_ids, new_tokens, new_depth, num_spliced_reqs)``.
    """
    bs = int(ids.shape[0])
    if (
        bs == 0
        or beam < 2
        or width < 4
        or int(ids.shape[1]) != width - 1
        or len(suffix_conts) != bs
        or len(carry_lens) != bs
        or not any(len(c) >= 3 for c in suffix_conts)
    ):
        return parents, ids, tokens, base_depth, 0

    dev = ids.device
    old_p = int(parents.shape[1])
    eff_sufs: list[list[int]] = []
    # mode per row: ("carry", tip_id, attach_depth) | ("match", match_id, 1) | ("root", slot0, 0) | None
    splice_plans: list[Optional[tuple[str, int, int, torch.Tensor, torch.Tensor]]] = []

    scores_cpu = scores.detach().float().cpu().tolist()
    parents_cpu = parents.detach().cpu().tolist()
    for b in range(bs):
        c_len = int(carry_lens[b])
        n_fresh = (width - 1) - c_len
        cand_suf = suffix_conts[b]
        if n_fresh < 6 or len(cand_suf) < 3:
            eff_sufs.append([])
            splice_plans.append(None)
            continue

        cap_ls = min(len(cand_suf), max(3, int(n_fresh * max_splice_frac)), 8)
        fresh_sc = scores_cpu[b][c_len : width - 1]
        # Sort ascending to inspect the cumulative probability mass of evicted tail leaves.
        asc_sc = sorted(fresh_sc)
        ls = cap_ls
        while ls >= 2 and sum(asc_sc[:ls]) > max_evict_score_sum:
            ls -= 1
        if ls < 2:
            eff_sufs.append([])
            splice_plans.append(None)
            continue

        fresh_ids = ids[b, c_len : width - 1]
        fresh_toks = tokens[b, c_len : width - 1]
        fresh_sc_t = scores[b, c_len : width - 1]
        # Stable descending argsort on topologically ordered fresh nodes preserves ancestor closure.
        order = fresh_sc_t.argsort(descending=True, stable=True)
        par_row_b = parents_cpu[b]

        # Walk and merge the longest retained matching token prefix from root (c_len==0)
        # or carry tip (c_len>0) to fixed point so overlapping suffix continuations never
        # duplicate existing token paths or waste audit capacity. Because cur_ls <= 8
        # strictly decreases on each retry and aborts below min_need >= 2, convergence is
        # guaranteed in <= cur_ls iterations with kept_ids matching the final cur_ls.
        cur_ls = ls
        kept_ids = fresh_ids[:0]
        kept_toks = fresh_toks[:0]
        attach_id = ((c_len - 1) * beam) if c_len > 0 else -1
        attach_depth = c_len
        matched_len = 0
        used_d1: set[int] = set()
        valid_plan = True
        while True:
            k_keep = n_fresh - cur_ls
            keep_idx = order[:k_keep].sort().values
            kept_ids = fresh_ids[keep_idx]
            kept_toks = fresh_toks[keep_idx]
            kept_ids_cpu = kept_ids.tolist()
            kept_toks_cpu = kept_toks.tolist()

            children_by_parent: dict[int, dict[int, int]] = {}
            used_d1 = set()
            for kid_raw, ktok_raw in zip(kept_ids_cpu, kept_toks_cpu):
                kid = int(kid_raw)
                ktok = int(ktok_raw)
                ptb = kid // beam
                if ptb == 0:
                    used_d1.add(kid)
                    par_id = -1
                elif ptb < old_p:
                    par_id = int(par_row_b[ptb])
                else:
                    continue
                children_by_parent.setdefault(par_id, {}).setdefault(ktok, kid)

            cur_node = ((c_len - 1) * beam) if c_len > 0 else -1
            cur_d = c_len
            m_len = 0
            while m_len < len(cand_suf):
                nxt_node = children_by_parent.get(cur_node, {}).get(
                    int(cand_suf[m_len])
                )
                if nxt_node is None:
                    break
                cur_node = nxt_node
                cur_d += 1
                m_len += 1

            rem_avail = len(cand_suf) - m_len
            min_need = 3 if m_len == 0 else 2
            next_ls = min(cur_ls, rem_avail)
            if next_ls < min_need:
                valid_plan = False
                break
            attach_id = cur_node
            attach_depth = cur_d
            matched_len = m_len
            if next_ls == cur_ls:
                break
            cur_ls = next_ls

        if not valid_plan:
            eff_sufs.append([])
            splice_plans.append(None)
            continue

        novel_suf = [int(x) for x in cand_suf[matched_len : matched_len + cur_ls]]
        if matched_len == 0 and c_len == 0:
            free_slot0 = next((s for s in range(beam) if s not in used_d1), -1)
            if free_slot0 < 0:
                eff_sufs.append([])
                splice_plans.append(None)
                continue
            eff_sufs.append(novel_suf)
            splice_plans.append(("root", free_slot0, 0, kept_ids, kept_toks))
        else:
            mode_tag = "carry" if (matched_len == 0 and c_len > 0) else "match"
            eff_sufs.append(novel_suf)
            splice_plans.append(
                (mode_tag, attach_id, attach_depth, kept_ids, kept_toks)
            )

    max_new_slots = 0
    max_branch_depth = base_depth
    for b in range(bs):
        plan = splice_plans[b]
        suf = eff_sufs[b]
        if plan is None or not suf:
            continue
        mode_b, _ref_id, attach_d, _, _ = plan
        slots_needed = (len(suf) - 1) if mode_b == "root" else len(suf)
        max_new_slots = max(max_new_slots, slots_needed)
        max_branch_depth = max(max_branch_depth, attach_d + len(suf))

    if not any(plan is not None for plan in splice_plans):
        return parents, ids, tokens, base_depth, 0

    # Depth-1 EAGLE trees arrive with parents.shape == (bs, 0); reserve slot 0
    # as the root sentinel (-1) before allocating new suffix parent slots.
    slot_base = max(1, old_p)
    min_req_p = slot_base + max_new_slots
    extra_depth = (max_new_slots + beam - 1) // beam if max_new_slots > 0 else 0
    depth_for_slots = ((max(0, min_req_p - 1) + beam - 1) // beam) + 1
    new_depth = max(base_depth + extra_depth, max_branch_depth, depth_for_slots)
    new_p = max(beam * (new_depth - 1) + 1, min_req_p)

    new_parents = (
        F.pad(parents, (0, new_p - old_p), value=-1)
        if new_p > old_p
        else parents.clone()
    )
    new_ids_rows: list[torch.Tensor] = []
    new_toks_rows: list[torch.Tensor] = []
    num_spliced = 0

    for b in range(bs):
        plan = splice_plans[b]
        suf = eff_sufs[b]
        if plan is None or not suf:
            new_ids_rows.append(ids[b])
            new_toks_rows.append(tokens[b])
            continue
        num_spliced += 1
        mode_b, ref_id, _attach_d, kept_ids, kept_toks = plan
        c_len = int(carry_lens[b])
        ls = len(suf)
        stem_ids = ids[b, :c_len]
        stem_toks = tokens[b, :c_len]

        if mode_b == "root":
            # First suffix token occupies free depth-1 slot ref_id (parent_tb_idx == 0 -> root).
            if ls == 1:
                suf_ids = ids.new_tensor([ref_id])
            else:
                tail_slots = torch.arange(
                    slot_base, slot_base + ls - 1, device=dev, dtype=ids.dtype
                )
                tail_ids = tail_slots * beam
                suf_ids = torch.cat((ids.new_tensor([ref_id]), tail_ids), dim=0)
                suf_parents = torch.empty(
                    (ls - 1,), device=dev, dtype=new_parents.dtype
                )
                suf_parents[0] = ref_id
                if ls > 2:
                    suf_parents[1:] = tail_ids[:-1].to(new_parents.dtype)
                new_parents[b, slot_base : slot_base + ls - 1] = suf_parents
        else:
            slots = torch.arange(slot_base, slot_base + ls, device=dev, dtype=ids.dtype)
            suf_ids = slots * beam
            suf_parents = torch.empty((ls,), device=dev, dtype=new_parents.dtype)
            suf_parents[0] = ref_id
            if ls > 1:
                suf_parents[1:] = suf_ids[:-1].to(new_parents.dtype)
            new_parents[b, slot_base : slot_base + ls] = suf_parents

        suf_toks = tokens.new_tensor(suf)
        new_ids_rows.append(torch.cat((stem_ids, kept_ids, suf_ids), dim=0))
        new_toks_rows.append(torch.cat((stem_toks, kept_toks, suf_toks), dim=0))

    return (
        new_parents,
        torch.stack(new_ids_rows, dim=0),
        torch.stack(new_toks_rows, dim=0),
        new_depth,
        num_spliced,
    )


class BiSpecOnlineController:
    """Two-regime physical coupon-collector RLS & MoE-optimal width controller."""

    def __init__(
        self,
        *,
        draft_width: int,
        max_audit_width: int,
        draft_steps: Optional[int] = None,
        num_experts: int = 128,
        num_experts_per_tok: int = 8,
    ) -> None:
        self.draft_width = max(2, int(draft_width))
        self.max_audit_width = max(self.draft_width, int(max_audit_width))
        self.draft_steps = (
            max(1, min(self.draft_width - 1, int(draft_steps)))
            if draft_steps is not None
            else max(1, self.draft_width - 1)
        )
        self.num_experts = max(1, int(num_experts))
        self.num_experts_per_tok = max(1, int(num_experts_per_tok))

        self.ema_filter_step_ms: float = 9.5
        self.ema_tip_draft_ms: float = 2.1
        self.ema_draft_extend_ms: float = 0.7
        self.ema_carry_survival: float = 0.90
        self.ema_filter_gain: float = 3.2
        self.ema_lookahead_gain: float = 2.4
        self.draft_alpha: float = 1.05
        self._draft_cal_obs: int = 0

        # Physical coupon-collector + linear dense/dispatch load RLS:
        # T_exact(bs, W) = a + b * psi(bs, W), where psi(M) = phi(M) + 0.008 * M
        # models unique routed experts out of E plus linear QKV/lm_head/multi-tile cost.
        self._t_fixed_ms: float = 5.5
        self._t_moe_ms: float = 18.0
        self._b_prior: float = 18.0
        init_pts = [4, 8, 12, 16, 20, 24, 28, 32, 48]
        xs = [self.load_feature(1, w) for w in init_pts]
        ys = [self._t_fixed_ms + self._t_moe_ms * x for x in xs]
        w_pt = 2.0 / len(xs)
        self._rls_n: float = 2.0
        self._rls_x: float = sum(xs) * w_pt
        self._rls_xx: float = sum(x * x for x in xs) * w_pt
        self._rls_y: float = sum(ys) * w_pt
        self._rls_xy: float = sum(x * y for x, y in zip(xs, ys)) * w_pt
        self._observed_bucket_ms: dict[tuple[int, int], float] = {}
        self.ema_audit_ms_by_bucket: dict[int, float] = {
            w: self._t_fixed_ms + self._t_moe_ms * self.load_feature(1, w)
            for w in BISPEC_AUDIT_BUCKETS
        }

        # Counterfactual direct acceptance curve tau(W) learned online from accept_index.
        self.ema_direct_tau_by_width: dict[int, float] = {}
        self._observed_direct_widths: set[int] = set()

        # Ground-truth realized end-to-end GPU throughput (tok/ms) per batch size.
        self.ema_direct_rate_by_bs: dict[int, float] = {}
        self.ema_cruise_rate_by_bs: dict[int, float] = {}
        self._direct_count_by_bs: dict[int, int] = {}
        self._cruise_count_by_bs: dict[int, int] = {}
        self._warmup_seen_by_bs: dict[int, int] = {}
        self._probe_step_by_bs: dict[int, int] = {}
        self._pending_cruise_probe_by_bs: dict[int, bool] = {}
        self._analytical_probe_step: int = 0
        self._pending_analytical_probe: bool = False
        self._live_telemetry_active: bool = False

        self._cycles_seen: int = 0
        self._filter_obs: int = 0
        self._direct_obs: int = 0
        self._last_direct_explore_obs: int = 0
        # Scope low-survival cooldown, filter quality, and recovery per batch size so
        # poor filter observations at one BS never starve another BS's pending probe.
        self._cycles_seen_by_bs: dict[int, int] = {}
        self._filter_obs_by_bs: dict[int, int] = {}
        self._ema_carry_survival_by_bs: dict[int, float] = {}
        self._ema_filter_gain_by_bs: dict[int, float] = {}
        self._bypass_countdown_by_bs: dict[int, int] = {}
        self._bypass_last_filter_obs_by_bs: dict[int, int] = {}
        self._bypass_recovery_pending_by_bs: dict[int, bool] = {}
        self.last_decision_was_probe: bool = False
        self._last_batch_size: int = 1

    def phi(self, batch_size: int, width: int) -> float:
        if self.num_experts <= 1 or self.num_experts_per_tok >= self.num_experts:
            return 1.0
        p = min(
            1.0,
            max(1e-4, float(self.num_experts_per_tok) / float(self.num_experts)),
        )
        m = max(1, int(batch_size) * int(width))
        return 1.0 - (1.0 - p) ** float(m)

    def load_feature(self, batch_size: int, width: int) -> float:
        m = max(1, int(batch_size) * int(width))
        return self.phi(batch_size, width) + 0.008 * float(m)

    def estimate_audit_ms(
        self, width: int, *, batch_size: Optional[int] = None
    ) -> float:
        bs = self._last_batch_size if batch_size is None else max(1, int(batch_size))
        w = max(1, int(width))
        rls_ms = max(1.0, self._t_fixed_ms + self._t_moe_ms * self.load_feature(bs, w))
        obs_ms = self._observed_bucket_ms.get((bs, w))
        if obs_ms is not None:
            return max(1.0, 0.65 * rls_ms + 0.35 * obs_ms)
        return rls_ms

    def max_direct_commits(self, width: Optional[int] = None) -> int:
        """Executable single-path commit limit for a draft tree of ``width`` tokens."""
        w = self.draft_width if width is None else max(1, int(width))
        return max(1, min(w, self.draft_steps + 1))

    def estimate_direct_tau(self, width: int) -> float:
        max_w_commits = float(self.max_direct_commits(width))
        if width in self._observed_direct_widths:
            return min(max_w_commits, self.ema_direct_tau_by_width[width])
        max_draft_commits = float(self.max_direct_commits(self.draft_width))
        raw_base = self.ema_direct_tau_by_width.get(
            self.draft_width, 1.0 + max(0.5, self.ema_filter_gain)
        )
        base = min(max_draft_commits, raw_base)
        est = 1.0 + max(0.0, base - 1.0) * min(
            1.0, (width / float(self.draft_width)) ** 0.36
        )
        return min(max_w_commits, est)

    def reset_for_new_request(self) -> None:
        """Re-center per-request draft calibration so low-acceptance prose never starves code/math."""
        self.draft_alpha = 0.50 * self.draft_alpha + 0.50 * 1.05
        self._draft_cal_obs = min(self._draft_cal_obs, 2)

    def observe_draft_score_calibration(
        self, predicted_draft_acc: float, actual_correct_drafts: float
    ) -> None:
        """Calibrate draft cumulative path probability sum against exact correct drafts."""
        if predicted_draft_acc < 0.15:
            return
        ratio = (float(actual_correct_drafts) + 0.30) / (
            float(predicted_draft_acc) + 0.30
        )
        ratio = max(0.18, min(1.95, ratio))
        self._draft_cal_obs += 1
        fast_shift = (
            self._draft_cal_obs <= 5
            or ratio < self.draft_alpha * 0.68
            or ratio > self.draft_alpha * 1.32
        )
        w_cal = 0.40 if fast_shift else 0.14
        self.draft_alpha = (1.0 - w_cal) * self.draft_alpha + w_cal * ratio

    def select_optimal_direct_width(
        self,
        sorted_scores: Sequence[float],
        *,
        batch_size: int,
        min_rem_budget: int,
        min_width: int = 4,
        max_width: Optional[int] = None,
        draft_ms_override: Optional[float] = None,
        buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
    ) -> tuple[int, float, float]:
        """Select per-step MoE-optimal verify bucket W* from live cumulative draft scores."""
        bs = max(1, int(batch_size))
        cap_w = (
            self.draft_width
            if max_width is None
            else min(self.draft_width, int(max_width))
        )
        floor_w = min(cap_w, max(2, int(min_width)))
        cands = [int(w) for w in buckets if floor_w <= int(w) <= cap_w]
        if not cands:
            cands = [max(2, cap_w)]
        n_s = len(sorted_scores)
        prefix = [0.0] * (n_s + 1)
        lin_prefix = [0.0] * (n_s + 1)
        acc = 0.0
        lin_acc = 0.0
        top4_sum = sum(max(0.0, float(x)) for x in sorted_scores[:4])
        use_concave = bs == 1 and top4_sum >= 1.65
        for idx, val in enumerate(sorted_scores):
            fval = max(0.0, float(val))
            lin_acc += fval
            lin_prefix[idx + 1] = lin_acc
            if fval < 0.008:
                acc += 0.15 * fval
            elif use_concave:
                acc += fval**0.62
            else:
                acc += fval
            prefix[idx + 1] = acc

        t_draft = (
            self.ema_tip_draft_ms
            if draft_ms_override is None
            else float(draft_ms_override)
        )
        rem_draft = max(0.0, float(min_rem_budget - 1))
        best_w = cands[0]
        best_rate = -1.0
        best_raw = 0.0
        for w in cands:
            k = min(max(0, w - 1), n_s)
            raw_sum = prefix[k]
            exp_tok = 1.0 + min(
                rem_draft,
                float(min(k, self.draft_steps)),
                self.draft_alpha * raw_sum,
            )
            repack_ms = 0.0 if w == cap_w else 0.08
            denom = max(
                1.0,
                t_draft
                + self.estimate_audit_ms(w, batch_size=bs)
                + self.ema_draft_extend_ms
                + repack_ms,
            )
            rate = exp_tok / denom
            if rate > best_rate:
                best_rate = rate
                best_w = w
                best_raw = lin_prefix[k]
        return best_w, best_rate, best_raw

    def observe_verify_bucket_gpu_ms(
        self,
        *,
        batch_size: int,
        audit_width: int,
        verify_gpu_ms: float,
        draft_gpu_ms: float = 0.0,
        ext_gpu_ms: float = 0.0,
    ) -> None:
        """Update coupon-collector RLS from asynchronous CUDA-event stage timings."""
        bs = max(1, int(batch_size))
        alpha = 0.25
        if 0.1 < draft_gpu_ms < 80.0:
            self.ema_tip_draft_ms = (
                1.0 - alpha
            ) * self.ema_tip_draft_ms + alpha * draft_gpu_ms
        if 0.05 < ext_gpu_ms < 50.0:
            self.ema_draft_extend_ms = (
                1.0 - alpha
            ) * self.ema_draft_extend_ms + alpha * ext_gpu_ms
        if 0.5 < verify_gpu_ms < 250.0:
            w_int = max(1, int(audit_width))
            prev_obs = self._observed_bucket_ms.get((bs, w_int))
            self._observed_bucket_ms[(bs, w_int)] = (
                verify_gpu_ms
                if prev_obs is None
                else 0.72 * prev_obs + 0.28 * verify_gpu_ms
            )
            x = self.load_feature(bs, w_int)
            decay = 0.96
            self._rls_n = self._rls_n * decay + 1.0
            self._rls_x = self._rls_x * decay + x
            self._rls_xx = self._rls_xx * decay + x * x
            self._rls_y = self._rls_y * decay + verify_gpu_ms
            self._rls_xy = self._rls_xy * decay + x * verify_gpu_ms
            x_bar = self._rls_x / self._rls_n
            y_bar = self._rls_y / self._rls_n
            vx = max(0.0, self._rls_xx / self._rls_n - x_bar * x_bar)
            cxy = self._rls_xy / self._rls_n - x_bar * y_bar
            lam = 0.008
            if self.num_experts <= 1 or self.num_experts_per_tok >= self.num_experts:
                b_fit = 0.0
            else:
                b_fit = max(0.0, (cxy + lam * self._b_prior) / (vx + lam))
            a_fit = y_bar - b_fit * x_bar
            if a_fit < 1.0:
                a_fit = 1.0
                b_fit = max(0.0, (y_bar - a_fit) / max(1e-6, x_bar))
            self._t_fixed_ms = a_fit
            self._t_moe_ms = b_fit
            for bk in BISPEC_AUDIT_BUCKETS:
                self.ema_audit_ms_by_bucket[bk] = self.estimate_audit_ms(
                    bk, batch_size=bs
                )

    def select_direct_verify_width(
        self,
        *,
        batch_size: int,
        min_rem_budget: int,
        buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
        allow_explore: bool = True,
    ) -> int:
        """Select MoE-optimal direct verification bucket W* maximizing E[tok]/ms."""
        bs = max(1, int(batch_size))
        cands = sorted({int(w) for w in buckets if 2 <= int(w) <= self.draft_width})
        if not cands:
            return self.draft_width
        if len(cands) == 1:
            return cands[0]
        rem_int = max(1, int(min_rem_budget))
        full_w = cands[-1]
        # Periodic full-width exploration keeps upper-bucket counterfactual tau fresh.
        # Consume each exploration checkpoint at most once and skip exhausted budgets.
        if (
            allow_explore
            and self._direct_obs > 0
            and (self._direct_obs % 12 == 0)
            and self._last_direct_explore_obs != self._direct_obs
            and rem_int >= full_w
        ):
            self._last_direct_explore_obs = self._direct_obs
            return full_w

        rem = float(rem_int)
        best_w = cands[-1]
        best_rate = -1.0
        for w in cands:
            exp_tok = min(rem, max(1.0, self.estimate_direct_tau(w)))
            denom = max(
                1.0,
                self.ema_tip_draft_ms
                + self.estimate_audit_ms(w, batch_size=bs)
                + self.ema_draft_extend_ms,
            )
            rate = exp_tok / denom
            if rate > best_rate:
                best_rate = rate
                best_w = w
        return best_w

    def observe_realized_step(
        self,
        *,
        step_kind: str,
        batch_size: int,
        elapsed_gpu_ms: float,
        num_accept_tokens: int,
    ) -> None:
        """Record ground-truth CUDA-event end-to-end throughput (tok/ms) without host stalls."""
        if (
            step_kind not in ("direct", "cruise")
            or elapsed_gpu_ms <= 0.2
            or elapsed_gpu_ms > 500.0
            or num_accept_tokens <= 0
        ):
            return
        bs = max(1, int(batch_size))
        self._live_telemetry_active = True
        seen = self._warmup_seen_by_bs.get(bs, 0) + 1
        self._warmup_seen_by_bs[bs] = seen
        # Skip the first 2 cold steps per batch size so JIT/autotune never poisons EMA.
        if seen <= 2:
            return
        rate = float(num_accept_tokens) / float(elapsed_gpu_ms)
        alpha = 0.25
        if step_kind == "direct":
            cnt = self._direct_count_by_bs.get(bs, 0) + 1
            self._direct_count_by_bs[bs] = cnt
            if cnt == 1 or bs not in self.ema_direct_rate_by_bs:
                self.ema_direct_rate_by_bs[bs] = rate
            else:
                self.ema_direct_rate_by_bs[bs] = (
                    1.0 - alpha
                ) * self.ema_direct_rate_by_bs[bs] + alpha * rate
        elif step_kind == "cruise":
            cnt = self._cruise_count_by_bs.get(bs, 0) + 1
            self._cruise_count_by_bs[bs] = cnt
            if cnt == 1 or bs not in self.ema_cruise_rate_by_bs:
                self.ema_cruise_rate_by_bs[bs] = rate
            else:
                self.ema_cruise_rate_by_bs[bs] = (
                    1.0 - alpha
                ) * self.ema_cruise_rate_by_bs[bs] + alpha * rate

    def should_bypass_filtering(
        self,
        *,
        batch_size: int = 1,
        min_rem_budget: int = 32,
        remaining_token_budgets: Optional[Sequence[int]] = None,
        buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
        max_filter_steps: int = 5,
        max_chain_tokens: int = 36,
    ) -> bool:
        """Decide whether 0-cruise Direct GPU verify beats multi-pass narrow cruising."""
        bs = max(1, int(batch_size))
        self._last_batch_size = bs
        self.last_decision_was_probe = False
        if remaining_token_budgets is not None and len(remaining_token_budgets) > 0:
            rem_list = [max(1, int(r)) for r in remaining_token_budgets]
            eff_min_rem = min(rem_list)
        else:
            eff_min_rem = max(1, int(min_rem_budget))
            rem_list = [eff_min_rem] * bs
        if eff_min_rem <= 4:
            return True
        cd = self._bypass_countdown_by_bs.get(bs, 0)
        if cd > 0:
            self._bypass_countdown_by_bs[bs] = cd - 1
            return True
        if self._bypass_recovery_pending_by_bs.get(bs, False) and eff_min_rem >= 8:
            # Force one measured recovery filter trial when this BS's cooldown expires.
            self._bypass_recovery_pending_by_bs[bs] = False
            self._pending_cruise_probe_by_bs[bs] = False
            self.last_decision_was_probe = True
            return False
        bs_cycles = self._cycles_seen_by_bs.get(bs, 0)
        bs_fobs = self._filter_obs_by_bs.get(bs, 0)
        bs_surv = self._ema_carry_survival_by_bs.get(bs, 0.90)
        bs_gain = self._ema_filter_gain_by_bs.get(bs, 3.2)
        if (
            bs_cycles >= 6
            and bs_fobs > self._bypass_last_filter_obs_by_bs.get(bs, -1)
            and bs_surv < 0.35
            and bs_gain < 1.35
        ):
            self._bypass_last_filter_obs_by_bs[bs] = bs_fobs
            self._bypass_countdown_by_bs[bs] = 7
            self._bypass_recovery_pending_by_bs[bs] = True
            return True

        d_cnt = self._direct_count_by_bs.get(bs, 0)
        c_cnt = self._cruise_count_by_bs.get(bs, 0)
        seen = self._warmup_seen_by_bs.get(bs, 0)
        # When live realized step telemetry is active, use ground-truth tok/ms comparison
        # with cold-step warmup protection and symmetric two-way re-probing.
        if self._live_telemetry_active or d_cnt > 0 or c_cnt > 0 or seen > 0:
            if d_cnt < 2:
                self.last_decision_was_probe = True
                return True
            if c_cnt == 0:
                self.last_decision_was_probe = True
                return False
            if d_cnt >= 2 and c_cnt >= 1:
                prefer_direct = (
                    self.ema_cruise_rate_by_bs[bs]
                    <= self.ema_direct_rate_by_bs[bs] * 1.02
                )
                # Advance probe step on every decision regardless of which arm runs so
                # a periodic probe fires once every 16 steps and never locks in.
                probe_step = self._probe_step_by_bs.get(bs, 0) + 1
                self._probe_step_by_bs[bs] = probe_step
                # Service any deferred cruise probe BEFORE ordinary preference selection
                # and clear it only when an eligible (rem >= 8) measured cruise executes.
                if self._pending_cruise_probe_by_bs.get(bs, False) and (
                    eff_min_rem >= 8
                ):
                    self._pending_cruise_probe_by_bs[bs] = False
                    self.last_decision_was_probe = True
                    return False
                if prefer_direct:
                    if probe_step % 16 == 0:
                        if eff_min_rem >= 8:
                            self.last_decision_was_probe = True
                            return False
                        self._pending_cruise_probe_by_bs[bs] = True
                    return True
                if probe_step % 16 == 0:
                    self.last_decision_was_probe = True
                    return True
                return False
            return False

        # Analytical RLS fallback before live telemetry (or in standalone unit tests).
        if self._filter_obs == 0 and eff_min_rem >= 8:
            self.last_decision_was_probe = True
            return False
        self._analytical_probe_step += 1
        if self._direct_obs > 0 and (self._analytical_probe_step % 16 == 0):
            self._pending_analytical_probe = True
        if self._pending_analytical_probe and eff_min_rem >= 8:
            self._pending_analytical_probe = False
            self.last_decision_was_probe = True
            return False

        # Standard EAGLE bypass executes at the configured draft_width, so price
        # direct verification at self.draft_width rather than an unexecuted width.
        w_direct = self.draft_width
        direct_tau_w = max(1.0, self.estimate_direct_tau(w_direct))
        tok_direct = sum(min(float(rem_i), direct_tau_w) for rem_i in rem_list) / float(
            len(rem_list)
        )
        t_direct = max(
            1.0,
            self.ema_tip_draft_ms
            + self.estimate_audit_ms(w_direct, batch_size=bs)
            + self.ema_draft_extend_ms,
        )
        rate_direct = tok_direct / t_direct

        # Compare against executable 1..min(3, max_filter_steps)-round narrow-view
        # cruising + eligible Zero-Draft or Tip-Draft Audit under configured limits.
        max_round_walk = float(self.max_direct_commits(self.draft_width))
        gain = min(max_round_walk, max(0.8, self.ema_filter_gain))
        surv = max(0.25, min(0.99, self.ema_carry_survival))
        la_gain = max(0.5, min(gain * 0.75, self.ema_lookahead_gain))
        max_r = min(3, max(0, int(max_filter_steps)))
        chain_cap = max(1, int(max_chain_tokens))
        eff_tip_la = max(2, min(12, self.draft_width))
        best_cruise_rate = -1.0
        max_phys_cap = float(max(0, self.max_audit_width - 3))
        prev_phys_carries = [0.0] * len(rem_list)
        for n_rounds in range(1, max_r + 1):
            if n_rounds > 1 and any(
                (float(rem_i) - prev_c) <= 0.0
                or prev_c >= float(chain_cap)
                or prev_c >= max_phys_cap
                for rem_i, prev_c in zip(rem_list, prev_phys_carries)
            ):
                # Filtering already terminated at the end of round (n_rounds - 1).
                break
            # Physical carries may consume the final remaining token in a filter walk
            # and must be budgeted in audit width & termination checks; credited carry
            # yield caps at rem_i - 1 because the final token cannot earn a root bonus.
            phys_carry_ests = [
                min(
                    float(rem_i),
                    max_phys_cap,
                    float(chain_cap),
                    n_rounds * gain,
                )
                for rem_i in rem_list
            ]
            prev_phys_carries = phys_carry_ests
            avg_phys_carry = sum(phys_carry_ests) / float(len(phys_carry_ests))
            max_phys_carry = max(phys_carry_ests)
            if avg_phys_carry < 2.0:
                continue
            eff_surv = surv ** (1.0 + 0.08 * (n_rounds - 1))
            # Execution prohibits 1-round zero-draft unless saturated (avg carry >= 8)
            # or EVERY request reaches terminal budget (rem_after <= 1).
            all_terminal = all(
                (float(rem_i) - phys_i) <= 1.0
                for rem_i, phys_i in zip(rem_list, phys_carry_ests)
            )
            zd_eligible = (n_rounds >= 2) or (avg_phys_carry >= 8.0) or all_terminal
            credited_carry_ests = [
                min(phys_i, max(0.0, float(rem_i - 1)))
                for rem_i, phys_i in zip(rem_list, phys_carry_ests)
            ]
            # Physically reachable zero-draft without suffix commits at most 1 + credited_i.
            tok_zd_per_req = [
                min(float(rem_i), 1.0 + cred_i * eff_surv)
                for rem_i, cred_i in zip(rem_list, credited_carry_ests)
            ]
            tok_zd = sum(tok_zd_per_req) / float(len(tok_zd_per_req))
            if zd_eligible:
                need_zd = int(math.ceil(max_phys_carry + 2))
                w_zd = self.max_audit_width
                for b in buckets:
                    if b >= need_zd and b <= self.max_audit_width:
                        w_zd = int(b)
                        break
                t_zd = max(
                    1.0,
                    n_rounds * self.ema_filter_step_ms
                    + max(0, n_rounds - 1) * self.ema_draft_extend_ms
                    + self.estimate_audit_ms(w_zd, batch_size=bs)
                    + self.ema_draft_extend_ms,
                )
                best_cruise_rate = max(best_cruise_rate, tok_zd / t_zd)

            # Actual execution stops cruising and runs Zero-Draft Audit whenever
            # every projected request reaches rem_after <= 1, making both Tip-Draft
            # Audit and any further filter round unavailable.
            if all_terminal:
                break

            # Plan B: Tip-Draft Audit
            min_tip = int(math.ceil(max_phys_carry + 2))
            target_tip = min(
                self.max_audit_width,
                max(min_tip, int(math.ceil(max_phys_carry + eff_tip_la))),
            )
            w_tip = -1
            for b in buckets:
                if min_tip <= b <= self.max_audit_width and b >= target_tip:
                    w_tip = int(b)
                    break
            if w_tip < 0:
                for b in buckets:
                    if min_tip <= b <= self.max_audit_width:
                        w_tip = int(b)
                        break
            if w_tip < 0:
                w_tip = max(min_tip, self.max_audit_width)
            tok_tip = sum(
                min(
                    float(rem_i),
                    tok_zd_i
                    + (eff_surv**1.3)
                    * min(
                        float(
                            max(
                                0,
                                min(
                                    self.draft_steps,
                                    w_tip - int(math.ceil(phys_i)) - 1,
                                ),
                            )
                        ),
                        max(0.0, float(rem_i) - phys_i - 1.0),
                        la_gain,
                    ),
                )
                for rem_i, phys_i, tok_zd_i in zip(
                    rem_list, phys_carry_ests, tok_zd_per_req
                )
            ) / float(len(rem_list))
            t_tip = max(
                1.0,
                n_rounds * (self.ema_filter_step_ms + self.ema_draft_extend_ms)
                + self.ema_tip_draft_ms
                + self.estimate_audit_ms(w_tip, batch_size=bs)
                + self.ema_draft_extend_ms,
            )
            best_cruise_rate = max(best_cruise_rate, tok_tip / t_tip)

        return best_cruise_rate <= rate_direct * 1.01

    def _executable_hedge_slots(
        self,
        state: RequestFilterState,
        *,
        audit_width: int,
        enable_hedge: bool,
        zero_draft: bool,
        carry_len_override: Optional[int] = None,
        budget_cap: Optional[float] = None,
        stop_token_ids: Optional[set[int]] = None,
    ) -> int:
        """Return executable hedge slot count (0, 1, or 2) for a candidate audit width."""
        c_len = (
            len(state.carry_tokens)
            if carry_len_override is None
            else max(0, int(carry_len_override))
        )
        if not (
            enable_hedge
            and state.is_greedy
            and c_len > 0
            and state.weakest_pos >= 0
            and state.hedge_token >= 0
            and state.min_margin < 3.5
            and (int(audit_width) - c_len) >= 4
        ):
            return 0
        if stop_token_ids and state.hedge_token in stop_token_ids:
            return 0
        rem_after_weak = (
            max(0.0, float(budget_cap) - float(state.weakest_pos + 1))
            if budget_cap is not None
            else float("inf")
        )
        if rem_after_weak < 1.0:
            return 0
        if (
            state.hedge_next_token >= 0
            and rem_after_weak >= 2.0
            and (not stop_token_ids or state.hedge_next_token not in stop_token_ids)
            and (int(audit_width) - c_len - 2) >= 1
        ):
            if zero_draft or (
                (int(audit_width) - c_len - 1) > self.draft_width
                or (int(audit_width) - c_len - 2) >= 4
            ):
                return 2
        return 1

    @staticmethod
    def _estimate_terminal_row_yield(
        *,
        carry_len: int,
        surv: float,
        h_slots: int,
        weakest_pos: int,
        budget_cap: float,
    ) -> float:
        """Bound expected commits for an EOS-terminated carry row.

        When all carries pass, commit trims at the stop token ``carry_preds[-1]``
        (at most ``carry_len`` tokens, with no root bonus or lookahead). Only an
        executable greedy hedge on a carry rollback can recover beyond ``weakest_pos + 1``.
        """
        c = max(1, int(carry_len))
        term_base = 1.0
        p_reach = 1.0
        for _ in range(1, c):
            p_reach *= surv
            term_base += p_reach
        phys_cap = float(c)
        hedge_bonus = 0.0
        if h_slots > 0 and 0 <= weakest_pos < c:
            rem_after_weak = max(0.0, budget_cap - float(weakest_pos + 1))
            max_h_ext = min(float(h_slots), rem_after_weak)
            if max_h_ext > 0.0:
                p_rej_weak = (surv**weakest_pos) * (1.0 - surv)
                if max_h_ext >= 2.0:
                    hedge_extra = 1.0 + surv
                elif max_h_ext >= 1.0:
                    hedge_extra = 1.0
                else:
                    hedge_extra = max_h_ext
                hedge_bonus = p_rej_weak * 0.5 * hedge_extra
                phys_cap = float(max(c, weakest_pos + 1 + int(max_h_ext)))
        return min(budget_cap, phys_cap, term_base + hedge_bonus)

    def _price_immediate_carry_audit(
        self,
        states: Sequence[RequestFilterState],
        *,
        triggered_by_quorum: bool,
        elapsed_filter_ms: float,
        buckets: Sequence[int],
        enable_hedge: bool,
        zero_draft_prefer_lookahead: int = 2,
        zero_draft_suffix_lens: Optional[Sequence[int]] = None,
        remaining_token_budgets: Optional[Sequence[int]] = None,
        stop_token_sets: Optional[Sequence[set[int]]] = None,
    ) -> tuple[bool, float, int]:
        """Price executable Zero-Draft vs Tip-Draft immediate audit strategies.

        Returns ``(use_zero_draft, best_rate, chosen_width)`` using physically reachable
        lookahead bounds, per-request suffix availability, per-width hedge eligibility,
        terminal-row bounds, remaining output budget caps, and full stage costs.
        """
        bs = len(states)
        rem_after = (
            [max(0, int(r)) for r in remaining_token_budgets]
            if (
                remaining_token_budgets is not None
                and len(remaining_token_budgets) == bs
            )
            else None
        )
        carry_lens = [len(s.carry_tokens) for s in states]
        stop_sets = (
            list(stop_token_sets)
            if (stop_token_sets is not None and len(stop_token_sets) == bs)
            else None
        )
        prelim_hedges = [
            should_arm_hedge(
                states[i],
                enable_hedge=enable_hedge,
                audit_capacity=self.max_audit_width,
                max_new_tokens_remaining=(
                    max(1, carry_lens[i] + rem_after[i])
                    if rem_after is not None
                    else None
                ),
                stop_token_ids=stop_sets[i] if stop_sets is not None else None,
            )
            for i in range(bs)
        ]
        all_stopped = all(
            states[i].reached_stop or (rem_after is not None and rem_after[i] <= 1)
            for i in range(bs)
        )
        avg_carry = sum(carry_lens) / bs
        max_rounds = max(s.filter_rounds for s in states)
        surv = max(0.2, min(0.99, self.ema_carry_survival))
        pass_all_prob = (0.55 if triggered_by_quorum else 0.85) * (
            surv ** max(1.0, avg_carry / 6.0)
        )
        req_suf_lens, zero_pref_la_per_req = zero_draft_prefer_lookahead_per_request(
            states,
            suffix_lens=zero_draft_suffix_lens,
            fallback_prefer_lookahead=zero_draft_prefer_lookahead,
        )
        w_zero = select_audit_bucket(
            states,
            hedge_flags=prelim_hedges,
            base_draft_tokens=self.draft_width,
            max_audit_width=self.max_audit_width,
            prefer_lookahead=2,
            prefer_lookahead_per_req=zero_pref_la_per_req,
            buckets=buckets,
        )
        w_tip = select_audit_bucket(
            states,
            hedge_flags=prelim_hedges,
            base_draft_tokens=self.draft_width,
            max_audit_width=self.max_audit_width,
            prefer_lookahead=12,
            buckets=buckets,
        )
        la_gain = max(0.5, self.ema_lookahead_gain)
        tot_zero = 0.0
        tot_tip = 0.0
        for i in range(bs):
            s_i = states[i]
            c_i = carry_lens[i]
            budget_cap = (
                float(max(1, c_i + rem_after[i]))
                if rem_after is not None
                else float("inf")
            )
            stop_i = stop_sets[i] if stop_sets is not None else None
            h_slots_z = self._executable_hedge_slots(
                s_i,
                audit_width=w_zero,
                enable_hedge=enable_hedge,
                zero_draft=True,
                budget_cap=budget_cap if rem_after is not None else None,
                stop_token_ids=stop_i,
            )
            h_slots_t = self._executable_hedge_slots(
                s_i,
                audit_width=w_tip,
                enable_hedge=enable_hedge,
                zero_draft=False,
                budget_cap=budget_cap if rem_after is not None else None,
                stop_token_ids=stop_i,
            )
            budget_la_cap = max(0, rem_after[i] - 1) if rem_after is not None else None
            if s_i.reached_stop:
                tot_zero += self._estimate_terminal_row_yield(
                    carry_len=c_i,
                    surv=surv,
                    h_slots=h_slots_z,
                    weakest_pos=s_i.weakest_pos,
                    budget_cap=budget_cap,
                )
                tot_tip += self._estimate_terminal_row_yield(
                    carry_len=c_i,
                    surv=surv,
                    h_slots=h_slots_t,
                    weakest_pos=s_i.weakest_pos,
                    budget_cap=budget_cap,
                )
                continue

            eff_carry_i = min(float(c_i), max(0.0, budget_cap - 1.0))
            base_i = 1.0 + eff_carry_i * surv
            # Physically reachable zero-draft lookahead contains only the tip root
            # (max carry + 1 committed tokens) unless THIS request has a suffix match
            # and remaining budget beyond the root token.
            suf_slots_i = (
                max(0, min(req_suf_lens[i], w_zero - c_i - 1 - h_slots_z))
                if req_suf_lens[i] > 0
                else 0
            )
            if budget_la_cap is not None:
                suf_slots_i = min(suf_slots_i, budget_la_cap)
            suf_bonus_i = (
                min(float(suf_slots_i), 0.85 * pass_all_prob)
                if suf_slots_i > 0
                else 0.0
            )
            phys_zero_cap = float(c_i + 1 + suf_slots_i)
            tot_zero += min(budget_cap, phys_zero_cap, base_i + suf_bonus_i)

            tip_la_slots_i = max(0, min(self.draft_steps, w_tip - c_i - 1 - h_slots_t))
            if budget_la_cap is not None:
                tip_la_slots_i = min(tip_la_slots_i, budget_la_cap)
            tip_bonus_i = (
                pass_all_prob * min(float(tip_la_slots_i), la_gain)
                if tip_la_slots_i > 0
                else 0.0
            )
            phys_tip_cap = float(c_i + 1 + tip_la_slots_i)
            tot_tip += min(budget_cap, phys_tip_cap, base_i + tip_bonus_i)

        e_toks_zero = tot_zero / bs
        t_zero = max(
            1.0,
            elapsed_filter_ms
            + self.estimate_audit_ms(w_zero, batch_size=bs)
            + self.ema_draft_extend_ms,
        )
        rate_zero = e_toks_zero / t_zero

        e_toks_tip = tot_tip / bs
        t_tip = max(
            1.0,
            elapsed_filter_ms
            + self.ema_draft_extend_ms
            + self.ema_tip_draft_ms
            + self.estimate_audit_ms(w_tip, batch_size=bs)
            + self.ema_draft_extend_ms,
        )
        rate_tip = e_toks_tip / t_tip

        if all_stopped:
            return True, rate_zero, w_zero
        zero_draft_allowed = any(s.reached_stop for s in states) or not (
            max_rounds <= 1 and avg_carry < 8.0
        )
        if not zero_draft_allowed:
            return False, rate_tip, w_tip
        if triggered_by_quorum and avg_carry >= 6.0:
            return True, rate_zero, w_zero
        if rate_zero >= rate_tip:
            return True, rate_zero, w_zero
        return False, rate_tip, w_tip

    def should_stop_cruising_for_throughput(
        self,
        states: Sequence[RequestFilterState],
        *,
        elapsed_filter_ms: float,
        buckets: Sequence[int],
        enable_hedge: bool,
        zero_draft_prefer_lookahead: int = 2,
        zero_draft_suffix_lens: Optional[Sequence[int]] = None,
        remaining_token_budgets: Optional[Sequence[int]] = None,
        next_walk_caps: Optional[Sequence[int]] = None,
        stop_token_sets: Optional[Sequence[set[int]]] = None,
    ) -> bool:
        if not states or not all(len(s.carry_tokens) > 0 for s in states):
            return False
        bs = len(states)
        rem_after = (
            [max(0, int(r)) for r in remaining_token_budgets]
            if (
                remaining_token_budgets is not None
                and len(remaining_token_budgets) == bs
            )
            else None
        )
        stop_sets = (
            list(stop_token_sets)
            if (stop_token_sets is not None and len(stop_token_sets) == bs)
            else None
        )
        _use_zd_now, rate_now, _w_now = self._price_immediate_carry_audit(
            states,
            triggered_by_quorum=False,
            elapsed_filter_ms=elapsed_filter_ms,
            buckets=buckets,
            enable_hedge=enable_hedge,
            zero_draft_prefer_lookahead=zero_draft_prefer_lookahead,
            zero_draft_suffix_lens=zero_draft_suffix_lens,
            remaining_token_budgets=rem_after,
            stop_token_sets=stop_sets,
        )
        if all(
            states[i].reached_stop or (rem_after is not None and rem_after[i] <= 1)
            for i in range(bs)
        ):
            return True

        carry_lens = [len(s.carry_tokens) for s in states]
        max_round_walk = float(self.max_direct_commits(self.draft_width))
        gain = min(max_round_walk, max(1.0, self.ema_filter_gain))
        next_carries: list[float] = []
        for i in range(bs):
            c_i = carry_lens[i]
            if states[i].reached_stop:
                next_carries.append(float(c_i))
                continue
            cap_audit = carry_capacity_remaining(
                max_audit_width=self.max_audit_width,
                current_chain_len=c_i,
                hedge_slots=(1 if (enable_hedge and states[i].is_greedy) else 0),
            )
            max_inc_i = min(float(cap_audit), max_round_walk)
            if rem_after is not None:
                max_inc_i = min(max_inc_i, float(rem_after[i]))
            if next_walk_caps is not None and len(next_walk_caps) == bs:
                max_inc_i = min(max_inc_i, float(max(0, int(next_walk_caps[i]))))
            next_carries.append(float(c_i) + min(gain, max(0.0, max_inc_i)))
        if max(next_carries[i] - carry_lens[i] for i in range(bs)) <= 0.0:
            return True

        surv = max(0.2, min(0.99, self.ema_carry_survival))
        eff_surv_next = surv**1.12
        next_ceil_carries = [int(math.ceil(nc)) for nc in next_carries]
        budget_caps = (
            [float(max(1, carry_lens[i] + rem_after[i])) for i in range(bs)]
            if rem_after is not None
            else [float("inf")] * bs
        )
        next_prelim_hedges = [
            self._executable_hedge_slots(
                states[i],
                audit_width=self.max_audit_width,
                enable_hedge=enable_hedge,
                zero_draft=True,
                carry_len_override=next_ceil_carries[i],
                budget_cap=budget_caps[i] if rem_after is not None else None,
                stop_token_ids=stop_sets[i] if stop_sets is not None else None,
            )
            > 0
            for i in range(bs)
        ]
        avg_next_carry = sum(next_carries) / bs
        next_rem_after = (
            [
                max(0.0, float(rem_after[i]) - (next_carries[i] - float(carry_lens[i])))
                for i in range(bs)
            ]
            if rem_after is not None
            else None
        )
        next_all_terminal = all(
            states[i].reached_stop
            or (next_rem_after is not None and next_rem_after[i] <= 1.0)
            for i in range(bs)
        )

        # Next round reaches >= 2 filter rounds, so zero-draft is executable after
        # one additional filter step. Compute width per request and reconcile
        # provisional hedge reservations against candidate-width capacity.
        w_next_zd = _select_reconciled_width_for_carries(
            next_ceil_carries,
            prelim_hedges=next_prelim_hedges,
            prefer_lookahead_per_req=[2] * bs,
            max_audit_width=self.max_audit_width,
            buckets=buckets,
        )
        tot_next_zd = 0.0
        for i in range(bs):
            s_i = states[i]
            if s_i.reached_stop:
                h_slots_nz = self._executable_hedge_slots(
                    s_i,
                    audit_width=w_next_zd,
                    enable_hedge=enable_hedge,
                    zero_draft=True,
                    carry_len_override=carry_lens[i],
                    budget_cap=budget_caps[i] if rem_after is not None else None,
                    stop_token_ids=stop_sets[i] if stop_sets is not None else None,
                )
                tot_next_zd += self._estimate_terminal_row_yield(
                    carry_len=carry_lens[i],
                    surv=surv,
                    h_slots=h_slots_nz,
                    weakest_pos=s_i.weakest_pos,
                    budget_cap=budget_caps[i],
                )
            else:
                eff_next_carry_i = min(next_carries[i], max(0.0, budget_caps[i] - 1.0))
                tot_next_zd += min(
                    budget_caps[i], 1.0 + eff_next_carry_i * eff_surv_next
                )
        e_next_zd = tot_next_zd / bs
        t_next_zd = max(
            1.0,
            elapsed_filter_ms
            + self.ema_draft_extend_ms
            + self.ema_filter_step_ms
            + self.estimate_audit_ms(w_next_zd, batch_size=bs)
            + self.ema_draft_extend_ms,
        )
        rate_next = e_next_zd / t_next_zd

        # Execution forces Zero-Draft Audit whenever every projected request is
        # terminal (stopped or rem_after <= 1), making tip-draft unavailable.
        if not next_all_terminal:
            eff_tip_la = max(2, min(12, self.draft_width))
            w_next_tip = _select_reconciled_width_for_carries(
                next_ceil_carries,
                prelim_hedges=next_prelim_hedges,
                prefer_lookahead_per_req=[eff_tip_la] * bs,
                max_audit_width=self.max_audit_width,
                buckets=buckets,
            )
            pass_all_next = 0.85 * (surv ** max(1.0, avg_next_carry / 6.0))
            la_gain = max(0.5, self.ema_lookahead_gain)
            tot_next_tip = 0.0
            for i in range(bs):
                s_i = states[i]
                h_slots_nt = self._executable_hedge_slots(
                    s_i,
                    audit_width=w_next_tip,
                    enable_hedge=enable_hedge,
                    zero_draft=False,
                    carry_len_override=(
                        carry_lens[i] if s_i.reached_stop else next_ceil_carries[i]
                    ),
                    budget_cap=budget_caps[i] if rem_after is not None else None,
                    stop_token_ids=stop_sets[i] if stop_sets is not None else None,
                )
                if s_i.reached_stop:
                    tot_next_tip += self._estimate_terminal_row_yield(
                        carry_len=carry_lens[i],
                        surv=surv,
                        h_slots=h_slots_nt,
                        weakest_pos=s_i.weakest_pos,
                        budget_cap=budget_caps[i],
                    )
                else:
                    tip_slots_next = max(
                        0,
                        min(
                            self.draft_steps,
                            w_next_tip - next_ceil_carries[i] - 1 - h_slots_nt,
                        ),
                    )
                    next_la_budget_cap = (
                        max(0.0, next_rem_after[i] - 1.0)
                        if next_rem_after is not None
                        else float("inf")
                    )
                    eff_tip_la_next = min(
                        float(tip_slots_next), next_la_budget_cap, la_gain
                    )
                    eff_next_carry_i = min(
                        next_carries[i], max(0.0, budget_caps[i] - 1.0)
                    )
                    tot_next_tip += min(
                        budget_caps[i],
                        1.0
                        + eff_next_carry_i * eff_surv_next
                        + pass_all_next * eff_tip_la_next,
                    )
            e_next_tip = tot_next_tip / bs
            t_next_tip = max(
                1.0,
                elapsed_filter_ms
                + self.ema_draft_extend_ms
                + self.ema_filter_step_ms
                + self.ema_draft_extend_ms
                + self.ema_tip_draft_ms
                + self.estimate_audit_ms(w_next_tip, batch_size=bs)
                + self.ema_draft_extend_ms,
            )
            rate_next = max(rate_next, e_next_tip / t_next_tip)
        return rate_next < rate_now * 1.03

    def should_use_zero_draft_audit(
        self,
        states: Sequence[RequestFilterState],
        *,
        triggered_by_quorum: bool,
        elapsed_filter_ms: float,
        buckets: Sequence[int],
        enable_hedge: bool,
        zero_draft_prefer_lookahead: int = 2,
        zero_draft_suffix_lens: Optional[Sequence[int]] = None,
        remaining_token_budgets: Optional[Sequence[int]] = None,
        stop_token_sets: Optional[Sequence[set[int]]] = None,
    ) -> bool:
        if not states or not all(len(s.carry_tokens) > 0 for s in states):
            return False
        use_zd, _rate, _w = self._price_immediate_carry_audit(
            states,
            triggered_by_quorum=triggered_by_quorum,
            elapsed_filter_ms=elapsed_filter_ms,
            buckets=buckets,
            enable_hedge=enable_hedge,
            zero_draft_prefer_lookahead=zero_draft_prefer_lookahead,
            zero_draft_suffix_lens=zero_draft_suffix_lens,
            remaining_token_budgets=remaining_token_budgets,
            stop_token_sets=stop_token_sets,
        )
        return use_zd

    def observe_direct_chain_accept_lens(
        self,
        *,
        audit_width: int,
        accept_lens: Sequence[int],
        buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
    ) -> None:
        """Record discretionary direct chain acceptance counts (advances _direct_obs)."""
        if not accept_lens or audit_width <= 0:
            return
        self._direct_obs += 1
        alpha = 0.22
        w_exec = int(audit_width)
        target_widths: list[int] = []
        seen_w: set[int] = set()
        for w in buckets:
            w_int = int(w)
            if 1 <= w_int <= w_exec and w_int not in seen_w:
                seen_w.add(w_int)
                target_widths.append(w_int)
        if w_exec not in seen_w:
            target_widths.append(w_exec)
        for w_int in target_widths:
            obs_tau = sum(
                float(min(w_int, max(1, int(a_len)))) for a_len in accept_lens
            ) / len(accept_lens)
            if w_int not in self._observed_direct_widths:
                self._observed_direct_widths.add(w_int)
                self.ema_direct_tau_by_width[w_int] = obs_tau
            else:
                prev = self.ema_direct_tau_by_width[w_int]
                self.ema_direct_tau_by_width[w_int] = (
                    1.0 - alpha
                ) * prev + alpha * obs_tau

    def observe_direct_accept_indices(
        self,
        *,
        audit_width: int,
        accept_indices_rows: Sequence[Sequence[int]],
        buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
    ) -> None:
        """Update counterfactual direct acceptance tau(w) for all buckets w <= audit_width."""
        if not accept_indices_rows or audit_width <= 0:
            return
        self._direct_obs += 1
        alpha = 0.22
        w_exec = int(audit_width)
        target_widths: list[int] = []
        seen_w: set[int] = set()
        for w in buckets:
            w_int = int(w)
            if 1 <= w_int <= w_exec and w_int not in seen_w:
                seen_w.add(w_int)
                target_widths.append(w_int)
        if w_exec not in seen_w:
            target_widths.append(w_exec)
        for w_int in target_widths:
            tot = 0.0
            for row in accept_indices_rows:
                prefix_cnt = 0
                for node_idx in row:
                    if 0 <= int(node_idx) < w_int:
                        prefix_cnt += 1
                    else:
                        break
                tot += float(max(1, prefix_cnt))
            obs_tau = tot / len(accept_indices_rows)
            if w_int not in self._observed_direct_widths:
                self._observed_direct_widths.add(w_int)
                self.ema_direct_tau_by_width[w_int] = obs_tau
            else:
                prev = self.ema_direct_tau_by_width[w_int]
                self.ema_direct_tau_by_width[w_int] = (
                    1.0 - alpha
                ) * prev + alpha * obs_tau

    def update(
        self,
        *,
        rounds_run: int,
        filter_phase_ms: float,
        tip_draft_ms: float,
        audit_width: int,
        audit_ms: float,
        carry_lens: Sequence[int],
        accept_lens: Sequence[int],
        used_zero_draft_audit: bool,
        batch_size: Optional[int] = None,
        audit_ext_ms: Optional[float] = None,
        carry_hits: Optional[Sequence[int]] = None,
        hedge_hit_flags: Optional[Sequence[bool]] = None,
        is_stochastic: bool = False,
        pure_target_fwd_ms: Optional[float] = None,
    ) -> None:
        alpha = 0.25
        bs = max(1, len(carry_lens)) if batch_size is None else max(1, int(batch_size))
        self._last_batch_size = bs
        if not is_stochastic:
            self._cycles_seen += 1
            self._cycles_seen_by_bs[bs] = self._cycles_seen_by_bs.get(bs, 0) + 1
        if audit_ext_ms is not None and 0.0 < audit_ext_ms < 50.0:
            self.ema_draft_extend_ms = (
                1.0 - alpha
            ) * self.ema_draft_extend_ms + alpha * audit_ext_ms
        if not is_stochastic and rounds_run > 0 and filter_phase_ms > 0.0:
            self._filter_obs += 1
            bs_fobs = self._filter_obs_by_bs.get(bs, 0) + 1
            self._filter_obs_by_bs[bs] = bs_fobs
            step_ms = filter_phase_ms / rounds_run
            if self._filter_obs == 1:
                self.ema_filter_step_ms = step_ms
            else:
                self.ema_filter_step_ms = (
                    1.0 - alpha
                ) * self.ema_filter_step_ms + alpha * min(
                    step_ms, self.ema_filter_step_ms * 2.5
                )
            avg_gain = (sum(carry_lens) / max(1, len(carry_lens))) / rounds_run
            if self._filter_obs == 1:
                self.ema_filter_gain = avg_gain
            else:
                self.ema_filter_gain = (
                    1.0 - alpha
                ) * self.ema_filter_gain + alpha * avg_gain
            if bs_fobs == 1:
                self._ema_filter_gain_by_bs[bs] = avg_gain
            else:
                prev_bs_gain = self._ema_filter_gain_by_bs.get(bs, 3.2)
                self._ema_filter_gain_by_bs[bs] = (
                    1.0 - alpha
                ) * prev_bs_gain + alpha * avg_gain
        if not used_zero_draft_audit and 0.0 < tip_draft_ms < 80.0:
            self.ema_tip_draft_ms = (
                1.0 - alpha
            ) * self.ema_tip_draft_ms + alpha * tip_draft_ms
        exact_fwd_obs: Optional[float] = None
        if pure_target_fwd_ms is not None and 0.0 < pure_target_fwd_ms < 250.0:
            exact_fwd_obs = float(pure_target_fwd_ms)
        elif not is_stochastic and 0.0 < audit_ms < 250.0:
            # Separate exact verify forward time from draft_extend when provided.
            # Never fold unisolated stochastic sampling + sync transfer into shared
            # hardware audit latency estimates.
            exact_fwd_obs = (
                max(0.5, audit_ms - audit_ext_ms)
                if audit_ext_ms is not None
                else audit_ms
            )
        if exact_fwd_obs is not None:
            exact_fwd_ms = exact_fwd_obs
            w_int = max(1, int(audit_width))
            prev_obs = self._observed_bucket_ms.get((bs, w_int))
            self._observed_bucket_ms[(bs, w_int)] = (
                exact_fwd_ms
                if prev_obs is None
                else 0.72 * prev_obs + 0.28 * exact_fwd_ms
            )
            x = self.load_feature(bs, w_int)
            decay = 0.96
            self._rls_n = self._rls_n * decay + 1.0
            self._rls_x = self._rls_x * decay + x
            self._rls_xx = self._rls_xx * decay + x * x
            self._rls_y = self._rls_y * decay + exact_fwd_ms
            self._rls_xy = self._rls_xy * decay + x * exact_fwd_ms
            x_bar = self._rls_x / self._rls_n
            y_bar = self._rls_y / self._rls_n
            vx = max(0.0, self._rls_xx / self._rls_n - x_bar * x_bar)
            cxy = self._rls_xy / self._rls_n - x_bar * y_bar
            lam = 0.008
            if self.num_experts <= 1 or self.num_experts_per_tok >= self.num_experts:
                b_fit = 0.0
            else:
                b_fit = max(0.0, (cxy + lam * self._b_prior) / (vx + lam))
            a_fit = y_bar - b_fit * x_bar
            if a_fit < 1.0:
                a_fit = 1.0
                b_fit = max(0.0, (y_bar - a_fit) / max(1e-6, x_bar))
            self._t_fixed_ms = a_fit
            self._t_moe_ms = b_fit
            for bk in BISPEC_AUDIT_BUCKETS:
                self.ema_audit_ms_by_bucket[bk] = self.estimate_audit_ms(
                    bk, batch_size=bs
                )
        if not is_stochastic:
            total_carry = sum(carry_lens)
            if total_carry > 0:
                if carry_hits is not None:
                    accepted_carry = sum(
                        min(c_len, max(0, int(h_cnt)))
                        for c_len, h_cnt in zip(carry_lens, carry_hits, strict=True)
                    )
                else:
                    accepted_carry = sum(
                        min(c_len, max(0, a_len - 1))
                        for c_len, a_len in zip(carry_lens, accept_lens, strict=True)
                    )
                surv = accepted_carry / float(total_carry)
                self.ema_carry_survival = (
                    1.0 - alpha
                ) * self.ema_carry_survival + alpha * surv
                prev_bs_surv = self._ema_carry_survival_by_bs.get(bs, 0.90)
                self._ema_carry_survival_by_bs[bs] = (
                    1.0 - alpha
                ) * prev_bs_surv + alpha * surv
            if not used_zero_draft_audit and carry_lens:
                extra_list: list[int] = []
                for idx, (c_len, a_len) in enumerate(
                    zip(carry_lens, accept_lens, strict=True)
                ):
                    if c_len <= 0 or a_len < c_len + 1:
                        continue
                    if carry_hits is not None and int(carry_hits[idx]) < c_len:
                        # Exclude carry rollbacks (including hedge recoveries) that
                        # never entered the tip-draft lookahead subtree.
                        continue
                    if hedge_hit_flags is not None and bool(hedge_hit_flags[idx]):
                        continue
                    extra_list.append(a_len - (c_len + 1))
                if extra_list:
                    avg_extra = sum(extra_list) / float(len(extra_list))
                    self.ema_lookahead_gain = (
                        1.0 - alpha
                    ) * self.ema_lookahead_gain + alpha * avg_extra


def carry_capacity_remaining(
    *,
    max_audit_width: int,
    current_chain_len: int,
    min_lookahead: int = 2,
    hedge_slots: int = 1,
) -> int:
    return max(0, max_audit_width - current_chain_len - min_lookahead - hedge_slots)


def should_arm_hedge(
    state: RequestFilterState,
    *,
    enable_hedge: bool,
    audit_capacity: int,
    hedge_margin_ceiling: float = 3.5,
    min_free_slots: int = 4,
    max_new_tokens_remaining: Optional[int] = None,
    stop_token_ids: Optional[set[int]] = None,
) -> bool:
    if not (
        enable_hedge
        and state.is_greedy
        and len(state.carry_tokens) > 0
        and state.weakest_pos >= 0
        and state.hedge_token >= 0
        and state.min_margin < hedge_margin_ceiling
        and (audit_capacity - len(state.carry_tokens)) >= min_free_slots
    ):
        return False
    if (
        max_new_tokens_remaining is not None
        and (int(max_new_tokens_remaining) - (state.weakest_pos + 1)) <= 0
    ):
        return False
    if stop_token_ids and state.hedge_token in stop_token_ids:
        return False
    return True


def should_terminate_filtering(
    states: Sequence[RequestFilterState],
    *,
    remaining_token_budgets: Sequence[int],
    max_filter_steps: int,
    max_chain_tokens: int,
    margin_threshold: float,
    quorum_ratio: float,
    max_audit_width: int,
    enable_hedge: bool = True,
) -> tuple[bool, bool]:
    """Return (need_audit, triggered_by_margin_quorum) for the active batch."""
    bs = len(states)
    if bs == 0 or max_filter_steps <= 0:
        return True, False

    hedge_slots = 1 if enable_hedge else 0
    if (
        carry_capacity_remaining(
            max_audit_width=max_audit_width,
            current_chain_len=0,
            hedge_slots=hedge_slots,
        )
        == 0
    ):
        return True, False

    num_risky = 0
    for state, rem_tokens in zip(states, remaining_token_budgets, strict=True):
        chain_len = len(state.carry_tokens)
        req_hedge = 1 if (enable_hedge and state.is_greedy) else 0
        if chain_len > 0:
            cap_left = carry_capacity_remaining(
                max_audit_width=max_audit_width,
                current_chain_len=chain_len,
                hedge_slots=req_hedge,
            )
            if (
                state.reached_stop
                or rem_tokens <= 0
                or state.filter_rounds >= max_filter_steps
                or chain_len >= max_chain_tokens
                or cap_left == 0
            ):
                return True, False
            if margin_threshold > 0.0 and state.min_margin < margin_threshold:
                num_risky += 1
        elif rem_tokens <= 1:
            return True, False

    if num_risky > 0 and (float(num_risky) / float(bs)) >= float(quorum_ratio):
        return True, True
    return False, False


def resolve_carry_audit_buckets(
    buckets: Sequence[int],
    *,
    topk: int,
    draft_width: int,
    max_audit_width: Optional[int] = None,
) -> tuple[int, ...]:
    """Return executable carry-audit buckets matching audit layout construction."""
    if int(topk) > 1 and int(draft_width) >= 8:
        filtered = tuple(int(b) for b in buckets if int(b) >= 8)
        if filtered:
            return filtered
        # Never restore W4 for branching trees (topk > 1, draft_width >= 8);
        # fall back consistently to an eligible eager width >= 8.
        eager_w = max(8, int(draft_width))
        if max_audit_width is not None:
            eager_w = max(8, min(int(max_audit_width), eager_w))
        return (eager_w,)
    return tuple(int(b) for b in buckets)


def zero_draft_prefer_lookahead_per_request(
    states: Sequence[RequestFilterState],
    *,
    suffix_lens: Optional[Sequence[int]] = None,
    fallback_prefer_lookahead: int = 2,
) -> tuple[list[int], list[int]]:
    """Return ``(req_suf_lens, prefer_la_per_req)`` for per-request zero-draft sizing."""
    bs = len(states)
    if suffix_lens is not None and len(suffix_lens) == bs:
        req_suf_lens = [
            max(0, int(suffix_lens[i]))
            if (states[i].is_greedy and not states[i].reached_stop)
            else 0
            for i in range(bs)
        ]
        prefer_la = [
            max(2, min(14, 1 + suf_i)) if suf_i > 0 else 2 for suf_i in req_suf_lens
        ]
        return req_suf_lens, prefer_la
    scalar_pref = max(2, int(fallback_prefer_lookahead))
    # Never synthesize multi-request suffix credit across peers from a scalar;
    # only single-request callers may infer suffix length from scalar_pref.
    fallback_suf = max(0, scalar_pref - 1) if (bs == 1 and scalar_pref > 2) else 0
    req_suf_lens = [
        fallback_suf if (states[i].is_greedy and not states[i].reached_stop) else 0
        for i in range(bs)
    ]
    prefer_la = [
        max(2, min(14, 1 + suf_i)) if suf_i > 0 else scalar_pref
        for suf_i in req_suf_lens
    ]
    return req_suf_lens, prefer_la


def _select_reconciled_width_for_carries(
    carry_lens: Sequence[int],
    *,
    prelim_hedges: Sequence[bool],
    prefer_lookahead_per_req: Sequence[int],
    max_audit_width: int,
    buckets: Sequence[int],
    min_free_slots_for_hedge: int = 4,
) -> int:
    """Select the smallest audit bucket covering per-request carry + lookahead + hedge.

    Reconciles provisional hedge reservations separately within the preferred-lookahead
    pass and the minimum-lookahead fallback pass, starting from hedges executable at
    the largest captured bucket so candidate width decreases monotonically and a
    discarded hedge can never re-arm and invalidate the selected bucket.
    """
    bs = len(carry_lens)
    carries = [int(c) for c in carry_lens]
    orig_hedges = [bool(h) for h in prelim_hedges]
    pref_la = [max(2, int(la)) for la in prefer_lookahead_per_req]
    sorted_buckets = sorted({int(b) for b in buckets if int(b) <= max_audit_width})

    def _armed_at(w: int) -> list[bool]:
        return [
            bool(orig_hedges[i] and (w - carries[i]) >= min_free_slots_for_hedge)
            for i in range(bs)
        ]

    if sorted_buckets:
        max_cap_hedges = _armed_at(sorted_buckets[-1])

        # Pass 1 (preferred lookahead): reconcile strictly within preferred target.
        cur_hedges = list(max_cap_hedges)
        for _ in range(bs + 1):
            min_needed = max(carries[i] + 2 + int(cur_hedges[i]) for i in range(bs))
            target_needed = max(
                carries[i] + pref_la[i] + int(cur_hedges[i]) for i in range(bs)
            )
            eff_target = min(max_audit_width, max(min_needed, target_needed))
            w_pref = next(
                (b for b in sorted_buckets if b >= eff_target and b >= min_needed),
                -1,
            )
            if w_pref < 0:
                break
            next_hedges = _armed_at(w_pref)
            if next_hedges == cur_hedges:
                return w_pref
            cur_hedges = next_hedges

        # Pass 2 (minimum 2-slot lookahead fallback): reconcile strictly within minimum.
        cur_hedges = list(max_cap_hedges)
        for _ in range(bs + 1):
            min_needed = max(carries[i] + 2 + int(cur_hedges[i]) for i in range(bs))
            w_min = next((b for b in sorted_buckets if b >= min_needed), -1)
            if w_min < 0:
                break
            next_hedges = _armed_at(w_min)
            if next_hedges == cur_hedges:
                return w_min
            cur_hedges = next_hedges

    # Pass 3 (no bucket covers min_needed): fall back to eager width >= min_needed.
    min_unhedged = max(carries[i] + 2 for i in range(bs))
    fallback_w = max(min_unhedged, max_audit_width)
    actual_fb = _armed_at(fallback_w)
    min_fb = max(carries[i] + 2 + int(actual_fb[i]) for i in range(bs))
    return max(min_fb, fallback_w)


def select_audit_bucket(
    states: Sequence[RequestFilterState],
    *,
    hedge_flags: Sequence[bool],
    base_draft_tokens: int,
    max_audit_width: int,
    prefer_lookahead: int = 8,
    prefer_lookahead_per_req: Optional[Sequence[int]] = None,
    buckets: Sequence[int] = BISPEC_AUDIT_BUCKETS,
) -> int:
    """Choose the smallest audit width bucket covering every request's chain + lookahead."""
    if not states:
        return base_draft_tokens
    has_carry = any(len(s.carry_tokens) > 0 for s in states)
    if not has_carry:
        return base_draft_tokens

    bs = len(states)
    if prefer_lookahead_per_req is not None and len(prefer_lookahead_per_req) == bs:
        eff_la_per_req = [
            max(2, min(int(la), base_draft_tokens)) for la in prefer_lookahead_per_req
        ]
    else:
        eff_la = max(2, min(int(prefer_lookahead), base_draft_tokens))
        eff_la_per_req = [eff_la] * bs
    return _select_reconciled_width_for_carries(
        [len(s.carry_tokens) for s in states],
        prelim_hedges=hedge_flags,
        prefer_lookahead_per_req=eff_la_per_req,
        max_audit_width=max_audit_width,
        buckets=buckets,
    )


def _append_tree_child(
    retrieve_next_token: list[int],
    retrieve_next_sibling: list[int],
    parent_idx: int,
    child_idx: int,
) -> None:
    first_child = retrieve_next_token[parent_idx]
    if first_child == -1:
        retrieve_next_token[parent_idx] = child_idx
        return
    cur = first_child
    max_steps = len(retrieve_next_sibling)
    steps = 0
    while retrieve_next_sibling[cur] != -1:
        steps += 1
        if steps > max_steps:
            raise ValueError("Cyclic sibling link detected in draft tree.")
        cur = retrieve_next_sibling[cur]
    retrieve_next_sibling[cur] = child_idx


def _tree_draft_stats(
    retrieve_next_token: Sequence[int], retrieve_next_sibling: Sequence[int]
) -> tuple[int, int]:
    """Return (max_draft_depth, reachable_non_root_nodes) in a local subtree."""
    width = len(retrieve_next_token)
    if width == 0:
        return 0, 0
    best_depth = 0
    stack = [(0, 0)]
    visited: set[int] = set()
    while stack:
        node, depth = stack.pop()
        if node in visited or node < 0 or node >= width:
            continue
        visited.add(node)
        best_depth = max(best_depth, depth)
        child = retrieve_next_token[node]
        steps = 0
        while 0 <= child < width and child not in visited and steps < width:
            stack.append((child, depth + 1))
            child = retrieve_next_sibling[child]
            steps += 1
    return best_depth, max(0, len(visited) - 1)


def _pack_qlen_bitmask(qlen_mask_2d: torch.Tensor) -> torch.Tensor:
    width = qlen_mask_2d.shape[0]
    if width > 32:
        raise ValueError(
            f"QLEN_ONLY_BITPACKING supports audit_width <= 32, got {width}."
        )
    num_bytes = (width + 7) // 8
    if num_bytes <= 1:
        out_dtype = torch.uint8
    elif num_bytes <= 2:
        out_dtype = torch.uint16
    else:
        out_dtype = torch.int32
    shifts = torch.arange(width, device=qlen_mask_2d.device, dtype=torch.int64)
    packed_i64 = (qlen_mask_2d.to(torch.int64) << shifts.unsqueeze(0)).sum(dim=-1)
    return packed_i64.to(out_dtype)


def materialize_qlen_tree_mask(
    qlen_3d: torch.Tensor,
    seq_lens_list: Sequence[int],
    mask_mode: TreeMaskMode,
    *,
    reuse_buf: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, TreeMaskMode]:
    """Materialize a [bs, W, W] bool qlen mask matching the exact TreeMaskMode.

    Never labels an unpacked boolean mask as ``QLEN_ONLY_BITPACKING`` and never
    copies into a reusable buffer whose dtype differs from the materialized tensor.
    """
    bs, w, _ = qlen_3d.shape
    if mask_mode == TreeMaskMode.QLEN_ONLY:
        flat_q = qlen_3d.reshape(-1)
        if (
            reuse_buf is not None
            and reuse_buf.dtype == flat_q.dtype
            and reuse_buf.numel() >= flat_q.numel()
        ):
            reuse_buf[: flat_q.numel()].copy_(flat_q)
            return reuse_buf[: flat_q.numel()], TreeMaskMode.QLEN_ONLY
        return flat_q, TreeMaskMode.QLEN_ONLY
    if mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING and w <= 32:
        packed_list = [_pack_qlen_bitmask(qlen_3d[i]) for i in range(bs)]
        flat_mask = torch.cat(packed_list, dim=0)
        if (
            reuse_buf is not None
            and reuse_buf.dtype == flat_mask.dtype
            and reuse_buf.numel() >= flat_mask.numel()
        ):
            reuse_buf[: flat_mask.numel()].copy_(flat_mask)
            return reuse_buf[: flat_mask.numel()], TreeMaskMode.QLEN_ONLY_BITPACKING
        return flat_mask, TreeMaskMode.QLEN_ONLY_BITPACKING
    total_mask_len = sum(w * (int(sl) + w) for sl in seq_lens_list)
    if (
        reuse_buf is not None
        and reuse_buf.dtype == torch.bool
        and reuse_buf.numel() >= total_mask_len
    ):
        target_buf = reuse_buf[:total_mask_len]
        target_buf.fill_(True)
    else:
        target_buf = torch.ones(
            (total_mask_len,), dtype=torch.bool, device=qlen_3d.device
        )
    offset = 0
    for b, sl_raw in enumerate(seq_lens_list):
        sl = int(sl_raw)
        seg_len = w * (sl + w)
        seg_2d = target_buf[offset : offset + seg_len].view(w, sl + w)
        seg_2d[:, sl:].copy_(qlen_3d[b])
        offset += seg_len
    return target_buf, TreeMaskMode.FULL_MASK


def build_coalesced_audit_layout(
    states: Sequence[RequestFilterState],
    *,
    hedge_flags: Sequence[bool],
    sub_tokens_list: Sequence[torch.Tensor | Sequence[int]],
    sub_positions_list: Sequence[torch.Tensor | Sequence[int]],
    sub_qlen_masks_2d: Sequence[torch.Tensor | Sequence[Sequence[bool]]],
    sub_rnt_cpu_list: Sequence[list[int]],
    sub_rns_cpu_list: Sequence[list[int]],
    audit_width: int,
    spec_steps: int,
    tree_mask_mode: TreeMaskMode,
    device: torch.device | str,
    tree_mask_buf: Optional[torch.Tensor] = None,
) -> CoalescedAuditLayout:
    """Pack [tentative chain | lookahead tree | hedge] with orthogonal causal masks."""
    if tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING and audit_width > 32:
        raise ValueError(
            f"QLEN_ONLY_BITPACKING supports audit_width <= 32, got {audit_width}."
        )

    bs = len(states)
    draft_tokens_rows_cpu: list[list[int]] = []
    positions_rows_cpu: list[list[int]] = []
    qlen_rows_cpu: list[list[list[bool]]] = []
    rnt_rows: list[list[int]] = []
    rns_rows: list[list[int]] = []
    chain_lens: list[int] = []
    lookahead_widths: list[int] = []
    proposed_draft_counts: list[int] = []
    hedge_positions: list[int] = []
    seq_starts: list[int] = []
    max_accept_chain = 1

    tok_dtype = torch.int64
    pos_dtype = torch.int64
    if sub_tokens_list and torch.is_tensor(sub_tokens_list[0]):
        tok_dtype = sub_tokens_list[0].dtype
    if sub_positions_list and torch.is_tensor(sub_positions_list[0]):
        pos_dtype = sub_positions_list[0].dtype

    for idx, state in enumerate(states):
        k_f = len(state.carry_tokens)
        use_hedge = bool(hedge_flags[idx] and state.is_greedy and k_f > 0)
        raw_sub_toks = sub_tokens_list[idx]
        raw_sub_pos = sub_positions_list[idx]
        raw_sub_qmask = sub_qlen_masks_2d[idx]
        sub_toks_cpu = (
            [int(x) for x in raw_sub_toks.detach().cpu().tolist()]
            if torch.is_tensor(raw_sub_toks)
            else [int(x) for x in raw_sub_toks]
        )
        sub_pos_cpu = (
            [int(x) for x in raw_sub_pos.detach().cpu().tolist()]
            if torch.is_tensor(raw_sub_pos)
            else [int(x) for x in raw_sub_pos]
        )
        sub_qmask_cpu = (
            raw_sub_qmask.detach().cpu().tolist()
            if torch.is_tensor(raw_sub_qmask)
            else [list(r) for r in raw_sub_qmask]
        )
        sub_rnt = sub_rnt_cpu_list[idx]
        sub_rns = sub_rns_cpu_list[idx]
        seq_start = state.committed_seq_len
        seq_starts.append(seq_start)

        use_hedge_2tok = bool(
            use_hedge
            and state.hedge_next_token >= 0
            and len(sub_toks_cpu) == (audit_width - k_f - 2)
        )
        h_slots = 2 if use_hedge_2tok else (1 if use_hedge else 0)
        t_new = audit_width - k_f - h_slots
        if t_new < 1:
            raise ValueError(
                f"Audit width {audit_width} is too small for chain length {k_f}"
            )
        if len(sub_toks_cpu) != t_new:
            raise ValueError(
                f"Expected lookahead subtree width {t_new}, got {len(sub_toks_cpu)}"
            )

        sub_depth, reachable_lookahead_drafts = _tree_draft_stats(sub_rnt, sub_rns)
        proposed_draft_counts.append(k_f + reachable_lookahead_drafts + h_slots)

        chain_lens.append(k_f)
        lookahead_widths.append(t_new)
        hedge_pos = (k_f + t_new) if use_hedge else -1
        hedge_positions.append(hedge_pos)
        max_accept_chain = max(
            max_accept_chain,
            min(audit_width, k_f + max(spec_steps, sub_depth, h_slots) + 1),
        )

        if k_f == 0:
            qlen_2d = sub_qmask_cpu
            row_toks = sub_toks_cpu
            row_pos = sub_pos_cpu
            row_rnt = list(sub_rnt)
            row_rns = list(sub_rns)
        else:
            qlen_2d = [[False] * audit_width for _ in range(audit_width)]
            for r_i in range(k_f):
                row_q = qlen_2d[r_i]
                for c_i in range(r_i + 1):
                    row_q[c_i] = True
            for u in range(t_new):
                row_q = qlen_2d[k_f + u]
                for c_i in range(k_f):
                    row_q[c_i] = True
                src_q = sub_qmask_cpu[u]
                for v in range(t_new):
                    row_q[k_f + v] = bool(src_q[v])

            row_rnt = [-1] * audit_width
            row_rns = [-1] * audit_width
            for j in range(k_f - 1):
                row_rnt[j] = j + 1
            row_rnt[k_f - 1] = k_f
            for u in range(t_new):
                if sub_rnt[u] != -1:
                    row_rnt[k_f + u] = k_f + sub_rnt[u]
                if sub_rns[u] != -1:
                    row_rns[k_f + u] = k_f + sub_rns[u]

            carry_pos_cpu = list(range(seq_start, seq_start + k_f))
            if use_hedge:
                j_weak = state.weakest_pos
                row_h = qlen_2d[hedge_pos]
                for c_i in range(j_weak + 1):
                    row_h[c_i] = True
                row_h[hedge_pos] = True
                _append_tree_child(row_rnt, row_rns, j_weak, hedge_pos)
                if use_hedge_2tok:
                    hedge_next_pos = hedge_pos + 1
                    row_hn = qlen_2d[hedge_next_pos]
                    for c_i in range(j_weak + 1):
                        row_hn[c_i] = True
                    row_hn[hedge_pos] = True
                    row_hn[hedge_next_pos] = True
                    row_rnt[hedge_pos] = hedge_next_pos
                    h_tok_cpu = [int(state.hedge_token), int(state.hedge_next_token)]
                    h_pos_cpu = [seq_start + j_weak + 1, seq_start + j_weak + 2]
                else:
                    h_tok_cpu = [int(state.hedge_token)]
                    h_pos_cpu = [seq_start + j_weak + 1]
                row_toks = (
                    [int(x) for x in state.carry_tokens] + sub_toks_cpu + h_tok_cpu
                )
                row_pos = carry_pos_cpu + sub_pos_cpu + h_pos_cpu
            else:
                row_toks = [int(x) for x in state.carry_tokens] + sub_toks_cpu
                row_pos = carry_pos_cpu + sub_pos_cpu

        draft_tokens_rows_cpu.append(row_toks)
        positions_rows_cpu.append(row_pos)
        qlen_rows_cpu.append(qlen_2d)
        rnt_rows.append(row_rnt)
        rns_rows.append(row_rns)

    qlen_3d_gpu = torch.tensor(qlen_rows_cpu, dtype=torch.bool, device=device)
    if tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        flat_mask = qlen_3d_gpu.reshape(-1)
        if (
            tree_mask_buf is not None
            and tree_mask_buf.dtype == flat_mask.dtype
            and tree_mask_buf.numel() >= flat_mask.numel()
        ):
            tree_mask_buf[: flat_mask.numel()].copy_(flat_mask)
            custom_mask = tree_mask_buf[: flat_mask.numel()]
        else:
            custom_mask = flat_mask
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_list = [_pack_qlen_bitmask(qlen_3d_gpu[i]) for i in range(bs)]
        flat_mask = torch.cat(packed_list, dim=0)
        # Preserve raw-byte compatible dtype: never numerically cast packed words
        # into torch.bool or widened integer lanes.
        if (
            tree_mask_buf is not None
            and tree_mask_buf.dtype == flat_mask.dtype
            and tree_mask_buf.numel() >= flat_mask.numel()
        ):
            tree_mask_buf[: flat_mask.numel()].copy_(flat_mask)
            custom_mask = tree_mask_buf[: flat_mask.numel()]
        else:
            custom_mask = flat_mask
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        total_mask_len = sum(
            audit_width * (s_start + audit_width) for s_start in seq_starts
        )
        if (
            tree_mask_buf is not None
            and tree_mask_buf.dtype == torch.bool
            and tree_mask_buf.numel() >= total_mask_len
        ):
            target_buf = tree_mask_buf[:total_mask_len]
            target_buf.fill_(True)
        else:
            target_buf = torch.ones((total_mask_len,), dtype=torch.bool, device=device)
        offset = 0
        for idx, s_start in enumerate(seq_starts):
            seg_len = audit_width * (s_start + audit_width)
            seg_2d = target_buf[offset : offset + seg_len].view(
                audit_width, s_start + audit_width
            )
            seg_2d[:, s_start:].copy_(qlen_3d_gpu[idx])
            offset += seg_len
        custom_mask = target_buf
    else:
        raise NotImplementedError(f"Unsupported TreeMaskMode: {tree_mask_mode}")

    flat_toks_cpu = [tok for row in draft_tokens_rows_cpu for tok in row]
    flat_pos_cpu = [pos for row in positions_rows_cpu for pos in row]
    draft_tokens_gpu = torch.tensor(flat_toks_cpu, dtype=tok_dtype, device=device)
    positions_gpu = torch.tensor(flat_pos_cpu, dtype=pos_dtype, device=device)
    meta_pair = torch.tensor([rnt_rows, rns_rows], dtype=torch.long, device=device)
    retrieve_index = torch.arange(
        bs * audit_width, dtype=torch.long, device=device
    ).view(bs, audit_width)

    return CoalescedAuditLayout(
        draft_tokens=draft_tokens_gpu,
        positions=positions_gpu,
        custom_mask=custom_mask,
        retrieve_index=retrieve_index,
        retrieve_next_token=meta_pair[0],
        retrieve_next_sibling=meta_pair[1],
        audit_width=audit_width,
        max_accept_chain=max_accept_chain,
        chain_lens=chain_lens,
        lookahead_widths=lookahead_widths,
        proposed_draft_counts=proposed_draft_counts,
        hedge_positions=hedge_positions,
        retrieve_next_token_cpu=rnt_rows,
        retrieve_next_sibling_cpu=rns_rows,
        draft_tokens_cpu=draft_tokens_rows_cpu,
    )


def _draw_uniform_coins(
    count: int,
    *,
    device: torch.device,
    gpu_rng: Optional[torch.Generator] = None,
    py_rng: Optional[random.Random] = None,
) -> torch.Tensor:
    if py_rng is not None and (gpu_rng is None or device.type == "cpu"):
        return torch.tensor(
            [py_rng.random() for _ in range(count)],
            dtype=torch.float32,
            device=device,
        )
    return torch.rand((count,), dtype=torch.float32, device=device, generator=gpu_rng)


def _sample_from_distribution(
    probs: torch.Tensor,
    *,
    gpu_rng: Optional[torch.Generator] = None,
    py_rng: Optional[random.Random] = None,
) -> int:
    total = probs.sum()
    if float(total.item()) <= 0.0:
        return int(torch.argmax(probs).item())
    if py_rng is not None and (gpu_rng is None or probs.device.type == "cpu"):
        cdf = torch.cumsum(probs.to(torch.float64), dim=0)
        cdf = cdf / cdf[-1]
        coin_t = torch.tensor(py_rng.random(), dtype=torch.float64, device=cdf.device)
        pos = int(torch.searchsorted(cdf, coin_t, right=True).item())
        return min(pos, int(probs.numel()) - 1)
    return int(torch.multinomial(probs, num_samples=1, generator=gpu_rng).item())


def resolve_request_audit_commit(
    state: RequestFilterState,
    *,
    draft_tokens_row: Sequence[int],
    greedy_preds_row: Sequence[int],
    retrieve_next_token_row: Sequence[int],
    retrieve_next_sibling_row: Sequence[int],
    hedge_pos: int,
    max_new_tokens_remaining: int,
    stop_token_ids: set[int],
    target_probs_row: Optional[torch.Tensor] = None,
    rng: Optional[random.Random] = None,
    gpu_rng: Optional[torch.Generator] = None,
) -> RequestAuditDecision:
    """Resolve one request's lossless commit sequence from coalesced exact logits."""
    k_f = len(state.carry_tokens)
    accept_indices: list[int] = []
    accept_tokens: list[int] = []
    audit_passed = True
    hedge_hit = False
    rolled_back = False
    original_carry_hits = 0

    is_stochastic = (not state.is_greedy) and (target_probs_row is not None)
    if not state.is_greedy and target_probs_row is None:
        raise ValueError("Stochastic request audit requires target_probs_row.")
    if is_stochastic and len(state.carry_proposal_probs) != k_f:
        raise ValueError(
            f"Stochastic request carried {k_f} tokens, but stored "
            f"{len(state.carry_proposal_probs)} proposal distributions."
        )

    if k_f > 0:
        if is_stochastic:
            assert target_probs_row is not None
            dev = target_probs_row.device
            q_stack = torch.stack(state.carry_proposal_probs, dim=0).to(
                device=dev, dtype=torch.float32
            )
            p_stack = target_probs_row[:k_f].to(dtype=torch.float32)
            prop_t = torch.tensor(state.carry_preds, dtype=torch.int64, device=dev)
            q_vals = q_stack.gather(1, prop_t.unsqueeze(1)).squeeze(1)
            p_vals = p_stack.gather(1, prop_t.unsqueeze(1)).squeeze(1)
            safe_q = torch.where(q_vals > 0.0, q_vals, torch.ones_like(q_vals))
            acc_probs = torch.where(
                q_vals > 0.0,
                torch.minimum(p_vals / safe_q, torch.ones_like(p_vals)),
                torch.where(
                    p_vals > 0.0,
                    torch.ones_like(p_vals),
                    torch.zeros_like(p_vals),
                ),
            )
            coins = _draw_uniform_coins(k_f, device=dev, gpu_rng=gpu_rng, py_rng=rng)
            rej_positions = torch.nonzero(coins >= acc_probs, as_tuple=False)
            if rej_positions.numel() > 0:
                j_rej = int(rej_positions[0, 0].item())
                for j in range(j_rej):
                    accept_indices.append(j)
                    accept_tokens.append(int(state.carry_preds[j]))
                residual = torch.clamp(p_stack[j_rej] - q_stack[j_rej], min=0.0)
                if float(residual.sum().item()) > 0.0:
                    exact_tok = _sample_from_distribution(
                        residual, gpu_rng=gpu_rng, py_rng=rng
                    )
                else:
                    exact_tok = _sample_from_distribution(
                        p_stack[j_rej], gpu_rng=gpu_rng, py_rng=rng
                    )
                accept_indices.append(j_rej)
                accept_tokens.append(exact_tok)
                original_carry_hits = j_rej
                audit_passed = False
                rolled_back = True
            else:
                for j in range(k_f):
                    accept_indices.append(j)
                    accept_tokens.append(int(state.carry_preds[j]))
                original_carry_hits = k_f
        else:
            for j in range(k_f):
                proposal = int(state.carry_preds[j])
                exact_tok = int(greedy_preds_row[j])
                accept_indices.append(j)
                accept_tokens.append(exact_tok)
                if exact_tok == proposal:
                    original_carry_hits += 1
                    continue
                audit_passed = False
                rolled_back = True
                if (
                    hedge_pos >= 0
                    and j == state.weakest_pos
                    and exact_tok == state.hedge_token
                ):
                    hedge_hit = True
                    accept_indices.append(hedge_pos)
                    pred_h = int(greedy_preds_row[hedge_pos])
                    accept_tokens.append(pred_h)
                    h_child = retrieve_next_token_row[hedge_pos]
                    if (
                        0 <= h_child < len(draft_tokens_row)
                        and int(draft_tokens_row[h_child]) == pred_h
                    ):
                        accept_indices.append(h_child)
                        accept_tokens.append(int(greedy_preds_row[h_child]))
                break

    if audit_passed:
        width = len(retrieve_next_token_row)
        visited_nodes: set[int] = set()
        cur = k_f
        while 0 <= cur < width and cur not in visited_nodes:
            visited_nodes.add(cur)
            if is_stochastic:
                assert target_probs_row is not None
                pred_cur = _sample_from_distribution(
                    target_probs_row[cur], gpu_rng=gpu_rng, py_rng=rng
                )
            else:
                pred_cur = int(greedy_preds_row[cur])
            accept_indices.append(cur)
            accept_tokens.append(pred_cur)

            child = retrieve_next_token_row[cur]
            nxt = -1
            sib_steps = 0
            while 0 <= child < width and sib_steps < width:
                if int(draft_tokens_row[child]) == pred_cur:
                    nxt = child
                    break
                child = retrieve_next_sibling_row[child]
                sib_steps += 1
            if nxt == -1 or nxt in visited_nodes:
                break
            cur = nxt

    # Enforce stop tokens and remaining token cap; every cycle commits >= 1 token.
    cap = max(1, int(max_new_tokens_remaining))
    trimmed_len = 0
    for tok in accept_tokens:
        trimmed_len += 1
        if tok in stop_token_ids or trimmed_len >= cap:
            break
    accept_indices = accept_indices[:trimmed_len]
    accept_tokens = accept_tokens[:trimmed_len]

    return RequestAuditDecision(
        accept_indices=accept_indices,
        accept_tokens=accept_tokens,
        bonus_token=accept_tokens[-1],
        num_correct_drafts=max(0, len(accept_tokens) - 1),
        hedge_hit=hedge_hit and (hedge_pos in accept_indices),
        rolled_back=rolled_back,
        original_carry_hits=original_carry_hits,
    )
