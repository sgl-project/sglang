"""Adaptive multi-source KV transfer selection for disaggregated decode.

Chooses how to split a decode request's cached-but-not-on-device prefix
``[l1_prefix_len, l1_prefix_len + avail_l2 + avail_l3)`` between:

- **Direct PD transfer** (``DIRECT``): Prefill transfers the entire missing
  prefix ``[l1_prefix_len, fill_len)`` over the PD link; local storage does
  zero restore work.
- **Full storage restoration** (``FULL_STORAGE``): Local HiCache restores the
  full cached prefix ``[l1_prefix_len, l1_prefix_len + avail_l2 + avail_l3)``
  while Prefill only sends the uncached suffix.
- **Split transfer** (``SPLIT``): Local HiCache restores
  ``[l1_prefix_len, split_len)`` concurrently while Prefill transfers
  ``[split_len, fill_len)`` over the PD link.
- **Adaptive** (``AUTO``): Minimizes predicted KV readiness latency
  ``max(T_storage(s), T_direct(M - s))`` using prefix length, uncached suffix
  compute overlap (with Prefill early-send modeling), L2 vs L3 bandwidth
  asymmetry, live queue/backpressure load signals, and online EWMA telemetry.
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from typing import Optional

import msgspec

from sglang.srt.disaggregation.decode_kv_ranges import DecodeRestoreLimits
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


class KVSourcePolicy(str, Enum):
    """Configured decode-side multi-source KV transfer policy."""

    DIRECT = "direct"
    FULL_STORAGE = "full_storage"
    SPLIT = "split"
    AUTO = "auto"

    @classmethod
    def configured(cls) -> KVSourcePolicy:
        raw = envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.get()
        normalized = raw.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        logger.warning(
            "Invalid SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY=%r; "
            "falling back to 'full_storage'.",
            raw,
        )
        return cls.FULL_STORAGE

    def restore_ratio(self, ratio: float) -> float:
        if self is KVSourcePolicy.DIRECT:
            return 0.0
        if self is KVSourcePolicy.SPLIT:
            # With the default (uncapped) ratio use half of the available hit.
            return ratio if ratio < 1.0 else 0.5
        return ratio


class KVSourceChoice(str, Enum):
    """Realized per-request source decision."""

    DIRECT = "direct"
    FULL_STORAGE = "full_storage"
    SPLIT = "split"


class KVSourceLoadState(msgspec.Struct, frozen=True):
    """Live decode-node queue and backpressure snapshot at admission time."""

    pending_restore_tokens: int = 0
    ongoing_prefetch_count: int = 0
    ongoing_prefetch_tokens: int = 0
    l3_rate_limited: bool = False
    has_free_load_back_slot: bool = True
    inflight_direct_tokens: int = 0
    inflight_direct_reqs: int = 0


def _validate_positive_finite(name: str, value: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _validate_non_negative_finite(name: str, value: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")


class KVSourceCostConfig(msgspec.Struct, frozen=True):
    """Physical cost model defaults and EWMA bounds (all rates in tokens/sec).

    Defaults correspond to an ~8B GQA model (~128 KB KV/token) on a datacenter
    node with ~23 GB/s RDMA PD link, ~25 GB/s PCIe Gen4/5 pinned H2D (L2),
    ~5.8 GB/s L3 storage prefetch, and ~16k tok/s prefill compute throughput.
    Online telemetry (``observe_direct_transfer`` / ``observe_storage_restore``)
    automatically calibrates the effective token rates to the deployed model
    and hardware links.
    """

    direct_tok_per_s: float = 180_000.0
    l2_tok_per_s: float = 200_000.0
    l3_tok_per_s: float = 45_000.0
    prefill_compute_tok_per_s: float = 16_000.0

    direct_overhead_s: float = 0.0005
    l2_overhead_s: float = 0.0012
    l3_overhead_s: float = 0.0040
    load_back_slot_wait_s: float = 0.0040
    prefetch_queue_penalty_per_req_s: float = 0.0020

    # Whether Prefill can transfer cached prefix KV concurrently with computing
    # uncached suffix tokens (mirrors SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX).
    enable_early_send: bool = True

    # Require at least this fractional latency reduction over the better
    # non-split endpoint (DIRECT or FULL_STORAGE) before choosing SPLIT.
    min_split_gain_ratio: float = 0.03

    # Online EWMA calibration parameters.
    ewma_alpha: float = 0.2
    min_rate_tok_per_s: float = 1_000.0
    max_rate_tok_per_s: float = 5_000_000.0
    min_sample_tokens: int = 32
    min_sample_duration_s: float = 1e-5

    def __post_init__(self) -> None:
        for name in (
            "direct_tok_per_s",
            "l2_tok_per_s",
            "l3_tok_per_s",
            "prefill_compute_tok_per_s",
            "min_rate_tok_per_s",
            "max_rate_tok_per_s",
            "min_sample_duration_s",
        ):
            _validate_positive_finite(name, getattr(self, name))
        for name in (
            "direct_overhead_s",
            "l2_overhead_s",
            "l3_overhead_s",
            "load_back_slot_wait_s",
            "prefetch_queue_penalty_per_req_s",
        ):
            _validate_non_negative_finite(name, getattr(self, name))
        if self.min_rate_tok_per_s > self.max_rate_tok_per_s:
            raise ValueError(
                f"min_rate_tok_per_s ({self.min_rate_tok_per_s}) must be <= "
                f"max_rate_tok_per_s ({self.max_rate_tok_per_s})"
            )
        if (
            not isinstance(self.ewma_alpha, (int, float))
            or isinstance(self.ewma_alpha, bool)
            or not math.isfinite(self.ewma_alpha)
            or not (0.0 < self.ewma_alpha <= 1.0)
        ):
            raise ValueError(
                f"ewma_alpha must be finite and in (0, 1], got {self.ewma_alpha!r}"
            )
        if (
            not isinstance(self.min_split_gain_ratio, (int, float))
            or isinstance(self.min_split_gain_ratio, bool)
            or not math.isfinite(self.min_split_gain_ratio)
            or not (0.0 <= self.min_split_gain_ratio < 1.0)
        ):
            raise ValueError(
                "min_split_gain_ratio must be finite and in [0, 1), "
                f"got {self.min_split_gain_ratio!r}"
            )
        if (
            not isinstance(self.min_sample_tokens, int)
            or isinstance(self.min_sample_tokens, bool)
            or self.min_sample_tokens < 1
        ):
            raise ValueError(
                f"min_sample_tokens must be an integer >= 1, got {self.min_sample_tokens!r}"
            )


class KVSourceDecision(msgspec.Struct, frozen=True):
    """Result of decode KV source selection for a single request."""

    choice: KVSourceChoice
    selected_l2_tokens: int
    selected_l3_tokens: int
    direct_prefix_tokens: int
    uncached_suffix_tokens: int
    estimated_latency_s: float
    estimated_storage_s: float
    estimated_direct_s: float

    @property
    def selected_restore_tokens(self) -> int:
        return self.selected_l2_tokens + self.selected_l3_tokens


class DecodeKVSourceSelector:
    """Cost-model and telemetry-driven KV transfer source selector.

    One instance is owned per decode prealloc/transfer queue pair (no process
    globals), keeping per-node online EWMA throughput estimates and decision
    counters.
    """

    def __init__(self, config: Optional[KVSourceCostConfig] = None):
        self.config = config or KVSourceCostConfig()
        self._direct_tok_per_s: float = float(self.config.direct_tok_per_s)
        self._l2_tok_per_s: float = float(self.config.l2_tok_per_s)
        self._l3_tok_per_s: float = float(self.config.l3_tok_per_s)
        self._prefill_compute_tok_per_s: float = float(
            self.config.prefill_compute_tok_per_s
        )

        # Telemetry & decision counters
        self._direct_observations: int = 0
        self._l2_observations: int = 0
        self._l3_observations: int = 0
        self._choice_counts: dict[KVSourceChoice, int] = {
            KVSourceChoice.DIRECT: 0,
            KVSourceChoice.FULL_STORAGE: 0,
            KVSourceChoice.SPLIT: 0,
        }
        self._total_selected_l2_tokens: int = 0
        self._total_selected_l3_tokens: int = 0
        self._total_direct_prefix_tokens: int = 0

    @property
    def direct_tok_per_s(self) -> float:
        return self._direct_tok_per_s

    @property
    def l2_tok_per_s(self) -> float:
        return self._l2_tok_per_s

    @property
    def l3_tok_per_s(self) -> float:
        return self._l3_tok_per_s

    @property
    def prefill_compute_tok_per_s(self) -> float:
        return self._prefill_compute_tok_per_s

    def _clamp_rate(self, rate: float) -> float:
        if not math.isfinite(rate) or rate <= 0.0:
            return self.config.min_rate_tok_per_s
        return min(
            self.config.max_rate_tok_per_s, max(self.config.min_rate_tok_per_s, rate)
        )

    def _is_valid_observation(self, tokens: int, duration_s: float) -> bool:
        cfg = self.config
        return (
            isinstance(tokens, int)
            and not isinstance(tokens, bool)
            and tokens >= cfg.min_sample_tokens
            and isinstance(duration_s, (int, float))
            and not isinstance(duration_s, bool)
            and math.isfinite(duration_s)
            and duration_s >= cfg.min_sample_duration_s
        )

    def observe_direct_transfer(self, num_tokens: int, duration_s: float) -> None:
        """Update EWMA direct PD transfer throughput from a completed transfer."""
        if not self._is_valid_observation(num_tokens, duration_s):
            return
        cfg = self.config
        net_time = max(duration_s - cfg.direct_overhead_s, duration_s * 0.25)
        rate = self._clamp_rate(num_tokens / net_time)
        alpha = cfg.ewma_alpha
        self._direct_tok_per_s = (1.0 - alpha) * self._direct_tok_per_s + alpha * rate
        self._direct_observations += 1

    def observe_storage_restore(
        self, l2_tokens: int, l3_tokens: int, duration_s: float
    ) -> None:
        """Update EWMA L2/L3 storage restore throughput from a completed restore."""
        safe_l2 = (
            max(0, int(l2_tokens))
            if isinstance(l2_tokens, int) and not isinstance(l2_tokens, bool)
            else 0
        )
        safe_l3 = (
            max(0, int(l3_tokens))
            if isinstance(l3_tokens, int) and not isinstance(l3_tokens, bool)
            else 0
        )
        total_tokens = safe_l2 + safe_l3
        if not self._is_valid_observation(total_tokens, duration_s):
            return
        cfg = self.config
        alpha = cfg.ewma_alpha
        if safe_l3 <= 0:
            net_time = max(duration_s - cfg.l2_overhead_s, duration_s * 0.25)
            rate_l2 = self._clamp_rate(safe_l2 / net_time)
            self._l2_tok_per_s = (1.0 - alpha) * self._l2_tok_per_s + alpha * rate_l2
            self._l2_observations += 1
        else:
            est_h2d = cfg.l2_overhead_s + total_tokens / self._l2_tok_per_s
            l3_time = max(duration_s - est_h2d - cfg.l3_overhead_s, duration_s * 0.25)
            rate_l3 = self._clamp_rate(safe_l3 / l3_time)
            self._l3_tok_per_s = (1.0 - alpha) * self._l3_tok_per_s + alpha * rate_l3
            self._l3_observations += 1

    def observe_prefill_compute(self, suffix_tokens: int, duration_s: float) -> None:
        """Update EWMA prefill compute throughput for uncached suffix tokens."""
        if not self._is_valid_observation(suffix_tokens, duration_s):
            return
        rate = self._clamp_rate(suffix_tokens / duration_s)
        alpha = self.config.ewma_alpha
        self._prefill_compute_tok_per_s = (
            1.0 - alpha
        ) * self._prefill_compute_tok_per_s + alpha * rate

    def estimate_latencies(
        self,
        *,
        selected_l2: int,
        selected_l3: int,
        total_available: int,
        uncached_suffix: int,
        load: KVSourceLoadState,
        enable_early_send: Optional[bool] = None,
    ) -> tuple[float, float, float]:
        """Estimate ``(total_s, storage_s, direct_s)`` for a candidate split."""
        cfg = self.config
        early_send = (
            cfg.enable_early_send if enable_early_send is None else enable_early_send
        )
        s = selected_l2 + selected_l3
        direct_prefix = max(0, total_available - s)
        suffix = max(0, uncached_suffix)
        direct_tokens = direct_prefix + suffix

        if s <= 0:
            storage_s = 0.0
        else:
            l2_queue_wait_s = load.pending_restore_tokens / self._l2_tok_per_s
            if not load.has_free_load_back_slot:
                l2_queue_wait_s += cfg.load_back_slot_wait_s
            h2d_copy_s = cfg.l2_overhead_s + s / self._l2_tok_per_s
            if selected_l3 > 0:
                l3_s = (
                    cfg.l3_overhead_s
                    + load.ongoing_prefetch_count * cfg.prefetch_queue_penalty_per_req_s
                    + (load.ongoing_prefetch_tokens + selected_l3) / self._l3_tok_per_s
                )
                # L3 prefetch of this request pipelines with prior H2D queue work;
                # this request's H2D begins once both its L3 fetch and H2D queue are ready.
                storage_s = max(l3_s, l2_queue_wait_s) + h2d_copy_s
            else:
                storage_s = l2_queue_wait_s + h2d_copy_s

        prefill_s = suffix / self._prefill_compute_tok_per_s if suffix > 0 else 0.0
        if direct_tokens <= 0:
            # No KV payload crosses the PD link; do not charge direct link backlog.
            direct_s = prefill_s
        elif early_send:
            # Prefill sends cached direct_prefix concurrently with computing suffix;
            # suffix KV transfers after both prefill compute and prefix wire finish.
            prefix_wire_s = (
                load.inflight_direct_tokens + direct_prefix
            ) / self._direct_tok_per_s
            suffix_wire_s = suffix / self._direct_tok_per_s
            direct_s = (
                cfg.direct_overhead_s + max(prefill_s, prefix_wire_s) + suffix_wire_s
            )
        else:
            direct_wire_s = (
                cfg.direct_overhead_s
                + (load.inflight_direct_tokens + direct_tokens) / self._direct_tok_per_s
            )
            direct_s = prefill_s + direct_wire_s

        return max(storage_s, direct_s), storage_s, direct_s

    def _analytical_candidates(
        self,
        limits: DecodeRestoreLimits,
        max_total: int,
        total_avail: int,
        suffix: int,
        load: KVSourceLoadState,
        enable_early_send: bool,
    ) -> list[tuple[int, int]]:
        """Project the endpoints and both sides of each cost intersection."""
        cfg = self.config
        avail_l2 = limits.available_l2
        raw_totals = {0, max_total, avail_l2}

        def _add_near_s(value: float) -> None:
            # split rounds down at the absolute handoff, including a partial L1.
            raw_totals.add(math.floor(value))
            raw_totals.add(math.ceil(value) + limits.align_size - 1)

        _add_near_s(limits.load_back_threshold)
        if max_total > avail_l2:
            _add_near_s(avail_l2 + max(1, limits.prefetch_threshold))

        inv_b_direct = 1.0 / self._direct_tok_per_s
        inv_b_l2 = 1.0 / self._l2_tok_per_s
        inv_b_l3 = 1.0 / self._l3_tok_per_s
        prefill_s = suffix / self._prefill_compute_tok_per_s if suffix > 0 else 0.0

        # Direct path linear branches for direct_tokens > 0:
        #   Wire branch:    T_direct(s) = d0_wire - s * inv_b_direct
        #   Flat branch:    T_direct(s) = d0_flat (early-send prefill-bound regime)
        if enable_early_send:
            d0_wire = (
                cfg.direct_overhead_s
                + (load.inflight_direct_tokens + total_avail + suffix) * inv_b_direct
            )
            d0_flat: Optional[float] = (
                cfg.direct_overhead_s + prefill_s + suffix * inv_b_direct
            )
            # Kink where prefix_wire_s == prefill_s
            s_kink = (
                total_avail
                + load.inflight_direct_tokens
                - prefill_s * self._direct_tok_per_s
            )
            if 0.0 < s_kink < max_total:
                _add_near_s(s_kink)
        else:
            d0_wire = (
                prefill_s
                + cfg.direct_overhead_s
                + (load.inflight_direct_tokens + total_avail + suffix) * inv_b_direct
            )
            d0_flat = None

        # Segment 1 (L2-only): T_storage(s) = c_l2 + s * inv_b_l2
        c_l2 = cfg.l2_overhead_s + load.pending_restore_tokens * inv_b_l2
        if not load.has_free_load_back_slot:
            c_l2 += cfg.load_back_slot_wait_s

        s_star_l2_wire = (d0_wire - c_l2) / (inv_b_l2 + inv_b_direct)
        if 0.0 < s_star_l2_wire < max_total:
            _add_near_s(s_star_l2_wire)
        if d0_flat is not None:
            s_star_l2_flat = (d0_flat - c_l2) / inv_b_l2
            if 0.0 < s_star_l2_flat < max_total:
                _add_near_s(s_star_l2_flat)

        # Segment 2 (L2 + L3):
        # storage_s = max(l3_s, l2_queue_wait_s) + l2_oh + s * inv_b_l2
        if max_total > avail_l2:
            c_l3_only = (
                cfg.l2_overhead_s
                + cfg.l3_overhead_s
                + load.ongoing_prefetch_count * cfg.prefetch_queue_penalty_per_req_s
                + load.ongoing_prefetch_tokens * inv_b_l3
            )
            slope_storage_l3 = inv_b_l2 + inv_b_l3
            s_star_l3_wire = (d0_wire - (c_l3_only - avail_l2 * inv_b_l3)) / (
                slope_storage_l3 + inv_b_direct
            )
            if avail_l2 < s_star_l3_wire < max_total:
                _add_near_s(s_star_l3_wire)
            if d0_flat is not None:
                s_star_l3_flat = (
                    d0_flat - (c_l3_only - avail_l2 * inv_b_l3)
                ) / slope_storage_l3
                if avail_l2 < s_star_l3_flat < max_total:
                    _add_near_s(s_star_l3_flat)

        spans = {limits.split(min(target, max_total)) for target in raw_totals}
        return sorted(spans, key=sum)

    def select(
        self,
        *,
        limits: DecodeRestoreLimits,
        budget: int,
        fill_len: int,
        load: KVSourceLoadState,
        enable_early_send: Optional[bool] = None,
    ) -> KVSourceDecision:
        """Choose the adaptive target within the admission budget."""
        missing = max(0, fill_len - limits.l1_prefix_len)
        total_avail = min(limits.available_l2 + limits.available_l3, missing)
        uncached_suffix = missing - total_avail
        if load.l3_rate_limited:
            budget = min(budget, limits.available_l2)
        early_send = (
            self.config.enable_early_send
            if enable_early_send is None
            else enable_early_send
        )
        candidates = self._analytical_candidates(
            limits, budget, total_avail, uncached_suffix, load, early_send
        )

        def evaluate(span: tuple[int, int]) -> tuple[float, float, float]:
            return self.estimate_latencies(
                selected_l2=span[0],
                selected_l3=span[1],
                total_available=total_avail,
                uncached_suffix=uncached_suffix,
                load=load,
                enable_early_send=early_send,
            )

        # Compare against direct and the largest permitted restore first.
        best = candidates[0]
        times = evaluate(best)
        if len(candidates) > 1:
            end_times = evaluate(candidates[-1])
            if end_times[0] < times[0]:
                best, times = candidates[-1], end_times
        threshold = times[0] * (1 - self.config.min_split_gain_ratio)
        for span in candidates[1:-1]:
            split_times = evaluate(span)
            if split_times[0] < threshold:
                best, times = span, split_times
                threshold = split_times[0]

        sel_l2, sel_l3 = best
        total_s, storage_s, direct_s = times
        sel_total = sel_l2 + sel_l3
        if sel_total == 0:
            choice = KVSourceChoice.DIRECT
        elif sel_total == total_avail:
            choice = KVSourceChoice.FULL_STORAGE
        else:
            choice = KVSourceChoice.SPLIT

        decision = KVSourceDecision(
            choice=choice,
            selected_l2_tokens=sel_l2,
            selected_l3_tokens=sel_l3,
            direct_prefix_tokens=total_avail - sel_total,
            uncached_suffix_tokens=uncached_suffix,
            estimated_latency_s=total_s,
            estimated_storage_s=storage_s,
            estimated_direct_s=direct_s,
        )
        self._record_decision(decision)
        return decision

    def _record_decision(self, decision: KVSourceDecision) -> None:
        self._choice_counts[decision.choice] += 1
        self._total_selected_l2_tokens += decision.selected_l2_tokens
        self._total_selected_l3_tokens += decision.selected_l3_tokens
        self._total_direct_prefix_tokens += decision.direct_prefix_tokens

    def snapshot_stats(self) -> dict:
        total_decisions = sum(self._choice_counts.values())
        return {
            "direct_tok_per_s": self._direct_tok_per_s,
            "l2_tok_per_s": self._l2_tok_per_s,
            "l3_tok_per_s": self._l3_tok_per_s,
            "prefill_compute_tok_per_s": self._prefill_compute_tok_per_s,
            "direct_observations": self._direct_observations,
            "l2_observations": self._l2_observations,
            "l3_observations": self._l3_observations,
            "total_decisions": total_decisions,
            "direct_count": self._choice_counts[KVSourceChoice.DIRECT],
            "full_storage_count": self._choice_counts[KVSourceChoice.FULL_STORAGE],
            "split_count": self._choice_counts[KVSourceChoice.SPLIT],
            "total_selected_l2_tokens": self._total_selected_l2_tokens,
            "total_selected_l3_tokens": self._total_selected_l3_tokens,
            "total_direct_prefix_tokens": self._total_direct_prefix_tokens,
        }
