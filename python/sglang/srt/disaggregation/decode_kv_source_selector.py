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
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class KVSourcePolicy(str, Enum):
    """Configured decode-side multi-source KV transfer policy."""

    DIRECT = "direct"
    FULL_STORAGE = "full_storage"
    SPLIT = "split"
    AUTO = "auto"

    @classmethod
    def parse(cls, raw: Optional[str]) -> KVSourcePolicy:
        if raw is None:
            return cls.FULL_STORAGE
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


class KVSourceChoice(str, Enum):
    """Realized per-request source decision."""

    DIRECT = "direct"
    FULL_STORAGE = "full_storage"
    SPLIT = "split"


@dataclass(frozen=True)
class KVSourceLoadState:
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


@dataclass(frozen=True)
class KVSourceCostConfig:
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


@dataclass(frozen=True)
class KVSourceDecision:
    """Result of decode KV source selection for a single request."""

    choice: KVSourceChoice
    selected_l2_tokens: int
    selected_l3_tokens: int
    direct_prefix_tokens: int
    uncached_suffix_tokens: int
    estimated_latency_s: float
    estimated_storage_s: float
    estimated_direct_s: float
    policy: KVSourcePolicy

    @property
    def selected_restore_tokens(self) -> int:
        return self.selected_l2_tokens + self.selected_l3_tokens


def _floor_align(value: int, align: int) -> int:
    if align <= 1 or value <= 0:
        return max(0, value)
    return (value // align) * align


def _ceil_align(value: int, align: int) -> int:
    if align <= 1 or value <= 0:
        return max(0, value)
    return ((value + align - 1) // align) * align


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

    @staticmethod
    def clamp_restore_span(
        target_total: int,
        *,
        l1_prefix_len: int,
        avail_l2: int,
        avail_l3: int,
        max_total: int,
        page_size: int,
        align_size: int,
        prefetch_threshold: int,
        load_back_threshold: int,
        l3_allowed: bool,
        enforce_prefetch_threshold: bool = True,
    ) -> tuple[int, int]:
        """Project a desired restore span onto the largest valid ``(s_l2, s_l3)`` <= target.

        Enforces:
        1. Contiguity: L3 tokens are only selected when all ``avail_l2`` tokens
           are selected (so ``last_host_node`` stays aligned with ``l1 + s_l2``).
        2. Absolute endpoint alignment: whenever ``s_l2 + s_l3 > 0``, the
           absolute ``decode_prefix_len = l1_prefix_len + s_l2 + s_l3`` is
           divisible by ``align_size``, and ``s_l3`` is divisible by ``page_size``.
        3. Thresholds: ``s_l3 == 0 or s_l3 >= prefetch_threshold`` (when
           ``enforce_prefetch_threshold`` is True) and
           ``(s_l2 + s_l3) == 0 or (s_l2 + s_l3) >= load_back_threshold``.
        """
        l1 = max(0, int(l1_prefix_len))
        eff_align = max(1, int(align_size))
        eff_page = max(1, int(page_size))
        capped_target = min(max(0, int(target_total)), max(0, int(max_total)))

        def _best_l2_only(limit_l2: int) -> tuple[int, int]:
            max_end = l1 + max(0, limit_l2)
            aligned_end = _floor_align(max_end, eff_align)
            while aligned_end > l1 and (aligned_end - l1) % eff_page != 0:
                aligned_end -= eff_align
            if aligned_end <= l1:
                return 0, 0
            s_l2_val = aligned_end - l1
            if s_l2_val < load_back_threshold:
                return 0, 0
            return s_l2_val, 0

        if capped_target <= 0:
            return 0, 0

        desired_end = _floor_align(l1 + capped_target, eff_align)
        if desired_end <= l1:
            return 0, 0
        s = desired_end - l1

        if s <= avail_l2:
            return _best_l2_only(min(s, avail_l2))

        if not l3_allowed or avail_l3 <= 0 or avail_l2 % eff_page != 0:
            return _best_l2_only(min(avail_l2, max_total))

        s_l2 = avail_l2
        max_l3 = min(s - avail_l2, avail_l3, max_total - avail_l2)
        cand_end = _floor_align(l1 + s_l2 + max(0, max_l3), eff_align)
        s_l3 = cand_end - (l1 + s_l2)
        while s_l3 > 0 and s_l3 % eff_page != 0:
            cand_end -= eff_align
            s_l3 = cand_end - (l1 + s_l2)

        if s_l3 <= 0 or (enforce_prefetch_threshold and s_l3 < prefetch_threshold):
            return _best_l2_only(min(avail_l2, max_total))

        if s_l2 + s_l3 < load_back_threshold:
            return 0, 0
        return s_l2, s_l3

    def _analytical_candidates(
        self,
        *,
        l1_prefix_len: int,
        avail_l2: int,
        avail_l3: int,
        max_total: int,
        uncached_suffix: int,
        page_size: int,
        align_size: int,
        prefetch_threshold: int,
        load_back_threshold: int,
        load: KVSourceLoadState,
        l3_allowed: bool,
        enable_early_send: bool,
    ) -> list[tuple[int, int]]:
        """Generate O(1) exact candidate ``(s_l2, s_l3)`` points for ``AUTO``."""
        cfg = self.config
        l1 = max(0, int(l1_prefix_len))
        eff_align = max(1, int(align_size))
        total_avail = avail_l2 + avail_l3
        suffix = max(0, uncached_suffix)

        raw_totals: set[int] = {0, max_total, min(avail_l2, max_total)}

        def _add_near_s(s_float: float) -> None:
            if not math.isfinite(s_float):
                return
            abs_end = l1 + s_float
            lo_end = _floor_align(int(math.floor(abs_end)), eff_align)
            hi_end = _ceil_align(int(math.ceil(abs_end)), eff_align)
            if lo_end > l1:
                raw_totals.add(lo_end - l1)
            if hi_end > l1:
                raw_totals.add(hi_end - l1)

        # Threshold boundaries
        if load_back_threshold > 0:
            _add_near_s(float(load_back_threshold))
        if l3_allowed and avail_l3 > 0:
            min_l3_total = avail_l2 + max(eff_align, prefetch_threshold)
            if min_l3_total <= max_total:
                _add_near_s(float(min_l3_total))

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
        if l3_allowed and avail_l3 > 0 and max_total > avail_l2:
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

        candidates: set[tuple[int, int]] = {(0, 0)}
        for target in raw_totals:
            cand = self.clamp_restore_span(
                target,
                l1_prefix_len=l1,
                avail_l2=avail_l2,
                avail_l3=avail_l3,
                max_total=max_total,
                page_size=page_size,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                l3_allowed=l3_allowed,
                enforce_prefetch_threshold=True,
            )
            candidates.add(cand)

        return sorted(candidates, key=lambda pair: pair[0] + pair[1])

    def select(
        self,
        *,
        l1_prefix_len: int,
        l2_host_hit_length: int,
        l3_storage_hit_length: int,
        fill_len: Optional[int] = None,
        policy: KVSourcePolicy = KVSourcePolicy.AUTO,
        restore_ratio: float = 1.0,
        max_restore_pages: Optional[int] = None,
        page_size: int = 1,
        align_size: int = 1,
        prefetch_threshold: int = 0,
        load_back_threshold: int = 0,
        load: Optional[KVSourceLoadState] = None,
        enable_early_send: Optional[bool] = None,
        enforce_prefetch_threshold: bool = True,
        record_stats: bool = True,
    ) -> KVSourceDecision:
        """Select ``(selected_l2, selected_l3)`` restore tokens for a request."""
        l1 = max(0, int(l1_prefix_len))
        avail_l2 = max(0, int(l2_host_hit_length))
        avail_l3 = max(0, int(l3_storage_hit_length))
        total_avail = avail_l2 + avail_l3
        eff_page = max(1, int(page_size))
        eff_align = max(1, int(align_size))
        load_state = load if load is not None else KVSourceLoadState()
        early_send = (
            self.config.enable_early_send
            if enable_early_send is None
            else bool(enable_early_send)
        )

        if fill_len is None:
            uncached_suffix = 0
        else:
            uncached_suffix = max(0, int(fill_len) - l1 - total_avail)

        if (
            not isinstance(restore_ratio, (int, float))
            or isinstance(restore_ratio, bool)
            or not math.isfinite(restore_ratio)
        ):
            logger.warning(
                "Invalid restore_ratio=%r; defaulting to 1.0.", restore_ratio
            )
            ratio = 1.0
        else:
            ratio = min(1.0, max(0.0, float(restore_ratio)))

        if total_avail == 0:
            total_s, storage_s, direct_s = self.estimate_latencies(
                selected_l2=0,
                selected_l3=0,
                total_available=0,
                uncached_suffix=uncached_suffix,
                load=load_state,
                enable_early_send=early_send,
            )
            decision = KVSourceDecision(
                choice=KVSourceChoice.DIRECT,
                selected_l2_tokens=0,
                selected_l3_tokens=0,
                direct_prefix_tokens=0,
                uncached_suffix_tokens=uncached_suffix,
                estimated_latency_s=total_s,
                estimated_storage_s=storage_s,
                estimated_direct_s=direct_s,
                policy=policy,
            )
            if record_stats:
                self._record_decision(decision)
            return decision

        cap_tokens = total_avail
        if max_restore_pages is not None:
            safe_pages = max(0, int(max_restore_pages))
            cap_tokens = min(cap_tokens, safe_pages * eff_page)

        l3_allowed = not load_state.l3_rate_limited
        max_total_cap = min(avail_l2 + (avail_l3 if l3_allowed else 0), cap_tokens)
        max_l2, max_l3 = self.clamp_restore_span(
            max_total_cap,
            l1_prefix_len=l1,
            avail_l2=avail_l2,
            avail_l3=avail_l3,
            max_total=max_total_cap,
            page_size=eff_page,
            align_size=eff_align,
            prefetch_threshold=prefetch_threshold,
            load_back_threshold=load_back_threshold,
            l3_allowed=l3_allowed,
            enforce_prefetch_threshold=enforce_prefetch_threshold,
        )
        max_valid_total = max_l2 + max_l3

        if policy == KVSourcePolicy.DIRECT or max_valid_total == 0 or ratio <= 0.0:
            sel_l2, sel_l3 = 0, 0
        elif policy == KVSourcePolicy.FULL_STORAGE:
            target = (
                int(math.floor(total_avail * ratio)) if ratio < 1.0 else max_valid_total
            )
            sel_l2, sel_l3 = self.clamp_restore_span(
                target,
                l1_prefix_len=l1,
                avail_l2=avail_l2,
                avail_l3=avail_l3,
                max_total=max_valid_total,
                page_size=eff_page,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                l3_allowed=l3_allowed,
                enforce_prefetch_threshold=enforce_prefetch_threshold,
            )
        elif policy == KVSourcePolicy.SPLIT:
            eff_ratio = ratio if ratio < 1.0 else 0.5
            target = int(math.floor(total_avail * eff_ratio))
            sel_l2, sel_l3 = self.clamp_restore_span(
                target,
                l1_prefix_len=l1,
                avail_l2=avail_l2,
                avail_l3=avail_l3,
                max_total=max_valid_total,
                page_size=eff_page,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                l3_allowed=l3_allowed,
                enforce_prefetch_threshold=True,
            )
        else:
            # AUTO policy: optimize max(T_storage(s), T_direct(M - s))
            auto_cap = max_valid_total
            if ratio < 1.0:
                auto_cap = min(auto_cap, int(math.floor(total_avail * ratio)))
            candidates = self._analytical_candidates(
                l1_prefix_len=l1,
                avail_l2=avail_l2,
                avail_l3=avail_l3,
                max_total=auto_cap,
                uncached_suffix=uncached_suffix,
                page_size=eff_page,
                align_size=eff_align,
                prefetch_threshold=prefetch_threshold,
                load_back_threshold=load_back_threshold,
                load=load_state,
                l3_allowed=l3_allowed,
                enable_early_send=early_send,
            )
            evaluated = [
                (
                    cand,
                    self.estimate_latencies(
                        selected_l2=cand[0],
                        selected_l3=cand[1],
                        total_available=total_avail,
                        uncached_suffix=uncached_suffix,
                        load=load_state,
                        enable_early_send=early_send,
                    ),
                )
                for cand in candidates
            ]
            # Endpoints: DIRECT=(0, 0) and max feasible restore span under cap.
            direct_eval = evaluated[0]
            max_cand_eval = evaluated[-1]
            endpoint_evals = [direct_eval]
            if max_cand_eval[0] != (0, 0):
                endpoint_evals.append(max_cand_eval)
            best_endpoint = min(
                endpoint_evals, key=lambda x: (x[1][0], x[0][0] + x[0][1])
            )

            max_cand_total = max_cand_eval[0][0] + max_cand_eval[0][1]
            interior_evals = [
                item
                for item in evaluated
                if 0 < (item[0][0] + item[0][1]) < max_cand_total
            ]
            if interior_evals:
                best_split = min(
                    interior_evals, key=lambda x: (x[1][0], x[0][0] + x[0][1])
                )
                gain_threshold = best_endpoint[1][0] * (
                    1.0 - self.config.min_split_gain_ratio
                )
                if best_split[1][0] < gain_threshold:
                    chosen = best_split
                else:
                    chosen = best_endpoint
            else:
                chosen = best_endpoint

            sel_l2, sel_l3 = chosen[0]

        total_s, storage_s, direct_s = self.estimate_latencies(
            selected_l2=sel_l2,
            selected_l3=sel_l3,
            total_available=total_avail,
            uncached_suffix=uncached_suffix,
            load=load_state,
            enable_early_send=early_send,
        )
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
            policy=policy,
        )
        if record_stats:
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
