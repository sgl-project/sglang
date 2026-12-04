"""Training-free uniform adaptive verify widths (D-cut) for DFLASH.

Dynamically selects a uniform per-step target verify width ``K_batch`` from a
pre-captured set of candidate widths (for example ``(4, 6, 8)``) while keeping
the draft model at its native ``block_size`` and downstream scheduler shapes
unchanged.

Key properties:
  1. **Works on dense-window backends**: Unlike ``SGLANG_RAGGED_VERIFY_MODE=compact``
     (which requires ``supports_ragged_verify_graph=True``), every verify step
     stays rectangular ``[bs, K_batch]``, remaining compatible with standard
     attention as well as hybrid GDN / Mamba / sparse-attention / PLE models
     and target verify CUDA graphs.
  2. **Strictly distribution-lossless**: ``K_batch`` is chosen strictly before
     inspecting target logits, using only token-independent draft distribution
     confidences (from ``OnlineAcceptanceEstimator``) or lagged historical
     acceptance rates. Standard greedy / rejection sampling over the truncated
     prefix ``candidates[:, :K_batch]`` preserves the exact target distribution
     (analytical TVD = 0).
  3. **Zero-stall overlap scheduling**: In the default ``lagged`` mode, mean
     prefix survival is staged via a non-blocking D2H copy + CUDA event and
     folded into an online EMA on subsequent steps without blocking the GPU.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Neutral prior per-position prefix survival s_1..s_7 (E[AL] ~ 2.65 at B=8)
# used only before the first online survival observation arrives.
_DEFAULT_PRIOR_SURVIVAL: Tuple[float, ...] = (
    0.62,
    0.42,
    0.26,
    0.15,
    0.09,
    0.06,
    0.05,
)


def parse_adaptive_verify_widths(
    raw: str,
    *,
    max_width: int,
    min_width: int = 2,
) -> Tuple[int, ...]:
    """Parse and validate ``SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS``.

    Returns an empty tuple when ``raw`` is empty/whitespace (disabled).
    Otherwise validates every width satisfies ``min_width <= w <= max_width``,
    deduplicates and sorts ascending, and ensures ``max_width`` is included so
    low-concurrency batches can always retain the full draft block.
    """
    text = (raw or "").strip()
    if not text:
        return ()

    max_w = int(max_width)
    min_w = int(min_width)
    if max_w < min_w:
        raise ValueError(
            f"SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS={raw!r} requires "
            f"block_size >= {min_w}, got block_size={max_w}."
        )

    parsed: set[int] = set()
    for token in text.split(","):
        tok = token.strip()
        if not tok:
            continue
        try:
            width = int(tok)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer width {tok!r} in "
                f"SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS={raw!r}."
            ) from exc
        if width < min_w or width > max_w:
            raise ValueError(
                f"Adaptive verify width {width} out of valid range "
                f"[{min_w}, {max_w}] in "
                f"SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS={raw!r}."
            )
        parsed.add(width)

    if not parsed:
        return ()

    parsed.add(max_w)
    return tuple(sorted(parsed))


def _to_2d_clamped_rows(confidence: object) -> List[List[float]]:
    """Convert a 2D sequence or tensor of probabilities into clamped floats."""
    if hasattr(confidence, "detach") and callable(confidence.detach):
        confidence = confidence.detach().to("cpu").tolist()
    elif hasattr(confidence, "tolist") and callable(confidence.tolist):
        confidence = confidence.tolist()

    rows: List[List[float]] = []
    for row in confidence:  # type: ignore[union-attr]
        parsed: List[float] = []
        for val in row:
            f = float(val)
            if math.isnan(f) or math.isinf(f) or f < 0.0:
                f = 0.0
            elif f > 1.0:
                f = 1.0
            parsed.append(f)
        rows.append(parsed)
    return rows


def compute_prefix_survival(confidence: object) -> List[List[float]]:
    """Compute prefix survival ``s_{i,k} = prod_{t=1..k} p_{i,t}``.

    Guarantees ``0.0 <= s_{i,k} <= 1.0`` and non-increasing order along ``k``.
    """
    rows = _to_2d_clamped_rows(confidence)
    survival: List[List[float]] = []
    for row in rows:
        acc = 1.0
        s_row: List[float] = []
        for prob in row:
            acc *= prob
            s_row.append(acc)
        survival.append(s_row)
    return survival


def _build_prior_survival(gamma: int) -> List[float]:
    if gamma <= 0:
        return []
    prior = list(_DEFAULT_PRIOR_SURVIVAL[:gamma])
    if len(prior) < gamma:
        tail = prior[-1] if prior else 0.05
        prior.extend([tail * (0.65 ** (i + 1)) for i in range(gamma - len(prior))])
    return prior


@dataclass(frozen=True)
class AdaptiveVerifyCostModel:
    """Piecewise-linear GPU step latency model ``T_step(bs, total_verify_tokens)``.

    Captures the memory-bound regime below ``knee_tokens`` (flat per-token
    marginal cost, keeping full ``block_size`` at low concurrency) and the
    compute-bound regime above ``knee_tokens`` (steeper per-token marginal cost,
    pruning low-survival suffix tokens at medium/high concurrency).
    """

    base_ms: float = 4.50
    draft_base_ms: float = 0.60
    draft_per_req_ms: float = 0.015
    per_req_ms: float = 0.045
    knee_tokens: int = 48
    slope_below_knee_ms: float = 0.020
    slope_above_knee_ms: float = 0.038

    def predict_step_ms(
        self,
        *,
        batch_size: int,
        total_verify_tokens: int,
    ) -> float:
        bs = max(1, int(batch_size))
        n_tokens = max(bs, int(total_verify_tokens))
        lo = min(n_tokens, self.knee_tokens)
        hi = max(0, n_tokens - self.knee_tokens)
        return (
            self.base_ms
            + self.draft_base_ms
            + (self.draft_per_req_ms + self.per_req_ms) * bs
            + self.slope_below_knee_ms * lo
            + self.slope_above_knee_ms * hi
        )


@dataclass(frozen=True)
class AdaptiveVerifyConfig:
    """Configuration for DFLASH uniform adaptive verify widths."""

    candidate_widths: Tuple[int, ...] = ()
    max_verify_tokens: int = 0
    min_batch_size: int = 2
    sync_mode: str = "lagged"  # "lagged" (0 GPU stall) | "sync"
    ema_alpha: float = 0.25
    switch_hysteresis: float = 0.02
    log_interval: int = 200

    @property
    def enabled(self) -> bool:
        return len(self.candidate_widths) > 1

    @classmethod
    def from_env(cls, *, block_size: int) -> AdaptiveVerifyConfig:
        raw_widths = envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS.get()
        widths = parse_adaptive_verify_widths(raw_widths, max_width=int(block_size))
        max_tokens = int(envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MAX_TOKENS.get())
        if max_tokens < 0:
            raise ValueError(
                f"SGLANG_DFLASH_ADAPTIVE_VERIFY_MAX_TOKENS must be >= 0, "
                f"got {max_tokens}."
            )
        min_bs = int(envs.SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS.get())
        if min_bs < 1:
            raise ValueError(
                f"SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS must be >= 1, got {min_bs}."
            )
        return cls(
            candidate_widths=widths,
            max_verify_tokens=max_tokens,
            min_batch_size=min_bs,
        )


@dataclass(frozen=True)
class UniformVerifyPlan:
    """Selected uniform verify width ``K_batch`` and expected throughput metrics."""

    width: int
    total_verify_tokens: int
    expected_accepted: float
    predicted_step_ms: float
    predicted_tps: float
    full_width_tps: float
    candidate_tps: Dict[int, float] = field(default_factory=dict)


def select_uniform_verify_width(
    confidence: Optional[object],
    candidate_widths: Sequence[int],
    cost_model: Optional[AdaptiveVerifyCostModel] = None,
    *,
    batch_size: Optional[int] = None,
    block_size: int = 8,
    max_verify_tokens: int = 0,
    min_batch_size: int = 1,
    per_pos_survival: Optional[Sequence[float]] = None,
    current_width: Optional[int] = None,
    switch_hysteresis: float = 0.0,
    is_survival: bool = False,
) -> UniformVerifyPlan:
    """Select ``K* = argmax_{K in widths} U(bs, K) / T_step(bs, bs * K)``.

    ``U(bs, K) = bs + sum_{i=1..bs} sum_{t=1..K-1} s_{i,t}`` is the expected
    accepted tokens (1 guaranteed anchor + surviving draft suffix slots).
    """
    model = cost_model or AdaptiveVerifyCostModel()
    if confidence is not None:
        survival = (
            _to_2d_clamped_rows(confidence)
            if is_survival
            else compute_prefix_survival(confidence)
        )
        bs = len(survival)
        gamma = len(survival[0]) if bs > 0 else max(0, int(block_size) - 1)
        resolved_block = max(int(block_size), gamma + 1)
        per_pos_sum = [0.0] * gamma
        for row in survival:
            for pos in range(gamma):
                per_pos_sum[pos] += row[pos]
    else:
        bs = int(batch_size or 0)
        resolved_block = max(1, int(block_size))
        gamma = max(0, resolved_block - 1)
        surv = (
            list(per_pos_survival[:gamma])
            if per_pos_survival is not None
            else _build_prior_survival(gamma)
        )
        if len(surv) < gamma:
            tail = surv[-1] if surv else 0.05
            surv.extend([tail * (0.65 ** (i + 1)) for i in range(gamma - len(surv))])
        per_pos_sum = [min(1.0, max(0.0, float(p))) * max(bs, 0) for p in surv]

    if bs <= 0:
        return UniformVerifyPlan(
            width=resolved_block,
            total_verify_tokens=0,
            expected_accepted=0.0,
            predicted_step_ms=1.0,
            predicted_tps=0.0,
            full_width_tps=0.0,
            candidate_tps={},
        )

    def _expected_accepted(width: int) -> float:
        slots = min(max(0, width - 1), len(per_pos_sum))
        return float(bs) + sum(per_pos_sum[:slots])

    full_ms = model.predict_step_ms(
        batch_size=bs, total_verify_tokens=bs * resolved_block
    )
    full_acc = _expected_accepted(resolved_block)
    full_tps = full_acc / (full_ms * 1e-3)

    if bs < int(min_batch_size):
        return UniformVerifyPlan(
            width=resolved_block,
            total_verify_tokens=bs * resolved_block,
            expected_accepted=full_acc,
            predicted_step_ms=full_ms,
            predicted_tps=full_tps,
            full_width_tps=full_tps,
            candidate_tps={resolved_block: full_tps},
        )

    valid_widths = sorted(
        {int(w) for w in candidate_widths if 2 <= int(w) <= resolved_block}
    )
    if not valid_widths:
        valid_widths = [resolved_block]

    feasible = list(valid_widths)
    if max_verify_tokens > 0:
        budget_ok = [w for w in feasible if bs * w <= max_verify_tokens]
        feasible = budget_ok if budget_ok else [feasible[0]]

    candidate_tps: Dict[int, float] = {}
    plans: Dict[int, UniformVerifyPlan] = {}
    best_width = feasible[0]
    best_tps = -1.0
    for width in feasible:
        exp_acc = _expected_accepted(width)
        step_ms = model.predict_step_ms(batch_size=bs, total_verify_tokens=bs * width)
        tps = exp_acc / (step_ms * 1e-3)
        candidate_tps[width] = tps
        plans[width] = UniformVerifyPlan(
            width=width,
            total_verify_tokens=bs * width,
            expected_accepted=exp_acc,
            predicted_step_ms=step_ms,
            predicted_tps=tps,
            full_width_tps=full_tps,
            candidate_tps=candidate_tps,
        )
        if tps > best_tps:
            best_tps = tps
            best_width = width

    if (
        current_width is not None
        and current_width in plans
        and current_width != best_width
        and switch_hysteresis > 0.0
    ):
        cur_tps = plans[current_width].predicted_tps
        if best_tps <= cur_tps * (1.0 + switch_hysteresis):
            best_width = current_width

    chosen = plans[best_width]
    return UniformVerifyPlan(
        width=chosen.width,
        total_verify_tokens=chosen.total_verify_tokens,
        expected_accepted=chosen.expected_accepted,
        predicted_step_ms=chosen.predicted_step_ms,
        predicted_tps=chosen.predicted_tps,
        full_width_tps=full_tps,
        candidate_tps=candidate_tps,
    )


class DFlashAdaptiveVerifyController:
    """Stateful per-worker controller for uniform adaptive DFLASH verify widths.

    In ``lagged`` mode (default), folds the previous step's non-blocking D2H
    prefix survival summary via a CUDA event + pinned CPU buffer so overlap
    scheduling never blocks on a host sync.
    """

    def __init__(
        self,
        *,
        block_size: int,
        config: Optional[AdaptiveVerifyConfig] = None,
        cost_model: Optional[AdaptiveVerifyCostModel] = None,
        log_rank: bool = True,
    ) -> None:
        self.block_size = int(block_size)
        self.gamma = max(0, self.block_size - 1)
        self.config = config or AdaptiveVerifyConfig.from_env(
            block_size=self.block_size
        )
        self.cost_model = cost_model or AdaptiveVerifyCostModel()
        self._log_rank = bool(log_rank)

        self._ema_survival: List[float] = _build_prior_survival(self.gamma)
        self._last_width_by_bs: Dict[int, int] = {}

        # Async pinned D2H staging for zero-stall lagged survival updates.
        self._lagged_cpu_buf = None
        self._lagged_event = None
        self._lagged_valid_len: int = 0

        # Telemetry counters.
        self.step_count: int = 0
        self.width_histogram: Dict[int, int] = {}
        self.total_baseline_tokens: int = 0
        self.total_actual_tokens: int = 0

    def _poll_lagged_survival(self) -> None:
        if self._lagged_valid_len <= 0 or self._lagged_cpu_buf is None:
            return
        if self._lagged_event is not None and not self._lagged_event.query():
            return
        vals = [
            float(x) for x in self._lagged_cpu_buf[: self._lagged_valid_len].tolist()
        ]
        self._update_ema_survival(vals)
        self._lagged_valid_len = 0

    def _update_ema_survival(self, mean_survival: Sequence[float]) -> None:
        alpha = self.config.ema_alpha
        n = min(len(self._ema_survival), len(mean_survival))
        for idx in range(n):
            val = float(mean_survival[idx])
            if not (math.isnan(val) or math.isinf(val)):
                val = min(1.0, max(0.0, val))
                self._ema_survival[idx] = (1.0 - alpha) * self._ema_survival[
                    idx
                ] + alpha * val

    def _stage_survival_vector_async(self, surv_1d, valid_len: int) -> None:
        """Copy a 1D GPU survival vector ``[valid_len]`` to pinned CPU memory."""
        import torch

        if valid_len <= 0 or self.gamma <= 0:
            return
        if self._lagged_cpu_buf is None or self._lagged_cpu_buf.numel() != self.gamma:
            self._lagged_cpu_buf = torch.empty(
                (self.gamma,), dtype=torch.float32, device="cpu", pin_memory=True
            )
        if self._lagged_event is None:
            self._lagged_event = torch.cuda.Event()
        self._lagged_cpu_buf[:valid_len].copy_(surv_1d[:valid_len], non_blocking=True)
        self._lagged_event.record()
        self._lagged_valid_len = valid_len

    def stage_confidence_async(self, confidence) -> None:
        """Stage mean prefix survival of ``[bs, gamma]`` confidence without stalling."""
        if confidence is None or self.gamma == 0:
            return
        if hasattr(confidence, "is_cuda") and confidence.is_cuda:
            import torch

            surv = torch.cumprod(confidence.float().clamp(0.0, 1.0), dim=1).mean(dim=0)
            self._stage_survival_vector_async(surv, min(self.gamma, int(surv.numel())))
        else:
            survival = compute_prefix_survival(confidence)
            if survival:
                bs = len(survival)
                means = [
                    sum(row[pos] for row in survival) / bs
                    for pos in range(len(survival[0]))
                ]
                self._update_ema_survival(means)

    def observe_accept_lens(
        self, num_correct_drafts, *, verify_width: Optional[int] = None
    ) -> None:
        """Censored-safe EMA survival fallback for drafts without an online estimator.

        Updates only positions ``0 .. (verify_width - 2)`` that were actually
        verified on this step, avoiding downward bias on unverified tail slots.
        """
        if num_correct_drafts is None or self.gamma == 0:
            return
        graded = self.gamma if verify_width is None else max(0, int(verify_width) - 1)
        graded = min(graded, self.gamma)
        if graded == 0:
            return
        if hasattr(num_correct_drafts, "is_cuda") and num_correct_drafts.is_cuda:
            import torch

            thresholds = torch.arange(
                graded, device=num_correct_drafts.device, dtype=num_correct_drafts.dtype
            )
            emp = (num_correct_drafts.reshape(-1, 1) > thresholds.view(1, -1)).float()
            self._stage_survival_vector_async(emp.mean(dim=0), graded)
        else:
            vals = (
                num_correct_drafts.detach().to("cpu").tolist()
                if hasattr(num_correct_drafts, "detach")
                else list(num_correct_drafts)
            )
            if not vals:
                return
            bs = len(vals)
            means = [
                sum(1.0 for v in vals if int(v) > pos) / bs for pos in range(graded)
            ]
            self._update_ema_survival(means)

    def choose_width(
        self,
        *,
        batch_size: int,
        confidence=None,
        available_widths: Optional[Sequence[int]] = None,
    ) -> UniformVerifyPlan:
        """Choose the uniform verify width ``K_batch`` for this decode step."""
        widths = tuple(available_widths or self.config.candidate_widths)
        if not self.config.enabled or batch_size <= 0:
            return UniformVerifyPlan(
                width=self.block_size,
                total_verify_tokens=max(0, batch_size) * self.block_size,
                expected_accepted=float(max(0, batch_size))
                * (1.0 + sum(self._ema_survival)),
                predicted_step_ms=self.cost_model.predict_step_ms(
                    batch_size=max(1, batch_size),
                    total_verify_tokens=max(1, batch_size) * self.block_size,
                ),
                predicted_tps=0.0,
                full_width_tps=0.0,
                candidate_tps={},
            )

        prev_width = self._last_width_by_bs.get(batch_size)
        if self.config.sync_mode == "sync" and confidence is not None:
            plan = select_uniform_verify_width(
                confidence=confidence,
                candidate_widths=widths,
                cost_model=self.cost_model,
                block_size=self.block_size,
                max_verify_tokens=self.config.max_verify_tokens,
                min_batch_size=self.config.min_batch_size,
                current_width=prev_width,
                switch_hysteresis=self.config.switch_hysteresis,
            )
            self.stage_confidence_async(confidence)
        else:
            self._poll_lagged_survival()
            plan = select_uniform_verify_width(
                confidence=None,
                candidate_widths=widths,
                cost_model=self.cost_model,
                batch_size=batch_size,
                block_size=self.block_size,
                max_verify_tokens=self.config.max_verify_tokens,
                min_batch_size=self.config.min_batch_size,
                per_pos_survival=self._ema_survival,
                current_width=prev_width,
                switch_hysteresis=self.config.switch_hysteresis,
            )
            if confidence is not None:
                self.stage_confidence_async(confidence)

        self._last_width_by_bs[batch_size] = plan.width
        self._record_step(batch_size=batch_size, width=plan.width)
        return plan

    def _record_step(self, *, batch_size: int, width: int) -> None:
        self.step_count += 1
        self.width_histogram[width] = self.width_histogram.get(width, 0) + 1
        self.total_baseline_tokens += batch_size * self.block_size
        self.total_actual_tokens += batch_size * width
        if (
            self._log_rank
            and self.config.log_interval > 0
            and self.step_count % self.config.log_interval == 0
        ):
            saved_pct = (
                100.0
                * (self.total_baseline_tokens - self.total_actual_tokens)
                / max(1, self.total_baseline_tokens)
            )
            avg_k = sum(k * c for k, c in self.width_histogram.items()) / max(
                1, self.step_count
            )
            logger.info(
                "DFLASH adaptive verify: steps=%d bs=%d last_K=%d avg_K=%.2f "
                "saved_verify_tokens=%.1f%% hist=%s ema_survival=%s",
                self.step_count,
                batch_size,
                width,
                avg_k,
                saved_pct,
                dict(sorted(self.width_histogram.items())),
                "[" + ", ".join(f"{v:.3f}" for v in self._ema_survival) + "]",
            )

    def telemetry_summary(self) -> Dict[str, object]:
        saved_pct = (
            100.0
            * (self.total_baseline_tokens - self.total_actual_tokens)
            / max(1, self.total_baseline_tokens)
        )
        avg_k = sum(k * c for k, c in self.width_histogram.items()) / max(
            1, self.step_count
        )
        return {
            "step_count": self.step_count,
            "avg_verify_width": round(avg_k, 3),
            "width_histogram": dict(sorted(self.width_histogram.items())),
            "total_baseline_verify_tokens": self.total_baseline_tokens,
            "total_actual_verify_tokens": self.total_actual_tokens,
            "verify_token_savings_pct": round(saved_pct, 2),
            "ema_survival": [round(v, 4) for v in self._ema_survival],
        }
