"""Per-request future decode token estimation for prefill admission."""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, Dict, Optional, Sequence

import msgspec

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats

logger = logging.getLogger(__name__)

# Caps the admission-time decode estimate without altering stop conditions.
_CLIP_MAX_NEW_TOKENS = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()

# Tuned across multi-turn agent, decode-heavy, SWA, and hybrid-SSM workloads.
_SURVIVAL_BUCKET = 64
_SURVIVAL_GAMMA = 0.96
_SURVIVAL_PRIOR_REM = 1024.0
_KAPPA_INIT = 0.6
_KAPPA_MAX = 1.0
_POST_RETRACT_FLOOR = 0.08
_TARGET_RETRACT_FRAC = 0.01
_UTIL_LO = 0.93
_UTIL_HI = 0.985
_EWMA_DECAY = 0.999


def clipped_remaining_decode(req: Req) -> int:
    remaining = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
    return min(remaining, _CLIP_MAX_NEW_TOKENS)


def _fixed_decode_slots(req: Req) -> int | None:
    group = req.beam_group
    return None if group is None else group.decode_slot_budget()


class DecodeTokenEstimator(msgspec.Struct, kw_only=True):
    init_ratio: float
    min_ratio: float
    decay: float
    new_token_ratio: float

    @classmethod
    def from_config(cls) -> DecodeTokenEstimator | AdaptiveDecodeTokenEstimator:
        if envs.SGLANG_ENABLE_ADAPTIVE_DECODE_ESTIMATOR.get():
            return AdaptiveDecodeTokenEstimator()
        init_ratio = min(
            envs.SGLANG_INIT_NEW_TOKEN_RATIO.get()
            * get_schedule().schedule_conservativeness,
            1.0,
        )
        min_ratio = min(
            init_ratio * envs.SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR.get(),
            1.0,
        )
        decay = (init_ratio - min_ratio) / envs.SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS.get()
        return cls(
            init_ratio=init_ratio,
            min_ratio=min_ratio,
            decay=decay,
            new_token_ratio=init_ratio,
        )

    @classmethod
    def fixed(cls, ratio: float) -> DecodeTokenEstimator:
        return cls(
            init_ratio=ratio,
            min_ratio=ratio,
            decay=0.0,
            new_token_ratio=ratio,
        )

    def on_decode_step(
        self,
        *,
        pool_stats: Optional[PoolStats] = None,
        blocked_by_kv: bool = False,
        running_reqs: Sequence[Req] = (),
    ) -> None:
        self.new_token_ratio = max(self.new_token_ratio - self.decay, self.min_ratio)

    def on_idle(self) -> None:
        self.new_token_ratio = self.init_ratio

    def on_retract(
        self,
        kept_reqs: Sequence[Req],
        *,
        retracted_reqs: Sequence[Req] = (),
        pool_kind: str = "full",
    ) -> None:
        total_decoded_tokens = sum(len(r.output_ids) for r in kept_reqs)
        total_clipped_max_new = sum(
            min(r.sampling_params.max_new_tokens, _CLIP_MAX_NEW_TOKENS)
            for r in kept_reqs
        )

        new_estimate_ratio = (
            total_decoded_tokens
            + envs.SGLANG_RETRACT_DECODE_STEPS.get() * len(kept_reqs)
        ) / (total_clipped_max_new + 1)  # avoid zero division
        self.new_token_ratio = min(
            1.0, max(self.new_token_ratio, self.min_ratio, new_estimate_ratio)
        )

    def on_finish(self, req: Req) -> None:
        pass

    def admitted_decode(self, req: Req) -> int:
        slots = _fixed_decode_slots(req)
        return clipped_remaining_decode(req) if slots is None else slots

    def running_decode(self, req: Req) -> float:
        slots = _fixed_decode_slots(req)
        if slots is not None:
            return slots
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return clipped_remaining_decode(req) * ratio

    def admitted_swa_decode(self, req: Req) -> int:
        return self.admitted_decode(req)

    def running_swa_decode(self, req: Req) -> float:
        return self.running_decode(req)


class _SurvivalModel(msgspec.Struct, kw_only=True):
    weights: Dict[int, float] = msgspec.field(default_factory=dict)
    total_weight: float = 0.0
    finished_count: int = 0
    max_obs: int = 0
    running_max_elapsed: int = 0
    ema_fast: float = _SURVIVAL_PRIOR_REM
    ema_slow: float = _SURVIVAL_PRIOR_REM
    _cache: Dict[int, float] = msgspec.field(default_factory=dict)
    _dirty: bool = True

    def observe_finish(self, length: int) -> None:
        if length <= 0:
            return
        self.finished_count += 1
        if self.finished_count == 1:
            self.ema_fast = float(length)
            self.ema_slow = float(length)
        else:
            self.ema_fast = 0.25 * float(length) + 0.75 * self.ema_fast
            self.ema_slow = 0.05 * float(length) + 0.95 * self.ema_slow

        # Flush stale history on abrupt regime shift (>2.2x up or <0.45x down).
        decay = _SURVIVAL_GAMMA
        if self.finished_count >= 12 and (
            self.ema_fast > 2.2 * max(self.ema_slow, 1.0)
            or self.ema_fast < 0.45 * max(self.ema_slow, 1.0)
        ):
            decay = 0.15
            self.ema_slow = self.ema_fast
            self.max_obs = length

        new_weights: Dict[int, float] = {}
        tot = 0.0
        for blk_id, w in self.weights.items():
            nw = w * decay
            if nw >= 1e-3:
                new_weights[blk_id] = nw
                tot += nw
        blk = length // _SURVIVAL_BUCKET
        new_weights[blk] = new_weights.get(blk, 0.0) + 1.0
        tot += 1.0
        self.weights = new_weights
        self.total_weight = tot
        if length > self.max_obs:
            self.max_obs = length
        self._dirty = True

    def predict(self, elapsed: int, max_new: int) -> float:
        rem_cap = max(max_new - elapsed, 0)
        if rem_cap == 0:
            return 0.0

        if self._dirty:
            self._cache.clear()
            self._dirty = False

        if self.finished_count < 6 or self.total_weight < 3.0:
            est_total = max(
                _SURVIVAL_PRIOR_REM, self.running_max_elapsed * 1.4, elapsed + 512.0
            )
            return min(float(rem_cap), max(64.0, est_total - elapsed))

        blk = elapsed // _SURVIVAL_BUCKET
        cached = self._cache.get(blk)
        if cached is not None:
            return min(cached, float(rem_cap))

        num = 0.0
        den = 0.0
        half = 0.5 * _SURVIVAL_BUCKET
        for blk_id, w in self.weights.items():
            center = blk_id * _SURVIVAL_BUCKET + half
            if center > elapsed:
                num += w * (center - elapsed)
                den += w

        if den < 0.5:
            max_seen = max(self.max_obs, self.running_max_elapsed)
            est = max(
                128.0, min(float(_CLIP_MAX_NEW_TOKENS), max_seen - elapsed + 256.0)
            )
        else:
            est = max(32.0, num / den)

        self._cache[blk] = est
        return min(est, float(rem_cap))


class _RetractBudgetController(msgspec.Struct, kw_only=True):
    kappa: float = _KAPPA_INIT
    ewma_work_tokens: float = 20000.0
    ewma_retr_tokens: float = 0.0
    hist: deque[float] = msgspec.field(default_factory=lambda: deque(maxlen=600))
    blocked_steps: int = 0
    since_eval: int = 0
    retract_cooldown: int = 0
    step_cooldown: int = 0
    steps_since_retract: int = 10000
    retract_events: int = 0

    @property
    def retract_frac(self) -> float:
        return self.ewma_retr_tokens / max(self.ewma_work_tokens, 1.0)

    def add_work_tokens(self, tokens: int) -> None:
        if tokens > 0:
            self.ewma_work_tokens += float(tokens)

    def on_step(
        self,
        *,
        util: float,
        blocked_by_kv: bool,
        num_running: int,
        warmed_up: bool,
        ema_osl: float,
    ) -> None:
        self.ewma_work_tokens = _EWMA_DECAY * self.ewma_work_tokens + float(
            max(num_running, 0)
        )
        self.ewma_retr_tokens *= _EWMA_DECAY
        self.steps_since_retract += 1
        self.hist.append(util)
        if blocked_by_kv:
            self.blocked_steps += 1
        self.since_eval += 1
        if self.retract_cooldown > 0:
            self.retract_cooldown -= 1
        if self.step_cooldown > 0:
            self.step_cooldown -= 1
            return

        horizon = max(80, min(400, int(0.35 * ema_osl)))
        eval_every = max(30, horizon // 4)
        if self.since_eval < eval_every or len(self.hist) < min(horizon, 50):
            return
        self.since_eval = 0

        recent = list(self.hist)[-horizon:]
        u_peak = max(recent)
        rf = self.retract_frac
        quiet_after_retract = self.steps_since_retract >= horizon

        if (
            u_peak > _UTIL_HI
            and rf > 0.5 * _TARGET_RETRACT_FRAC
            and not quiet_after_retract
        ):
            self.kappa = min(_KAPPA_MAX, self.kappa + 0.02)
            self.step_cooldown = eval_every
        elif (
            warmed_up
            and self.blocked_steps >= max(5, eval_every // 4)
            and u_peak < _UTIL_LO
            and (rf < 0.7 * _TARGET_RETRACT_FRAC or quiet_after_retract)
        ):
            floor = _POST_RETRACT_FLOOR if self.retract_events > 0 else 0.0
            self.kappa = max(floor, self.kappa * 0.90 - 0.01)
            self.step_cooldown = eval_every // 2

        self.blocked_steps = 0

    def on_retract(self, victim_tokens: int) -> None:
        self.retract_events += 1
        self.steps_since_retract = 0
        # Cap single-event impulse so one long-context victim cannot lock EWMA.
        capped_vic = min(
            float(victim_tokens), 0.25 * max(self.ewma_work_tokens, 1000.0)
        )
        self.ewma_retr_tokens += capped_vic
        if self.retract_cooldown > 0:
            return

        rf = self.retract_frac
        if rf > _TARGET_RETRACT_FRAC:
            excess = min(2.0, rf / max(_TARGET_RETRACT_FRAC, 1e-4))
            delta = min(0.10, 0.03 * excess)
            self.kappa = min(_KAPPA_MAX, max(self.kappa + delta, _POST_RETRACT_FLOOR))
        else:
            self.kappa = min(_KAPPA_MAX, self.kappa + 0.015)

        self.retract_cooldown = 40
        self.step_cooldown = 40
        self.blocked_steps = 0
        self.since_eval = 0


class AdaptiveDecodeTokenEstimator(msgspec.Struct, kw_only=True):
    """Opt-in adaptive decode-token estimator using unified `kappa * E[Y-o | Y>o]`
    for admitted and running requests with independent FULL and SWA controllers."""

    survival: _SurvivalModel = msgspec.field(default_factory=_SurvivalModel)
    ctrl_full: _RetractBudgetController = msgspec.field(
        default_factory=_RetractBudgetController
    )
    ctrl_swa: _RetractBudgetController = msgspec.field(
        default_factory=_RetractBudgetController
    )
    step_count: int = 0
    has_split_swa: bool = False

    def __post_init__(self) -> None:
        logger.info("Enabled AdaptiveDecodeTokenEstimator for prefill admission.")

    @property
    def new_token_ratio(self) -> float:
        return self.ctrl_full.kappa

    def _estimate(self, req: Req, kappa: float) -> float:
        slots = _fixed_decode_slots(req)
        if slots is not None:
            return float(slots)
        if req.sampling_params.ignore_eos:
            return float(clipped_remaining_decode(req))
        return (
            self.survival.predict(
                len(req.output_ids), req.sampling_params.max_new_tokens
            )
            * kappa
        )

    def admitted_decode(self, req: Req) -> int:
        return int(round(self._estimate(req, self.ctrl_full.kappa)))

    def running_decode(self, req: Req) -> float:
        return self._estimate(req, self.ctrl_full.kappa)

    def admitted_swa_decode(self, req: Req) -> int:
        kappa = self.ctrl_swa.kappa if self.has_split_swa else self.ctrl_full.kappa
        return int(round(self._estimate(req, kappa)))

    def running_swa_decode(self, req: Req) -> float:
        kappa = self.ctrl_swa.kappa if self.has_split_swa else self.ctrl_full.kappa
        return self._estimate(req, kappa)

    def on_decode_step(
        self,
        *,
        pool_stats: Optional[PoolStats] = None,
        blocked_by_kv: bool = False,
        running_reqs: Sequence[Req] = (),
    ) -> None:
        self.step_count += 1
        self.survival.running_max_elapsed = max(
            (len(r.output_ids) for r in running_reqs), default=0
        )
        warmed = self.survival.finished_count >= 8 or (
            self.step_count >= 150
            and self.survival.running_max_elapsed >= 0.5 * _SURVIVAL_PRIOR_REM
        )
        ema_osl = self.survival.ema_fast
        n_run = len(running_reqs)

        if pool_stats is not None:
            if pool_stats.total_kv_bytes_usage is not None:
                full_u = float(pool_stats.total_kv_bytes_usage)
                swa_u = None
            else:
                full_u = float(pool_stats.full_token_usage)
                swa_u = (
                    max((float(w.token_usage) for w in pool_stats.windows), default=0.0)
                    if pool_stats.windows
                    else None
                )
        else:
            full_u = 0.0
            swa_u = None

        self.ctrl_full.on_step(
            util=full_u,
            blocked_by_kv=blocked_by_kv,
            num_running=n_run,
            warmed_up=warmed,
            ema_osl=ema_osl,
        )
        if swa_u is not None:
            self.has_split_swa = True
            self.ctrl_swa.on_step(
                util=swa_u,
                blocked_by_kv=blocked_by_kv,
                num_running=n_run,
                warmed_up=warmed,
                ema_osl=ema_osl,
            )

    def on_retract(
        self,
        kept_reqs: Sequence[Req],
        *,
        retracted_reqs: Sequence[Req] = (),
        pool_kind: str = "full",
    ) -> None:
        # Charge recomputable work (output + uncached prompt suffix).
        victim_tokens = sum(
            len(r.output_ids) + max(0, len(r.origin_input_ids) - r.cached_tokens)
            for r in retracted_reqs
        )
        if pool_kind == "swa" and self.has_split_swa:
            self.ctrl_swa.on_retract(victim_tokens)
        else:
            self.ctrl_full.on_retract(victim_tokens)

    def on_idle(self) -> None:
        # Preserve learned survival distribution and kappa across brief idle gaps.
        pass

    def on_finish(self, req: Req) -> None:
        if isinstance(req.finished_reason, FINISH_ABORT):
            return
        self.survival.observe_finish(len(req.output_ids))
        uncached_in = max(0, len(req.origin_input_ids) - req.cached_tokens)
        self.ctrl_full.add_work_tokens(uncached_in)
        if self.has_split_swa:
            self.ctrl_swa.add_work_tokens(uncached_in)
