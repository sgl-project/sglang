"""Per-request future decode token estimation for prefill admission."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

# Caps the admission-time decode estimate without altering stop conditions.
_CLIP_MAX_NEW_TOKENS = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()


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
    def from_config(cls) -> DecodeTokenEstimator:
        init_ratio = min(
            envs.SGLANG_INIT_NEW_TOKEN_RATIO.get()
            * get_schedule().schedule_conservativeness,
            1.0,
        )
        min_ratio = min(
            init_ratio * envs.SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR.get(),
            1.0,
        )
        decay_steps = envs.SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS.get()
        if decay_steps <= 0:
            raise ValueError("SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS must be positive")
        decay = (init_ratio - min_ratio) / decay_steps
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

    def on_decode_step(self) -> None:
        self.new_token_ratio = max(self.new_token_ratio - self.decay, self.min_ratio)

    def on_idle(self) -> None:
        self.new_token_ratio = self.init_ratio

    def on_retract(self, kept_reqs: Sequence[Req]) -> None:
        total_decoded_tokens = sum(len(r.output_ids) for r in kept_reqs)
        total_max_new_tokens = sum(r.sampling_params.max_new_tokens for r in kept_reqs)

        new_estimate_ratio = (
            total_decoded_tokens
            + envs.SGLANG_RETRACT_DECODE_STEPS.get() * len(kept_reqs)
        ) / (total_max_new_tokens + 1)  # avoid zero division
        self.new_token_ratio = min(1.0, new_estimate_ratio)

    def admitted_decode(self, req: Req) -> int:
        slots = _fixed_decode_slots(req)
        return clipped_remaining_decode(req) if slots is None else slots

    def running_decode(self, req: Req) -> float:
        slots = _fixed_decode_slots(req)
        if slots is not None:
            return slots
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return clipped_remaining_decode(req) * ratio
