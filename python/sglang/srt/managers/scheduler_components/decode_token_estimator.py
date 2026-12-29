"""Per-request future decode token estimation for prefill admission."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.environ import envs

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


class DecodeTokenEstimator(msgspec.Struct, frozen=True):
    new_token_ratio: float

    def admitted_decode(self, req: Req) -> int:
        slots = _fixed_decode_slots(req)
        return clipped_remaining_decode(req) if slots is None else slots

    def running_decode(self, req: Req) -> float:
        slots = _fixed_decode_slots(req)
        if slots is not None:
            return slots
        ratio = 1.0 if req.sampling_params.ignore_eos else self.new_token_ratio
        return clipped_remaining_decode(req) * ratio
