"""Single-level and two-level prefill/decode interval gating for the scheduler."""

from __future__ import annotations

from enum import Enum
from typing import Optional


class PrefillGateMode(Enum):
    """Prefill admission mode selected for the current scheduling pass."""

    DEFER = "defer"
    CHUNK_ONLY = "chunk_only"
    ADMIT = "admit"


class PrefillDecodeIntervalController:
    """Track decode-step countdowns between prefill batches.

    When ``min_interval`` is ``None``, behaves as the single-level interval:
    every scheduled extend/mixed batch arms ``full_remaining = full_interval``,
    and prefill is deferred until it reaches zero.

    When ``min_interval`` is set (non-DP, non-coalesce), two clocks run:
    - ``short_remaining`` is armed to ``min_interval`` on any extend/mixed batch
      and protects decode steps between chunks of a continuing chunked request.
    - ``full_remaining`` is armed to ``full_interval`` only when a prefill batch
      actually admits new waiting-queue request(s), so continuation chunks never
      starve waiting requests by resetting the outer interval.
    """

    def __init__(
        self,
        *,
        full_interval: int,
        min_interval: Optional[int] = None,
        min_bs: int = 0,
    ) -> None:
        if full_interval < 0:
            raise ValueError(f"full_interval must be non-negative, got {full_interval}")
        if min_bs < 0:
            raise ValueError(f"min_bs must be non-negative, got {min_bs}")
        if min_interval is not None:
            if min_interval < 0:
                raise ValueError(
                    f"min_interval must be non-negative, got {min_interval}"
                )
            if full_interval == 0:
                raise ValueError("min_interval requires full_interval > 0")
            if min_interval > full_interval:
                raise ValueError(
                    f"min_interval ({min_interval}) must not exceed "
                    f"full_interval ({full_interval})"
                )
        self.full_interval = full_interval
        self.min_interval = min_interval
        self.min_bs = min_bs
        self.short_remaining = 0
        self.full_remaining = 0

    @property
    def is_two_level(self) -> bool:
        return self.min_interval is not None and self.full_interval > 0

    def disable(self) -> None:
        self.full_interval = 0
        self.min_interval = None
        self.short_remaining = 0
        self.full_remaining = 0

    def select_gate(
        self,
        *,
        running_bs: int,
        nothing_decodes: bool,
        has_continuing_chunk: bool,
        require_mlp_sync: bool = False,
    ) -> PrefillGateMode:
        if self.full_interval == 0:
            return PrefillGateMode.ADMIT

        if not self.is_two_level:
            if self.full_remaining == 0:
                return PrefillGateMode.ADMIT
            if running_bs < self.min_bs or (nothing_decodes and not require_mlp_sync):
                self.full_remaining = 0
                return PrefillGateMode.ADMIT
            self.full_remaining -= 1
            return PrefillGateMode.DEFER

        # Two-level mode (non-DP, single-PP, non-coalesce): select_gate only clears
        # on idle/small-batch; countdowns advance strictly on observed decode steps.
        if running_bs < self.min_bs or nothing_decodes:
            self.short_remaining = 0
            self.full_remaining = 0
            return PrefillGateMode.ADMIT

        if has_continuing_chunk and self.short_remaining > 0:
            return PrefillGateMode.DEFER

        if self.full_remaining == 0:
            return PrefillGateMode.ADMIT

        if has_continuing_chunk:
            return PrefillGateMode.CHUNK_ONLY

        return PrefillGateMode.DEFER

    def observe_batch(
        self,
        *,
        has_batch: bool,
        is_extend: bool,
        admitted_new: bool,
    ) -> None:
        """Update countdowns from the batch actually scheduled for this step."""
        if not has_batch or self.full_interval == 0:
            return
        if not self.is_two_level:
            if is_extend:
                self.full_remaining = self.full_interval
            return
        assert self.min_interval is not None
        if is_extend:
            self.short_remaining = self.min_interval
            if admitted_new:
                self.full_remaining = self.full_interval
        else:
            if self.short_remaining > 0:
                self.short_remaining -= 1
            if self.full_remaining > 0:
                self.full_remaining -= 1
