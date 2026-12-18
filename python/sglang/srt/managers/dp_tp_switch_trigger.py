"""State machine deciding when to switch between DP and TP decode views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

__all__ = ["DpTpSwitchConfig", "DpTpSwitchTrigger", "TO_TP", "TO_DP"]

TO_TP = "to_tp"
TO_DP = "to_dp"


@dataclass
class DpTpSwitchConfig:
    """Switch thresholds and dwell/cooldown controls."""

    max_live_seqs: int = 4
    exit_live_seqs: int = 8
    enter_steps: int = 8
    exit_steps: int = 4
    cooldown_steps: int = 32
    # Back off repeated guard-triggered exits under a steady request stream.
    guard_long_residency_steps: int = 128
    guard_backoff_max_steps: int = 256

    def __post_init__(self):
        if self.max_live_seqs < 0 or self.exit_live_seqs < 0:
            raise ValueError("live sequence thresholds must be non-negative")
        if self.exit_live_seqs <= self.max_live_seqs:
            raise ValueError(
                "exit_live_seqs must exceed max_live_seqs for hysteresis, "
                f"got exit={self.exit_live_seqs} max={self.max_live_seqs}"
            )
        if self.enter_steps < 1 or self.exit_steps < 1 or self.cooldown_steps < 0:
            raise ValueError("step counts are invalid")
        if self.guard_long_residency_steps < 1:
            raise ValueError("guard_long_residency_steps must be >= 1")
        if self.guard_backoff_max_steps < self.enter_steps:
            raise ValueError("guard_backoff_max_steps must be >= enter_steps")


class DpTpSwitchTrigger:
    """Pure state machine; ``in_tp`` tracks the active decode view."""

    def __init__(self, config: Optional[DpTpSwitchConfig] = None):
        self.cfg = config or DpTpSwitchConfig()
        self.in_tp = False
        self._enter_run = 0
        self._exit_run = 0
        self._cooldown = 0
        self._tp_iters = 0
        self._guard_enter_steps = self.cfg.enter_steps

    def on_tp_iteration(self) -> None:
        """Account one scheduler iteration while the TP view is active."""
        if self.in_tp:
            self._tp_iters += 1

    def cancel_pending_enter(self) -> None:
        """Roll back a TO_TP decision when fresh snapshot verification fails."""
        self.in_tp = False
        self._enter_run = 0
        self._exit_run = 0
        self._tp_iters = 0
        self._cooldown = 0

    def on_guard_exit(self) -> None:
        """Record a guard-triggered TP -> DP exit and back off re-entry."""
        if self.in_tp:
            if self._tp_iters >= self.cfg.guard_long_residency_steps:
                self._guard_enter_steps = self.cfg.enter_steps
            else:
                cur = max(self._guard_enter_steps, self.cfg.enter_steps)
                self._guard_enter_steps = min(
                    self.cfg.guard_backoff_max_steps,
                    max(self.cfg.enter_steps, cur * 4),
                )
            self._cooldown = max(self._cooldown, self.cfg.cooldown_steps)
        self.in_tp = False
        self._enter_run = 0
        self._exit_run = 0
        self._tp_iters = 0

    def observe(self, live_seqs: int, had_prefill: bool = False) -> Optional[str]:
        """Observe one step and return TO_TP, TO_DP, or None."""
        if self._cooldown > 0:
            self._cooldown -= 1
            return None

        if not self.in_tp:
            if (not had_prefill) and 0 < live_seqs <= self.cfg.max_live_seqs:
                self._enter_run += 1
            else:
                self._enter_run = 0
            if self._enter_run >= max(
                self.cfg.enter_steps, self._guard_enter_steps
            ):
                self.in_tp = True
                self._enter_run = 0
                self._exit_run = 0
                self._tp_iters = 0
                self._cooldown = self.cfg.cooldown_steps
                return TO_TP
            return None

        if live_seqs > self.cfg.exit_live_seqs or had_prefill:
            self._exit_run += 1
        else:
            self._exit_run = 0
        if self._exit_run >= self.cfg.exit_steps:
            self.in_tp = False
            self._enter_run = 0
            self._exit_run = 0
            self._tp_iters = 0
            self._cooldown = self.cfg.cooldown_steps
            return TO_DP
        return None
