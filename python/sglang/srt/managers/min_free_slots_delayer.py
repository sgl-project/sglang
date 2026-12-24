from typing import Optional


def resolve_min_free_slots(
    user_value: Optional[int],
    admission_cap: int,
    is_dflash_family: bool = False,
) -> Optional[int]:
    """Resolve the min-free-slots threshold (None = disabled).

    An explicit user value always wins, but one <= 1 or at or above
    admission_cap disables the delay. When unset, DFlash workloads fall back to
    the legacy formula over admission_cap, preserving the always-on behavior
    and disabled when the cap is < 8; other workloads stay disabled.
    """
    limit = max(0, int(admission_cap))
    if user_value is not None:
        # A threshold at or above the cap is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        return user_value if 1 < user_value < limit else None
    if is_dflash_family and limit >= 8:
        return min(4, max(2, (limit + 5) // 6))
    return None


# Scheduling rounds a prefill whose waiting requests all fit in the free slots
# is held, so that requests arriving under sustained load still coalesce, before
# it is admitted anyway. Rounds rather than wall time keep TP ranks in agreement.
MAX_FITTING_HOLD_ROUNDS = 8


class MinFreeSlotsDelayer:
    """Delay fresh prefill admissions until at least ``min_free_slots`` running-
    request slots free up, batching them into one admission instead of one at a
    time. Useful when each admission is expensive (e.g. DFlash's draft prefill).
    When every waiting request already fits in the free slots, the prefill is
    held for at most ``MAX_FITTING_HOLD_ROUNDS`` rounds rather than until the
    running batch drains.

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(self, min_free_slots: int):
        self._min_free_slots = min_free_slots
        self._fitting_hold_rounds = 0

    def should_delay(
        self, *, running_bs: int, num_allocatable_reqs: int, num_waiting_reqs: int
    ) -> bool:
        if running_bs == 0 or num_allocatable_reqs >= self._min_free_slots:
            self._fitting_hold_rounds = 0
            return False
        if num_waiting_reqs > num_allocatable_reqs:
            self._fitting_hold_rounds = 0
            return True
        if self._fitting_hold_rounds < MAX_FITTING_HOLD_ROUNDS:
            self._fitting_hold_rounds += 1
            return True
        self._fitting_hold_rounds = 0
        return False
