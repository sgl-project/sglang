from typing import Optional


def resolve_min_free_slots(
    user_value: Optional[int],
    max_running_requests: int,
    is_dflash_family: bool = False,
    admission_cap: Optional[int] = None,
) -> Optional[int]:
    """Resolve the min-free-slots threshold (None = disabled).

    An explicit user value always wins, capped by max_running_requests
    (<= 1 disables). When unset, DFlash workloads fall back to the legacy
    formula over the smaller of max_running_requests and admission_cap
    (--pp-max-micro-batch-size), preserving the always-on behavior and
    disabled when that limit is < 8; other workloads stay disabled.
    """
    max_running_requests = max(0, int(max_running_requests))
    if user_value is not None:
        threshold = min(user_value, max_running_requests)
        return threshold if threshold > 1 else None
    limit = max_running_requests
    if admission_cap is not None:
        # A threshold at or above the admission cap is never met while a
        # request runs, so every admission would wait for the batch to drain.
        limit = min(limit, max(0, int(admission_cap)))
    if is_dflash_family and limit >= 8:
        return min(4, max(2, (limit + 5) // 6))
    return None


class MinFreeSlotsDelayer:
    """Delay fresh prefill admissions until at least ``min_free_slots`` running-
    request slots free up, batching them into one admission instead of one at a
    time. Useful when each admission is expensive (e.g. DFlash's draft prefill).

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(self, min_free_slots: int, *, bound_fitting_wait: bool = False):
        self._min_free_slots = min_free_slots
        self._bound_fitting_wait = bound_fitting_wait
        self.reset()

    # Speculative replacement prefills are still coalesced. Count attempts
    # instead of wall time so that TP peers make the same admission decision.
    _MAX_FITTING_WAIT_ROUNDS = 32

    def reset(self) -> None:
        self._fitting_wait_rounds = 0

    def should_delay(
        self, *, running_bs: int, num_allocatable_reqs: int, num_waiting_reqs: int = 0
    ) -> bool:
        delay = running_bs > 0 and num_allocatable_reqs < self._min_free_slots
        if not self._bound_fitting_wait:
            return delay
        if not delay or not 0 < num_waiting_reqs <= num_allocatable_reqs:
            self.reset()
            return delay
        if self._fitting_wait_rounds >= self._MAX_FITTING_WAIT_ROUNDS:
            # If KV capacity prevents admission this round, keep trying without
            # starting another coalescing window for the same waiting work.
            return False
        self._fitting_wait_rounds += 1
        return True
