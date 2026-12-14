from typing import Optional


def resolve_min_free_slots(
    user_value: Optional[int],
    max_running_requests: int,
    is_dflash_family: bool = False,
    admission_cap: Optional[int] = None,
) -> Optional[int]:
    """Resolve the min-free-slots threshold (None = disabled).

    The limit is the smaller of max_running_requests (the running-request
    cap) and admission_cap (--pp-max-micro-batch-size). An explicit user value
    always wins, but one <= 1 or at or above the limit disables the delay.
    When unset, DFlash workloads fall back to the legacy formula over the
    limit, preserving the always-on behavior and disabled when the limit is
    < 8; other workloads stay disabled.
    """
    limit = max(0, int(max_running_requests))
    if admission_cap is not None:
        limit = min(limit, max(0, int(admission_cap)))
    if user_value is not None:
        # A threshold at or above the limit is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        return user_value if 1 < user_value < limit else None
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

    def __init__(self, min_free_slots: int):
        self._min_free_slots = min_free_slots

    def should_delay(self, *, running_bs: int, num_allocatable_reqs: int) -> bool:
        return running_bs > 0 and num_allocatable_reqs < self._min_free_slots
