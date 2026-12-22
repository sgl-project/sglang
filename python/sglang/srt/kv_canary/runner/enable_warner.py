from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class CanaryEnableWarner:
    def __init__(self, *, verify_capacity: int) -> None:
        self._verify_capacity = verify_capacity
        self._overflow_count_total: int = 0

    @property
    def overflow_count(self) -> int:
        return self._overflow_count_total

    def tick(self, previous_enable: int | None) -> None:
        if previous_enable == -1:
            logger.error(
                "kv-canary: malformed request indices or lengths, skipped verification and label writes"
            )
        elif previous_enable == 0:
            self._overflow_count_total += 1
            logger.warning(
                "kv-canary: per-forward verify skipped this step due to overflow "
                "(total=%d, capacity=%d); check ServerArgs / pool sizing",
                self._overflow_count_total,
                self._verify_capacity,
            )
