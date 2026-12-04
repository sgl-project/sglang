"""Launched steps whose results are not processed yet, in launch order.

Each event loop decides when it processes an in-flight step.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Deque, Iterator, Union

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import EmbeddingBatchResult, GenerationBatchResult


@dataclass(frozen=True, slots=True)
class InflightStep:
    step: ScheduleBatch
    result: Union[GenerationBatchResult, EmbeddingBatchResult]


class InflightSteps:
    def __init__(self):
        self._records: Deque[InflightStep] = deque()

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[InflightStep]:
        return iter(self._records)

    def push(self, record: InflightStep) -> None:
        self._records.append(record)

    def popleft(self) -> InflightStep:
        return self._records.popleft()

    def oldest(self) -> InflightStep:
        return self._records[0]
