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
    batch: ScheduleBatch
    result: Union[GenerationBatchResult, EmbeddingBatchResult]


class InflightSteps:
    def __init__(self):
        self._steps: Deque[InflightStep] = deque()

    def __len__(self) -> int:
        return len(self._steps)

    def __iter__(self) -> Iterator[InflightStep]:
        return iter(self._steps)

    def push(self, step: InflightStep) -> None:
        self._steps.append(step)

    def popleft(self) -> InflightStep:
        return self._steps.popleft()

    def oldest(self) -> InflightStep:
        return self._steps[0]
