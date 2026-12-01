from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import EmbeddingBatchResult, GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors


@dataclass(frozen=True)
class EventLoopSteps:
    """The steps of shared scheduler code whose body depends on the event loop.
    The scheduler starts with the normal loop's; a loop that differs installs
    its own at entry."""

    # Launch a generation forward; the PP proxy tensors are None outside PP.
    run_generation: Callable[
        [ScheduleBatch, Optional[PPProxyTensors]], GenerationBatchResult
    ]
    run_embedding: Callable[[ScheduleBatch], EmbeddingBatchResult]
    # Process every launched result the loop has not processed, before a
    # retract pause takes the requests back.
    drain_before_retract: Callable[[], None]
    # How many launched results the loop has not processed; the argument skips
    # request-free batches.
    count_unprocessed_results: Callable[[bool], int]
