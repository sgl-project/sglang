from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import EmbeddingBatchResult, GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors


@dataclass(frozen=True)
class EventLoopSteps:
    """Steps of shared scheduler code whose body depends on the event loop; the
    scheduler starts with the normal loop's and another loop installs its own."""

    # Launch a generation forward; the PP proxy tensors are None outside PP.
    run_generation: Callable[
        [ScheduleBatch, Optional[PPProxyTensors]], GenerationBatchResult
    ]
    run_embedding: Callable[[ScheduleBatch], EmbeddingBatchResult]
    # Process every unprocessed launched result before a retract pause.
    drain_before_retract: Callable[[], None]
    # Launched results not yet processed; the argument skips request-free batches.
    count_unprocessed_results: Callable[[bool], int]
