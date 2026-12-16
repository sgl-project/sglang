"""Route new requests using the previous attention-DP step, keeping KV local."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:
    from sglang.srt.managers.load_snapshot import LoadSnapshot
    from sglang.srt.managers.scheduler_components.dp_attn import MLPSyncBatchInfo

# Step number, active rows and sum of committed sequence lengths per rank.
DecodeFrame = tuple[int, list[int], list[int]]


class DecodeFeedback:
    """Rank zero publishes all ranks' decode rows from one existing MLP sync."""

    def __init__(self):
        self.frame: DecodeFrame | None = None

    def observe(self, step: int | None, info: MLPSyncBatchInfo) -> None:
        # Empty votes do not launch a step. On extend, the same columns
        # describe prompt tokens and causal attention pairs, not decode rows.
        self.frame = None
        if (
            step is not None
            and not info.is_extend_in_batch
            and not info.any_health_check
            and not info.any_shutting_down
        ):
            self.frame = (step, info.global_num_tokens, info.global_attention_pairs)


class DecodeAdmission:
    """Reconcile the controller's reservations with scheduler intake.

    A load report can arrive between dispatching a request and the scheduler
    receiving it. Keep charging that request until a report accounts for it.
    """

    # Bound the age of decode feedback across long prefills or idle periods.
    MAX_FRAME_AGE_S = 0.25

    def __init__(self, size: int):
        self.loads: list[LoadSnapshot | None] = [None] * size
        self.sent = [0] * size
        self.sent_tokens = [0] * size
        self.counts = [0] * size
        self.contexts = [0] * size

    def update_budget(self, loads: Iterable[LoadSnapshot]) -> None:
        for load in loads:
            rank = load.dp_rank
            previous = self.loads[rank]
            if previous is None or load.timestamp > previous.timestamp:
                self.loads[rank] = load

        leader = self.loads[0]
        frame = leader.decode_frame if leader is not None else None
        if frame is not None and (
            len(frame[1]) != len(self.loads)
            or len(frame[2]) != len(self.loads)
            or not 0 <= time.time() - leader.timestamp < self.MAX_FRAME_AGE_S
        ):
            frame = None

        for rank, load in enumerate(self.loads):
            received, tokens = (0, 0)
            if load is not None and load.decode_received is not None:
                received, tokens = load.decode_received
            count = max(0, self.sent[rank] - received)
            context = max(0, self.sent_tokens[rank] - tokens)
            if load is not None:
                count += load.num_waiting_reqs
                context += max(0, load.num_total_tokens - load.num_used_tokens)
            if frame is not None:
                count += frame[1][rank]
                context += frame[2][rank]
            elif load is not None:
                # No fresh, coherent decode step. Balance the latest reported
                # counts and use only pending prompt lengths to break ties.
                count += load.num_running_reqs
            self.counts[rank] = count
            self.contexts[rank] = context

    def dispatch(self, ranks: Sequence[int], tokens: int) -> int:
        rank = min(ranks, key=lambda i: (self.counts[i], self.contexts[i]))
        self.sent[rank] += 1
        self.sent_tokens[rank] += tokens
        self.counts[rank] += 1
        self.contexts[rank] += tokens
        return rank
