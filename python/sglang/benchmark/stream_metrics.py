"""Token accounting for streaming benchmarks.

A TokenCurve holds one request's cumulative completion tokens at each chunk
(the server may coalesce chunks); counts between chunks are interpolated, so
chunk delivery order within a step cannot skew a window.

A batch's steady-state window runs from the last first token to the first finish.
"""

from array import array
from bisect import bisect_right
from typing import List, Optional, Sequence, Tuple

import msgspec


class SteadyStateWindow(msgspec.Struct, frozen=True):
    """Full-batch decode window: every request started, none finished yet."""

    start: float
    end: float
    output_tokens: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def output_throughput(self) -> float:
        return self.output_tokens / self.duration


def validate_finish_reason(finish_reason: dict, *, ignore_eos: bool) -> None:
    """Raise on any finish reason the benchmark must not silently accept."""
    finish_type = finish_reason["type"]
    if finish_type == "length":
        return
    if finish_type == "stop":
        # The scheduler's NaN detector reports as a "stop" match; never accept it.
        if finish_reason["matched"] == "NaN happened":
            raise RuntimeError(f"Request hit NaN logits: {finish_reason}.")
        if not ignore_eos:
            return
        raise RuntimeError(
            f"Request stopped early despite ignore_eos=True: {finish_reason}."
        )
    raise RuntimeError(f"Unexpected finish reason: {finish_reason}.")


class TokenCurve:
    """Cumulative completion tokens of one request, as its chunks arrived."""

    def __init__(self) -> None:
        self.times = array("d")
        self.tokens = array("q")
        self.first_token_time: Optional[float] = None
        self.finish_time: Optional[float] = None
        self.finish_type: Optional[str] = None

    def record(
        self, *, now: float, completion_tokens: int, finish_type: Optional[str] = None
    ) -> None:
        self.times.append(now)
        self.tokens.append(completion_tokens)
        if self.first_token_time is None and completion_tokens > 0:
            self.first_token_time = now
        if finish_type is not None and self.finish_type is None:
            self.finish_type = finish_type
            self.finish_time = now

    @property
    def completion_tokens(self) -> int:
        return self.tokens[-1] if self.tokens else 0

    def tokens_at(self, time: float) -> float:
        """Tokens at `time`, interpolated between the chunks around it."""
        after = bisect_right(self.times, time)
        if after == 0:
            return 0.0
        t_before, c_before = self.times[after - 1], self.tokens[after - 1]
        if after == len(self.times):
            return float(c_before)
        t_after, c_after = self.times[after], self.tokens[after]
        return c_before + (c_after - c_before) * (time - t_before) / (
            t_after - t_before
        )


def total_tokens_at(curves: Sequence[TokenCurve], time: float) -> float:
    return sum(curve.tokens_at(time) for curve in curves)


def full_batch_span(curves: Sequence[TokenCurve]) -> Optional[Tuple[float, float]]:
    """(last first token, first finish); None unless every request started
    before any finished."""
    starts = [curve.first_token_time for curve in curves]
    ends = [curve.finish_time for curve in curves if curve.finish_time is not None]
    if not ends or any(start is None for start in starts):
        return None
    start, end = max(starts), min(ends)
    if end <= start:
        return None
    return start, end


class BatchStreamRecorder:
    """Tracks per-request progress of one batched streaming /generate call."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.curves = [TokenCurve() for _ in range(batch_size)]

    def record_chunk(
        self,
        *,
        index: int,
        completion_tokens: int,
        finish_type: Optional[str],
        now: float,
    ) -> None:
        self.curves[index].record(
            now=now, completion_tokens=completion_tokens, finish_type=finish_type
        )

    def missing_indices(self) -> List[int]:
        return [
            i for i, curve in enumerate(self.curves) if curve.first_token_time is None
        ]

    @property
    def all_started_time(self) -> Optional[float]:
        """When the last request produced its first token; None before then."""
        starts = [curve.first_token_time for curve in self.curves]
        if any(start is None for start in starts):
            return None
        return max(starts)

    @property
    def total_output_tokens(self) -> int:
        return sum(curve.completion_tokens for curve in self.curves)

    @property
    def num_early_stopped(self) -> int:
        return sum(1 for curve in self.curves if curve.finish_type == "stop")

    @property
    def tokens_before_all_started(self) -> Optional[float]:
        """Batch tokens at the last request's first token; None before then."""
        all_started_time = self.all_started_time
        if all_started_time is None:
            return None
        return total_tokens_at(self.curves, all_started_time)

    def steady_state_window(self) -> Optional[SteadyStateWindow]:
        """None when the batch never decoded at full size for a nonzero span."""
        span = full_batch_span(self.curves)
        if span is None:
            return None
        start, end = span
        output_tokens = total_tokens_at(self.curves, end) - total_tokens_at(
            self.curves, start
        )
        if output_tokens <= 0:
            return None
        return SteadyStateWindow(start=start, end=end, output_tokens=output_tokens)
