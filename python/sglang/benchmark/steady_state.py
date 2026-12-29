"""Steady-state window, metrics and report of ``server_traffic --steady-state-concurrency-ratio``."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import numpy as np

from sglang.benchmark.result_table import print_end, print_rows, print_title
from sglang.benchmark.traffic_metrics import retokenize_output_len

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from sglang.benchmark.datasets.common import DatasetRow
    from sglang.benchmark.traffic_requests import RequestFuncOutput


@dataclass(frozen=True)
class ConcurrencyWindow:
    start: float
    end: float
    duration: float
    concurrency_threshold: int
    peak_concurrency: int


@dataclass(frozen=True)
class SteadyStateMetrics:
    concurrency_ratio: float
    window_start: float
    window_end: float
    duration: float
    concurrency_threshold: int
    completed: int
    total_input: Optional[int]
    input_throughput: Optional[float]
    total_output: float
    total_output_retokenized: float
    output_throughput: float
    output_throughput_retokenized: float
    average_concurrency: float
    peak_concurrency: int
    peak_output_throughput: float


def find_steady_state_window(
    outputs: Sequence[RequestFuncOutput], concurrency_ratio: float
) -> ConcurrencyWindow:
    """Select the longest continuous interval above the concurrency threshold."""
    if not 0 < concurrency_ratio <= 1:
        raise ValueError("steady-state concurrency ratio must be in (0, 1]")

    successful = [output for output in outputs if output.success and output.latency > 0]
    if not successful:
        raise ValueError("no successful requests with positive latency")

    events = {}
    for output in successful:
        events[output.start_time] = events.get(output.start_time, 0) + 1
        end_time = output.start_time + output.latency
        events[end_time] = events.get(end_time, 0) - 1

    concurrency = 0
    intervals = []
    event_times = sorted(events)
    for index, event_time in enumerate(event_times[:-1]):
        concurrency += events[event_time]
        next_time = event_times[index + 1]
        if next_time > event_time:
            intervals.append((event_time, next_time, concurrency))

    peak_concurrency = max((item[2] for item in intervals), default=0)
    threshold = max(1, int(np.ceil(peak_concurrency * concurrency_ratio)))

    spans: List[Tuple[float, float]] = []
    span_start: Optional[float] = None
    span_end: Optional[float] = None
    for start, end, active_requests in intervals:
        if active_requests >= threshold:
            if span_start is None:
                span_start = start
            span_end = end
        elif span_start is not None and span_end is not None:
            spans.append((span_start, span_end))
            span_start = span_end = None
    if span_start is not None and span_end is not None:
        spans.append((span_start, span_end))

    if not spans:
        raise ValueError("no steady-state measurement window could be determined")

    # max() keeps the first span when durations tie, making selection deterministic.
    window_start, window_end = max(spans, key=lambda span: span[1] - span[0])
    return ConcurrencyWindow(
        start=window_start,
        end=window_end,
        duration=window_end - window_start,
        concurrency_threshold=threshold,
        peak_concurrency=peak_concurrency,
    )


def _count_chunks_in_window(
    output: RequestFuncOutput,
    window: ConcurrencyWindow,
    tokens_per_chunk: float,
    tokens_per_second: np.ndarray | None,
) -> int:
    offset = output.ttft
    # The fallback length may be a request cap, not a reported token count.
    if output.ttft == 0.0 and not output.itl and output.output_len_reported:
        offset = output.latency
    first = output.start_time + offset

    # Avoid NumPy setup for short streams and usage-only responses.
    if len(output.itl) < 64:
        count = 0
        for timestamp in accumulate(output.itl, initial=first):
            if window.start <= timestamp <= window.end:
                count += 1
                if tokens_per_second is not None:
                    bucket = max(0, math.ceil(timestamp - window.start) - 1)
                    tokens_per_second[bucket] += tokens_per_chunk
        return count

    # Start the cumulative sum at the absolute timestamp to preserve rounding.
    times = np.empty(len(output.itl) + 1)
    times[0] = first
    times[1:] = output.itl
    np.cumsum(times, out=times)
    selected = times[(times >= window.start) & (times <= window.end)]
    if tokens_per_second is not None:
        # Exact second boundaries belong to the preceding bucket.
        buckets = np.ceil(selected - window.start).astype(np.intp) - 1
        np.maximum(buckets, 0, out=buckets)
        np.add.at(tokens_per_second, buckets, tokens_per_chunk)
    return len(selected)


def _output_tokens_in_window(
    outputs: Sequence[RequestFuncOutput],
    output_lens: Sequence[int],
    retokenized_output_lens: Sequence[int],
    window: ConcurrencyWindow,
    *,
    tokens_per_second: np.ndarray | None = None,
) -> tuple[float, float]:
    output_tokens = 0.0
    retokenized_tokens = 0.0

    for output, output_len, retokenized_len in zip(
        outputs, output_lens, retokenized_output_lens
    ):
        if not output.success or output.latency <= 0:
            continue

        chunk_count = 1 + len(output.itl)
        chunks_in_window = _count_chunks_in_window(
            output,
            window,
            tokens_per_chunk=output_len / chunk_count,
            tokens_per_second=tokens_per_second,
        )
        fraction_in_window = chunks_in_window / chunk_count
        output_tokens += output_len * fraction_in_window
        retokenized_tokens += retokenized_len * fraction_in_window

    return output_tokens, retokenized_tokens


def calculate_steady_state_metrics(
    outputs: Sequence[RequestFuncOutput],
    tokenizer: PreTrainedTokenizerBase,
    concurrency_ratio: float,
    input_requests: Optional[Sequence[DatasetRow]] = None,
) -> SteadyStateMetrics:
    """Calculate token throughput metrics for the steady-state window.

    Input tokens do not have per-token timestamps. Their throughput therefore uses
    an arrival-based definition: prompt tokens from successful requests that start
    inside the half-open measurement window ``[start, end)`` divided by its duration.
    ``None`` is reported when aligned input requests are unavailable, as in the
    current multi-turn serving benchmark.
    """
    window = find_steady_state_window(outputs, concurrency_ratio)

    if input_requests is not None and len(input_requests) != len(outputs):
        raise ValueError("input requests and outputs must have the same length")

    if input_requests is None:
        total_input = None
        input_throughput = None
    else:
        total_input = sum(
            request.prompt_len
            for request, output in zip(input_requests, outputs)
            if output.success and window.start <= output.start_time < window.end
        )
        input_throughput = total_input / window.duration

    output_lens = [output.output_len if output.success else 0 for output in outputs]
    retokenized_output_lens = [
        retokenize_output_len(output, tokenizer) for output in outputs
    ]
    tokens_per_second = np.zeros(math.ceil(window.duration))
    total_output, total_output_retokenized = _output_tokens_in_window(
        outputs,
        output_lens,
        retokenized_output_lens,
        window,
        tokens_per_second=tokens_per_second,
    )

    successful = [output for output in outputs if output.success and output.latency > 0]
    completed = sum(
        window.start <= output.start_time + output.latency <= window.end
        for output in successful
    )
    overlap_duration = sum(
        max(
            0.0,
            min(output.start_time + output.latency, window.end)
            - max(output.start_time, window.start),
        )
        for output in successful
    )

    return SteadyStateMetrics(
        concurrency_ratio=concurrency_ratio,
        window_start=window.start,
        window_end=window.end,
        duration=window.duration,
        concurrency_threshold=window.concurrency_threshold,
        completed=completed,
        total_input=total_input,
        input_throughput=input_throughput,
        total_output=total_output,
        total_output_retokenized=total_output_retokenized,
        output_throughput=total_output / window.duration,
        output_throughput_retokenized=total_output_retokenized / window.duration,
        average_concurrency=overlap_duration / window.duration,
        peak_concurrency=window.peak_concurrency,
        peak_output_throughput=float(np.max(tokens_per_second)),
    )


def steady_state_output_throughput(
    outputs: Sequence[RequestFuncOutput],
    output_lens: Sequence[int],
    retokenized_output_lens: Sequence[int],
    concurrency_ratio: float,
) -> Tuple[float, float, float, int]:
    warnings.warn(
        "steady_state_output_throughput is deprecated and will be removed in the "
        "next release; use calculate_steady_state_metrics.",
        FutureWarning,
        stacklevel=2,
    )
    window = find_steady_state_window(outputs, concurrency_ratio)
    output_tokens, retokenized_tokens = _output_tokens_in_window(
        outputs, output_lens, retokenized_output_lens, window
    )
    return (
        output_tokens / window.duration,
        retokenized_tokens / window.duration,
        window.duration,
        window.concurrency_threshold,
    )


def print_steady_state_metrics(metrics: SteadyStateMetrics) -> None:
    if metrics.input_throughput is None:
        input_rows = [("Input token throughput (tok/s):", "N/A", "")]
    else:
        input_rows = [
            ("Input tokens:", metrics.total_input, ""),
            ("Input token throughput (tok/s):", metrics.input_throughput, ".2f"),
        ]
    print_title("Steady-State Result")
    print_rows(
        [
            ("Concurrency ratio:", metrics.concurrency_ratio, ".2f"),
            ("Measurement duration (s):", metrics.duration, ".2f"),
            ("Minimum concurrency:", metrics.concurrency_threshold, ""),
            ("Completed requests:", metrics.completed, ""),
            *input_rows,
            ("Generated tokens:", metrics.total_output, ".2f"),
            ("Output token throughput (tok/s):", metrics.output_throughput, ".2f"),
            (
                "Output throughput, retokenized (tok/s):",
                metrics.output_throughput_retokenized,
                ".2f",
            ),
            ("Average concurrency:", metrics.average_concurrency, ".2f"),
            ("Peak concurrency:", metrics.peak_concurrency, ""),
            (
                "Peak output throughput (tok/s):",
                metrics.peak_output_throughput,
                ".2f",
            ),
        ]
    )
    print_end()
