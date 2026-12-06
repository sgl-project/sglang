# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (timeline.py).
from __future__ import annotations

import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptSegment:
    start: float
    end: float
    prompt: str


def parse_prompt_timeline(
    prompt: str | list | dict,
    duration: float | None = None,
) -> list[PromptSegment]:
    """Parse a prompt timeline JSON into chronological segments.

    Accepted shapes::

        [{"time_range": [0, 5], "Style": "...", ...}, ...]
        [{"start": 0, "end": 5, "prompt": "..."}, ...]
        [[0, 5, "..."], ...]
        {"start": 0, "end": 5, "prompt": "..."}
        "plain prompt"  ->  one segment covering ``duration``

    A dict with ``time_range`` is encoded as JSON without that key, matching
    the structured captions used by the benchmark.
    """
    data = _load(prompt)
    segments = _parse(data, duration)
    return _validate(segments, duration)


def _load(prompt: str | list | dict):
    if not isinstance(prompt, str):
        return prompt
    text = prompt.strip()
    if not text.startswith(("[", "{")):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("prompt is not valid timeline JSON") from exc


def _parse(data, duration: float | None) -> list[PromptSegment]:
    if isinstance(data, str):
        return [PromptSegment(0.0, duration or 1.0, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [
                PromptSegment(
                    0.0, duration or 1.0, json.dumps(data, ensure_ascii=False)
                )
            ]
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("prompt timeline must be a non-empty JSON list")

    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, text = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                text = (
                    item["prompt"]
                    if set(item) == {"prompt"}
                    else json.dumps(item, ensure_ascii=False)
                )
            else:
                raise ValueError(
                    f"prompt timeline item {index} needs start/end/prompt or time_range"
                )
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, text = item
        else:
            raise ValueError(f"prompt timeline item {index} has unsupported shape")
        segments.append(PromptSegment(float(start), float(end), str(text)))
    return segments


def _validate(
    segments: list[PromptSegment], duration: float | None
) -> list[PromptSegment]:
    previous_end = 0.0
    for index, segment in enumerate(segments):
        if not math.isfinite(segment.start) or not math.isfinite(segment.end):
            raise ValueError(f"prompt timeline item {index} has non-finite times")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(
                f"prompt timeline item {index} has invalid range "
                f"[{segment.start}, {segment.end}]"
            )
        if segment.start < previous_end - 1e-6:
            raise ValueError(
                f"prompt timeline item {index} overlaps the previous segment"
            )
        if segment.start > previous_end + 1e-6:
            # Avatar samples the head at zero and the body every half-second.
            # An interval ending at a sample excludes it; the next start includes it.
            if duration is None or (
                previous_end < duration
                and math.ceil(previous_end * 2) / 2 < min(segment.start, duration)
            ):
                raise ValueError(
                    "Vidu S3 prompt timeline must cover sampled times without gaps"
                )
        elif segment.start != previous_end:
            # The backbone selects captions using exact half-open intervals.
            if segment.end <= previous_end:
                raise ValueError(
                    f"prompt timeline item {index} ends within the previous segment"
                )
            segments[index] = PromptSegment(previous_end, segment.end, segment.prompt)
        previous_end = segment.end

    if duration is not None:
        duration = float(duration)
        if duration <= 0:
            raise ValueError("duration must be positive")
        if segments[-1].end < duration:
            tail = segments[-1]
            segments[-1] = PromptSegment(tail.start, duration, tail.prompt)
        segments = [
            PromptSegment(s.start, min(s.end, duration), s.prompt)
            for s in segments
            if s.start < duration
        ]
        if not segments:
            raise ValueError(f"prompt timeline has no segment within {duration}s")
    return segments
