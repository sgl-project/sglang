"""Protocol-v4 isolated multi-question packing and readout probability helpers."""

import math
from typing import Iterable, List, Sequence, Tuple


def append_isolated_question(
    packed: List[int],
    anchors: List[int],
    candidates: List[List[int]],
    *,
    ids: List[int],
    labels: List[int],
    images: Sequence,
    is_first: bool,
    separator: int,
    marker: int,
    max_length: int,
) -> None:
    if separator == marker:
        raise ValueError(
            "isolated separator and readout marker must be distinct tokens"
        )
    expected_separators = 1 if is_first else 0
    if (
        images
        or not ids
        or ids.count(separator) != expected_separators
        or ids.count(marker) != 1
        or ids[-1] != marker
        or (is_first and ids.index(marker) <= ids.index(separator))
    ):
        raise ValueError(
            "expected text-only protocol-v4 question chunk with one final marker"
        )
    if len(packed) + len(ids) > max_length:
        raise ValueError(
            f"isolated prompt has at least {len(packed) + len(ids)} tokens, "
            f"limit is {max_length}; no truncation"
        )
    packed.extend(ids)
    anchors.append(len(packed) - 1)
    candidates.append(labels)


def pack_questions(
    encoded: Iterable[Tuple[List[int], List[int], Sequence]],
    separator: int,
    marker: int,
    max_length: int,
) -> Tuple[List[int], List[int], List[List[int]]]:
    packed, anchors, candidates = [], [], []
    for index, (ids, labels, images) in enumerate(encoded):
        append_isolated_question(
            packed,
            anchors,
            candidates,
            ids=ids,
            labels=labels,
            images=images,
            is_first=(index == 0),
            separator=separator,
            marker=marker,
            max_length=max_length,
        )
    if not candidates:
        raise ValueError("isolated requests need at least one question")
    return packed, anchors, candidates


def probabilities(
    logprob_rows: Sequence[Sequence[Tuple[float, int, object]]],
    candidates: Sequence[Sequence[int]],
    temperature: float,
) -> List[List[float]]:
    if (
        len(logprob_rows) != len(candidates)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise RuntimeError("incomplete isolated marker scores or invalid temperature")
    results = []
    for raw, labels in zip(logprob_rows, candidates):
        by_id = {token: value for value, token, _ in (raw or ())}
        if not labels or any(
            token not in by_id or not math.isfinite(by_id[token]) for token in labels
        ):
            raise RuntimeError("missing or nonfinite isolated candidate logits")
        logits = [by_id[token] for token in labels]
        maximum = max(logits)
        weights = [math.exp((value - maximum) / temperature) for value in logits]
        total = math.fsum(weights)
        results.append([value / total for value in weights])
    return results
